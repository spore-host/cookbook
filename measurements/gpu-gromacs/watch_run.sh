#!/bin/bash
# #125, capacity-blocked GPU legs: run an unchanged `spawn task run` spec on the LAUNCH path, which is
# what a hosted `lagotto watch --action spawn` fires (its spawn config is a launch config, not a
# TaskSpec). This does by hand what task run's wrapper does, in the same order: stage the spec's
# inputs, run its command, stage its outputs to the spec's own prefixes. It adds what the launch
# path lacks: the command's log, phase stamps and a completion record, uploaded beside the outputs
# on every exit path, and a pre-stop mode for a lifecycle kill (TTL or cost limit).
#
#   watch_run.sh run     LEG SPEC_SHA256   the spawn config's command (launch --command runs as ec2-user)
#   watch_run.sh prestop LEG               the spawn config's pre_stop (spored, before a lifecycle stop)
#
# The spec is s3://$BUCKET/inputs/gpu-watch/LEG.task.json, the repo's spec with ${COOKBOOK_BUCKET}
# substituted, checked against SPEC_SHA256 before anything runs. Nothing here can fail the run
# early: every step records its rc and carries on to the uploads (launch --command runs under
# `bash -e`, so the bootstrap's first line is `set +e` and this script re-asserts it).
set +e
BUCKET=cookbook-942542972736-us-west-2
export AWS_DEFAULT_REGION=us-west-2 AWS_REGION=us-west-2
MODE=$1 LEG=$2 WANT=$3
W=/tmp/watch                       # the runner's own files; never inside the spec's output dirs
mkdir -p "$W" 2>/dev/null
now() { date -u +%FT%T.%3NZ; }
ph() { echo "watch: [$(now)] $*" >> "$W/phases.txt"; echo "watch: [$(now)] $*"; }

# upload_outputs: the spec's outputs (a source ending in / is a directory, as in task run), then the
# runner's log, phases and record; the record goes last, so its presence means the rest landed
upload_outputs() {  # STATE REASON
  local state=$1 reason=$2 src dst rc orc=0 prefix=""
  [ -d /tmp/out ] && sudo chown -R "$(id -u):$(id -g)" /tmp/out 2>/dev/null
  ph "stage-out start"
  while IFS=$'\t' read -r src dst; do
    [ -n "$src" ] || continue
    [ -n "$prefix" ] || prefix=$dst
    if [ "${src%/}" != "$src" ]; then
      if [ -d "$src" ]; then aws s3 cp --recursive --only-show-errors "$src" "$dst"; rc=$?; else rc=99; fi
    else
      aws s3 cp --only-show-errors "$src" "$dst"; rc=$?
    fi
    ph "stage-out $src -> $dst rc=$rc"
    [ "$rc" = 0 ] || orc=$rc
  done < "$W/outputs.tsv"
  ph "stage-out done rc=$orc"
  [ -n "$prefix" ] || prefix="s3://$BUCKET/runs-x86_64/gpu-watch/$LEG/"   # spec never parsed
  prefix=${prefix%/}/
  PREFIX=$prefix
  local T iid itype az ami
  T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 120')
  md() { curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" "http://169.254.169.254/latest/meta-data/$1"; }
  iid=$(md instance-id) itype=$(md instance-type) az=$(md placement/availability-zone) ami=$(md ami-id)
  aws ec2 describe-tags --filters "Name=resource-id,Values=$iid" --output text > "$W/instance-tags.txt" 2>&1
  [ -s "$W/command.log" ] && aws s3 cp --only-show-errors "$W/command.log" "${prefix}launch-command.log"
  aws s3 cp --only-show-errors "$W/instance-tags.txt" "${prefix}launch-instance-tags.txt"
  aws s3 cp --only-show-errors "$W/phases.txt" "${prefix}launch-phases.txt"
  cat > "$W/completion.json" <<EOF
{"leg": "$LEG", "path": "lagotto watch -> spawn launch --command", "state": "$state", "reason": "$reason",
 "command_rc": ${CMD_RC:-null}, "stage_in_rc": ${IN_RC:-null}, "stage_out_rc": $orc,
 "spec_sha256": "${WANT:-}", "instance_id": "$iid", "instance_type": "$itype", "az": "$az", "ami": "$ami",
 "runner_started_at": "${T0:-}", "ended_at": "$(date -u +%FT%TZ)", "boot_to_runner_s": "${BOOT_S:-}"}
EOF
  aws s3 cp --only-show-errors "$W/completion.json" "${prefix}launch-completion.json"; rc=$?
  [ "$rc" = 0 ] && touch "$W/UPLOADED"
  return $orc
}

if [ "$MODE" = prestop ]; then
  # spored runs this before a lifecycle stop/terminate. On the normal path the runner has already
  # uploaded everything and exited; then there is nothing to do.
  [ -e "$W/UPLOADED" ] && exit 0
  ph "pre-stop fired before the runner finished: a lifecycle kill (TTL or cost limit)"
  [ -s "$W/outputs.tsv" ] || : > "$W/outputs.tsv"
  CMD_RC=null upload_outputs killed "pre-stop: the instance was stopped before the command finished (TTL or cost limit)"
  exit 0
fi

T0=$(date -u +%FT%TZ)
BOOT_S=$(awk '{printf "%d", $1}' /proc/uptime)
# lagotto 0.78.0 confirms a landing only at its next poll (~5 min), and an --until-landed watch whose
# instance is gone by then records landing_failed and launches it again (measured 2026-12-20: the w0-canary
# finished in 2 min, self-terminated, and was relaunched). So on every exit path the runner holds until
# MIN_UP s of uptime; a GPU leg that ran its course is past it already, and a fast failure costs one hold,
# not a relaunch per poll.
MIN_UP=480
hold_min_up() {
  local up
  up=$(awk '{printf "%d", $1}' /proc/uptime)
  if [ "$up" -lt "$MIN_UP" ]; then ph "hold: uptime ${up}s < ${MIN_UP}s, sleeping $((MIN_UP - up))s so the poller sees the instance running"; sleep $((MIN_UP - up)); fi
}
trap hold_min_up EXIT
: > "$W/outputs.tsv"
ph "runner start leg=$LEG uptime_s=$BOOT_S user=$(id -un) shell_opts=$-"
SPEC=$W/spec.json
aws s3 cp --only-show-errors "s3://$BUCKET/inputs/gpu-watch/$LEG.task.json" "$SPEC"
if ! echo "$WANT  $SPEC" | sha256sum -c --quiet; then
  ph "FAIL: spec missing or not its pin ($WANT)"
  upload_outputs failed "spec did not match its pin"; exit 3
fi
# the plan: inputs, outputs and the command body, from the spec itself (host python3, stdlib only)
python3 -I - "$SPEC" "$W" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); w = sys.argv[2]
c = d["command"]
assert c[:2] == ["bash", "-c"] and len(c) == 3, "command is not [bash, -c, body]"
assert "container" not in d, "a container spec is task run's path, not this one"
open(w + "/body.sh", "w").write(c[2])
with open(w + "/inputs.tsv", "w") as f:
    for i in d.get("inputs", []): f.write(i["source"] + "\t" + i["destination"] + "\n")
with open(w + "/outputs.tsv", "w") as f:
    for o in d.get("outputs", []): f.write(o["source"] + "\t" + o["destination"] + "\n")
open(w + "/want.txt", "w").write(d["resources"]["instance_type"] + " " + d.get("placement", {}).get("ami", "-") + "\n")
print("spec", d["task_id"], d["resources"]["instance_type"], "inputs", len(d.get("inputs", [])), "outputs", len(d.get("outputs", [])))
PY
PRC=$?
if [ "$PRC" != 0 ] || [ ! -s "$W/body.sh" ]; then
  ph "FAIL: spec did not parse (rc=$PRC)"; upload_outputs failed "spec did not parse"; exit 3
fi
ph "spec ok $(python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["task_id"])' "$SPEC")"
# the box the watch launched must be the one the spec was written for: type and AMI, from IMDS
TK=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 120')
HAVE="$(curl -s -m 5 -H "X-aws-ec2-metadata-token: $TK" http://169.254.169.254/latest/meta-data/instance-type) $(curl -s -m 5 -H "X-aws-ec2-metadata-token: $TK" http://169.254.169.254/latest/meta-data/ami-id)"
read -r WT WA < "$W/want.txt"
if [ "$WA" = "-" ]; then BOX_OK=$([ "${HAVE% *}" = "$WT" ] && echo 1); else BOX_OK=$([ "$HAVE" = "$WT $WA" ] && echo 1); fi
if [ -z "$BOX_OK" ]; then
  ph "FAIL: launched on [$HAVE], the spec wants [$WT $WA]"; upload_outputs failed "wrong instance type or AMI: [$HAVE] vs [$WT $WA]"; exit 3
fi
ph "box ok: $HAVE"

ph "stage-in start"
IN_RC=0
while IFS=$'\t' read -r src dst; do
  [ -n "$src" ] || continue
  if [ "${src%/}" != "$src" ]; then mkdir -p "$dst"; aws s3 cp --recursive --only-show-errors "$src" "$dst"; rc=$?
  else mkdir -p "$(dirname "$dst")"; aws s3 cp --only-show-errors "$src" "$dst"; rc=$?; fi
  [ "$rc" = 0 ] || { IN_RC=$rc; ph "stage-in FAILED rc=$rc $src"; }
done < "$W/inputs.tsv"
ph "stage-in done rc=$IN_RC bytes=$(du -sb /tmp 2>/dev/null | cut -f1)"
if [ "$IN_RC" != 0 ]; then
  upload_outputs failed "stage-in failed (rc=$IN_RC); the command did not run"; exit 4
fi

ph "command start"
( cd /tmp && bash "$W/body.sh" ) > "$W/command.log" 2>&1
CMD_RC=$?
ph "command exit rc=$CMD_RC"
if [ "$CMD_RC" = 0 ]; then STATE=completed REASON="the spec's own pass line succeeded"
else STATE=failed REASON="the spec's command exited $CMD_RC; its own smoke checks say why"; fi
upload_outputs "$STATE" "$REASON"
ORC=$?
ph "runner end command_rc=$CMD_RC stage_out_rc=$ORC"
aws s3 cp --only-show-errors "$W/phases.txt" "${PREFIX}launch-phases.txt"
[ "$CMD_RC" = 0 ] && [ "$ORC" = 0 ]
