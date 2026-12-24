# #125 capacity-blocked GPU legs: run each GPU container under tach (scttfrdmn/tach, the release binary by
# sha256, attested by its own release workflow), which records DCGM GPU usage for right-sizing. v0.1.2 through
# 2026-12-22 (3f620de4..., the copy staged at inputs/gpu-watch/); v0.1.3 from B5 on (106d91c3..., staged at
# inputs/gpu-b5/). B5 also adds TACH_PROFILE (the profile of a container-level run, hpc).
# Sourced after b2_host.sh (and b3_host.sh). It defines tach_setup and tach_or_plain and redefines run_in
# with b2_host.sh's docker run unchanged, so a GPU container (gpu=1) runs as `tach -- docker run ...`.
# The 1 Hz nvidia-smi series inside each container is unchanged and stays the record's util_series; tach
# is additional, and nothing here can fail a leg:
#   - tach_setup starts the DCGM host engine, records the maintainer's raw dcgmi canary (DCGM 4.8 is
#     unvalidated by tach, tach#76) and a 30 s `tach -- sleep 30`, all under $OUT/tach/. TACH_OK=1 only if
#     that canary has >= 25 samples per GPU, sample_coverage >= 0.9, and dcp true, unless dcgmi lists no
#     profiling metrics at all (a vGPU may not: tach#8, a device-only read). Otherwise every container
#     runs without tach and the reason is in tach-setup.txt.
#   - tach exits 1 before it starts its command when dcgmi cannot read the GPUs. The wrapped command
#     writes a marker first, so a container that tach never started is run again without tach.
TACH_SRC=/tmp/tach_linux_amd64   # a spec input
TACH_SHA=106d91c3d862b37fef6dfe31614d5c98d2990312ac05fa3f4499ebefbafccdf4   # v0.1.3
TACH=/tmp/tach-bin/tach
TOUT=$OUT/tach
TACH_OK=0 TACH_WHY="tach_setup did not run" TACH_LEG="" TACH_PRICE=0

tach_setup() {  # LEG PRICE_PER_HOUR (the on-demand rate spawn printed for this type)
  TACH_LEG=$1 TACH_PRICE=$2
  local S R i c n=0 rc prof=0 v
  mkdir -p "$TOUT/dcgm-raw" /tmp/tach-bin
  S=$TOUT/tach-setup.txt R=$TOUT/dcgm-raw
  echo "tach_setup start $(date -u +%FT%TZ) leg=$TACH_LEG price_per_hour=$TACH_PRICE" >> "$S"
  if echo "$TACH_SHA  $TACH_SRC" | sha256sum -c --quiet >> "$S" 2>&1; then
    install -m 0755 "$TACH_SRC" "$TACH" >> "$S" 2>&1
    "$TACH" version >> "$S" 2>&1
  else
    echo "the tach binary is missing or not its pin" >> "$S"
  fi
  { systemctl cat nvidia-dcgm || systemctl cat dcgm; } > "$R/0-systemctl-cat.txt" 2>&1
  sudo systemctl --now enable nvidia-dcgm > "$R/0-systemctl-enable.txt" 2>&1
  rc=$?
  echo "sudo systemctl --now enable nvidia-dcgm rc=$rc; is-active: $(systemctl is-active nvidia-dcgm 2>&1)" >> "$S"
  for i in $(seq 1 15); do dcgmi discovery -l > /dev/null 2>&1 && break; sleep 2; done
  if ! dcgmi discovery -l > /dev/null 2>&1; then
    echo "dcgmi reached no host engine after the service start, so: sudo nv-hostengine" >> "$S"
    sudo nv-hostengine > "$R/0-nv-hostengine.txt" 2>&1
    echo "sudo nv-hostengine rc=$?" >> "$S"
    for i in $(seq 1 10); do dcgmi discovery -l > /dev/null 2>&1 && break; sleep 2; done
  fi
  # the maintainer's raw canary: each command's own output to its own file, nothing piped through it
  for c in "version:dcgmi --version" "discovery:dcgmi discovery -l" "profile:dcgmi profile -l -i 0" \
           "dmon-prof:dcgmi dmon -e 1002,1003,1004,1005,1006,1007,1013,1014,250,252,155,156 -d 1000 -c 5" \
           "dmon-dev:dcgmi dmon -e 1002,155,156,203,252 -c 3"; do
    n=$((n + 1))
    timeout -k 5 60 ${c#*:} > "$R/$n-${c%%:*}.txt" 2>&1
    rc=$?
    echo "\$ ${c#*:}  rc=$rc" >> "$S"
    [ "${c%%:*}" = profile ] && [ "$rc" = 0 ] && grep -qw 1002 "$R/$n-${c%%:*}.txt" && prof=1
  done
  echo "dcgmi profile -l lists profiling metrics (1002 sm_active): $prof" >> "$S"
  if [ -x "$TACH" ]; then
    timeout -k 10 120 "$TACH" --profile hpc --label "$TACH_LEG/canary-sleep30" --price-per-hour "$TACH_PRICE" \
      --csv "$TOUT/canary-sleep30.csv" -- sleep 30 > "$TOUT/canary-sleep30.log" 2>&1
    echo "tach --profile hpc -- sleep 30 rc=$?" >> "$S"
    v=$(python3 -I - "$TOUT/canary-sleep30.csv.summary.json" "$prof" <<'PY' 2>&1
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("no canary summary (%s)" % e.__class__.__name__)
    sys.exit()
g = [e for e in d.get("entities") or [] if e.get("type") == "GPU"]
cov, dcp = d.get("sample_coverage") or 0, d.get("dcp")
print("canary: dcp=%s sample_coverage=%s samples=%s unsupported_fields=%s gaps=%s findings=%s energy=%s" % (
    dcp, cov, [e.get("samples") for e in g], d.get("unsupported_fields"), d.get("sampling_gaps"),
    [f.get("code") for f in d.get("findings") or []], d.get("energy_method")))
bad = [] if g else ["no GPU entity"]
bad += ["GPU %s has %s samples" % (e.get("id"), e.get("samples")) for e in g if (e.get("samples") or 0) < 25]
if cov < 0.9:
    bad.append("sample_coverage %s" % cov)
if dcp is not True and sys.argv[2] == "1":
    bad.append("dcp %s while dcgmi profile -l lists profiling metrics" % dcp)
print("ok" if not bad else "; ".join(bad))
PY
)
    echo "$v" >> "$S"
    TACH_WHY=$(echo "$v" | tail -1)
  else
    TACH_WHY="no tach binary"
  fi
  [ "$TACH_WHY" = ok ] && TACH_OK=1
  echo "tach_setup end $(date -u +%FT%TZ) TACH_OK=$TACH_OK ($TACH_WHY)" >> "$S"
  hlog "tach_setup TACH_OK=$TACH_OK ($TACH_WHY)"
}

# tach_or_plain NAME CMD...: CMD under tach; CMD's output goes to $OUT/NAME.container.log, as run_in's does,
# and tach's own to $TOUT/NAME.tach.log, its samples to $TOUT/NAME.csv(.summary.json)
tach_or_plain() {
  local name=$1 rc; shift
  rm -f "$TOUT/$name.started"
  "$TACH" --profile "${TACH_PROFILE:-hpc}" --label "$TACH_LEG/$name" --price-per-hour "$TACH_PRICE" --csv "$TOUT/$name.csv" -- \
    bash -c ': > "$1"; log=$2; shift 2; exec "$@" > "$log" 2>&1' tach-run "$TOUT/$name.started" "$OUT/$name.container.log" "$@" \
    > "$TOUT/$name.tach.log" 2>&1
  rc=$?
  if [ ! -e "$TOUT/$name.started" ]; then
    hlog "tach did not start $name (rc=$rc: $(tr '\n' ' ' < "$TOUT/$name.tach.log" | cut -c1-300)); running it without tach"
    "$@" > "$OUT/$name.container.log" 2>&1
    rc=$?
  else
    hlog "tach $name rc=$rc summary=$([ -s "$TOUT/$name.csv.summary.json" ] && echo present || echo MISSING)"
  fi
  return $rc
}

# run_in NAME IMAGE GPU(1|0) USER SCRIPT [extra docker args...]: b2_host.sh's, with a GPU container under tach
run_in() {
  local name=$1 img=$2 gpu=$3 user=$4 script=$5 rc t0 on=off; shift 5
  local g=()
  [ "$gpu" = 1 ] && g=(--privileged --gpus all -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
  [ "$gpu" = 1 ] && [ "$TACH_OK" = 1 ] && on=on
  local d=(sudo docker run --rm "${g[@]}" --user "$user" --shm-size=8g
    -e OMPI_MCA_plm_rsh_agent=false -e HOME=/tmp -e TMPDIR=/tmp -e LC_ALL=C -e B2_NAME="$name"
    -v /tmp:/tmp "$@" "$img" bash -c "$script")
  t0=$(date +%s)
  hlog "run_in $name start ($img, gpu=$gpu, user=$user, tach=$on)"
  if [ "$on" = on ]; then
    tach_or_plain "$name" "${d[@]}"
  else
    "${d[@]}" > "$OUT/$name.container.log" 2>&1
  fi
  rc=$?
  hlog "run_in $name end rc=$rc wall=$(( $(date +%s) - t0 ))s"
  return $rc
}
