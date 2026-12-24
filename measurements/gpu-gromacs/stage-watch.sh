#!/usr/bin/env bash
# Stage the #125 lagotto-watch legs: watch_run.sh, tach_host.sh plus each leg's task-run spec with ${COOKBOOK_BUCKET}
# substituted, under inputs/gpu-watch/, and print the sha256 each *.lagotto.yaml pins. The specs are
# the repo's own, unchanged except b2w-g6-4xl (b2f-g6-4xl without its OpenMM and Amber legs), b4w-l40s
# (b4-l40s without the DCGM canary its card already ran), tach_host.sh in the B2/B3 legs, and the
# CPU wiring canaries (w0-*). The scripts and data the specs name are already staged by B2/B3; the tach
# binary is the v0.1.2 release asset (tach_linux_amd64, sha256 3f620de4...), staged under inputs/tach/0.1.2/.
# Cross-region (#125, approved 2026-12-22 for the RTX PRO 6000 and g6f only): each of those three legs is also
# staged as LEG.REGION for us-east-1 and us-east-2, the same spec with placement.ami set to that region's copy of
# the same DLAMI build (20261215, owner 898082745236), so watch_run.sh's box check holds there. Its command,
# inputs and output prefix are unchanged, and the bucket stays where it is, so those legs stage cross-region.
# With a second argument, the leg's lagotto config is written there per region, region/ami/name/leg rewritten.
# B5 (#125) reuses it for its own legs through three overrides: LEGS (the specs staged under inputs/gpu-watch/), XLEGS (the
# legs also staged per east region, with their configs derived) and SHARED (the shared scripts staged beside them; B5
# stages only watch_run.sh there, unchanged, and its own scripts under inputs/gpu-b5/ with stage-b5.sh).
# Usage: [LEGS=... XLEGS=... SHARED=...] stage-watch.sh <bucket> [config-out-dir]
set -euo pipefail
B="${1:?pass your bucket}"
CO="${2:-}"
M="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
stage() {  # LOCAL KEY
  aws s3 cp "$1" "s3://$B/inputs/gpu-watch/$2" --only-show-errors
  printf '%s  %s\n' "$(shasum -a 256 "$1" | cut -c1-64)" "$2"
}
for f in ${SHARED:-gpu-gromacs/watch_run.sh gpu-gromacs/tach_host.sh gpu-pytorch/b4_watch.sh}; do
  stage "$M/$f" "${f#*/}"
done
for s in ${LEGS:-gpu-gromacs/w0-canary gpu-gromacs/w0-kill gpu-gromacs/w0-canary2 gpu-gromacs/b2w-g6-4xl gpu-gromacs/b2f-rtx6000 \
         gpu-gromacs/b2f-g6f gpu-openmm/b2f-l40s gpu-relion/b3-l4x1 gpu-relion/b3-l4x4 \
         gpu-pytorch/b4w-l40s gpu-pytorch/b4-rtx6000}; do
  leg=${s#*/}
  sed "s|\${COOKBOOK_BUCKET}|$B|g" "$M/$s.task.json" > "$T/$leg.task.json"
  stage "$T/$leg.task.json" "$leg.task.json"
done
W2_AMI=ami-08fbb02d44c187ac9   # the specs' placement.ami (us-west-2)
for s in ${XLEGS:-gpu-gromacs/b2f-rtx6000 gpu-gromacs/b2f-g6f gpu-pytorch/b4-rtx6000}; do
  leg=${s#*/}
  for ra in us-east-1:ami-0357de377c971b7e8 us-east-2:ami-050e00dacdde7bbc9; do
    r=${ra%%:*} a=${ra#*:} x=$leg.${ra%%:*}
    sed -e "s|\${COOKBOOK_BUCKET}|$B|g" -e "s|\"ami\": \"$W2_AMI\"|\"ami\": \"$a\"|" "$M/$s.task.json" > "$T/$x.task.json"
    [ "$(grep -c "\"ami\": \"$a\"" "$T/$x.task.json")" = 1 ] || { echo "$s: placement.ami was not rewritten" >&2; exit 1; }
    line=$(stage "$T/$x.task.json" "$x.task.json"); echo "$line"
    [ -n "$CO" ] || continue
    { echo "# DERIVED by stage-watch.sh from $leg.lagotto.yaml for $r: region, ami, name and the leg rewritten; nothing else."
      sed -e "s|^name: cookbook-$leg\$|name: cookbook-$leg-$r|" -e "s|^region: us-west-2\$|region: $r|" -e "s|^ami: $W2_AMI\$|ami: $a|" \
          -e "s|^  leg: $leg\$|  leg: $x|" -e "s|prestop $leg\"\$|prestop $x\"|" \
          -e "s|watch_run.sh run $leg [0-9a-f]\{64\}\$|watch_run.sh run $x ${line%% *}|" "$M/$s.lagotto.yaml"; } > "$CO/$x.lagotto.yaml"
    for want in "^name: cookbook-$leg-$r\$" "^region: $r\$" "^ami: $a\$" "^  leg: $x\$" "prestop $x\"\$" "run $x ${line%% *}\$"; do
      [ "$(grep -c -- "$want" "$CO/$x.lagotto.yaml")" = 1 ] || { echo "$CO/$x.lagotto.yaml: not exactly one line matching $want" >&2; exit 1; }
    done
  done
done
