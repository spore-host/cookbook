#!/usr/bin/env bash
# Stage the #125 lagotto-watch legs: watch_run.sh, tach_host.sh plus each leg's task-run spec with ${COOKBOOK_BUCKET}
# substituted, under inputs/gpu-watch/, and print the sha256 each *.lagotto.yaml pins. The specs are
# the repo's own, unchanged except b2w-g6-4xl (b2f-g6-4xl without its OpenMM and Amber legs), b4w-l40s
# (b4-l40s without the DCGM canary its card already ran), tach_host.sh in the B2/B3 legs, and the
# CPU wiring canaries (w0-*). The scripts and data the specs name are already staged by B2/B3; the tach
# binary is the v0.1.2 release asset (tach_linux_amd64, sha256 3f620de4...), staged under inputs/tach/0.1.2/.
# Usage: stage-watch.sh <bucket>
set -euo pipefail
B="${1:?pass your bucket}"
M="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
stage() {  # LOCAL KEY
  aws s3 cp "$1" "s3://$B/inputs/gpu-watch/$2" --only-show-errors
  printf '%s  %s\n' "$(shasum -a 256 "$1" | cut -c1-64)" "$2"
}
stage "$M/gpu-gromacs/watch_run.sh" watch_run.sh
stage "$M/gpu-gromacs/tach_host.sh" tach_host.sh
stage "$M/gpu-pytorch/b4_watch.sh" b4_watch.sh
for s in gpu-gromacs/w0-canary gpu-gromacs/w0-kill gpu-gromacs/w0-canary2 gpu-gromacs/b2w-g6-4xl gpu-gromacs/b2f-rtx6000 \
         gpu-gromacs/b2f-g6f gpu-openmm/b2f-l40s gpu-relion/b3-l4x1 gpu-relion/b3-l4x4 \
         gpu-pytorch/b4w-l40s gpu-pytorch/b4-rtx6000; do
  leg=${s#*/}
  sed "s|\${COOKBOOK_BUCKET}|$B|g" "$M/$s.task.json" > "$T/$leg.task.json"
  stage "$T/$leg.task.json" "$leg.task.json"
done
