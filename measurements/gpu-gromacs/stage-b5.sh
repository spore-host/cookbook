#!/usr/bin/env bash
# Stage B5 (#125): the scripts every B5 spec pins, under inputs/gpu-b5/ (B2's and B4's, the ones B5 extended, and B5's
# tach#50 reader, b5_tach50.py), then the four watch legs through stage-watch.sh (their specs under inputs/gpu-watch/; the
# RTX PRO 6000, quarter-L4 and, from 2026-12-24, H100 legs also per east region, with their lagotto configs derived into
# config-out-dir), and print every sha256. The data are already staged: benchRIB.tpr (d8ad9ec4..., unzipped from mpinat's benchRIB.zip 39acb014...)
# at inputs/gromacs/, tach v0.1.3's binary (106d91c3...) at inputs/tach/0.1.3/.
# Usage: stage-b5.sh <bucket> <config-out-dir>
set -euo pipefail
B="${1:?pass your bucket}"
CO="${2:?pass a directory for the derived east-region configs}"
M="$(cd "$(dirname "$0")/.." && pwd)"
for f in gpu-gromacs/b2_host.sh gpu-gromacs/b2_in_lib.sh gpu-gromacs/tach_host.sh gpu-gromacs/b2_gmx.sh gpu-amber/b2_amber.sh \
         gpu-openmm/b2_omm.sh gpu-openmm/b2_omm.py gpu-pytorch/b4_host.sh gpu-pytorch/b4_torch.sh gpu-pytorch/b4_torch.py \
         gpu-pytorch/b4_ladder.py gpu-lammps/b4_lmp.sh gpu-lammps/b4_lmp_check.py gpu-pytorch/b5_tach50.py; do
  aws s3 cp "$M/$f" "s3://$B/inputs/gpu-b5/${f#*/}" --only-show-errors
  printf '%s  gpu-b5/%s\n' "$(shasum -a 256 "$M/$f" | cut -c1-64)" "${f#*/}"
done
SHARED="gpu-gromacs/watch_run.sh" \
LEGS="gpu-gromacs/b5-l40s gpu-gromacs/b5-rtx6000 gpu-gromacs/b5-g6f gpu-gromacs/b5-h100" \
XLEGS="gpu-gromacs/b5-rtx6000 gpu-gromacs/b5-g6f gpu-gromacs/b5-h100" \
  "$M/gpu-gromacs/stage-watch.sh" "$B" "$CO"
