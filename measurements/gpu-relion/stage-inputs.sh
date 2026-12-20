#!/usr/bin/env bash
# Stage measurements/gpu-relion: the B3 scripts, plus its own copy of gpu-gromacs's b2_host.sh (same bytes,
# same pin) so another batch revising the B2 copy cannot change what these specs run. The particles,
# references and the depositors' outputs are relion-real's staged prefix, read in place.
# Usage: stage-inputs.sh <bucket>
set -euo pipefail
B="${1:?pass your bucket}"
D="$(cd "$(dirname "$0")" && pwd)"
aws s3 cp "$D/../gpu-gromacs/b2_host.sh" "s3://$B/inputs/gpu-relion/b2_host.sh" --only-show-errors
for f in b3_host.sh b3_relion.sh b3_report.py; do
  aws s3 cp "$D/$f" "s3://$B/inputs/gpu-relion/$f" --only-show-errors
done
echo "relion-real's prefix: $(aws s3 ls "s3://$B/inputs/relion-real/Tutorial5.0/" --recursive | wc -l) files (want 40)"
