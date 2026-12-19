#!/usr/bin/env bash
# Stage quant-depth: put the four objects its specs read where they read them, and check each against its
# pin. No new data: all four are recipes/salmon and recipes/kallisto outputs.
#
# The specs read r1 paths, the objects this repo's run read: pinned in pins.sha256, and the salmon index
# in ../salmon-real/index.sha256. Since 2026-12-19 `make run RECIPE=salmon` and `RECIPE=kallisto` write
# r2 instead (#127), so those pinned objects are never overwritten. In a bucket without an r1 object this
# copies the r2 one into place. S3 hashes every object itself (a CopyObject with SHA256; nothing is
# downloaded; all four are under CopyObject's 5 GB), and each hash is compared with its pin. A rebuilt
# index differs in bytes, so in another account the two indexes will not match: the script says which
# line to re-pin and exits 1.
#   bash measurements/quant-depth/stage-inputs.sh <bucket>
set -euo pipefail
B="${1:?pass your bucket}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PROBE="scratch/quant-depth-pin-check"
trap 'aws s3 rm --only-show-errors "s3://$B/$PROBE" 2>/dev/null || true' EXIT
s3sha() {  # s3sha <source key> <destination key>: copy server-side, print S3's full-object SHA256 as hex
  aws s3api copy-object --bucket "$B" --copy-source "$B/$1" --key "$2" --checksum-algorithm SHA256 \
      --query CopyObjectResult.ChecksumSHA256 --output text \
    | python3 -I -c 'import base64, sys; print(base64.b64decode(sys.stdin.read().strip()).hex())'
}
REPIN=0
for row in "inputs/kallisto/kallisto.idx inputs/kallisto/r2/kallisto.idx pins.sha256" \
           "runs/kallisto/r1/abundance.tsv runs/kallisto/r2/abundance.tsv pins.sha256" \
           "runs/salmon/r1/quant-c8g-16t.sf runs/salmon/r2/quant-c8g-16t.sf pins.sha256" \
           "runs/salmon/r1/salmon-index.tar runs/salmon/r2/salmon-index.tar ../salmon-real/index.sha256"; do
  read -r R1 R2 PINS <<< "$row"
  PIN=$(awk -v k="$R1" '$2 == k {print $1}' "$HERE/$PINS")
  if aws s3 ls "s3://$B/$R1" > /dev/null 2>&1; then
    GOT=$(s3sha "$R1" "$PROBE")
  else
    aws s3 ls "s3://$B/$R2" > /dev/null 2>&1 \
      || { echo "missing s3://$B/$R2 -- run 'make run RECIPE=salmon' and 'make run RECIPE=kallisto' first" >&2; exit 1; }
    echo "copying $R2 to $R1 (server-side)"
    GOT=$(s3sha "$R2" "$R1")
  fi
  if [ -n "$PIN" ] && [ "$GOT" = "$PIN" ]; then echo "pinned   $R1"
  else echo "RE-PIN   $R1 is $GOT; $PINS pins ${PIN:-nothing}" >&2; REPIN=1; fi
done
if [ "$REPIN" = 1 ]; then
  echo "These are not the bytes this repo's run read. Index builds are not byte-reproducible, and the" >&2
  echo "recipes' 2026-12-19 rebuilds of both indexes left salmon's quant.sf and kallisto's Graviton4" >&2
  echo "abundance.tsv byte-identical, so the science is unchanged. But the pins no longer name the bytes" >&2
  echo "you will run: put each sha256 above in the file named, then run this again." >&2
  exit 1
fi
