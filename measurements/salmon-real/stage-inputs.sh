#!/usr/bin/env bash
# Stage salmon-real: put the three index tars its specs read where they read them, and check each
# against its pin. No new data: the reads and the cDNA are recipes/salmon's (`make stage RECIPE=salmon`),
# and each chip's tar is the index recipes/salmon built on that chip.
#
# The specs read <prefix>/salmon/r1/salmon-index.tar (runs/, and runs-x86_64/ and runs-amd/ for the x86
# legs), the builds index.sha256 pins. Since 2026-12-19 `make run RECIPE=salmon` writes r2 instead
# (#128), so those pinned objects are never overwritten. In a bucket without an r1 tar this copies the r2
# one into place. S3 hashes every tar itself (a CopyObject with SHA256; nothing is downloaded; each is
# 1.68 GB, under CopyObject's 5 GB), and each hash is compared with its pin. A rebuilt index differs in
# bytes, so in another account the tars will not match: the script says which line to re-pin and exits 1.
#   bash measurements/salmon-real/stage-inputs.sh <bucket>
set -euo pipefail
B="${1:?pass your bucket}"
HERE="$(cd "$(dirname "$0")" && pwd)"
for f in ERR188026_1.fastq.gz ERR188026_2.fastq.gz; do
  aws s3 ls "s3://$B/inputs/salmon-real/$f" > /dev/null 2>&1 \
    || { echo "missing s3://$B/inputs/salmon-real/$f -- run 'make stage RECIPE=salmon' first" >&2; exit 1; }
done
PROBE="scratch/salmon-real-pin-check"
trap 'aws s3 rm --only-show-errors "s3://$B/$PROBE" 2>/dev/null || true' EXIT
s3sha() {  # s3sha <source key> <destination key>: copy server-side, print S3's full-object SHA256 as hex
  aws s3api copy-object --bucket "$B" --copy-source "$B/$1" --key "$2" --checksum-algorithm SHA256 \
      --query CopyObjectResult.ChecksumSHA256 --output text \
    | python3 -I -c 'import base64, sys; print(base64.b64decode(sys.stdin.read().strip()).hex())'
}
REPIN=0
for row in "runs arm64" "runs-x86_64 x86_64" "runs-amd amd"; do
  read -r P ARCH <<< "$row"
  R1=$P/salmon/r1/salmon-index.tar; R2=$P/salmon/r2/salmon-index.tar
  PIN=$(awk -v k="$R1" '$2 == k {print $1}' "$HERE/index.sha256")
  LINE=$(awk -v k="$R1" '$2 == k {print NR}' "$HERE/index.sha256")
  if aws s3 ls "s3://$B/$R1" > /dev/null 2>&1; then
    GOT=$(s3sha "$R1" "$PROBE")
  else
    aws s3 ls "s3://$B/$R2" > /dev/null 2>&1 \
      || { echo "missing s3://$B/$R2 -- run 'make run RECIPE=salmon ARCH=$ARCH' first" >&2; exit 1; }
    echo "copying $R2 to $R1 (server-side)"
    GOT=$(s3sha "$R2" "$R1")
  fi
  if [ -n "$PIN" ] && [ "$GOT" = "$PIN" ]; then echo "pinned   $R1"
  else echo "RE-PIN   $R1 is $GOT; index.sha256 line ${LINE:-?} pins ${PIN:-nothing}" >&2; REPIN=1; fi
done
if [ "$REPIN" = 1 ]; then
  echo "These are not the index builds this repo's runs read. A salmon index tar is not byte-reproducible," >&2
  echo "and recipes/salmon's 2026-12-19 rebuilds on all three chips left quant.sf byte-identical to the" >&2
  echo "pinned table (sha256 7ea70b61...), so the science is unchanged. But index.sha256 no longer names the" >&2
  echo "bytes you will run: put each sha256 above on the line named, then run this again." >&2
  exit 1
fi
