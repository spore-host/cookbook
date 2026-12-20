#!/usr/bin/env bash
# Stage rsem-real. No new data: the reads (ERR188026) and the transcriptome (Ensembl 116 cDNA) are
# the bytes salmon-real already staged, and salmon-real's own Graviton4 quant.sf is copied
# server-side as the cross-check's other half.
#
# DATA TIER: durable public ids, then build.
#   ERR188026 (ENA, Geuvadis GEUV:NA20510, 15,800,127 pairs), pinned by ENA's fastq_md5.
#   Ensembl release-116 Homo_sapiens.GRCh38.cdna.all.fa.gz, pinned by Ensembl's CHECKSUMS; release
#   paths are immutable.
#   The RSEM reference and the bowtie2 alignment (build tier) are made once on Graviton4 by tasks
#   00 and 01 and pinned by sha256 in inputs.sha256, which every quant task checks first.
#
# The scripts are staged as pinned files rather than inlined in the spec (EC2 user data is
# 16 KiB, spawn#1063); each spec checks their sha256 before running them.
#   stage-inputs.sh <bucket>
set -euo pipefail
B="${1:?pass your bucket}"
BUCKET="s3://$B"
DST="$BUCKET/inputs/rsem-real"
HERE="$(cd "$(dirname "$0")" && pwd)"
# 00-prepare reads runs/salmon/r1/quant-c8g-16t.sf, and task 2 (and kallisto-real's check) the copy of it
# made below, as salmon.quant.sf, pinned in inputs.sha256. Since 2026-12-19 recipes/salmon writes its
# table to runs/salmon/r2/ instead (#128), so that pinned object is never overwritten. In a bucket without
# the first, copy the second into place, server-side. S3 hashes it (a CopyObject with SHA256; nothing is
# downloaded), and nothing is staged unless it matches the pin. The table is byte-reproducible: the
# recipe's 2026-12-19 re-run wrote these exact bytes on all three chips, so no re-pin is needed for it.
SF=runs/salmon/r1/quant-c8g-16t.sf
PROBE="scratch/rsem-real-pin-check"
trap 'aws s3 rm --only-show-errors "s3://$B/$PROBE" 2>/dev/null || true' EXIT
s3sha() {  # s3sha <source key> <destination key>: copy server-side, print S3's full-object SHA256 as hex
  aws s3api copy-object --bucket "$B" --copy-source "$B/$1" --key "$2" --checksum-algorithm SHA256 \
      --query CopyObjectResult.ChecksumSHA256 --output text \
    | python3 -I -c 'import base64, sys; print(base64.b64decode(sys.stdin.read().strip()).hex())'
}
if aws s3 ls "$BUCKET/$SF" > /dev/null 2>&1; then
  GOT=$(s3sha "$SF" "$PROBE")
else
  aws s3 ls "$BUCKET/runs/salmon/r2/quant-c8g-16t.sf" > /dev/null 2>&1 \
    || { echo "missing $BUCKET/runs/salmon/r2/quant-c8g-16t.sf -- run 'make run RECIPE=salmon' first" >&2; exit 1; }
  echo "copying runs/salmon/r2/quant-c8g-16t.sf to $SF (server-side)"
  GOT=$(s3sha runs/salmon/r2/quant-c8g-16t.sf "$SF")
fi
PIN=$(awk '$2 == "salmon.quant.sf" {print $1}' "$HERE/inputs.sha256")
LINE=$(awk '$2 == "salmon.quant.sf" {print NR}' "$HERE/inputs.sha256")
if [ -z "$PIN" ] || [ "$GOT" != "$PIN" ]; then
  echo "RE-PIN   $SF is $GOT; inputs.sha256 line ${LINE:-?} pins ${PIN:-nothing}" >&2
  echo "Unlike an index, this table is byte-reproducible: recipes/salmon's 2026-12-19 re-run wrote exactly the" >&2
  echo "pinned bytes on all three chips. So a different sha256 is not a rebuild: salmon gave different numbers." >&2
  echo "Find out why before putting it on that line (and in ../kallisto-real/siblings.sha256 and" >&2
  echo "../quant-depth/pins.sha256), and re-run every check that compares against it." >&2
  echo "Nothing was staged to inputs/rsem-real/." >&2
  exit 1
fi
echo "pinned   $SF"
for f in prepare.sh align.sh quant.sh check.R crosschip.R timed.py; do
  aws s3 cp --only-show-errors "$HERE/$f" "$DST/$f"
  shasum -a 256 "$HERE/$f"
done
aws s3 cp --only-show-errors "$BUCKET/$SF" "$DST/salmon.quant.sf"
# after task 01: every input the quant tasks stage, by sha256
if [ -f "$HERE/inputs.sha256" ]; then
  aws s3 cp --only-show-errors "$HERE/inputs.sha256" "$DST/inputs.sha256"
  cat "$HERE/inputs.sha256"
fi
