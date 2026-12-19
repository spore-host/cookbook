#!/usr/bin/env bash
# Stage kallisto-real. No new data: the reads (ERR188026) are the bytes salmon-real staged, the index
# is the one recipes/kallisto built from salmon-real's Ensembl 116 cDNA, and the cross-check reads
# salmon-real's and rsem-real's own outputs in place.
#
# DATA TIER: durable public ids, plus one built intermediate.
#   ERR188026 (ENA, Geuvadis, 15,800,127 pairs), pinned by ENA's fastq_md5 (reads.md5, checked on
#   every box). Ensembl release-116 Homo_sapiens.GRCh38.cdna.all.fa.gz, pinned by Ensembl's CHECKSUMS
#   when salmon-real staged it. The kallisto index (build tier, recipes/kallisto task 01) is hashed on
#   every box and task 3 asserts all three chips read one file. The sibling outputs are pinned in
#   siblings.sha256 and checked before task 3 reads them.
#
# Only the scripts are staged here (EC2 user data is 16 KiB, spawn#1063); each spec pins them by sha256.
#   stage-inputs.sh <bucket>
set -euo pipefail
BUCKET="s3://${1:?pass your bucket}"
HERE="$(cd "$(dirname "$0")" && pwd)"
# 02-quant reads inputs/kallisto/kallisto.idx, the build index.sha256 pins. Since 2026-12-19 the recipe
# writes its build to inputs/kallisto/r2/ instead (#127), so that pinned object is never overwritten. In
# a bucket without the first, copy the second into place, server-side. A rebuilt index differs in bytes,
# so collect.sh compares what every box hashed with index.sha256 and says when to re-pin.
IDX="$BUCKET/inputs/kallisto/kallisto.idx"
if ! aws s3 ls "$IDX" >/dev/null 2>&1; then
  aws s3 ls "$BUCKET/inputs/kallisto/r2/kallisto.idx" >/dev/null || { echo "run 'make stage RECIPE=kallisto' first" >&2; exit 1; }
  echo "copying recipes/kallisto's index from inputs/kallisto/r2/ to $IDX (server-side)"
  aws s3 cp --only-show-errors "$BUCKET/inputs/kallisto/r2/kallisto.idx" "$IDX"
  echo "note: this is your build, not the one index.sha256 pins; collect.sh will ask you to re-pin"
fi
for f in quant.sh reads.md5 check.R siblings.sha256; do
  aws s3 cp --only-show-errors "$HERE/$f" "$BUCKET/inputs/kallisto-real/$f"
  shasum -a 256 "$HERE/$f"
done
