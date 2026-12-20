# B2 step 2 (#125): rebuild Scott's licensed Amber 26 (pmemd26) with MPI and CUDA, on a CPU box (nvcc
# needs no GPU). Host side; sourced after b2_host.sh. The licensed source, the install tree, the compile
# logs and the test harness go ONLY to the private prefix (/tmp/private -> inputs/amber/b2/); /tmp/out
# carries names, hashes, flags and arch lists, never source. Three other jobs ride along, because they
# need the internet or the images and no GPU:
#   - stage the public Amber20 benchmark suite (ambermd.org), sha256 at stage, to /tmp/stage (-> inputs/gpu-amber/);
#   - download, in the pinned RUNTIME image, the .debs it lacks to run pmemd.MPI and the test harness
#     (Open MPI, tcsh, make, ...), so every run container installs them offline from pinned bytes;
#   - prove the runtime image runs the tree: ldd finds every library, and pmemd.MPI runs JAC on 4 ranks.
# Build in the pinned 12.8.1-devel image (Amber 26 requires CUDA >= 7.5 and < 12.9); run in 12.8.1-runtime.
PRIV=/tmp/private; STAGE=/tmp/stage; W=/var/tmp/amberwork
mkdir -p "$PRIV/harness" "$PRIV/logs" "$STAGE/debs" "$OUT/build"; sudo mkdir -p "$W"; sudo chmod 1777 "$W" "$PRIV" "$STAGE"
B=$OUT/build

# --- 1. the public benchmark suite, staged with its sha256 ---
t0=$(date +%s)
curl -sSL -m 600 -o "$STAGE/Amber20_Benchmark_Suite.tar.gz" https://ambermd.org/Amber20_Benchmark_Suite.tar.gz
{ echo "fetched $(date -u +%FT%TZ) from https://ambermd.org/Amber20_Benchmark_Suite.tar.gz in $(( $(date +%s) - t0 ))s"
  echo "bytes $(stat -c %s "$STAGE/Amber20_Benchmark_Suite.tar.gz" 2>/dev/null)  (plan: 74,935,770)"
  ( cd "$STAGE" && sha256sum Amber20_Benchmark_Suite.tar.gz ); } > "$B/suite-stage.txt" 2>&1
tar tzvf "$STAGE/Amber20_Benchmark_Suite.tar.gz" > "$B/suite-listing.txt" 2>&1
mkdir -p "$W/suite" && tar xzf "$STAGE/Amber20_Benchmark_Suite.tar.gz" -C "$W/suite" 2>> "$B/suite-stage.txt"
# every mdin of the PME systems, verbatim (public files), and each prmtop's atom count (POINTERS, NATOM)
for f in $(cd "$W/suite" && find . -path '*PME*' \( -name 'mdin*' -o -name '*.in' \) | sort); do
  echo "=== $f"; cat "$W/suite/$f"; done > "$B/suite-pme-mdins.txt" 2>&1
for p in $(cd "$W/suite" && find . -name '*.prmtop' -o -name 'prmtop*' | sort); do
  n=$(awk '/%FLAG POINTERS/{getline; getline; print $1; exit}' "$W/suite/$p")
  echo "$p natom $n  sha256 $(sha256sum "$W/suite/$p" | cut -c1-64)"; done > "$B/suite-prmtops.txt" 2>&1
( cd "$W/suite" && find . -type f \( -name '*inpcrd*' -o -name '*.rst*' -o -name '*.prmtop' -o -name 'prmtop*' -o -name 'mdin*' \) -exec sha256sum {} + | sort -k2 ) > "$B/suite-files.sha256" 2>&1
hlog "suite staged"

# --- 2. the build, in the devel image, as root (apt needs it) ---
cp /tmp/pmemd26.tar.bz2 "$W/" && echo "source sha256 $(sha256sum "$W/pmemd26.tar.bz2" | cut -c1-64)" > "$B/source.txt"
pull "$CUDA_DEV_IMG" "$CUDA_RT_IMG"
run_in amber-build "$CUDA_DEV_IMG" 0 0:0 '. /tmp/b2_amber_build_in.sh' -v "$W:/amber" -e NPROC="$(nproc)"
RC_BUILD=$?
hlog "build rc=$RC_BUILD"
# the private copies: the tree (with its test/), the compile logs, the harness entry points
[ -s "$W/pmemd26-b2.tar.gz" ] && cp "$W/pmemd26-b2.tar.gz" "$PRIV/" && ( cd "$PRIV" && sha256sum pmemd26-b2.tar.gz ) > "$B/tree.sha256"
cp "$W"/logs/*.log "$PRIV/logs/" 2>/dev/null
cp -r "$W/harness/." "$PRIV/harness/" 2>/dev/null

# --- 3. the runtime image: which .debs does it lack to run pmemd.MPI and the harness? download them pinned ---
run_in amber-debs "$CUDA_RT_IMG" 0 0:0 '
  set +e; export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq > /tmp/out/build/apt-update.log 2>&1
  apt-get install -y -qq --download-only --no-install-recommends openmpi-bin libgfortran5 tcsh csh make gawk bc python3 perl bzip2 > /tmp/out/build/apt-download.log 2>&1
  echo "download rc=$?" >> /tmp/out/build/apt-download.log
  cp /var/cache/apt/archives/*.deb /tmp/stage/debs/ 2>/dev/null
  cd /tmp/stage/debs && sha256sum *.deb > /tmp/out/build/debs.sha256
  dpkg-query -W -f="\${Package} \${Version}\n" | sort > /tmp/out/build/runtime-image-packages.txt'
# --- 4. offline install in a FRESH runtime container, then ldd and a 4-rank pmemd.MPI run on JAC ---
run_in amber-runtime-check "$CUDA_RT_IMG" 0 0:0 '. /tmp/b2_amber_runtime_check.sh' -v "$W:/amber"
hlog "runtime check rc=$?"
ls -la "$STAGE/debs" > "$B/debs-listing.txt" 2>&1
du -sh "$STAGE"/* "$PRIV"/* >> "$OUT/host.txt" 2>&1
