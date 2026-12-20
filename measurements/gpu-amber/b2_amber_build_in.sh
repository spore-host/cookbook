# B2 step 2 (#125), inside the pinned nvidia/cuda 12.8.1-devel-ubuntu24.04 image, as root: build Amber 26
# (pmemd26, Scott's licensed source) with MPI and CUDA, tests installed. The compile logs and the harness
# are licensed output and go to /amber/logs and /amber/harness (private only). /tmp/out/build gets the
# toolchain, the cmake configuration lines, the flags, the binary names, the native-cubin list, counts.
set +e
export DEBIAN_FRONTEND=noninteractive
L=/amber/logs; P=/tmp/out/build; mkdir -p "$L" /amber/harness "$P"
apt-get update -qq > "$L/apt.log" 2>&1
apt-get install -y -qq gcc g++ gfortran cmake make patch flex bison zlib1g-dev tcsh bzip2 libopenmpi-dev openmpi-bin >> "$L/apt.log" 2>&1
echo "apt rc=$?" >> "$L/apt.log"
{ nvcc --version | tail -2; gfortran --version | head -1; g++ --version | head -1; cmake --version | head -1
  mpirun --version 2>&1 | head -1; dpkg-query -W -f='${Package} ${Version}\n' gfortran libopenmpi-dev openmpi-bin cmake 2>/dev/null; } > "$P/toolchain.txt" 2>&1
cd /amber && rm -rf src bld && mkdir src && tar xjf pmemd26.tar.bz2 -C src
SRC=$(ls -d /amber/src/*/ | head -1)
echo "source dir: $(basename "$SRC")" >> "$P/toolchain.txt"
mkdir -p /amber/bld && cd /amber/bld
cmake "$SRC" -Wno-dev -DCMAKE_INSTALL_PREFIX=/amber/pmemd26 -DCOMPILER=GNU -DMPI=TRUE -DCUDA=TRUE -DINSTALL_TESTS=TRUE \
  -DDOWNLOAD_MINICONDA=FALSE -DBUILD_PYTHON=FALSE -DBUILD_PERL=FALSE -DBUILD_GUI=FALSE -DPMEMD_ONLY=TRUE -DCHECK_UPDATES=FALSE > "$L/cmake.log" 2>&1
RC_CMAKE=$?
{ echo "cmake rc=$RC_CMAKE"
  echo "cmake -DCOMPILER=GNU -DMPI=TRUE -DCUDA=TRUE -DINSTALL_TESTS=TRUE -DDOWNLOAD_MINICONDA=FALSE -DBUILD_PYTHON=FALSE -DBUILD_PERL=FALSE -DBUILD_GUI=FALSE -DPMEMD_ONLY=TRUE -DCHECK_UPDATES=FALSE"
  grep -iE 'CUDA version|Configuring for|MPI|Building Tools|^-- [a-z_ ]+$' "$L/cmake.log" | grep -viE 'warning' | head -30; } > "$P/cmake-summary.txt"
grep -E '^(CMAKE_(C|CXX|Fortran)_FLAGS(_RELEASE)?|CMAKE_BUILD_TYPE|CUDA_NVCC_FLAGS|OPTIMIZE|TARGET_ARCH|MPI_(C|Fortran)_COMPILER)[:=]' CMakeCache.txt > "$P/build-flags.txt" 2>&1
grep -rhoE -- '-march=[a-z0-9_-]+|-mtune=[a-z0-9_-]+|-x[A-Z][A-Za-z0-9-]*' CMakeCache.txt CMakeFiles 2>/dev/null | sort | uniq -c >> "$P/build-flags.txt"
T0=$(date +%s)
make -j"${NPROC:-32}" install > "$L/make.log" 2>&1
RC_MAKE=$?
echo "make rc=$RC_MAKE wall_s=$(( $(date +%s) - T0 )) jobs=${NPROC:-32}" >> "$P/cmake-summary.txt"
grep -cE 'error' "$L/make.log" | sed 's/^/make.log lines matching error: /' >> "$P/cmake-summary.txt"
A=/amber/pmemd26
ls -la "$A/bin" > "$P/bin-listing.txt" 2>&1
# native code per CUDA binary: SASS (cubin) archs, and PTX
for b in pmemd.cuda_SPFP pmemd.cuda_DPFP pmemd.cuda_SPFP.MPI pmemd.cuda_DPFP.MPI; do
  [ -e "$A/bin/$b" ] || { echo "$b: absent"; continue; }
  echo "$b: elf $(cuobjdump --list-elf "$A/bin/$b" 2>/dev/null | grep -oE 'sm_[0-9]+[a-z]?' | sort | uniq -c | tr '\n' ' ')"
  echo "$b: ptx $(cuobjdump --list-ptx "$A/bin/$b" 2>/dev/null | grep -oE 'sm_[0-9]+[a-z]?' | sort | uniq -c | tr '\n' ' ')"
done > "$P/cubins.txt" 2>&1
# what the runtime image will not have: the gfortran runtime (the plan bundles it into the tree)
for l in libgfortran.so.5 libquadmath.so.0; do cp -L /usr/lib/x86_64-linux-gnu/$l "$A/lib/" && echo "bundled $l $(sha256sum "$A/lib/$l" | cut -c1-16)"; done >> "$P/cmake-summary.txt" 2>&1
find "$A" -type l -lname '/*' -printf '%p -> %l\n' > "$P/absolute-symlinks.txt" 2>&1
for b in pmemd pmemd.MPI pmemd.cuda_SPFP pmemd.cuda_DPFP; do echo "== $b"; ldd "$A/bin/$b" 2>&1 | awk '{print $1, $3}'; done > "$P/ldd-devel.txt"
# the harness: its entry points (licensed, private) and counts (public)
T=$A/test
if [ -d "$T" ]; then
  find "$T" -maxdepth 1 -type f -exec cp {} /amber/harness/ \; 2>/dev/null
  [ -d "$T/cuda" ] && find "$T/cuda" -maxdepth 1 -type f -exec cp {} /amber/harness/ \; 2>/dev/null
  find "$T" -name 'Run.*' -type f | sort > /amber/harness/run-scripts.txt
  for f in $(cat /amber/harness/run-scripts.txt); do echo "$f $(head -1 "$f")"; done > /amber/harness/run-shebangs.txt
  { echo "test dir present: $T"
    echo "Run.* scripts under test/: $(wc -l < /amber/harness/run-scripts.txt)"
    echo "Run.* under test/cuda: $(grep -c '/test/cuda/' /amber/harness/run-scripts.txt)"
    echo "saved *.GPU_SPFP files: $(find "$T" -name '*GPU_SPFP*' | wc -l)  *.GPU_DPFP: $(find "$T" -name '*GPU_DPFP*' | wc -l)"
    echo "shebangs: $(awk '{print $2}' /amber/harness/run-shebangs.txt | sort | uniq -c | tr '\n' ' ')"
    echo "top-level harness files: $(ls /amber/harness | tr '\n' ' ')"; } > "$P/harness-summary.txt"
else
  echo "no test dir at $T (INSTALL_TESTS did not install it)" > "$P/harness-summary.txt"
  find /amber/src -maxdepth 3 -type d -name test > "$P/harness-summary-src.txt" 2>&1
fi
du -sh "$A" "$T" >> "$P/cmake-summary.txt" 2>&1
cd /amber && tar czf pmemd26-b2.tar.gz pmemd26 && echo "tree tar $(stat -c %s pmemd26-b2.tar.gz) bytes" >> "$P/cmake-summary.txt"
chmod -R a+rX /amber/logs /amber/harness /amber/pmemd26-b2.tar.gz 2>/dev/null
[ "$RC_CMAKE" = 0 ] && [ "$RC_MAKE" = 0 ] && [ -x "$A/bin/pmemd.cuda_SPFP" ] && [ -x "$A/bin/pmemd.MPI" ]
