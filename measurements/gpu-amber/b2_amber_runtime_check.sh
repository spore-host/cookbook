# B2 step 2 (#125), inside a FRESH pinned nvidia/cuda 12.8.1-runtime-ubuntu24.04 container, as root: does
# the image every Amber run uses run the tree the devel image built? Install the staged .debs offline,
# then ldd every binary (libcuda.so.1 is the driver's and is absent on a CPU box by design), then run
# pmemd.MPI on the suite's JAC for 200 steps on 4 ranks and read the rank count Amber reports.
set +e
R=/tmp/out/build/runtime-check.txt; : > "$R"
dpkg -i /tmp/stage/debs/*.deb > /tmp/out/build/dpkg-offline.log 2>&1; echo "dpkg -i (offline, staged debs) rc=$?" >> "$R"
export AMBERHOME=/amber/pmemd26 PATH=/amber/pmemd26/bin:$PATH LD_LIBRARY_PATH=/amber/pmemd26/lib:$LD_LIBRARY_PATH
for b in pmemd pmemd.MPI pmemd.cuda_SPFP pmemd.cuda_DPFP pmemd.cuda_SPFP.MPI pmemd.cuda_DPFP.MPI; do
  miss=$(ldd "$AMBERHOME/bin/$b" 2>&1 | awk '/not found/{print $1}' | sort -u | tr '\n' ' ')
  echo "ldd $b: missing [${miss}]" >> "$R"
done
for t in csh tcsh make gawk bc mpirun python3 perl; do echo "tool $t: $(command -v $t)"; done >> "$R"
J=$(find /amber/suite -type d -name 'JAC_production_NVE*' | head -1)
PT=$(find /amber/suite -iname 'JAC*.prmtop' -o -iname 'prmtop' -path '*JAC*' | head -1)
CR=$(find /amber/suite -iname 'JAC*.inpcrd' -o -iname 'inpcrd' -path '*JAC*' | head -1)
MI=$(ls "$J"/mdin* 2>/dev/null | head -1)
echo "jac dir $J  mdin $MI  prmtop $PT  inpcrd $CR" >> "$R"
mkdir -p /var/tmp/jac && cd /var/tmp/jac
sed -E 's/nstlim *= *[0-9]+/nstlim=200/; s/ntpr *= *[0-9]+/ntpr=50/; s/ntwx *= *[0-9]+/ntwx=0/; s/ntwr *= *-?[0-9]+/ntwr=200/' "$MI" > mdin 2>/dev/null
cat mdin >> "$R"
T0=$(date +%s)
OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 mpirun -np 4 --bind-to none pmemd.MPI -O -i mdin -p "$PT" -c "$CR" -o mdout -r restrt > pmemd.out 2>&1
echo "pmemd.MPI rc=$? wall=$(( $(date +%s) - T0 ))s" >> "$R"
grep -E 'Running AMBER/MPI version on|NSTEP = +200|ns/day' mdout | head -5 >> "$R"
cp mdout /tmp/out/build/jac-cpu-mpi4.mdout 2>/dev/null; cp pmemd.out /tmp/out/build/jac-cpu-mpi4.out 2>/dev/null
grep -qE 'Running AMBER/MPI version on +4 MPI task' mdout && grep -qE 'NSTEP = +200' mdout
