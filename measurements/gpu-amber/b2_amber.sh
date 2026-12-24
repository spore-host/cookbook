# B2 (#125): Amber 26 pmemd (Scott's licensed source, rebuilt with MPI + CUDA 12.8 by b2-amber-build) in the
# pinned nvidia/cuda 12.8.1-runtime-ubuntu24.04 image, as root, the tree at the absolute path it was built
# for (/amber/pmemd26), so its RPATH and symlinks resolve. The AMI supplies only the driver.
# Workload: the Amber20 benchmark suite's JAC (S, 23,558 atoms) and FactorIX (M, 90,906), by their own
# mdin.GPU (NVE, 4 fs, SHAKE, 9 A, PME), with nstlim set for the >= 60 s window, ntwx=0 and ntwr=nstlim (one
# restart, at the end: the ntwr guard). The same mdin on the CPU leg (pmemd.MPI, same build tree).
# Settings: A_TAG, A_MODE (gpu|cpu), A_RUNS ("S:nstlim M:nstlim"), A_MPS_S ("1 2 3 4", per-job nstlim sized
# from the S solo rate to ~70 s), A_SP (1: single points SPFP / DPFP / CPU), A_COLD (1: cold, warm,
# warm with CUDA_CACHE_DISABLE=1), A_NP (pmemd.MPI ranks). smoke-check.txt on every path.
# B5 (#125) adds the suite's L and XL sizes, Cellulose (408,609 atoms) and STMV (1,067,095), by their own NVE
# mdin.GPU, and, defaulting to B2's behaviour: A_PREC (SPFP | DPFP: the GPU binary of the timed runs) and
# A_SP_SYSTEMS (the single points' systems, "JAC FactorIX"). The big restarts (L, XL) are deleted once counted.
D=/tmp/out/amber-$A_TAG; mkdir -p "$D"; cd "$D" || exit 1
: > "$D/checks.txt"; : > "$D/rows.txt"
# three passes: dpkg -i takes the files in name order, so a package whose Pre-Depends sorts after it
# installs on a later pass (gawk on libmpfr6 and python3-minimal on python3.12-minimal on the second,
# python3 on python3-minimal on the third: measured, b2-build and b2-suite)
for pass in 1 2 3; do dpkg -i /tmp/amber-debs/*.deb > "$D/dpkg-pass$pass.log" 2>&1; RC_DPKG=$?; done
. /tmp/b2_in_lib.sh
chk debs_offline_install $([ $RC_DPKG = 0 ] && command -v python3 > /dev/null && command -v mpirun > /dev/null; echo $?) "dpkg -i x3 of the staged .debs rc $RC_DPKG; python3 $(command -v python3) mpirun $(command -v mpirun)"
export AMBERHOME=/amber/pmemd26 PATH=/amber/pmemd26/bin:$PATH LD_LIBRARY_PATH=/amber/pmemd26/lib:$LD_LIBRARY_PATH
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
NP=${A_NP:-16}; [ "$NP" = auto ] && NP=$(nproc)
MPIRUN="mpirun -np $NP --use-hwthread-cpus --bind-to hwthread"
MISS=$(for b in pmemd.cuda_SPFP pmemd.cuda_DPFP pmemd.MPI; do ldd "$AMBERHOME/bin/$b" 2>&1 | awk '/not found/{print $1}'; done | sort -u | grep -v '^libcuda.so' | tr '\n' ' ')
chk ldd_preflight $([ -z "$MISS" ]; echo $?) "missing libraries: [${MISS}] (libcuda.so.1 is the driver's; on the GPU box the toolkit mounts it)"
# the suite, by its pin; JAC and FactorIX
W=/var/tmp/suite; mkdir -p "$W"; cd "$W"
echo "7fee3a02f85f0eb1d07b6eb8902516947f29774ac870dbe17a7cb134d916f401  /tmp/Amber20_Benchmark_Suite.tar.gz" | sha256sum -c --quiet
chk suite_pinned $? "Amber20_Benchmark_Suite.tar.gz 7fee3a02... (openmm-mdanalysis-real's pin)"
tar xzf /tmp/Amber20_Benchmark_Suite.tar.gz PME/Topologies/JAC.prmtop PME/Coordinates/JAC.inpcrd PME/Topologies/FactorIX.prmtop \
  PME/Coordinates/FactorIX.inpcrd PME/JAC_production_NVE_4fs/mdin.GPU PME/FactorIX_production_NVE_4fs/mdin.GPU \
  PME/Topologies/Cellulose.prmtop PME/Coordinates/Cellulose.inpcrd PME/Cellulose_production_NVE_4fs/mdin.GPU \
  PME/Topologies/STMV.prmtop PME/Coordinates/STMV.inpcrd PME/STMV_production_NVE_4fs/mdin.GPU
declare -A SYS=([S]=JAC [M]=FactorIX [L]=Cellulose [XL]=STMV) ATOMS=([S]=23558 [M]=90906 [L]=408609 [XL]=1067095)
for s in S M L XL; do
  n=$(awk '/%FLAG POINTERS/{getline; getline; print $1; exit}' "PME/Topologies/${SYS[$s]}.prmtop")
  chk "atoms-${SYS[$s]}" $([ "$n" = "${ATOMS[$s]}" ]; echo $?) "prmtop NATOM $n want ${ATOMS[$s]} (suite README)"
done
cd "$D"
if [ "$A_MODE" = gpu ]; then gpu_capture; else
  { command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia*; } > "$D/no-gpu.txt" 2>&1
  chk no_gpu_on_box $(! grep -q '^GPU 0' "$D/no-gpu.txt"; echo $?) "$(tr '\n' ' ' < "$D/no-gpu.txt" | cut -c1-120)"
fi
# mdin: the suite's mdin.GPU, nstlim set, ntwx=0 and ntwr=nstlim (the plan's I/O guard: one restart, no trajectory)
mkmdin() {  # SIZE NSTLIM OUT
  sed -E "s/nstlim *= *[0-9]+/nstlim=$2/; s/ntwx *= *[0-9]+/ntwx=0/; s/ntwr *= *-?[0-9]+/ntwr=$2/" \
    "$W/PME/${SYS[$1]}_production_NVE_4fs/mdin.GPU" > "$3"
}
mdns() { awk '/Average timings for all steps/{f=1} f && match($0, /ns\/day *= *[0-9.]+/){x=substr($0, RSTART, RLENGTH); sub(/.*= */, "", x); print x; exit}' "$1" 2>/dev/null; }
mdT() { awk '/A V E R A G E S/{f=1} f && /TEMP\(K\)/{for(i=1;i<=NF;i++) if($i=="TEMP(K)") {print $(i+2); exit}}' "$1" 2>/dev/null; }
lastnstep() { grep -oE 'NSTEP = +[0-9]+' "$1" 2>/dev/null | awk '{print $3}' | sort -n | tail -1; }
PREC=${A_PREC:-SPFP}
BIN=pmemd.cuda_$PREC; [ "$A_MODE" = cpu ] && BIN="$MPIRUN pmemd.MPI"
# one run: SIZE NSTLIM TAG [env]
run1() {
  local sz=$1 st=$2 tag=$3 rc ns T last nrst ntraj
  mkdir -p "$D/$tag" && cd "$D/$tag" || return
  mkmdin "$sz" "$st" mdin
  [ "$A_MODE" = gpu ] && smp_start "$tag" || { SMP_T0=$(date +%s.%N); SMP_C0=$(cpu_usec); }
  $BIN -O -i mdin -p "$W/PME/Topologies/${SYS[$sz]}.prmtop" -c "$W/PME/Coordinates/${SYS[$sz]}.inpcrd" -o mdout -r restrt -x mdcrd -inf mdinfo > pmemd.out 2>&1; rc=$?
  if [ "$A_MODE" = gpu ]; then smp_stop; else
    SMP_T1=$(date +%s.%N); SMP_C1=$(cpu_usec)
    SMP_WALL=$(awk -v a="$SMP_T0" -v b="$SMP_T1" 'BEGIN{printf "%.1f", b-a}')
    SMP_AVGC=$(awk -v a="$SMP_C0" -v b="$SMP_C1" -v w="$SMP_WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
  fi
  ns=$(mdns mdout); T=$(mdT mdout); last=$(lastnstep mdout)
  nrst=$(ls restrt* 2>/dev/null | wc -l | tr -d ' '); ntraj=$( [ -s mdcrd ] && echo 1 || echo 0)
  chk "$tag-completed" $([ "$rc" = 0 ] && [ "$last" = "$st" ]; echo $?) "rc $rc last NSTEP $last want $st  ns/day $ns  wall ${SMP_WALL}s avg_cores $SMP_AVGC"
  chk "$tag-io-guard" $([ "$nrst" = 1 ] && [ "$ntraj" = 0 ]; echo $?) "restart files $nrst want 1; trajectory written $ntraj want 0 (ntwx=0)"
  chk "$tag-temperature-band" $(awk -v t="$T" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "mean TEMP(K) $T want 280..330 (a path band)"
  if [ "$A_MODE" = gpu ]; then
    grep -E 'CUDA Capable Devices Detected|CUDA Device Name|CUDA Device Global Mem|CUDA Device Compute|GPU Device|Version' mdout | head -12 > offload.txt
    chk "$tag-offload" $(grep -qE 'CUDA Capable Devices Detected: +1' offload.txt; echo $?) "$(grep -m1 'CUDA Capable Devices Detected' offload.txt | tr -s ' ') / $(grep -m1 'CUDA Device Name' offload.txt | tr -s ' ')"
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s (want >= 60, 0, >= 60)"
    rep "$tag-util" "$(plat "$SMP_CSV")"
  else
    chk "$tag-mpi-ranks" $(grep -qE "Running AMBER/MPI version on +$NP MPI task" mdout; echo $?) "$(grep -m1 'Running AMBER/MPI version' mdout | tr -s ' ') want $NP"
  fi
  echo "$tag size=$sz nstlim=$st N=1 ns_day=$ns wall_s=$SMP_WALL avg_cores=$SMP_AVGC rc=$rc T=$T $( [ "$A_MODE" = gpu ] && echo "bin=$PREC $(plat "$SMP_CSV")")" >> "$D/rows.txt"
  case $sz in L|XL) rm -f restrt* mdcrd;; esac   # 30-80 MB restarts: counted above, not kept
  LAST_NS=$ns; cd "$D"
}
# cold / warm / warm with the CUDA JIT cache disabled: time to first GPU activity, from the 1 Hz sampler
if [ "${A_COLD:-0}" = 1 ] && [ "$A_MODE" = gpu ]; then
  t0=$(date +%s.%N); cat "$AMBERHOME/bin/pmemd.cuda_SPFP" "$AMBERHOME"/lib/*.so* /usr/local/cuda/lib64/*.so* > /dev/null 2>&1; t1=$(date +%s.%N)
  rep preread_libs "$(du -cshL "$AMBERHOME/bin/pmemd.cuda_SPFP" "$AMBERHOME"/lib/*.so* /usr/local/cuda/lib64/*.so* 2>/dev/null | tail -1 | cut -f1) read in $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.2f", b-a}') s (tree on tmpfs, libs in the pulled image)"
  ls -la /tmp/.nv/ComputeCache > "$D/jit-cache-before.txt" 2>&1
  for ph in cold warm warm-nocache; do
    mkdir -p "$D/jit-$ph" && cd "$D/jit-$ph"
    mkmdin S 10000 mdin
    smp_start "jit-$ph"
    if [ $ph = warm-nocache ]; then CUDA_CACHE_DISABLE=1 pmemd.cuda_SPFP -O -i mdin -p "$W/PME/Topologies/JAC.prmtop" -c "$W/PME/Coordinates/JAC.inpcrd" -o mdout -r restrt > pmemd.out 2>&1
    else pmemd.cuda_SPFP -O -i mdin -p "$W/PME/Topologies/JAC.prmtop" -c "$W/PME/Coordinates/JAC.inpcrd" -o mdout -r restrt > pmemd.out 2>&1; fi
    rc=$?; smp_stop
    first=$(awk -F', ' '$1 !~ /^timestamp/ {n++; u=$3; sub(/ %/,"",u); if (u+0 > 0) {print n-1; exit}}' "$SMP_CSV")
    rep "jit-$ph" "rc $rc wall ${SMP_WALL}s; seconds to first GPU activity ${first:-NA}; Amber's own $(grep -m1 -E 'Total wall time' mdout | tr -s ' ')"
    cd "$D"
  done
  du -sh /tmp/.nv/ComputeCache > "$D/jit-cache-after.txt" 2>&1
fi
for r in $A_RUNS; do run1 "${r%%:*}" "${r##*:}" "${A_TAG}-${r%%:*}"; [ "${r%%:*}" = S ] && S_NS=$LAST_NS; [ "${r%%:*}" = M ] && M_NS=$LAST_NS; done
# the CPU leg's comparator for M: FactorIX sized to ~70 s on this card, from the rate just measured
if [ "${A_SHORT_M:-0}" = 1 ] && [ -n "$M_NS" ]; then
  PJM=$(awk -v r="$M_NS" 'BEGIN{s = r / 86400 * 70 / 4e-6; s = int((s + 9999) / 10000) * 10000; if (s < 10000) s = 10000; print s}')
  rep m_short_nstlim "$PJM (from the M rate $M_NS ns/day, ~70 s)"
  run1 M "$PJM" "${A_TAG}-Mshort"
fi
# MPS rungs, S: per-job nstlim from the solo rate measured just now, to ~70 s per job
if [ -n "$A_MPS_S" ] && [ "$A_MODE" = gpu ]; then
  PJ=$(awk -v r="${S_NS:-0}" 'BEGIN{s = r / 86400 * 70 / 4e-6; s = int((s + 9999) / 10000) * 10000; if (s < 10000) s = 10000; print s}')
  rep mps_per_job_nstlim "$PJ (from the solo S rate ${S_NS} ns/day, sized to ~70 s per job at 4 fs)"
  for n in $A_MPS_S; do
    tag=${A_TAG}-mpsS-n$n; PIDS=""; ok=0; per=""; agg=0
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe-$tag CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log-$tag
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d > "$D/$tag.mps-start.txt" 2>&1
    smp_start "$tag"
    for i in $(seq 1 "$n"); do
      mkdir -p "$D/$tag-j$i"; mkmdin S "$PJ" "$D/$tag-j$i/mdin"
      ( cd "$D/$tag-j$i" && pmemd.cuda_SPFP -O -i mdin -p "$W/PME/Topologies/JAC.prmtop" -c "$W/PME/Coordinates/JAC.inpcrd" -o mdout -r restrt > pmemd.out 2>&1 ) &
      PIDS="$PIDS $!"
    done
    for p in $PIDS; do wait "$p"; done
    smp_stop
    echo quit | nvidia-cuda-mps-control > /dev/null 2>&1
    cp "$CUDA_MPS_LOG_DIRECTORY/control.log" "$D/$tag.mps-control.log" 2>/dev/null
    for i in $(seq 1 "$n"); do
      x=$(mdns "$D/$tag-j$i/mdout"); per="$per $x"; agg=$(awk -v a="$agg" -v b="$x" 'BEGIN{printf "%.2f", a+b}')
      [ "$(lastnstep "$D/$tag-j$i/mdout")" = "$PJ" ] && ok=$((ok + 1))
    done
    clients=$(grep -oiE 'new client [0-9]+' "$D/$tag.mps-control.log" 2>/dev/null | awk '{print $3}' | sort -u | wc -l | tr -d ' ')
    chk "$tag-all-completed" $([ $ok = "$n" ]; echo $?) "$ok of $n jobs at NSTEP $PJ; per-job ns/day$per; aggregate $agg; wall ${SMP_WALL}s; MPS clients $clients"
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s"
    rep "$tag-util" "$(plat "$SMP_CSV")"
    echo "$tag size=S nstlim=$PJ N=$n per_job=[$per ] ns_day=$agg wall_s=$SMP_WALL avg_cores=$SMP_AVGC mps_clients=$clients $(plat "$SMP_CSV")" >> "$D/rows.txt"
  done
fi
# single points of the restart geometry: sander.sh's sp.in (openmm-mdanalysis-real), vdwmeth=0 (sander's
# default correction overflows on big boxes, so it is off on both sides of any cross-code check).
#   o4  pmemd's defaults (order 4, its own grid): what a user runs. B2 L4 found pmemd.cuda picks another grid
#       for FactorIX (144x84x80 against the CPU's 144x90x80), so o4 compares two methods there: reported only.
#   o4g one grid pinned on every binary (nfft1-3): like for like, so this is where the bounds apply. FactorIX
#       needs a grid both builds accept: pmemd.cuda refuses the CPU's 144x90x80 ("nfft2 must be a multiple of
#       4 with prime factors of only 2,3,5,7") and pmemd.MPI dies with no message on the GPU's 144x84x80 (a
#       factor of 7), both measured on the L4, so it is 144x96x80. JAC is 64^3, which both choose.
#   o5  order 5, CPU only (pmemd.cuda supports order 4 only and says so): equals sander's committed single point.
#   ctl the CPU at a coarser grid (0.75x): reported. B2 pre-registered it, with order 4 -> 5, as a control that
#       must exceed the SPFP bound, and both fell short of 1e-5 (PME is that accurate); those fails stay recorded.
#   ctl2 the CPU at cut = 8 A: THE registered control for every single point since (#125, decision 2,
#       2026-12-20). It must exceed the SPFP bound, so a bound that passes is shown able to see a method change.
if [ "${A_SP:-0}" = 1 ]; then
  mkdir -p "$D/sp" && cd "$D/sp"
  # Cellulose (259.2 x 124.6 x 123.5 A) and STMV (221.2 x 223.2 x 224.5 A), B5: multiples of 4 with prime factors 2
  # and 3 only, at <= 1 A spacing, so neither binary refuses them (the FactorIX lesson above); 0.75x for the coarse one
  declare -A GRID=([JAC]="64 64 64" [FactorIX]="144 96 80" [Cellulose]="288 128 128" [STMV]="240 240 240") \
    CGRID=([JAC]="48 48 48" [FactorIX]="108 64 60" [Cellulose]="216 96 96" [STMV]="180 180 180")
  mk() {  # tag order "nfft1 nfft2 nfft3"|"" [cut]
    local g="" c=${4:-9.0}; [ -n "$3" ] && g=$(set -- $3; echo "nfft1=$1, nfft2=$2, nfft3=$3,")
    printf 'single point, Amber20 suite production settings\n &cntrl\n  imin=1, maxcyc=1, ncyc=0, ntx=1, ntb=1, cut=%s, ntc=1, ntf=2, ntpr=1, igb=0,\n /\n &ewald\n  order=%s, vdwmeth=0, %s\n /\n' "$c" "$2" "$g" > "$1.in"
  }
  spE() { awk '/FINAL RESULTS/{f=1} f' "$1" 2>/dev/null | grep -oE '(BOND|ANGLE|DIHED|VDWAALS|EEL|HBOND|1-4 VDW|1-4 EEL|RESTRAINT) += +-?[0-9]+\.[0-9]+' | awk -F'= *' '{gsub(/ +$/,"",$1); printf "%s=%s;", $1, $2; s+=$2} END{printf "SUM=%.4f\n", s}'; }
  for S in ${A_SP_SYSTEMS:-JAC FactorIX}; do
    mk "$S-o4" 4 ""; mk "$S-o4g" 4 "${GRID[$S]}"; mk "$S-o5" 5 ""; mk "$S-ctl" 4 "${CGRID[$S]}"; mk "$S-ctl2" 4 "${GRID[$S]}" 8.0
    for v in o4 o4g o5 ctl ctl2; do
      bins="mpi"; [ "$A_MODE" = gpu ] && { [ $v = o4 ] || [ $v = o4g ]; } && bins="mpi spfp dpfp"
      for b in $bins; do
        case $b in mpi) X="$MPIRUN pmemd.MPI";; spfp) X=pmemd.cuda_SPFP;; dpfp) X=pmemd.cuda_DPFP;; esac
        $X -O -i "$S-$v.in" -p "$W/PME/Topologies/$S.prmtop" -c "$W/PME/Coordinates/$S.inpcrd" -o "$S-$v-$b.mdout" -r "$S-$v-$b.rst" > "$S-$v-$b.out" 2>&1
        echo "$S $v $b rc=$? nfft=$(grep -oE 'NFFT1 = +[0-9]+ +NFFT2 = +[0-9]+ +NFFT3 = +[0-9]+' "$S-$v-$b.mdout" | tr -s ' ' | tr ' ' '_') order=$(grep -oE 'Interpolation order = +[0-9]+' "$S-$v-$b.mdout" | awk '{print $NF}') $(spE "$S-$v-$b.mdout")" >> "$D/sp-terms.txt"
        case $S in Cellulose|STMV) rm -f "$S-$v-$b.rst";; esac
      done
    done
  done
  sumof() { awk -v k="$1 $2 $3 " 'index($0, k) == 1' "$D/sp-terms.txt" | grep -oE 'SUM=-?[0-9.]+' | cut -d= -f2; }
  for S in ${A_SP_SYSTEMS:-JAC FactorIX}; do
    C=$(sumof $S o4g mpi); CC=$(sumof $S ctl mpi); C2=$(sumof $S ctl2 mpi)
    rep "sp-$S-coarse-grid" "CPU EPtot at the pinned grid $C, at 0.75x the grid $CC: $(rel "$CC" "$C") (reported: B2's pre-registered control, which fell short of 1e-5)"
    chk "sp-$S-control-cut8" $(gt "$(rel "$C2" "$C")" 1e-5; echo $?) "CPU EPtot at cut 9 A $C, at cut 8 A $C2: $(rel "$C2" "$C") must exceed 1e-5 (the registered control, #125 decision 2)"
    rep "sp-$S-o5-cpu" "order 5 on pmemd.MPI: SUM $(sumof $S o5 mpi) (compare sander's committed single point term by term)"
    if [ "$A_MODE" = gpu ]; then
      SP=$(sumof $S o4g spfp); DP=$(sumof $S o4g dpfp)
      chk "sp-$S-spfp-vs-cpu" $(lt "$(rel "$SP" "$C")" 1e-5; echo $?) "grid pinned: SPFP $SP vs pmemd.MPI $C kcal/mol: $(rel "$SP" "$C") want < 1e-5 (single-precision forces, fixed-point accumulation)"
      chk "sp-$S-dpfp-vs-cpu" $(lt "$(rel "$DP" "$C")" 1e-8; echo $?) "grid pinned: DPFP $DP vs pmemd.MPI $C kcal/mol: $(rel "$DP" "$C") want < 1e-8 (double); control: SPFP is $(rel "$SP" "$C") away"
      rep "sp-$S-default-grids" "o4 at each binary's own grid: SPFP $(rel "$(sumof $S o4 spfp)" "$(sumof $S o4 mpi)"), DPFP $(rel "$(sumof $S o4 dpfp)" "$(sumof $S o4 mpi)") from pmemd.MPI (reported: a grid difference is a method difference)"
    fi
  done
  cd "$D"
fi
[ "$A_MODE" = gpu ] && nvidia-smi -L > "$D/gpus-end.txt" 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B2 Amber 26 pmemd ($([ "$A_MODE" = gpu ] && echo "cuda_$PREC" || echo "MPI x $NP")), $A_TAG, runs [$A_RUNS] mps S [$A_MPS_S] sp ${A_SP:-0} [${A_SP_SYSTEMS:-JAC FactorIX}] cold ${A_COLD:-0}"
  [ "$A_MODE" = gpu ] && echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime: 12.8 (the pinned runtime image; build CUDA 12.8)  hbm_total_mib: $HBM_TOTAL"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- rows ---"; cat "$D/rows.txt"
  echo "--- checks ---"; cat "$D/checks.txt"
  [ -s "$D/sp-terms.txt" ] && { echo "--- single points (kcal/mol; SUM = sum of the printed terms) ---"; cat "$D/sp-terms.txt"; }
} > "$D/smoke-check.txt"
cat "$D/smoke-check.txt"
[ -z "$FAILS" ]
