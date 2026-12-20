# B4 (#125): LAMMPS 22 Jul 2025 (conda-forge 2025.07.22 cuda129, KOKKOS with CUDA) from the lock
# envs-x86_64/md-f7ed8789d24e-cuda129-lammps, on one card (KOKKOS on the GPU, 1 rank) or CPU-only (the same
# binary's plain MPI styles). Sourced after the env twin installs, with b2_in_lib.sh (the B2 check ladder:
# every check prints PASS/FAIL to checks.txt and nothing exits early).
# Settings, from the task: L_TAG (card), L_MODE (gpu|cpu), L_NP (CPU ranks: the CPU reference on a GPU box,
# the whole run on a CPU box), L_STEPS (the timed run's steps, or "auto": this card's 1000-step rate x L_SEC,
# rounded up to 1000), L_SEC (300).
D=/tmp/out/lmp-$L_TAG; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"; : > "$D/rows.txt"
# KOKKOS here is compiled for one architecture (the feedstock sets Kokkos_ARCH_MAXWELL50 for CUDA 12), so a
# newer card runs it by PTX JIT: keep the JIT cache across this task's invocations, and measure cold vs warm.
# the rank count first: GNU nproc honours OMP_NUM_THREADS, so read after the export below it says 1 (that ran the
# first L4 task's CPU reference on one rank, and the first c8a task's CPU twin serially, into its cost limit)
NP=${L_NP:-$(getconf _NPROCESSORS_ONLN)}
export CUDA_CACHE_PATH=/tmp/nvcache-$L_TAG CUDA_CACHE_MAXSIZE=4294967296 OMP_NUM_THREADS=1 OMPI_MCA_btl_sm_backing_directory=/tmp
LMP=lmp
M1="mpiexec -n 1 --bind-to none"
MN="mpiexec -n $NP --oversubscribe --bind-to none"
# KOKKOS on the GPU defaults to full neighbour lists, and `dihedral_style charmm/kk` refuses them ("ERROR:
# Dihedral_style charmm/kk requires half neighbor list"); the half-list form is the package's documented one
# (doc/src/Speed_kokkos.rst). Measured on the L4 by b4_lmp_diag.sh, which also showed KOKKOS itself runs there
# (bench/in.lj) despite the build's compute-capability-5.0 code.
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
# L_WANT_BUILD: the CPU leg can also run the md CPU twin (envs-x86_64/md-f7ed8789d24e), same version, other build
WANT_BUILD=${L_WANT_BUILD:-lammps-2025.07.22-cuda129_py314_h1d14a1a_mpi_openmpi_6}
printf '9b14e259b99b8a28ebbfd86715524c415f82cd5912c164c3827991ac32f23863  /tmp/data.rhodo\n' | sha256sum -c --quiet
chk data_pinned $? "data.rhodo 9b14e259... (the lammps recipe's pin)"
ln -sf /tmp/data.rhodo data.rhodo
ls /var/tmp/env/conda-meta/ | grep -E '^lammps-[0-9]' > build.txt
chk same_build $(grep -qx "$WANT_BUILD.json" build.txt; echo $?) "$(cat build.txt) want $WANT_BUILD.json"
ls /var/tmp/env/conda-meta/ | grep -E '^(cuda-version|cuda-cudart|libcufft|libcublas|openmpi|fftw|kokkos)-[0-9]' > cuda-pkgs.txt
# the lock adds cuda-cudart: the cuda129 package links libcudart.so.12 but declares no cuda-cudart run dependency,
# so without it lmp does not load (B4's first L4 run: "libcudart.so.12: cannot open shared object file")
rep cudart_in_env "$(grep -E '^cuda-cudart-[0-9]' cuda-pkgs.txt | tr '\n' ' ')(added to the lock by --add cuda-cudart; not a lammps dependency)"
$LMP -h > lmp-h.txt 2>&1; RC_H=$?
chk binary_loads $([ "$RC_H" = 0 ]; echo $?) "lmp -h rc $RC_H: $(grep -m1 -E '^Large-scale|LAMMPS \(' lmp-h.txt | tr -s ' ' | cut -c1-80) $(grep -m1 -iE 'error|not found' lmp-h.txt | cut -c1-160)"
rep kokkos_build "$(grep -iE 'KOKKOS package API|KOKKOS package precision|Kokkos library version' lmp-h.txt | tr -s ' ' | tr '\n' ';' | cut -c1-220)"
{ ldd "$(command -v $LMP)"; ldd /var/tmp/env/lib/liblammps.so.0 2>/dev/null || ldd /var/tmp/env/lib/liblammps.so; } > ldd.txt 2>&1
rep cuda_libs_linked "$(grep -oE 'lib(cuda|cudart|cufft|nvidia)[^ ]*' ldd.txt | sort -u | tr '\n' ' ') $(grep -c 'not found' ldd.txt) not found"
python3 -u - > cuda-versions.txt 2>&1 <<'PY'
# The runtime lmp loads (the env's libcudart.so.12) and the driver's own version (the injected libcuda.so.1).
# Describes the run only; never fails it.
import ctypes, glob
try:
    rt = ctypes.CDLL(sorted(glob.glob("/var/tmp/env/lib/libcudart.so.12*"))[0])
    v = ctypes.c_int(); rt.cudaRuntimeGetVersion(ctypes.byref(v)); print("cudaRuntimeGetVersion %d" % v.value)
except Exception as exc:
    print("cudaRuntimeGetVersion unavailable (%s)" % type(exc).__name__)
try:
    d = ctypes.c_int(); ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(d)); print("cuDriverGetVersion %d" % d.value)
except Exception as exc:
    print("cuDriverGetVersion unavailable (%s)" % type(exc).__name__)
PY
CUDA_RT=$(awk '/^cudaRuntimeGetVersion [0-9]/{v=$2; printf "%d.%d", int(v/1000), int((v%1000)/10)}' cuda-versions.txt)
rep cuda_runtime "$(tr '\n' ' ' < cuda-versions.txt) -> $CUDA_RT"
if [ "$L_MODE" = gpu ]; then
  gpu_capture
else
  { command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia*; } > no-gpu.txt 2>&1
  chk no_gpu_on_box $(! grep -q '^GPU 0' no-gpu.txt; echo $?) "$(tr '\n' ' ' < no-gpu.txt | cut -c1-120)"
fi

# --- decks. s0: lammps-real's single-evaluation deck (upstream's physics, run 0, every term at %.17g), less its
# `atom_modify map hash`: under KOKKOS on the L4 that aborts in AtomKokkos::map_set_device with
# cudaErrorIllegalAddress (b4_lmp_diag.sh), and the default map is what the recipe's deck uses -----
mkdeck() {  # REPLICATE PPPM_ACCURACY [EXTRA_LINE]
cat <<DECK
units           real
neigh_modify    delay 5 every 1
atom_style      full
bond_style      harmonic
angle_style     charmm
dihedral_style  charmm
improper_style  harmonic
pair_style      lj/charmm/coul/long 8.0 10.0
pair_modify     mix arithmetic
kspace_style    pppm $2
$3
read_data       /tmp/data.rhodo
replicate       $1
fix             1 all shake 0.0001 5 0 m 1.0 a 232
fix             2 all npt temp 300.0 300.0 100.0 z 0.0 0.0 1000.0 mtk no pchain 0 tchain 1
special_bonds   charmm
thermo_style    custom step ke pe ebond eangle edihed eimp evdwl ecoul elong press vol
thermo_modify   format float %.17g
timestep        2.0
run             0
DECK
}
mkdeck "1 1 1" 1e-4 > in.s0-base
mkdeck "2 2 1" 1e-4 > in.s0-128k
mkdeck "2 2 1" 1e-5 > in.s0-128k-pppm1e-5
mkdeck "2 2 1" 1e-4 "pair_modify     table 0" > in.s0-128k-table0
# the recipe's deck, verbatim (recipes/lammps/01-rhodo.task.json): bench/in.rhodo + replicate 2 2 1 + run 1000
cat > in.rhodo <<'DECK'
units           real
neigh_modify    delay 5 every 1

atom_style      full
bond_style      harmonic
angle_style     charmm
dihedral_style  charmm
improper_style  harmonic
pair_style      lj/charmm/coul/long 8.0 10.0
pair_modify     mix arithmetic
kspace_style    pppm 1e-4

read_data       data.rhodo

replicate       2 2 1

fix             1 all shake 0.0001 5 0 m 1.0 a 232
fix             2 all npt temp 300.0 300.0 100.0 &
                z 0.0 0.0 1000.0 mtk no pchain 0 tchain 1

special_bonds   charmm

thermo          100
thermo_style    multi
timestep        2.0

run             1000
DECK

# a timed window: the 1 Hz GPU sampler on a GPU box, bracketed by the start/end markers the host's tach
# watcher wraps (b4_host.sh); on a CPU box only the wall and cgroup cores
win_start() {
  WIN_TAG=$1
  if [ "$L_MODE" = gpu ]; then : > "/tmp/tach-mark/$B2_NAME-$1.start" 2>/dev/null; smp_start "$1"; else SMP_T0=$(date +%s.%N); SMP_C0=$(cpu_usec); fi
}
win_stop() {
  if [ "$L_MODE" = gpu ]; then smp_stop; : > "/tmp/tach-mark/$B2_NAME-$WIN_TAG.end" 2>/dev/null; return; fi
  SMP_T1=$(date +%s.%N); SMP_C1=$(cpu_usec)
  SMP_WALL=$(awk -v a="$SMP_T0" -v b="$SMP_T1" 'BEGIN{printf "%.1f", b-a}')
  SMP_AVGC=$(awk -v a="$SMP_C0" -v b="$SMP_C1" -v w="$SMP_WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
}
# one LAMMPS invocation: TAG TIMEOUT_S LAUNCHER... ; sets RC and WALL
lrun() {
  local tag=$1 tmo=$2 t0; shift 2
  t0=$(date +%s.%N)
  timeout "$tmo" "$@" -log "$tag.log" > "$tag.out" 2>&1; RC=$?
  WALL=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  echo "$tag rc=$RC wall_s=$WALL" >> invocations.txt
}
perf() {  # LOG -> "ns/day steps atoms ranks finalT neighbor_builds"
  awk '/^Performance:/{ns=$2} /^Loop time of/{for(i=1;i<=NF;i++){if($i=="steps")st=$(i-1); if($i=="atoms")at=$(i-1)}}
       /% CPU use with/{for(i=1;i<=NF;i++) if($i=="MPI") rk=$(i-1)} /Temp *=/{for(i=1;i<=NF;i++) if($i=="Temp") t=$(i+2)}
       /^Neighbor list builds/{nb=$NF} END{print ns, st, at, rk, t, nb}' "$1" 2>/dev/null
}
rate_row() {  # TAG MODE RANKS LOG -> a rows.txt line, and the window's work (simulated ns at 2 fs) for tach annotate
  read -r ns st at rk T nb <<< "$(perf "$4")"
  [ "$L_MODE" = gpu ] && awk -v s="$st" 'BEGIN{if (s > 0) printf "%.6f ns\n", s * 2e-6}' > "/tmp/tach-mark/$B2_NAME-$WIN_TAG.work" 2>/dev/null
  echo "$1 mode=$2 ranks=$3 steps=$st atoms=$at ns_day=$ns wall_s=$SMP_WALL avg_cores=$SMP_AVGC neighbor_builds=$nb rc=$RC $( [ "$L_MODE" = gpu ] && plat "$SMP_CSV")" >> rows.txt
}

SKIP=0
# a binary that does not load answers the same-binary question by itself; nothing after it can run
[ "$RC_H" = 0 ] || { SKIP=1; rep skipped "lmp does not load, so no LAMMPS run was attempted"; }
if [ $SKIP = 0 ] && [ "$L_MODE" = gpu ]; then
  # 1. the Kokkos canary: KOKKOS on this card at all, cold (the first run JITs whatever has no native code)
  lrun s0-base-kk-cold 1500 $M1 $LMP $KK -in in.s0-base
  grep -hE 'KOKKOS mode|GPU\(s\) per node|/kk|Kokkos' s0-base-kk-cold.log s0-base-kk-cold.out 2>/dev/null | sort -u > offload.txt
  grep -hiE 'compute capability|WARNING' s0-base-kk-cold.out > kokkos-warnings.txt 2>/dev/null
  if [ "$RC" = 0 ] && grep -q 'Total wall time' s0-base-kk-cold.log 2>/dev/null; then
    chk kokkos_canary 0 "KOKKOS run 0 on the GPU completed, cold wall ${WALL}s; $(head -c 220 kokkos-warnings.txt | tr '\n' ' ')"
  else
    chk kokkos_canary 1 "rc $RC wall ${WALL}s: $(grep -hiE 'error|abort|terminate|illegal|not supported|kokkos' s0-base-kk-cold.out s0-base-kk-cold.log 2>/dev/null | head -6 | tr '\n' ' ' | cut -c1-600)"
    SKIP=1
  fi
fi
if [ $SKIP = 0 ]; then
  if [ "$L_MODE" = gpu ]; then
    lrun s0-base-kk 900 $M1 $LMP $KK -in in.s0-base
    rep jit_cold_vs_warm "run 0 of the 32,000-atom system with KOKKOS, whole lmp process: cold $(awk '/^s0-base-kk-cold /{sub("wall_s=","",$3); print $3}' invocations.txt) s, warm $WALL s"
    chk offload $(grep -q 'KOKKOS mode' offload.txt && grep -q 'GPU(s) per node' offload.txt && grep -q 'lj/charmm/coul/long/kk' offload.txt; echo $?) "$(grep -E 'KOKKOS mode|GPU\(s\) per node' offload.txt | head -2 | tr -s ' ' | tr '\n' ';'); $(grep -c '/kk' offload.txt) /kk lines"
    lrun s0-128k-kk 900 $M1 $LMP $KK -in in.s0-128k
  else
    lrun s0-base-cpu 900 $MN $LMP -in in.s0-base
    timeout 180 $M1 $LMP -k on t 4 -sf kk -in in.s0-base -log s0-base-kkhost.log > s0-base-kkhost.out 2>&1
    rep kokkos_without_gpu "rc $?: $(grep -hiE 'error|abort|kokkos|cuda' s0-base-kkhost.out | head -3 | tr '\n' ' ' | cut -c1-300)"
  fi
  # 2. the CPU reference, the same binary's plain styles on this box, plus its control and a table-0 observation
  lrun s0-128k-cpu 900 $MN $LMP -in in.s0-128k
  lrun s0-128k-cpu-pppm1e-5 900 $MN $LMP -in in.s0-128k-pppm1e-5
  lrun s0-128k-cpu-table0 900 $MN $LMP -in in.s0-128k-table0
  [ "$L_MODE" = gpu ] && lrun s0-128k-kk-table0 900 $M1 $LMP $KK -in in.s0-128k-table0
  python3 -u /tmp/b4_lmp_check.py "$D" "$L_MODE" > s0-checks.txt 2> check-py.err
  cat s0-checks.txt >> checks.txt
  FAILS="$FAILS $(awk '$2=="FAIL"{print $1}' s0-checks.txt | tr '\n' ' ')"; FAILS="${FAILS%% }"; [ -z "${FAILS// /}" ] && FAILS=""
  grep -q PASS s0-checks.txt || chk s0-checks-ran 1 "b4_lmp_check.py wrote no passing check: $(head -c 300 check-py.err | tr '\n' ' ')"
  [ -s check-py.err ] && rep check_py_stderr "$(head -c 300 check-py.err | tr '\n' ' ')"

  # 3. the recipe's deck, verbatim: 128,000 atoms, 1000 steps, NPT 300 K
  if [ "$L_MODE" = gpu ]; then LAUNCH="$M1 $LMP $KK"; RK=1; else LAUNCH="$MN $LMP"; RK=$NP; fi
  win_start rec
  lrun recipe 1200 $LAUNCH -in in.rhodo
  win_stop
  read -r NS ST AT GOTRK T NB <<< "$(perf recipe.log)"
  chk recipe-completed $([ "$RC" = 0 ] && grep -q 'Total wall time' recipe.log; echo $?) "rc $RC, ${WALL}s, ns/day $NS"
  chk recipe-atoms $([ "$AT" = 128000 ]; echo $?) "$AT want 128000 (32,000 replicated 2x2x1)"
  chk recipe-steps $([ "$ST" = 1000 ]; echo $?) "$ST want 1000"
  chk recipe-ranks $([ "$GOTRK" = "$RK" ]; echo $?) "with $GOTRK MPI tasks, want $RK (LAMMPS' own count)"
  chk recipe-temperature-band $(awk -v t="$T" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "final T $T K want 280..330 (a path band)"
  rate_row recipe "$L_MODE" "$RK" recipe.log
  # 4. the timed run: the same deck at L_STEPS, under the 1 Hz sampler (>= 60 s window on every card)
  if [ "$L_STEPS" = auto ]; then
    L_STEPS=$(awk -v ns="$NS" -v s="${L_SEC:-300}" 'BEGIN{x = ns / 86400 * s / 2e-6; x = int((x + 999) / 1000) * 1000; if (x < 2000) x = 2000; if (x > 40000) x = 40000; print x}')
    rep timed_steps "$L_STEPS (auto: the recipe run's $NS ns/day x ${L_SEC:-300} s, rounded up to 1000)"
  fi
  sed "s/^run             1000\$/run             $L_STEPS/" in.rhodo > in.timed
  NCH=$(awk 'NR==FNR{a[FNR]=$0; next} a[FNR]!=$0{n++} END{print n+0}' in.rhodo in.timed)
  chk timed-deck $([ "$NCH" = 1 ]; echo $?) "lines changed from the recipe's deck: $NCH (want 1, run 1000 -> run $L_STEPS)"
  win_start timed
  lrun timed 2700 $LAUNCH -in in.timed
  win_stop
  read -r NS2 ST2 AT2 GOTRK2 T2 NB2 <<< "$(perf timed.log)"
  chk timed-completed $([ "$RC" = 0 ] && [ "$ST2" = "$L_STEPS" ] && [ "$AT2" = 128000 ] && [ "$GOTRK2" = "$RK" ]; echo $?) "rc $RC steps $ST2 want $L_STEPS, atoms $AT2, ranks $GOTRK2; ns/day $NS2; wall ${SMP_WALL}s avg_cores $SMP_AVGC"
  chk timed-temperature-band $(awk -v t="$T2" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "final T $T2 K (a path band)"
  if [ "$L_MODE" = gpu ]; then
    chk timed-window $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s (want >= 60, 0, >= 60)"
    rep timed-util "$(plat "$SMP_CSV")"
  fi
  rate_row timed "$L_MODE" "$RK" timed.log
fi
[ "$L_MODE" = gpu ] && nvidia-smi -L > gpus-end.txt 2>&1
rm -f data.rhodo   # the symlink to the staged input (a directory output would stage its 6 MB target out again)
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B4 LAMMPS 2025.07.22 cuda129 lock, $L_TAG ($L_MODE), CPU ranks $NP, timed steps $L_STEPS"
  [ "$L_MODE" = gpu ] && echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime_used: $CUDA_RT  hbm_total_mib: $HBM_TOTAL"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- invocations ---"; cat invocations.txt 2>/dev/null
  echo "--- rows ---"; cat rows.txt
  echo "--- checks ---"; cat checks.txt
} > smoke-check.txt
cat smoke-check.txt
[ -z "$FAILS" ]
