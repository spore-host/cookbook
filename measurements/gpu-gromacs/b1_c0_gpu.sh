# B1 canary C0 (#125): GROMACS 2026.3 CUDA (envs-x86_64/md-f7ed8789d24e-cuda129-gromacs) on one L4,
# under `spawn task run` (container by digest, no --privileged). Sourced after the env twin installs.
# Answers four things before B2 spends anything: does the GPU stay visible past 60 s without
# --privileged (the September NVML device loss), does md.log say what was offloaded, which driver and
# which CUDA runtime ran, and does MPS start in an unprivileged container. Also builds the 21,087-atom
# SPC box ONCE with this pinned build and stages the tpr by sha256, so every later rung reads the same
# bytes (September built it in-task, unpinned).
#
# set +e and a check ladder: every block runs if its inputs exist, each check prints PASS/FAIL, and
# smoke-check.txt is written on every path. Samplers are waited by PID, never a bare `wait`.
set +e
cd /tmp
export HOME=/tmp TMPDIR=/tmp LC_ALL=C OMPI_MCA_plm_rsh_agent=false
NSTEPS=200000            # 400 ps; >= 60 s on an L4 at September's 393 ns/day (sized there, retightened here)
FAILS=""
chk() {  # name ok(0/1) detail
  if [ "$2" = 0 ]; then printf '%-28s PASS  %s\n' "$1" "$3"; else printf '%-28s FAIL  %s\n' "$1" "$3"; FAILS="$FAILS $1"; fi >> /tmp/checks.txt
}
num() { awk -v x="$1" 'BEGIN{exit !(x ~ /^-?[0-9.]+([eE][-+]?[0-9]+)?$/)}'; }
: > /tmp/checks.txt
GMX="mpiexec -n 1 --bind-to none gmx_mpi"   # one rank; --bind-to none or OMPI binds the rank's 8 threads to one core

# --- 0. the GPU at container start, and the driver (host side: nvidia-smi is the host's, injected) ---
T_GPU0=$(date +%s)
nvidia-smi -L > /tmp/gpus-start.txt 2>&1; RC_L0=$?
chk gpu_visible_at_start $([ $RC_L0 = 0 ] && grep -q '^GPU 0' /tmp/gpus-start.txt; echo $?) "$(head -1 /tmp/gpus-start.txt)"
{ echo "# host side: nvidia-smi (the driver's own tool, injected by the NVIDIA container toolkit)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id --format=csv
  echo "# nvidia-smi banner: its 'CUDA Version' is the DRIVER's ceiling, not the runtime the binary used"
  nvidia-smi
} > /tmp/gpu-host.txt 2>&1
nvidia-smi -q > /tmp/gpu-host-q.txt 2>&1
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
DRV_CEIL=$(awk -F'CUDA Version: ' 'NF>1{split($2,a," "); print a[1]; exit}' /tmp/gpu-host.txt)
# a version, not merely a non-empty line: under an NVML failure nvidia-smi prints its error on stdout,
# and the first C0 counted "Failed to initialize NVML: Unknown Error" as a captured driver
chk driver_captured $(echo "$DRIVER" | grep -qE '^[0-9]+\.[0-9]+'; echo $?) "driver $DRIVER  (driver CUDA ceiling $DRV_CEIL)  $GPUNAME"

# --- 1. the CUDA runtime the binary uses, in GROMACS's own words ---
$GMX -version > /tmp/gmx-version.txt 2>&1
CUDA_RT=$(awk -F': *' '/^CUDA runtime/{print $2; exit}' /tmp/gmx-version.txt)
CUDA_DRV_GMX=$(awk -F': *' '/^CUDA driver/{print $2; exit}' /tmp/gmx-version.txt)
CUDA_CC=$(awk -F': *' '/^CUDA compiler:/{print $2; exit}' /tmp/gmx-version.txt)
GPU_SUPPORT=$(awk -F': *' '/^GPU support/{print $2; exit}' /tmp/gmx-version.txt)
chk gmx_is_cuda_build $(echo "$GPU_SUPPORT" | grep -q CUDA; echo $?) "GPU support: $GPU_SUPPORT  CUDA runtime: $CUDA_RT  CUDA driver (as GROMACS reads it): $CUDA_DRV_GMX"

# --- 2. build the box once (September's system, verbatim), plus the fourier-spacing control tpr ---
printf '#include "oplsaa.ff/forcefield.itp"\n#include "oplsaa.ff/spc.itp"\n[ system ]\nwater\n[ molecules ]\n' > topol.top
$GMX solvate -cs spc216 -box 6 6 6 -o box.gro -p topol.top > solvate.log 2>&1
printf 'integrator=md\nnsteps=%s\ndt=0.002\ncutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\ntcoupl=V-rescale\ntc-grps=System\ntau-t=0.1\nref-t=300\nconstraints=h-bonds\n' $NSTEPS > md.mdp
{ cat md.mdp; echo 'fourier-spacing=0.16'; } > md-fs016.mdp
$GMX grompp -f md.mdp -c box.gro -p topol.top -o spc21087.tpr -maxwarn 5 > grompp.log 2>&1
$GMX grompp -f md-fs016.mdp -c box.gro -p topol.top -o spc21087-fs016.tpr -maxwarn 5 > grompp-fs016.log 2>&1
BOX_ATOMS=$(sed -n 2p box.gro 2>/dev/null | tr -d ' ')
sha256sum spc21087.tpr spc21087-fs016.tpr box.gro topol.top md.mdp md-fs016.mdp > tpr.sha256 2>/dev/null
chk tpr_built $([ -s spc21087.tpr ] && [ -s spc21087-fs016.tpr ] && [ "$BOX_ATOMS" = 21087 ]; echo $?) "box.gro atoms $BOX_ATOMS want 21087 (7,029 SOL); $(cut -c1-16 tpr.sha256 2>/dev/null | head -1 | tr -d '\n')..."

# --- 3. step-0 potential energy on the GPU, at full precision (gmx energy -dp), and its control ---
step0() {  # tpr tag -> prints Potential at step 0
  $GMX mdrun -s "$1" -deffnm "s0-$2" -nsteps 0 -ntomp 8 -nb gpu -pme gpu -update gpu > "s0-$2.out" 2>&1
  printf 'Potential\n\n' | $GMX energy -f "s0-$2.edr" -o "s0-$2.xvg" -dp > "s0-$2-energy.log" 2>&1
  awk '!/^[#@]/ && NF>=2 {v=$2} END{print v}' "s0-$2.xvg" 2>/dev/null
}
J0=$(date +%s.%N)
E012=$(step0 spc21087.tpr gpu)   # the first CUDA launch on this instance: any PTX JIT is paid here
J1=$(date +%s.%N)
E016=$(step0 spc21087-fs016.tpr gpu-fs016)
J2=$(date +%s.%N)
CTRL=$(awk -v a="$E012" -v b="$E016" 'BEGIN{d=a-b; if(d<0)d=-d; if(a<0)a=-a; if(a>0) printf "%.3e", d/a}')
{ echo "epot_step0_gpu_fs012 $E012"; echo "epot_step0_gpu_fs016 $E016"; echo "control_rel_fs012_vs_fs016 $CTRL"
  echo "wall_first_cuda_step0_s $(awk -v a=$J0 -v b=$J1 'BEGIN{printf "%.1f", b-a}')  wall_second_step0_s $(awk -v a=$J1 -v b=$J2 'BEGIN{printf "%.1f", b-a}')  (mdrun -nsteps 0 + gmx energy each)"; } > /tmp/step0.txt
chk step0_gpu_parsed $(num "$E012" && num "$E016"; echo $?) "Epot(step 0, GPU) fs0.12 $E012  fs0.16 $E016 kJ/mol  control |dE|/|E| $CTRL (must exceed 1e-5 to be a control)"

# --- 4. one job on the card, >= 60 s, with the 1 Hz sampler: this run IS the persistence test ---
CPU0=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv -lms 1000 > /tmp/util-solo.csv 2>&1 &
SMI=$!
W0=$(date +%s.%N)
$GMX mdrun -s spc21087.tpr -deffnm solo -ntomp 8 -nb gpu -pme gpu -update gpu -resethway > solo.out 2>&1; RC_SOLO=$?
W1=$(date +%s.%N)
kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
CPU1=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null)
WALL=$(awk -v a=$W0 -v b=$W1 'BEGIN{printf "%.1f", b-a}')
AVGC=$(awk -v a="$CPU0" -v b="$CPU1" -v w="$WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
NSDAY=$(awk '/^Performance:/{print $2; exit}' solo.log 2>/dev/null)
STEPS=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' solo.log 2>/dev/null)
RANKS=$(awk '/Using [0-9]+ MPI process/{print $2; exit}' solo.log 2>/dev/null)
OUT_ATOMS=$(sed -n 2p solo.gro 2>/dev/null | tr -d ' ')
python3 -u - solo.log > /tmp/solo-avg.txt 2>&1 <<'PY'
import sys
L = open(sys.argv[1], errors="replace").read().splitlines()
i = max(k for k, l in enumerate(L) if "A V E R A G E S" in l)
j = next(k for k in range(i, len(L)) if L[k].strip().startswith("Energies"))
vals = {}
k = j + 1
while k + 1 < len(L) and L[k].strip():
    names, nums = L[k], L[k + 1]
    for c in range(0, len(names), 15):
        n, v = names[c:c + 15].strip(), nums[c:c + 15].strip()
        if n:
            vals[n] = v
    k += 2
for n in ("Potential", "Temperature", "Pressure (bar)"):
    print("%s=%s" % (n.split()[0], vals.get(n, "NA")))
PY
TEMP=$(awk -F= '/^Temperature=/{print $2}' /tmp/solo-avg.txt)
grep -E 'GPU.*selected|Mapping of GPU|PP:[0-9]|on the GPU|GPU-aware|Using [0-9]+ MPI|Using [0-9]+ OpenMP' solo.log > /tmp/offload.txt 2>/dev/null
grep -iE 'CUDA (compiler|runtime|driver)' solo.log | head -6 >> /tmp/offload.txt
chk solo_completed $([ "$RC_SOLO" = 0 ] && [ "$STEPS" = $((NSTEPS + 1)) ]; echo $?) "rc $RC_SOLO  steps $STEPS want $((NSTEPS + 1))  ns/day $NSDAY  wall ${WALL}s  avg_cores $AVGC"
chk solo_one_rank $([ "$RANKS" = 1 ]; echo $?) "Using $RANKS MPI process(es), want 1"
chk solo_atoms_conserved $([ "$OUT_ATOMS" = 21087 ]; echo $?) "solo.gro atoms $OUT_ATOMS want 21087"
chk solo_temperature_band $(awk -v t="$TEMP" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "mean T $TEMP K want 280..330 (a path band, as on CPU)"
chk offload_gpu_selected $(grep -qE 'GPU.*selected' /tmp/offload.txt; echo $?) "$(grep -m1 -E 'GPU.*selected' /tmp/offload.txt)"
chk offload_pme_on_gpu $(grep -qE 'PME.*on the GPU' /tmp/offload.txt; echo $?) "$(grep -m1 -E 'PME.*on the GPU' /tmp/offload.txt)"
chk offload_update_on_gpu $(grep -qiE 'update.*on the GPU' /tmp/offload.txt; echo $?) "$(grep -m1 -iE 'update.*on the GPU' /tmp/offload.txt)"

# persistence: every sampler line a real sample (an NVML device loss prints an error line instead),
# >= 60 of them, over >= 60 s of wall, and the GPU still listed at the end of the task
NSAMP=$(awk -F', ' '$1 !~ /^timestamp/ && $3 ~ /^[0-9]+ %$/' /tmp/util-solo.csv | wc -l | tr -d ' ')
NBAD=$(awk -F', ' '$1 !~ /^timestamp/ && $3 !~ /^[0-9]+ %$/' /tmp/util-solo.csv | wc -l | tr -d ' ')
chk gpu_sampled_through_run $([ "$NBAD" = 0 ] && [ "$NSAMP" -ge 60 ] && awk -v w="$WALL" 'BEGIN{exit !(w>=60)}'; echo $?) "$NSAMP samples, $NBAD error lines, over ${WALL}s of mdrun (want 0 errors, >= 60 samples, >= 60 s)"

# --- 5. MPS, N = 2, in this unprivileged container ---
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d > /tmp/mps-start.txt 2>&1 && MPS=started || MPS="did-not-start(rc $?)"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv -lms 1000 > /tmp/util-mps2.csv 2>&1 &
SMI=$!
M0=$(date +%s.%N); PIDS=""
for i in 1 2; do
  mkdir -p m$i
  ( cd m$i && $GMX mdrun -s /tmp/spc21087.tpr -deffnm mps -ntomp 4 -nb gpu -pme gpu -update gpu -resethway > mdrun.out 2>&1 ) &
  PIDS="$PIDS $!"
done
( sleep 20; echo get_server_list | nvidia-cuda-mps-control > /tmp/mps-servers.txt 2>&1 ) &
PROBE=$!
for p in $PIDS; do wait "$p"; done
M1=$(date +%s.%N)
wait $PROBE 2>/dev/null
kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
echo quit | nvidia-cuda-mps-control > /dev/null 2>&1
cp m1/mps.log /tmp/mps-1.log 2>/dev/null; cp m2/mps.log /tmp/mps-2.log 2>/dev/null
cat "$CUDA_MPS_LOG_DIRECTORY"/control.log > /tmp/mps-control.log 2>/dev/null
cat "$CUDA_MPS_LOG_DIRECTORY"/server.log > /tmp/mps-server.log 2>/dev/null
MPS_CLIENTS=$(grep -c 'New client' /tmp/mps-control.log 2>/dev/null)
P1=$(awk '/^Performance:/{print $2; exit}' /tmp/mps-1.log 2>/dev/null); P2=$(awk '/^Performance:/{print $2; exit}' /tmp/mps-2.log 2>/dev/null)
S1=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' /tmp/mps-1.log 2>/dev/null); S2=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' /tmp/mps-2.log 2>/dev/null)
MWALL=$(awk -v a=$M0 -v b=$M1 'BEGIN{printf "%.1f", b-a}')
AGG=$(awk -v a="$P1" -v b="$P2" 'BEGIN{printf "%.3f", a+b}')
echo "mps: $MPS; server list after 20 s: $(tr '\n' ' ' < /tmp/mps-servers.txt 2>/dev/null); 'New client' lines in control.log: $MPS_CLIENTS" > /tmp/mps.txt
chk mps2_both_completed $([ "$S1" = $((NSTEPS + 1)) ] && [ "$S2" = $((NSTEPS + 1)) ]; echo $?) "steps $S1 / $S2  ns/day $P1 + $P2 = $AGG aggregate  wall ${MWALL}s  ($(cat /tmp/mps.txt))"

# --- 6. the GPU at the end of the task ---
nvidia-smi -L > /tmp/gpus-end.txt 2>&1; RC_L1=$?
T_END=$(date +%s)
chk gpu_visible_at_end $([ $RC_L1 = 0 ] && grep -q '^GPU 0' /tmp/gpus-end.txt && [ $((T_END - T_GPU0)) -gt 60 ]; echo $?) "$(head -1 /tmp/gpus-end.txt)  $((T_END - T_GPU0)) s after the first GPU call"

cp solo.log /tmp/md.log 2>/dev/null   # the tool's own log, under the name the plan uses
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B1 C0, GROMACS 2026.3 CUDA, 21,087-atom SPC box, $NSTEPS steps, spawn task run (no --privileged)"
  echo "gpu: $GPUNAME  driver: $DRIVER (host nvidia-smi)  driver_cuda_ceiling: $DRV_CEIL (nvidia-smi banner)"
  echo "cuda_runtime_used: $CUDA_RT (gmx -version 'CUDA runtime')  cuda_compiler: $CUDA_CC"
  echo "solo_ns_per_day: $NSDAY  solo_wall_s: $WALL  avg_cores: $AVGC  mps2_aggregate_ns_per_day: $AGG  mps2_wall_s: $MWALL"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide, includes the env install)"
  echo "--- checks ---"; cat /tmp/checks.txt
  echo "--- offload lines (solo md.log, verbatim) ---"; cat /tmp/offload.txt
  echo "--- step 0 ---"; cat /tmp/step0.txt
  echo "--- tpr sha256 ---"; cat /tmp/tpr.sha256
} > /tmp/smoke-check.txt
cat /tmp/smoke-check.txt
[ -z "$FAILS" ]
