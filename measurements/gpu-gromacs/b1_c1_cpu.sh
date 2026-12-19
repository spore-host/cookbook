# B1 canary C1 (#125): the SAME lock as C0 (envs-x86_64/md-f7ed8789d24e-cuda129-gromacs, gromacs 2026.3
# mpi_openmpi_cuda) on a GPU-less c8a.4xlarge. The question is a yes/no: does the CUDA build run
# CPU-only? If it does, B2's CPU legs are `same-binary` rather than `same-version-other-build`. It also
# measures the CPU half of the plan's GPU-reproduces-CPU fixed point on C0's own tpr: step-0 potential
# energy at full precision, and its control (the same box at fourier-spacing 0.16, which must move the
# energy by more than the 1e-5 bound). The GPU half is C0's; the two are compared from the artifacts,
# because C0 had not produced its GPU value when this ran.
# Sourced after the env twin installs. set +e and a check ladder; smoke-check.txt on every path.
set +e
cd /tmp
export HOME=/tmp TMPDIR=/tmp LC_ALL=C OMPI_MCA_plm_rsh_agent=false
NSTEPS=200000
NT=16
FAILS=""
chk() {
  if [ "$2" = 0 ]; then printf '%-28s PASS  %s\n' "$1" "$3"; else printf '%-28s FAIL  %s\n' "$1" "$3"; FAILS="$FAILS $1"; fi >> /tmp/checks.txt
}
num() { awk -v x="$1" 'BEGIN{exit !(x ~ /^-?[0-9.]+([eE][-+]?[0-9]+)?$/)}'; }
: > /tmp/checks.txt
GMX="mpiexec -n 1 --bind-to none gmx_mpi"

# --- 0. the inputs C0 staged, by their pins ---
printf 'd29eee7cc9bee43e577d74b1d253b434f4fa51b25a9993000e56dee8948a07f1  spc21087.tpr\nda297800d1fe107583ca2507611b7e7ee064a58f031e018657159e51e5830974  spc21087-fs016.tpr\n' | sha256sum -c --quiet; RC_PIN=$?
chk tpr_pin $RC_PIN "spc21087.tpr $(sha256sum spc21087.tpr | cut -c1-16)... spc21087-fs016.tpr $(sha256sum spc21087-fs016.tpr | cut -c1-16)... (C0's, by pin)"
# --- 1. no GPU here, and this is the CUDA build ---
{ command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia* ; } > /tmp/no-gpu.txt 2>&1
chk no_gpu_on_box $(! grep -q '^GPU 0' /tmp/no-gpu.txt; echo $?) "$(tr '\n' ' ' < /tmp/no-gpu.txt | cut -c1-160)"
ls /var/tmp/env/conda-meta/ | grep -E '^(gromacs|cuda-cudart|libcufft|openmpi)-[0-9]' > /tmp/build.txt
chk same_build_as_c0 $(grep -q '^gromacs-2026.3-mpi_openmpi_cuda_h56f47eb_0.json$' /tmp/build.txt; echo $?) "$(tr '\n' ' ' < /tmp/build.txt)"
$GMX -version > /tmp/gmx-version.txt 2>&1; RC_V=$?
GPU_SUPPORT=$(awk -F': *' '/^GPU support/{print $2; exit}' /tmp/gmx-version.txt)
chk gmx_loads_cpu_only $([ $RC_V = 0 ] && echo "$GPU_SUPPORT" | grep -q CUDA; echo $?) "rc $RC_V  GPU support: $GPU_SUPPORT  SIMD: $(awk -F': *' '/^SIMD instructions/{print $2; exit}' /tmp/gmx-version.txt)"

# --- 2. step 0 on the CPU, at full precision (gmx energy -dp), on C0's two tprs ---
step0() {
  $GMX mdrun -s "$1" -deffnm "s0-$2" -nsteps 0 -ntomp $NT -nb cpu -pme cpu -update cpu > "s0-$2.out" 2>&1
  printf 'Potential\n\n' | $GMX energy -f "s0-$2.edr" -o "s0-$2.xvg" -dp > "s0-$2-energy.log" 2>&1
  awk '!/^[#@]/ && NF>=2 {v=$2} END{print v}' "s0-$2.xvg" 2>/dev/null
}
ECPU=$(step0 spc21087.tpr cpu)
ECPU16=$(step0 spc21087-fs016.tpr cpu-fs016)
CTRL=$(awk -v a="$ECPU" -v b="$ECPU16" 'BEGIN{d=a-b; if(d<0)d=-d; if(a<0)a=-a; if(a>0) printf "%.3e", d/a}')
{ echo "epot_step0_cpu_fs012 $ECPU"; echo "epot_step0_cpu_fs016 $ECPU16"; echo "control_rel_fs012_vs_fs016 $CTRL"; } > /tmp/step0-cpu.txt
chk step0_cpu_parsed $(num "$ECPU" && num "$ECPU16"; echo $?) "Epot(step 0, CPU) fs0.12 $ECPU  fs0.16 $ECPU16 kJ/mol"
chk step0_control_exceeds $(num "$CTRL" && awk -v c="$CTRL" 'BEGIN{exit !(c>1e-5)}'; echo $?) "fourier-spacing 0.12 vs 0.16 |dE|/|E| $CTRL  must exceed 1e-5 for a 1e-5 GPU-vs-CPU bound to mean anything"

# --- 3. the run, CPU-only, same tpr and steps as C0's solo GPU run ---
CPU0=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null); W0=$(date +%s.%N)
$GMX mdrun -s spc21087.tpr -deffnm cpu -ntomp $NT -nb cpu -pme cpu -update cpu -resethway > cpu.out 2>&1; RC_RUN=$?
W1=$(date +%s.%N); CPU1=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null)
WALL=$(awk -v a=$W0 -v b=$W1 'BEGIN{printf "%.1f", b-a}')
AVGC=$(awk -v a="$CPU0" -v b="$CPU1" -v w="$WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
NSDAY=$(awk '/^Performance:/{print $2; exit}' cpu.log 2>/dev/null)
STEPS=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' cpu.log 2>/dev/null)
RANKS=$(awk '/Using [0-9]+ MPI process/{print $2; exit}' cpu.log 2>/dev/null)
OUT_ATOMS=$(sed -n 2p cpu.gro 2>/dev/null | tr -d ' ')
python3 -u - cpu.log > /tmp/cpu-avg.txt 2>&1 <<'PY'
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
TEMP=$(awk -F= '/^Temperature=/{print $2}' /tmp/cpu-avg.txt)
grep -iE 'GPU|CUDA|SIMD instructions|Using [0-9]+ (MPI|OpenMP)' cpu.log | head -30 > /tmp/gpu-detect.txt
chk cpu_completed $([ "$RC_RUN" = 0 ] && [ "$STEPS" = $((NSTEPS + 1)) ]; echo $?) "rc $RC_RUN  steps $STEPS want $((NSTEPS + 1))  ns/day $NSDAY  wall ${WALL}s  avg_cores $AVGC"
chk cpu_one_rank $([ "$RANKS" = 1 ]; echo $?) "Using $RANKS MPI process(es), want 1"
chk cpu_atoms_conserved $([ "$OUT_ATOMS" = 21087 ]; echo $?) "cpu.gro atoms $OUT_ATOMS want 21087"
chk cpu_temperature_band $(awk -v t="$TEMP" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "mean T $TEMP K want 280..330 (a path band)"
chk nothing_on_a_gpu $(! grep -qE 'GPU.*selected|on the GPU' cpu.log; echo $?) "no 'GPU selected' / 'on the GPU' line in md.log"

cp cpu.log /tmp/md.log 2>/dev/null
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B1 C1, the C0 CUDA lock CPU-only on a GPU-less box, 21,087-atom SPC box, $NSTEPS steps, 1 rank x $NT threads"
  echo "ns_per_day: $NSDAY  wall_s: $WALL  avg_cores: $AVGC  memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- checks ---"; cat /tmp/checks.txt
  echo "--- GPU detection and SIMD, md.log verbatim ---"; cat /tmp/gpu-detect.txt
  echo "--- step 0 ---"; cat /tmp/step0-cpu.txt
} > /tmp/smoke-check.txt
cat /tmp/smoke-check.txt
[ -z "$FAILS" ]
