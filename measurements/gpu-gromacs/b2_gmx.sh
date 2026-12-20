# B2 (#125): GROMACS 2026.3 CUDA (envs-x86_64/md-f7ed8789d24e-cuda129-gromacs) on one card, or the same
# binary CPU-only. Sourced after the env twin installs, with b2_in_lib.sh. One script for every card, so
# the card is the only variable: the S box (spc21087.tpr, staged by B1, 21,087 atoms) and M (benchMEM.tpr,
# the gromacs recipe's pin, 81,743 atoms), each at a step count fixed for the whole card series; then,
# where asked, an MPS ladder (N packed jobs, equal steps each, 8/N OpenMP threads each).
# Settings, from the task: G_TAG (card), G_MODE (gpu|cpu), G_NT (threads, 8), G_RUNS ("S:steps M:steps"),
# G_MPS_S / G_MPS_M ("N N ..." rungs), G_MPS_STEPS_S / G_MPS_STEPS_M, G_STEP0 (1: step 0 of M, GPU vs CPU),
# G_MPS_SEC (the seconds "auto" sizes for, 70) and G_MPS_SPLIT (1: each rung's N jobs share one solo-sized
# count, N jobs x steps/N, so a rung is constant total work; 0, the B2 L4 ladders: every job runs the count).
# Each configuration's window must hold >= 60 samples and >= 60 s (the rule B1 missed); a miss is a FAIL.
D=/tmp/out/gmx-$G_TAG; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"; : > "$D/rows.txt"
GMX="mpiexec -n 1 --bind-to none gmx_mpi"
NT=${G_NT:-8}
printf 'd29eee7cc9bee43e577d74b1d253b434f4fa51b25a9993000e56dee8948a07f1  /tmp/spc21087.tpr\n5099268bf3a3d948c03b3b78432f29a2c5d4207b54d02e7e294f8138b587d473  /tmp/benchMEM.tpr\n' | sha256sum -c --quiet
chk tprs_pinned $? "spc21087.tpr d29eee7c... (B1's staged box), benchMEM.tpr 5099268b... (the gromacs recipe's pin)"
declare -A TPR=([S]=/tmp/spc21087.tpr [M]=/tmp/benchMEM.tpr) ATOMS=([S]=21087 [M]=81743)
if [ "$G_MODE" = gpu ]; then
  gpu_capture
  FL="-nb gpu -pme gpu -update gpu"
  declare -A UPD=([S]=gpu [M]=${G_UPDATE_M:-gpu})
  flags() { echo "-nb gpu -pme gpu -update ${UPD[$1]}"; }
else
  flags() { echo "-nb cpu -pme cpu -update cpu"; }
  { command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia*; } > "$D/no-gpu.txt" 2>&1
  chk no_gpu_on_box $(! grep -q '^GPU 0' "$D/no-gpu.txt"; echo $?) "$(tr '\n' ' ' < "$D/no-gpu.txt" | cut -c1-120)"
  FL="-nb cpu -pme cpu -update cpu"
fi
ls /var/tmp/env/conda-meta/ | grep -E '^gromacs-[0-9]' > "$D/build.txt"
chk same_build $(grep -q '^gromacs-2026.3-mpi_openmpi_cuda_h56f47eb_0.json$' "$D/build.txt"; echo $?) "$(cat "$D/build.txt")"
$GMX -version > "$D/gmx-version.txt" 2>&1
CUDA_RT=$(awk -F': *' '/^CUDA runtime/{print $2; exit}' "$D/gmx-version.txt")
rep cuda_runtime "CUDA runtime $CUDA_RT (gmx -version); SIMD $(awk -F': *' '/^SIMD instructions/{print $2; exit}' "$D/gmx-version.txt")"

meanT() {  # md.log -> mean temperature from the averages block
  python3 -u - "$1" <<'PY' 2>/dev/null
import sys
L = open(sys.argv[1], errors="replace").read().splitlines()
i = max(k for k, l in enumerate(L) if "A V E R A G E S" in l)
j = next(k for k in range(i, len(L)) if L[k].strip().startswith("Energies"))
v = {}; k = j + 1
while k + 1 < len(L) and L[k].strip():
    for c in range(0, len(L[k]), 15):
        n = L[k][c:c + 15].strip()
        if n: v[n] = L[k + 1][c:c + 15].strip()
    k += 2
print(v.get("Temperature", "NA"))
PY
}
# one job: SIZE STEPS TAG -> row line in rows.txt and checks
solo() {
  local sz=$1 st=$2 tag=$3 rc ns steps atoms T
  smp_start "$tag"
  $GMX mdrun -s "${TPR[$sz]}" -deffnm "$tag" -nsteps "$st" -ntomp "$NT" $(flags "$sz") -resethway > "$tag.out" 2>&1; rc=$?
  # benchMEM: "Update task can not run on the GPU ... The number of coupled constraints is higher than
  # supported in the GPU LINCS code" (B2 L4, in mdrun's stderr, not md.log). Then the update runs on the CPU
  # for this size, here and in its MPS rungs and step 0; nonbonded and PME stay on the GPU.
  if [ $rc != 0 ] && [ "$G_MODE" = gpu ] && grep -q 'Update task can not run on the GPU' "$tag.out" "$tag.log" 2>/dev/null; then
    rep "$tag-update-fallback" "$(grep -h -A3 'Update task can not run on the GPU' "$tag.out" | tr '\n' ' ' | tr -s ' ' | cut -c1-220); rerun with -update cpu"
    cp "$tag.out" "$tag.update-gpu-refused.out"
    UPD[$sz]=cpu
    $GMX mdrun -s "${TPR[$sz]}" -deffnm "$tag" -nsteps "$st" -ntomp "$NT" $(flags "$sz") -resethway > "$tag.out" 2>&1; rc=$?
  fi
  smp_stop
  ns=$(awk '/^Performance:/{print $2; exit}' "$tag.log" 2>/dev/null)
  steps=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' "$tag.log" 2>/dev/null)
  atoms=$(sed -n 2p "$tag.gro" 2>/dev/null | tr -d ' ')
  T=$(meanT "$tag.log")
  chk "$tag-completed" $([ "$rc" = 0 ] && [ "$steps" = $((st + 1)) ]; echo $?) "rc $rc steps $steps want $((st + 1))  ns/day $ns  wall ${SMP_WALL}s avg_cores $SMP_AVGC"
  chk "$tag-atoms" $([ "$atoms" = "${ATOMS[$sz]}" ]; echo $?) "out $atoms want ${ATOMS[$sz]}"
  chk "$tag-temperature-band" $(awk -v t="$T" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "mean T $T K want 280..330 (a path band)"
  if [ "$G_MODE" = gpu ]; then
    grep -E 'GPU.*selected|PP:[0-9]|on the GPU' "$tag.log" > "$tag.offload.txt" 2>/dev/null
    chk "$tag-offload" $(grep -qE 'GPU.*selected' "$tag.offload.txt" && grep -qE 'PME.*on the GPU' "$tag.offload.txt"; echo $?) "$(grep -cE 'on the GPU' "$tag.offload.txt") 'on the GPU' lines; $(grep -m1 -E 'PME.*on the GPU' "$tag.offload.txt"); update on the ${UPD[$sz]}"
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s (want >= 60, 0, >= 60)"
    rep "$tag-util" "$(plat "$SMP_CSV")"
  fi
  echo "$tag size=$sz steps=$st N=1 ntomp=$NT ns_day=$ns wall_s=$SMP_WALL avg_cores=$SMP_AVGC rc=$rc $( [ "$G_MODE" = gpu ] && plat "$SMP_CSV")" >> "$D/rows.txt"
  cp "$tag.log" "$D/$tag.md.log" 2>/dev/null
  LAST_NS=$ns
}
# an MPS rung: SIZE STEPS N TAG
mps() {
  local sz=$1 st=$2 n=$3 tag=$4 nt i p PIDS="" agg=0 ok=0 per=""
  nt=$(( NT / n )); [ $nt -lt 1 ] && nt=1
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe-$tag CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log-$tag
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d > "$D/$tag.mps-start.txt" 2>&1
  smp_start "$tag"
  for i in $(seq 1 "$n"); do
    mkdir -p "$D/$tag-j$i"
    ( cd "$D/$tag-j$i" && $GMX mdrun -s "${TPR[$sz]}" -deffnm job -nsteps "$st" -ntomp "$nt" $(flags "$sz") -resethway > job.out 2>&1 ) &
    PIDS="$PIDS $!"
  done
  for p in $PIDS; do wait "$p"; done
  smp_stop
  echo get_server_list | nvidia-cuda-mps-control > "$D/$tag.mps-servers.txt" 2>&1
  echo quit | nvidia-cuda-mps-control > /dev/null 2>&1
  cp "$CUDA_MPS_LOG_DIRECTORY/control.log" "$D/$tag.mps-control.log" 2>/dev/null
  for i in $(seq 1 "$n"); do
    local ns st1
    ns=$(awk '/^Performance:/{print $2; exit}' "$D/$tag-j$i/job.log" 2>/dev/null)
    st1=$(awk 'tolower($0) ~ /statistics over/ {print $3; exit}' "$D/$tag-j$i/job.log" 2>/dev/null)
    [ "$st1" = $((st + 1)) ] && ok=$((ok + 1))
    per="$per $ns"; agg=$(awk -v a="$agg" -v b="$ns" 'BEGIN{printf "%.3f", a+b}')
  done
  local clients; clients=$(grep -oiE 'new client [0-9]+' "$D/$tag.mps-control.log" 2>/dev/null | awk '{print $3}' | sort -u | wc -l | tr -d ' ')
  chk "$tag-all-completed" $([ $ok = "$n" ]; echo $?) "$ok of $n jobs at $((st + 1)) steps; per-job ns/day$per; aggregate $agg; wall ${SMP_WALL}s; MPS clients $clients"
  chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s"
  rep "$tag-util" "$(plat "$SMP_CSV")"
  echo "$tag size=$sz steps=$st N=$n ntomp=$nt per_job=[$per ] ns_day=$agg wall_s=$SMP_WALL avg_cores=$SMP_AVGC mps_clients=$clients $(plat "$SMP_CSV")" >> "$D/rows.txt"
}

for r in $G_RUNS; do solo "${r%%:*}" "${r##*:}" "${G_TAG}-${r%%:*}"; [ "${r%%:*}" = S ] && S_NS=$LAST_NS; [ "${r%%:*}" = M ] && M_NS=$LAST_NS; done
# "auto": per-job MPS steps sized from this card's own solo rate, to ~G_MPS_SEC (70) s per job at 2 fs (both tprs)
SEC=${G_MPS_SEC:-70}
auto() { awk -v r="${1:-0}" -v t="$SEC" 'BEGIN{s = r / 86400 * t / 2e-6; s = int((s + 9999) / 10000) * 10000; if (s < 10000) s = 10000; print s}'; }
# G_MPS_SPLIT=1: a rung of N jobs runs steps/N each (rounded up to 10,000), so every rung is the same total work
per() { if [ "${G_MPS_SPLIT:-0}" = 1 ]; then awk -v s="$1" -v n="$2" 'BEGIN{x = int((s / n + 9999) / 10000) * 10000; if (x < 10000) x = 10000; print x}'; else echo "$1"; fi; }
[ "$G_MPS_STEPS_S" = auto ] && G_MPS_STEPS_S=$(auto "$S_NS") && rep mps_S_per_job_steps "$G_MPS_STEPS_S (from the S solo rate $S_NS ns/day, ~$SEC s per job; split over N jobs: ${G_MPS_SPLIT:-0})"
[ "$G_MPS_STEPS_M" = auto ] && G_MPS_STEPS_M=$(auto "$M_NS") && rep mps_M_per_job_steps "$G_MPS_STEPS_M (from the M solo rate $M_NS ns/day, ~$SEC s per job; split over N jobs: ${G_MPS_SPLIT:-0})"
for n in $G_MPS_S; do mps S "$(per "$G_MPS_STEPS_S" "$n")" "$n" "${G_TAG}-mpsS-n$n"; done
for n in $G_MPS_M; do mps M "$(per "$G_MPS_STEPS_M" "$n")" "$n" "${G_TAG}-mpsM-n$n"; done
if [ "${G_STEP0:-0}" = 1 ]; then   # benchMEM step 0, GPU vs the same binary CPU-only on this box: reported (no control tpr for M)
  for m in gpu cpu; do
    f="-nb $m -pme $m -update $m"; [ $m = gpu ] && f=$(flags M)
    $GMX mdrun -s /tmp/benchMEM.tpr -deffnm "s0M-$m" -nsteps 0 -ntomp "$NT" $f > "s0M-$m.out" 2>&1
    printf 'Potential\n\n' | $GMX energy -f "s0M-$m.edr" -o "s0M-$m.xvg" -dp > /dev/null 2>&1
  done
  EG=$(awk '!/^[#@]/ && NF>=2 {v=$2} END{print v}' s0M-gpu.xvg 2>/dev/null); EC=$(awk '!/^[#@]/ && NF>=2 {v=$2} END{print v}' s0M-cpu.xvg 2>/dev/null)
  rep step0_M_gpu_vs_cpu "benchMEM Epot(step 0) GPU $EG CPU $EC kJ/mol: |dE|/|E| $(rel "$EG" "$EC") (same binary, this box; reported, no control)"
fi
[ "$G_MODE" = gpu ] && nvidia-smi -L > "$D/gpus-end.txt" 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B2 GROMACS 2026.3 CUDA lock, $G_TAG ($G_MODE), runs [$G_RUNS] mps S [$G_MPS_S] x $G_MPS_STEPS_S, M [$G_MPS_M] x $G_MPS_STEPS_M, split ${G_MPS_SPLIT:-0}, ntomp $NT"
  [ "$G_MODE" = gpu ] && echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime_used: $CUDA_RT  hbm_total_mib: $HBM_TOTAL"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- rows ---"; cat "$D/rows.txt"
  echo "--- checks ---"; cat "$D/checks.txt"
} > "$D/smoke-check.txt"
cat "$D/smoke-check.txt"
[ -z "$FAILS" ]
