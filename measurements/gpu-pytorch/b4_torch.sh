# B4 (#125): PyTorch 2.14.1 cuda129_generic (envs-x86_64/single-cell-957f8c9c38e0-cuda129-pytorch) on one card,
# or the same binary CPU-only. Sourced after the env twin installs, with b2_in_lib.sh (the B2 check ladder:
# every check prints PASS/FAIL to checks.txt and nothing exits early; samplers are stopped by PID).
#   1. the recipe's identities on the device (b4_torch.py), under the sampler (reported: a correctness phase);
#   2. the memory ladder (b4_ladder.py): batch T_B0, doubled up to T_BMAX, one process per rung, each its own
#      >= 60 s window; the first out-of-memory rung is the wall, recorded and not retried.
# Settings, from the task: T_TAG (card), T_MODE (gpu|cpu), T_B0, T_BMAX, T_SEC (timed seconds per rung).
D=/tmp/out/torch-$T_TAG; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"; : > "$D/rows.txt"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 MPLCONFIGDIR=/tmp/mpl-$T_TAG
DEV=cuda; [ "$T_MODE" = gpu ] || DEV=cpu
WANT_BUILD=pytorch-2.14.1-cuda129_generic_py314_h176d184_200
ls /var/tmp/env/conda-meta/ | grep -E '^(pytorch|libtorch|cuda-version|cuda-cudart|cudnn|libcublas|nccl|triton|libopenblas)-[0-9]' > packages.txt
chk same_build $(grep -qx "$WANT_BUILD.json" packages.txt; echo $?) "$(grep -E '^(pytorch|libtorch|cudnn)-' packages.txt | tr '\n' ' ')want $WANT_BUILD"
if [ "$T_MODE" = gpu ]; then
  gpu_capture
else
  { command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia*; } > no-gpu.txt 2>&1
  chk no_gpu_on_box $(! grep -q '^GPU 0' no-gpu.txt; echo $?) "$(tr '\n' ' ' < no-gpu.txt | cut -c1-120)"
fi
# a window: the 1 Hz GPU sampler on a GPU box, bracketed by the start/end markers the host's tach watcher
# wraps (b4_host.sh); on a CPU box only the wall and cgroup cores
win_start() {
  WIN_TAG=$1
  if [ "$T_MODE" = gpu ]; then : > "/tmp/tach-mark/$B2_NAME-$1.start" 2>/dev/null; smp_start "$1"; else SMP_T0=$(date +%s.%N); SMP_C0=$(cpu_usec); fi
}
win_stop() {
  if [ "$T_MODE" = gpu ]; then smp_stop; : > "/tmp/tach-mark/$B2_NAME-$WIN_TAG.end" 2>/dev/null; return; fi
  SMP_T1=$(date +%s.%N); SMP_C1=$(cpu_usec)
  SMP_WALL=$(awk -v a="$SMP_T0" -v b="$SMP_T1" 'BEGIN{printf "%.1f", b-a}')
  SMP_AVGC=$(awk -v a="$SMP_C0" -v b="$SMP_C1" -v w="$SMP_WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
}

# 1. identities
win_start ident
timeout 1800 python3 -u /tmp/b4_torch.py "$DEV" > identities.log 2>&1; RC=$?
win_stop
chk identities $([ "$RC" = 0 ] && grep -q 'PYTORCH IDENTITIES OK' identities.log; echo $?) "rc $RC, ${SMP_WALL}s; $(grep -c '^FAIL' identities.log) failed: $(grep '^FAIL' identities.log | cut -c7-140 | tr '\n' ';' | cut -c1-420)"
for k in 'autograd cases passing' 'svd: ||U S V' 'observed: svd driver gesvd,' 'observed: svd driver gesvdj' 'observed: svd driver gesvda' 'logistic: torch vs statsmodels' 'logistic: cuda optimum vs' 'determinism: same seed' 'torch.version.cuda' 'device_name' 'arch_list' 'lstsq driver'; do
  rep "id:${k// /_}" "$(grep -m1 -F "$k" identities.log | cut -f2- | cut -c1-200)"
done
CUDA_RT=$(awk -F'\t' '$1=="torch.version.cuda"{print $2}' identities.log)
if [ "$T_MODE" = gpu ]; then
  # offload: the device torch used, and CUDA kernels in the profiler's own list (kernels.txt)
  DEVNAME=$(awk -F'\t' '$1=="device_name"{print $2}' identities.log)
  NK=$(awk -F'\t' '$1=="kernel evidence: CUDA kernels profiled"{print $2}' identities.log)
  chk offload $([ "$DEVNAME" = "$GPUNAME" ] && [ "${NK:-0}" -gt 0 ] 2>/dev/null; echo $?) "torch.cuda.get_device_name '$DEVNAME' (nvidia-smi '$GPUNAME'); torch.version.cuda $CUDA_RT; $NK CUDA kernels profiled, top: $(head -2 kernels.txt 2>/dev/null | cut -f2 | cut -c1-90 | tr '\n' ';')"
  rep ident-util "$(plat "$SMP_CSV")"
fi

# 2. the memory ladder
B=${T_B0:-8}; WALL_AT=""; PARAMS=""
while [ "$B" -le "${T_BMAX:-512}" ]; do
  tag="b$B"
  win_start "$tag"
  timeout 1200 python3 -u /tmp/b4_ladder.py --dev "$DEV" --batch "$B" --sec "${T_SEC:-65}" --out "$tag.json" > "$tag.log" 2>&1; RC=$?
  win_stop
  ST=$(python3 -c "import json;print(json.load(open('$tag.json')).get('status','none'))" 2>/dev/null)
  if [ "$RC" = 3 ] || [ "$ST" = oom ]; then
    WALL_AT=$B
    rep "$tag-wall" "out of memory at batch $B: $(python3 -c "import json;d=json.load(open('$tag.json'));print(d.get('error','')[:160], '| max_memory_allocated_mib', d.get('max_memory_allocated_mib'))" 2>/dev/null) (the wall: recorded, not retried)"
    echo "$tag batch=$B status=oom rc=$RC wall_s=$SMP_WALL $( [ "$T_MODE" = gpu ] && plat "$SMP_CSV")" >> rows.txt
    break
  fi
  read -r P TPS MTH NST LF LL FIN MA MR <<< "$(python3 -c "
import json; d=json.load(open('$tag.json'))
print(d.get('parameters'), d.get('tokens_per_s'), d.get('mtok_per_hr'), d.get('steps_timed'), d.get('loss_first5'), d.get('loss_last'), d.get('loss_finite'), d.get('max_memory_allocated_mib','NA'), d.get('max_memory_reserved_mib','NA'))" 2>/dev/null)"
  [ -z "$PARAMS" ] && PARAMS=$P
  # the rung's work for tach annotate: the timed tokens, in millions (the window also holds startup and warm-up)
  [ "$T_MODE" = gpu ] && python3 -c "import json;d=json.load(open('$tag.json'));print('%.6f Mtok' % (d['tokens_timed']/1e6))" > "/tmp/tach-mark/$B2_NAME-$tag.work" 2>/dev/null
  chk "$tag-completed" $([ "$RC" = 0 ] && [ "$ST" = ok ]; echo $?) "rc $RC status $ST; $NST timed steps, $TPS tokens/s ($MTH Mtok/hr); wall ${SMP_WALL}s avg_cores $SMP_AVGC"
  chk "$tag-same-model" $([ "$P" = 86628864 ] && [ "$P" = "$PARAMS" ]; echo $?) "parameters $P want 86628864 (every rung, every card)"
  chk "$tag-trains" $([ "$FIN" = True ] && awk -v a="$LL" -v b="$LF" 'BEGIN{exit !(a+0 < b+0)}'; echo $?) "loss first 5 steps $LF, last 10% $LL (ln V = 6.9315), finite $FIN"
  if [ "$T_MODE" = gpu ]; then
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s (want >= 60, 0, >= 60)"
    rep "$tag-util" "$(plat "$SMP_CSV"); torch max_memory_allocated $MA MiB, reserved $MR MiB"
  fi
  echo "$tag batch=$B status=$ST tokens_per_s=$TPS mtok_per_hr=$MTH steps=$NST loss_first5=$LF loss_last=$LL wall_s=$SMP_WALL avg_cores=$SMP_AVGC alloc_mib=$MA reserved_mib=$MR $( [ "$T_MODE" = gpu ] && plat "$SMP_CSV")" >> rows.txt
  [ "$RC" = 0 ] || break
  B=$((B * 2))
done
rep ladder "$(awk '{print $1, $3}' rows.txt | tr '\n' ';') wall at batch ${WALL_AT:-none below ${T_BMAX:-512}}"
[ "$T_MODE" = gpu ] && nvidia-smi -L > gpus-end.txt 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B4 PyTorch 2.14.1 cuda129_generic lock, $T_TAG ($T_MODE), ladder batch ${T_B0:-8}..${T_BMAX:-512} x ${T_SEC:-65} s, wall at ${WALL_AT:-none}"
  [ "$T_MODE" = gpu ] && echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime_used: $CUDA_RT  hbm_total_mib: $HBM_TOTAL"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- rows ---"; cat rows.txt
  echo "--- checks ---"; cat checks.txt
} > smoke-check.txt
cat smoke-check.txt
[ -z "$FAILS" ]
