# B2 (#125), in-container helpers shared by the GROMACS, Amber and OpenMM scripts. Sourced, never run.
# A check ladder: every check prints PASS/FAIL to $D/checks.txt and nothing exits early. Samplers are
# started per tool invocation and stopped by PID (never a bare `wait`: it would wait on the sampler).
set +e
export HOME=/tmp TMPDIR=/tmp LC_ALL=C OMPI_MCA_plm_rsh_agent=false
FAILS=""
chk() {  # name ok(0/1) detail
  if [ "$2" = 0 ]; then printf '%-34s PASS  %s\n' "$1" "$3"; else printf '%-34s FAIL  %s\n' "$1" "$3"; FAILS="$FAILS $1"; fi >> "$D/checks.txt"
}
rep() { printf '%-34s ----  %s\n' "$1" "$2" >> "$D/checks.txt"; }   # reported, not asserted
num() { awk -v x="$1" 'BEGIN{exit !(x ~ /^-?[0-9.]+([eE][-+]?[0-9]+)?$/)}'; }
rel() { awk -v a="$1" -v b="$2" 'BEGIN{d=a-b; if(d<0)d=-d; m=b; if(m<0)m=-m; if(m>0) printf "%.3e", d/m; else print "nan"}'; }
lt()  { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 < b+0 && a ~ /^[0-9.]+([eE][-+]?[0-9]+)?$/)}'; }   # a NaN or blank never passes
gt()  { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 > b+0 && a ~ /^[0-9.]+([eE][-+]?[0-9]+)?$/)}'; }
cpu_usec() { awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null; }

# smp_start TAG -> 1 Hz util/HBM CSV at $D/util-TAG.csv (the header gen_catalog.gpu_summary parses)
smp_start() {
  SMP_CSV="$D/util-$1.csv"
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv -lms 1000 > "$SMP_CSV" 2>&1 &
  SMP_PID=$!
  SMP_T0=$(date +%s.%N); SMP_C0=$(cpu_usec)
}
# smp_stop -> sets SMP_WALL SMP_AVGC SMP_N SMP_BAD (samples, NVML error lines)
smp_stop() {
  SMP_T1=$(date +%s.%N); SMP_C1=$(cpu_usec)
  kill "$SMP_PID" 2>/dev/null; wait "$SMP_PID" 2>/dev/null
  SMP_WALL=$(awk -v a="$SMP_T0" -v b="$SMP_T1" 'BEGIN{printf "%.1f", b-a}')
  SMP_AVGC=$(awk -v a="$SMP_C0" -v b="$SMP_C1" -v w="$SMP_WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
  SMP_N=$(awk -F', ' '$1 !~ /^timestamp/ && $3 ~ /^[0-9]+ %$/' "$SMP_CSV" | wc -l | tr -d ' ')
  SMP_BAD=$(awk -F', ' '$1 !~ /^timestamp/ && $3 !~ /^[0-9]+ %$/' "$SMP_CSV" | wc -l | tr -d ' ')
}
# the window rule, per configuration: >= 60 samples, 0 NVML errors, >= 60 s of tool wall
win_ok() { [ "$SMP_BAD" = 0 ] && [ "${SMP_N:-0}" -ge 60 ] && awk -v w="$SMP_WALL" 'BEGIN{exit !(w>=60)}'; }
# plateau summary of one CSV (the record's rule: half the p90 sample, median of the active window)
plat() {
  python3 -u - "$1" <<'PY' 2>/dev/null
import sys
rows = []
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    if len(p) < 4 or p[0].startswith("timestamp") or not p[2].endswith("%"):
        continue
    try:
        rows.append((float(p[2].rstrip(" %")), float(p[3].split()[0])))
    except ValueError:
        pass
if not rows:
    print("plateau=NA hbm_peak_mib=NA n=0"); sys.exit()
u = [r[0] for r in rows]
thr = 0.5 * sorted(u)[max(0, -(-9 * len(u) // 10) - 1)]
act = [i for i, x in enumerate(u) if x >= thr]
w = sorted(u[act[0]:act[-1] + 1])
pl = (w[(len(w) - 1) // 2] + w[len(w) // 2]) / 2 if len(w) >= 5 else float("nan")
print("plateau=%.1f mean=%.1f hbm_peak_mib=%d n=%d active=%d" % (pl, sum(u) / len(u), max(r[1] for r in rows), len(u), len(w)))
PY
}
gpu_capture() {  # driver and card, from inside the container (the host's nvidia-smi, injected)
  nvidia-smi -L > "$D/gpus-start.txt" 2>&1
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  HBM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  DRV_CEIL=$(nvidia-smi 2>/dev/null | awk -F'CUDA (UMD )?Version: ' 'NF>1{split($2,a," "); print a[1]; exit}')
  chk driver_captured $(echo "$DRIVER" | grep -qE '^[0-9]+\.[0-9]+'; echo $?) "driver $DRIVER  driver_cuda_ceiling $DRV_CEIL (nvidia-smi 'CUDA UMD Version')  $GPUNAME  ${HBM_TOTAL} MiB"
}
