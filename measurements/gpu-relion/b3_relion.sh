# B3 (#125), inside the NGC RELION 5.0.0 container: relion-real's Refine3D/job019 (4,452 particles,
# box 256, D2) with the depositors' flags, then relion-real's two post-processings (ours, and theirs
# as the control) and the map-to-map FSC. Sourced by run_in (b2_host.sh): bash -c '. /tmp/b3_relion.sh'.
#   R_TAG name    R_MODE gpu|cpu    R_NP MPI ranks    R_NT threads per rank
#   R_GPU the --gpu device string (gpu mode)    R_WANT_DEVS the devices it names, space-separated
#   R_BUILD a /usr/local/relion/<dir> to put on PATH when the image's entrypoint (nventry) is bypassed
#   R_TIMEOUT seconds the refinement may run before it is stopped, so a hang is a status, not a dead box
# A check ladder: nothing exits early, every check prints PASS/FAIL to $D/checks.txt, and the host runs
# relion-real's pinned check.py afterwards and writes smoke-check.txt. Samplers are stopped by PID.
set +e
export HOME=/tmp TMPDIR=/tmp LC_ALL=C OMPI_MCA_plm_rsh_agent=false OMPI_MCA_rmaps_base_oversubscribe=yes \
       OMPI_MCA_btl_vader_single_copy_mechanism=none
D=/tmp/out/$R_TAG
mkdir -p "$D"
: > "$D/checks.txt"
chk() { if [ "$2" = 0 ]; then printf '%-36s PASS  %s\n' "$1" "$3"; else printf '%-36s FAIL  %s\n' "$1" "$3"; fi >> "$D/checks.txt"; }
rep() { printf '%-36s ----  %s\n' "$1" "$2" >> "$D/checks.txt"; }
yes0() { if "$@"; then echo 0; else echo 1; fi; }
cpu_usec() { awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null; }
echo "b3_relion start $(date -u +%FT%TZ) tag=$R_TAG mode=$R_MODE np=$R_NP nt=$R_NT gpu='${R_GPU:-}' build='${R_BUILD:-nventry}'"

# ---- which binary: the image's entrypoint chose one, or R_BUILD names the build directory ----
if [ -n "${R_BUILD:-}" ]; then
  RRB=$(find "$R_BUILD" -name relion_refine_mpi -type f 2>/dev/null | head -1)
  if [ -n "$RRB" ]; then
    export PATH="$(dirname "$RRB"):$PATH"
    L="$(dirname "$(dirname "$RRB")")/lib"
    [ -d "$L" ] && export LD_LIBRARY_PATH="$L${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  rep build_selected "$R_BUILD (the entrypoint bypassed), binary dir $(dirname "${RRB:-/absent/x}")"
else
  rep build_selected "chosen by the image's entrypoint (nventry -build=gpu_native)"
fi
RR=$(command -v relion_refine_mpi)
chk binary_found "$(yes0 test -n "$RR")" "relion_refine_mpi -> ${RR:-absent} ($(readlink -f "$RR" 2>/dev/null))"
MISS=$(ldd "$RR" 2>&1 | awk '/not found/{print $1}' | tr '\n' ' ')
if [ -n "$MISS" ] && [ -d /usr/local/cuda/compat ]; then
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/cuda/compat"
  rep lib_fallback "missing: $MISS -> appended /usr/local/cuda/compat"
  MISS=$(ldd "$RR" 2>&1 | awk '/not found/{print $1}' | tr '\n' ' ')
fi
chk libs_resolve "$(yes0 test -z "$MISS")" "ldd relion_refine_mpi: ${MISS:-every library found}"
BIN_SHA=$(sha256sum "$(readlink -f "$RR")" 2>/dev/null | awk '{print $1}')
rep binary_sha256 "${BIN_SHA:-none}"
CUDART=$(ldd "$RR" 2>/dev/null | awk '/libcudart/{print $3}')
rep cuda_runtime "$(readlink -f "$CUDART" 2>/dev/null || echo none) (the runtime the binary loads; not the driver's ceiling)"
{
  echo "== env =="; echo "PATH=$PATH"; echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
  echo "CUDA_MODULE_LOADING=${CUDA_MODULE_LOADING:-unset}"
  echo "uname $(uname -m)  nproc $(nproc)"; awk -F': ' '/^model name/{print "cpu " $2; exit}' /proc/cpuinfo
  awk '/^MemTotal/{print "mem_kib " $2}' /proc/meminfo
  echo "== builds in the image =="; ls -la /usr/local/relion
  for b in /usr/local/relion/*/bin/relion_refine_mpi; do sha256sum "$b"; done
  echo "== the binary this run uses =="; echo "$RR -> $(readlink -f "$RR")  $BIN_SHA"
  ldd "$RR"
  echo "== versions =="; relion_refine --version 2>&1 | head -5; mpirun --version 2>&1 | head -2
} > "$D/env.txt" 2>&1

# ---- the card(s), or their absence ----
if [ "$R_MODE" = gpu ]; then
  NWANT=$(echo $R_WANT_DEVS | wc -w)
  { nvidia-smi -L; nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap,pci.bus_id,power.limit --format=csv; } > "$D/gpus-start.txt" 2>&1
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  DRV_CEIL=$(nvidia-smi 2>/dev/null | awk -F'CUDA (UMD )?Version: ' 'NF>1{split($2,a," "); print a[1]; exit}')
  NGPU=$(grep -c '^GPU [0-9]' "$D/gpus-start.txt")
  chk driver_captured "$(yes0 grep -qE '^[0-9]+\.[0-9]+' <<< "$DRIVER")" "driver $DRIVER  driver_cuda_ceiling ${DRV_CEIL:-?} (nvidia-smi banner, not the runtime)"
  chk gpus_visible "$(yes0 test "${NGPU:-0}" -ge "$NWANT")" "$NGPU visible, $NWANT launched ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort | uniq -c | tr -s ' ' | tr '\n' ';'))"
else
  NWANT=0
  { ls -la /dev/nvidia* ; command -v nvidia-smi && nvidia-smi -L; } > "$D/gpus-start.txt" 2>&1
  chk no_gpu_on_box "$(yes0 test -z "$(ls /dev/nvidia0 2>/dev/null)")" "no /dev/nvidia0 in the container (a CPU-only run of the CUDA build)"
fi

# ---- the staged project files must be the pinned bytes (relion-real's inputs.sha256) ----
( cd /tmp/Tutorial5.0 && sha256sum -c /tmp/inputs.sha256 ) > "$D/inputs-check.txt" 2>&1
IN_OK=$?
chk inputs_pinned "$IN_OK" "$(grep -c ': OK$' "$D/inputs-check.txt") of $(wc -l < /tmp/inputs.sha256) staged files match relion-real's pins"

# ---- relion-real's project layout: staged inputs read through symlinks, nothing written into them ----
mkdir -p /tmp/proj/Refine3D /tmp/proj/PostProcess /tmp/proj/Class3D /tmp/proj/MaskCreate
cd /tmp/proj
ln -sfn /tmp/Tutorial5.0/Extract Extract
ln -sfn /tmp/Tutorial5.0/mtf_k2_200kV.star mtf_k2_200kV.star
ln -sfn /tmp/Tutorial5.0/Class3D/job016 Class3D/job016
ln -sfn /tmp/Tutorial5.0/MaskCreate/job020 MaskCreate/job020
ln -sfn /tmp/Tutorial5.0/Refine3D/job019 Refine3D/job019
ln -sfn /tmp/Tutorial5.0/PostProcess/job021 PostProcess/job021
mkdir -p Refine3D/job100 PostProcess/job101 PostProcess/job102
relion_refine --help > "$D/refine-help.txt" 2>&1
rep cpu_kernels_in_build "$(grep -q -- '--cpu ' "$D/refine-help.txt" && echo yes || echo no); used: no (relion-real's default path)"

# ---- samplers: cgroup memory/CPU every 5 s; on a GPU box, every device at 1 Hz ----
CG=/sys/fs/cgroup
( : > "$D/samples.tsv"; while : ; do
    printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$(cat $CG/memory.current 2>/dev/null || echo 0)" \
      "$(awk '/^usage_usec/{print $2; exit}' $CG/cpu.stat 2>/dev/null || echo 0)" \
      "$(df -k /tmp 2>/dev/null | awk 'NR==2{print $3}')" >> "$D/samples.tsv"
    sleep 5; done ) &
SPID=$!
GPID=""
if [ "$R_MODE" = gpu ]; then
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv -lms 1000 > "$D/util-$R_TAG.csv" 2>&1 &
  GPID=$!
fi

# ---- the depositors' command (Refine3D/job019/note.txt), relion-real's seed and pipeline control;
#      --gpu only on a GPU box, this box's ranks and threads ----
GPUFLAG=()
[ "$R_MODE" = gpu ] && GPUFLAG=(--gpu "$R_GPU")
RC=99
T0=$(date +%s.%N); C0=$(cpu_usec)
if [ "$IN_OK" = 0 ] && [ -n "$RR" ] && [ -z "$MISS" ]; then
  echo "refine start $(date -u +%FT%TZ)"
  timeout --kill-after=30 "${R_TIMEOUT:-1800}" \
  mpirun --bind-to none -np "$R_NP" relion_refine_mpi --o Refine3D/job100/run --auto_refine --split_random_halves \
    --i Extract/job018/particles.star --ref Class3D/job016/run_it025_class002_box256.mrc --firstiter_cc \
    --ini_high 50 --dont_combine_weights_via_disc --preread_images --pool 30 --pad 1 --auto_ignore_angles \
    --auto_resol_angles --ctf --particle_diameter 200 --flatten_solvent --zero_mask --oversampling 1 \
    --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym D2 \
    --low_resol_join_halves 40 --norm --scale --j "$R_NT" "${GPUFLAG[@]}" --random_seed 1697716706 \
    --pipeline_control Refine3D/job100/ > Refine3D/job100/run.out 2> Refine3D/job100/run.err
  RC=$?
  echo "refine end $(date -u +%FT%TZ) rc=$RC"
fi
T1=$(date +%s.%N); C1=$(cpu_usec)
[ -n "$GPID" ] && nvidia-smi -L > "$D/gpus-end.txt" 2>&1
kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
[ -n "$GPID" ] && { kill "$GPID" 2>/dev/null; wait "$GPID" 2>/dev/null; }
WALL=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.1f", b-a}')
AVGC=$(awk -v a="$C0" -v b="$C1" -v w="$WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
chk refine_exit "$(yes0 test "$RC" = 0)" "rc=$RC (124 = stopped at R_TIMEOUT ${R_TIMEOUT:-1800} s; 99 = never started)"
{
  echo "refine_exit	$RC"
  echo "refine_wall_s	$WALL"
  echo "avg_cores	$AVGC"
  awk -F'\t' '{if($2>mc)mc=$2; if($4>tk)tk=$4} END{printf "peak_mem_current_gib\t%.2f\ntmpfs_peak_gib\t%.2f\n", mc/2^30, tk/2^20}' "$D/samples.tsv"
  [ -r $CG/memory.peak ] && awk '{printf "cgroup_peak_gib\t%.2f\n", $1/2^30}' $CG/memory.peak
  grep -E 'Auto-refine: Iteration' Refine3D/job100/run.out 2>/dev/null | tail -1
} > "$D/refine-metrics.txt"
cat "$D/refine-metrics.txt"

# ---- offload evidence, in RELION's own words (run.out's device-mapping block) ----
RO=Refine3D/job100/run.out
grep -E 'Precision:|uniqueHost|will distribute threads over devices|mapped to device|Number of (MPI processes|threads per MPI)' "$RO" > "$D/run-out-setup.txt" 2>/dev/null
NMAP=$(grep -cE 'Thread [0-9]+ on (follower|slave) [0-9]+ mapped to device [0-9]+' "$RO" 2>/dev/null)
DEVS=$(grep -oE 'mapped to device [0-9]+' "$RO" 2>/dev/null | awk '{print $4}' | sort -un | tr '\n' ' ' | sed 's/ $//')
rep precision_line "$(grep -m1 'Precision:' "$RO" 2>/dev/null | sed 's/^ *//')"
if [ "$R_MODE" = gpu ]; then
  WANT_MAP=$(( (R_NP - 1) * R_NT ))
  chk gpu_threads_mapped "$(yes0 test "${NMAP:-0}" -eq "$WANT_MAP")" "${NMAP:-0} 'Thread t on follower f mapped to device d' lines, want $WANT_MAP = $((R_NP - 1)) followers x $R_NT threads"
  chk gpu_devices_as_launched "$(yes0 test "$DEVS" = "$R_WANT_DEVS")" "devices mapped {${DEVS}} want {${R_WANT_DEVS}} (--gpu \"$R_GPU\")"
  # the window rule, per launched device: >= 60 samples at 1 Hz, 0 NVML error lines, >= 60 s of refinement
  BAD=$(awk -F', ' 'NR>1 && $3 !~ /^[0-9]+ %$/' "$D/util-$R_TAG.csv" | wc -l | tr -d ' ')
  for d in $R_WANT_DEVS; do
    N=$(awk -F', ' -v d="$d" 'NR>1 && $2==d && $3 ~ /^[0-9]+ %$/' "$D/util-$R_TAG.csv" | wc -l | tr -d ' ')
    chk "gpu_window_dev$d" "$(yes0 test "$N" -ge 60 -a "$BAD" = 0)" "$N samples on device $d, $BAD NVML error lines, refinement ${WALL} s"
  done
  chk gpu_persisted "$(yes0 test "$(grep -c '^GPU [0-9]' "$D/gpus-end.txt" 2>/dev/null)" -ge "$NWANT")" "nvidia-smi -L after the run: $(grep -c '^GPU [0-9]' "$D/gpus-end.txt" 2>/dev/null) cards"
else
  chk cpu_no_device_mapping "$(yes0 test "${NMAP:-0}" -eq 0)" "${NMAP:-0} device-mapping lines in run.out (the CPU path names none)"
fi

# ---- relion-real's post-processing, exactly (PostProcess/job021/note.txt; --o absolute, see recipes/relion) ----
PP="--mask MaskCreate/job020/mask.mrc --angpix 1.244 --mtf mtf_k2_200kV.star --mtf_angpix 0.885 --auto_bfac --autob_lowres 10"
relion_postprocess $PP --i Refine3D/job100/run_half1_class001_unfil.mrc --o /tmp/proj/PostProcess/job101/postprocess \
  > PostProcess/job101/run.out 2>&1; echo "postprocess_ours_exit	$?" >> "$D/refine-metrics.txt"
relion_postprocess $PP --i Refine3D/job019/run_half1_class001_unfil.mrc --o /tmp/proj/PostProcess/job102/postprocess \
  > PostProcess/job102/run.out 2>&1; echo "postprocess_control_exit	$?" >> "$D/refine-metrics.txt"
relion_image_handler --i Refine3D/job100/run_class001.mrc --fsc Refine3D/job019/run_class001.mrc \
  --angpix 1.244531 > /tmp/xfsc.txt 2>&1; echo "cross_fsc_exit	$?" >> "$D/refine-metrics.txt"

# ---- the tool's own logs and outputs, staged out ----
mkdir -p "$D/refine" "$D/maps"
for f in run.out run.err run_model.star run_data.star run_optimiser.star RELION_JOB_EXIT_SUCCESS RELION_JOB_EXIT_FAILURE; do
  [ -e "Refine3D/job100/$f" ] && cp "Refine3D/job100/$f" "$D/refine/"
done
cp PostProcess/job101/postprocess.star "$D/postprocess-ours.star" 2>/dev/null
cp PostProcess/job101/run.out "$D/postprocess-ours.out" 2>/dev/null
cp PostProcess/job102/postprocess.star "$D/postprocess-control.star" 2>/dev/null
cp PostProcess/job102/run.out "$D/postprocess-control.out" 2>/dev/null
cp /tmp/xfsc.txt "$D/xfsc.txt" 2>/dev/null
for f in run_half1_class001_unfil.mrc run_half2_class001_unfil.mrc run_class001.mrc; do
  cp "Refine3D/job100/$f" "$D/maps/" 2>/dev/null
done
sha256sum Refine3D/job100/run_half1_class001_unfil.mrc Refine3D/job100/run_half2_class001_unfil.mrc \
  Refine3D/job100/run_class001.mrc Refine3D/job100/run_data.star PostProcess/job101/postprocess.star > "$D/digests.txt" 2>&1
echo "b3_relion end $(date -u +%FT%TZ)"
