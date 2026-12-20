# B3 (#125), host side of every RELION task. Sourced after b2_host.sh (gpu-gromacs, the B2 template:
# a host command, so the image runs under docker run --privileged --gpus all; spawn#1758). Defines
# functions only; nothing here can fail the run.
RELION_IMG=nvcr.io/hpc/relion@sha256:cfdff40e27784912dd7c758be53e4f7e58e80fe318cf363a1b4faefde1a4df4c   # 5.0.0, the linux/amd64 entry

# On a box with no GPU: does the image's own entrypoint (nventry -build=gpu_native) hand over a binary?
# Returns 0 only if it ran our command and relion_refine_mpi was on its PATH.
b3_probe_nventry() {
  local rc
  sudo timeout 180 docker run --rm --name b3probe --user 0:0 -v /tmp:/tmp "$RELION_IMG" \
    bash -c 'echo "PATH=$PATH"; echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"; command -v relion_refine_mpi || echo "relion_refine_mpi: not on PATH"' \
    > "$OUT/probe-nventry.log" 2>&1
  rc=$?
  sudo docker rm -f b3probe > /dev/null 2>&1
  hlog "nventry probe (no GPU) rc=$rc: $(tr '\n' '|' < "$OUT/probe-nventry.log" | cut -c1-400)"
  [ "$rc" = 0 ] && grep -q '^/.*/relion_refine_mpi$' "$OUT/probe-nventry.log"
}

# b3_leg TAG MODE(gpu|cpu) RANKS THREADS GPU_STRING WANT_DEVS TIMEOUT_S
b3_leg() {
  local tag=$1 mode=$2 np=$3 nt=$4 gpus=$5 want=$6 tmo=$7 g=0 extra=() D=$OUT/$1 crc
  if [ "$mode" = gpu ]; then
    g=1
  else
    extra=(--privileged)   # the GPU legs' container privileges, without --gpus
    if b3_probe_nventry; then
      hlog "nventry handed over a binary without a GPU: the CPU leg runs through it"
    else
      extra+=(--entrypoint /usr/bin/env -e R_BUILD=/usr/local/relion/sm86)
      hlog "nventry refused or gave no binary without a GPU: the CPU leg bypasses it for /usr/local/relion/sm86"
    fi
  fi
  run_in "relion-$tag" "$RELION_IMG" "$g" 0:0 '. /tmp/b3_relion.sh' "${extra[@]}" \
    -e R_TAG="$tag" -e R_MODE="$mode" -e R_NP="$np" -e R_NT="$nt" -e R_GPU="$gpus" -e R_WANT_DEVS="$want" -e R_TIMEOUT="$tmo"
  hlog "relion-$tag container rc=$?"
  # the container ran as root, so it created $D and /tmp/proj as root: hand both to the host user before
  # the host writes into them (the first canary lost its check.txt and smoke-check.txt to EACCES here)
  sudo chown -R "$H_UID" "$OUT" /tmp/proj 2>> "$OUT/host.txt"
  mkdir -p "$D"
  # relion-real's own assertions, unchanged (check.py pinned by the spec), run by the host's python3
  ( cd /tmp/proj && python3 -u /tmp/check.py "$np" "$nt" ) > "$D/check.txt" 2>&1
  crc=$?
  python3 -u /tmp/b3_report.py "$D" "$tag" "$want" > "$D/report.txt" 2>&1
  local fails
  fails=$(awk '$2=="FAIL"{print $1}' "$D/checks.txt" 2>/dev/null | tr '\n' ' ')
  [ -s "$D/checks.txt" ] || fails="$fails container-never-ran"
  [ "$crc" = 0 ] || fails="$fails check.py($(grep -m1 '^CHECK' "$D/check.txt" | cut -c1-200))"
  if [ -z "${fails// /}" ]; then echo "status: OK" > "$D/smoke-check.txt"
  else echo "status: FAIL reason: $fails" > "$D/smoke-check.txt"; fi
  { cat "$D/smoke-check.txt"; cat "$D/checks.txt"; cat "$D/check.txt"; } >> "$OUT/host.txt" 2>&1
}
