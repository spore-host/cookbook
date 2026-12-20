# B2 (#125), the host side of every GPU task: fallback (i) of the plan, promoted to the template by B1.
# spawn task run's container path loses the GPU at the host's first systemd reload (spawn#1758), so each
# task is a HOST command (no spec.container) that runs each pinned image itself under
# `docker run --privileged --gpus all`. Still `spawn task run`, still self-terminating.
#
# Sourced by the task command; defines functions only. Nothing here can fail the run: every step
# writes what it saw to $OUT/host.txt and carries on, and the in-container scripts write their own
# smoke checks on every path. Everything a task produces lands in $OUT, a directory output.
set +e
OUT=/tmp/out
mkdir -p "$OUT" && chmod 1777 "$OUT"
MM_IMG=docker.io/mambaorg/micromamba@sha256:9a2239d03b9464c761ac87c13f45b37ec0f774db7d1b152a5f9add146bee2e72
CUDA_RT_IMG=docker.io/nvidia/cuda@sha256:828c4d878adcaa4265d80c95d8ec877149b49bb2419a4cf3bb6aa889bbb7ca2e   # 12.8.1-runtime-ubuntu24.04, linux/amd64
CUDA_DEV_IMG=docker.io/nvidia/cuda@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43  # 12.8.1-devel-ubuntu24.04, linux/amd64
H_UID="$(id -u):$(id -g)"

hlog() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/host.txt"; }

host_setup() {
  local T
  {
    echo "host_start $(date -u +%FT%TZ)"
    T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 120')
    for k in ami-id instance-type placement/availability-zone instance-id; do
      echo "imds_$k $(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/$k)"
    done
    echo "ami_pin ami-08fbb02d44c187ac9 (GPU tasks)"
    echo "kernel $(uname -r)  cgroup $(stat -fc %T /sys/fs/cgroup)  host_uid $H_UID ($(id -un))"
    echo "cpu $(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)  nproc $(nproc)  mem_kib $(awk '/^MemTotal/{print $2}' /proc/meminfo)"
    command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id --format=csv
    nvidia-ctk --version 2>&1 | head -1
    docker --version 2>&1
  } >> "$OUT/host.txt" 2>&1
  command -v docker > /dev/null 2>&1 || sudo dnf install -y docker >> "$OUT/host.txt" 2>&1
  sudo systemctl enable --now docker >> "$OUT/host.txt" 2>&1
  command -v nvidia-ctk > /dev/null 2>&1 && sudo nvidia-ctk runtime configure --runtime=docker >> "$OUT/host.txt" 2>&1
  sudo systemctl restart docker >> "$OUT/host.txt" 2>&1
  for _i in $(seq 1 30); do sudo docker info > /dev/null 2>&1 && break; sleep 2; done
  sudo docker info 2>/dev/null | grep -iE 'cgroup|runtimes|default runtime' >> "$OUT/host.txt"
  # the driver, host side, before any container: nvidia-smi's banner field 'CUDA UMD Version' (driver
  # 620 renamed 'CUDA Version') is the DRIVER's CUDA ceiling, not the runtime a binary uses
  if command -v nvidia-smi > /dev/null 2>&1; then
    { echo "# host nvidia-smi, before any container"
      nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id,power.limit,clocks.max.sm --format=csv
      nvidia-smi; } > "$OUT/gpu-host.txt" 2>&1
    nvidia-smi -q > "$OUT/gpu-host-q.txt" 2>&1
  fi
  hlog "host_setup done"
}

pull() {  # image... ; records the wall of each pull
  local i t0
  for i in "$@"; do
    t0=$(date +%s)
    if sudo docker pull "$i" >> "$OUT/pull.log" 2>&1; then hlog "pull ok $(( $(date +%s) - t0 ))s $i"; else hlog "PULL FAILED $i"; fi
  done
}

# run_in NAME IMAGE GPU(1|0) USER SCRIPT [extra docker args...]
# SCRIPT is a bash -c string; the container sees the host's /tmp. Its stdout/stderr go to
# $OUT/NAME.container.log. Returns the container's exit code (recorded, never fatal).
run_in() {
  local name=$1 img=$2 gpu=$3 user=$4 script=$5 rc t0; shift 5
  local g=()
  [ "$gpu" = 1 ] && g=(--privileged --gpus all -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
  t0=$(date +%s)
  hlog "run_in $name start ($img, gpu=$gpu, user=$user)"
  sudo docker run --rm "${g[@]}" --user "$user" --shm-size=8g \
    -e OMPI_MCA_plm_rsh_agent=false -e HOME=/tmp -e TMPDIR=/tmp -e LC_ALL=C -e B2_NAME="$name" \
    -v /tmp:/tmp "$@" "$img" bash -c "$script" > "$OUT/$name.container.log" 2>&1
  rc=$?
  hlog "run_in $name end rc=$rc wall=$(( $(date +%s) - t0 ))s"
  return $rc
}

host_end() {
  { echo "host_end $(date -u +%FT%TZ)"
    echo "--- host journal: systemd reloads and nvidia events since boot (tail) ---"
    sudo journalctl -b --no-pager -o short-iso 2>/dev/null | grep -iE 'Reloading|nvidia|Xid' | tail -40
    echo "--- disk ---"; df -h / /tmp 2>/dev/null
  } >> "$OUT/host.txt" 2>&1
  sudo chown -R "$H_UID" "$OUT" 2>/dev/null
  chmod -R a+rX "$OUT" 2>/dev/null
}
