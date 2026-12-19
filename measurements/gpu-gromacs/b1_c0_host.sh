# B1 C0, fallback (i) of the #125 plan, run ONCE because the first C0 lost the GPU under the container
# path (every nvidia-smi call in the container: "Failed to initialize NVML: Unknown Error"; GROMACS:
# "GPU detection failed: no CUDA-capable device is detected"). Still `spawn task run`, still
# self-terminating, but a HOST command: it runs the same pinned image and the same pinned
# b1_c0_gpu.sh with `docker run --privileged --gpus all`, the September fix, which spawn's container
# path cannot express (no TaskSpec field for it).
#
# Alongside it, a diagnostic for the spawn issue, which can never fail the run: an UNPRIVILEGED
# container started at the same moment samples `nvidia-smi -L` once a second, so the record shows
# whether the unprivileged GPU is visible at start and when it goes, and the host journal's systemd
# reloads are kept to line up against it.
set +e
cd /tmp
IMG=docker.io/mambaorg/micromamba@sha256:9a2239d03b9464c761ac87c13f45b37ec0f774db7d1b152a5f9add146bee2e72
{
  echo "host_start $(date -u +%FT%TZ)"
  T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  echo "imds_ami_id $(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/ami-id)  (pin ami-08fbb02d44c187ac9)"
  echo "kernel $(uname -r)  cgroup $(stat -fc %T /sys/fs/cgroup)"
  echo "host_uid $(id -u):$(id -g) ($(id -un))"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id --format=csv
  nvidia-ctk --version 2>&1 | head -1
  docker --version 2>&1
} > /tmp/host.txt 2>&1
# what spawn's container path does before its docker run: configure the toolkit, restart docker
command -v docker > /dev/null 2>&1 || sudo dnf install -y docker >> /tmp/host.txt 2>&1
sudo systemctl enable --now docker >> /tmp/host.txt 2>&1
sudo nvidia-ctk runtime configure --runtime=docker >> /tmp/host.txt 2>&1
sudo systemctl restart docker >> /tmp/host.txt 2>&1
for _i in $(seq 1 30); do sudo docker info > /dev/null 2>&1 && break; sleep 2; done
sudo docker info 2>/dev/null | grep -iE 'cgroup|runtimes|default runtime' >> /tmp/host.txt
sudo docker pull "$IMG" > /tmp/pull.log 2>&1 || { echo "status: FAIL reason: image pull (see pull.log)" > /tmp/smoke-check.txt; exit 1; }

# the diagnostic: two UNPRIVILEGED containers sampling the GPU once a second for up to 15 min, one
# with spawn's own flags (--user the instance uid, --gpus all) and one as root (--user 0:0: the image's
# default user is mambauser, not root), so a lost
# GPU can be told apart from a device-permission problem
PROBE='echo "$(date -u +%T) uid $(id -u)"; for i in $(seq 1 900); do echo "$(date -u +%T) $(nvidia-smi -L 2>&1 | head -1)"; sleep 1; done'
sudo docker run -d --name gpuprobe --gpus all --user "$(id -u):$(id -g)" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$IMG" bash -c "$PROBE" > /tmp/probe-id.txt 2>&1
sudo docker run -d --name gpuprobe-root --user 0:0 --gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$IMG" bash -c "$PROBE" >> /tmp/probe-id.txt 2>&1

# the run: the same image, env twin and script as the first C0; only --privileged differs
sudo docker run --rm --privileged --gpus all --user "$(id -u):$(id -g)" --shm-size=2g \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e OMPI_MCA_plm_rsh_agent=false \
  -v /tmp:/tmp "$IMG" \
  bash -c '. /tmp/xenv-install.sh; . /tmp/b1_c0_gpu.sh'
RC=$?

sudo docker logs gpuprobe > /tmp/probe-unprivileged.txt 2>&1
sudo docker logs gpuprobe-root > /tmp/probe-unprivileged-root.txt 2>&1
sudo docker rm -f gpuprobe gpuprobe-root > /dev/null 2>&1
{ echo "host_end $(date -u +%FT%TZ)  privileged_rc $RC"
  for f in probe-unprivileged probe-unprivileged-root; do
    echo "--- $f: the first sample, every change, and the last ---"
    awk '{s=$0; sub(/^[^ ]+ /,"",s); if (s != prev) print; prev=s} END{print "last: " $0}' /tmp/$f.txt
  done
  echo "--- host journal: systemd reloads and docker/nvidia events since boot ---"
  sudo journalctl -b --no-pager -o short-iso 2>/dev/null | grep -iE 'reload|daemon-reload|nvidia|docker.service|Started docker' | tail -60
} >> /tmp/host.txt 2>&1
exit $RC
