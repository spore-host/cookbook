# OpenMM on GPUs: the comp-chem x86 twin's CUDA platform — not yet run

> **The B1 canary (#125) could not be placed, twice.** `g6.2xlarge` was refused for capacity at
> 2026-12-19 01:05:39 UTC, and `g6.4xlarge` at 19:11:53. So OpenMM has no GPU row yet. What is
> established costs $0: the lock the recipe already verified CPU-only on `c8i`/`c8a` ships
> OpenMM's CUDA platform.

This directory is the GPU leg of [openmm-mdanalysis](../../recipes/openmm-mdanalysis/README.md),
under the #125 plan. Its CPU rows are in
[openmm-mdanalysis-real](../openmm-mdanalysis-real/README.md). It is also the plan's cleanest
same-binary pair: the GPU and CPU legs install the same `@EXPLICIT` lock,
[`comp-chem-1243f25ebfec`](../../envs-x86_64/comp-chem-1243f25ebfec.linux-64.lock). No new pins
were needed.

## What the lock carries — `results/b0-openmm-cuda-plugin.txt`

`openmm-8.6.1-py313h85d92b1_0` depends on `cuda-version >=13.0,<14`, `cuda-nvrtc` and `libcufft`.
The lock resolves these to 13.4, 13.4.92 and 12.4.0.43. The package's own file list, read from the
staged copy in the bucket, includes `lib/plugins/libOpenMMCUDA.so` (3,266,024 bytes), beside the
CPU, OpenCL and HIP plugins. A dependency list only says what a build needs; the file list shows
the plugin is there. Whether the plugin loads and agrees with the other platforms is what C2 was
for.

## C2 — `b1-c2-privileged.task.json`, not placed

| | |
|---|---|
| spec | [`b1-c2-privileged.task.json`](b1-c2-privileged.task.json): `spawn task run`, host command, `g6.2xlarge` (L4), `placement.ami` `ami-08fbb02d44c187ac9`, `resources.gpus: 1`, cost limit $0.50, TTL 40m |
| why a host command | [gpu-gromacs](../gpu-gromacs/README.md) C0 showed that the container path never got a usable GPU, and its fallback showed that `--privileged` keeps it. [`b1_c2_host.sh`](b1_c2_host.sh) therefore runs the image under `docker run --privileged --gpus all`, the #125 plan's fallback (i). It also starts the same two unprivileged probes, one as uid 1000 and one as root (`--user 0:0`, repinned to `668ca624…` before the retry) |
| script | [`b1_c2_gpu.sh`](b1_c2_gpu.sh): host-side driver capture (`nvidia-smi`); `python -m openmm.testInstallation`; the recipe's 20 ps argon NVE on `CUDA` at `Precision=mixed`, then `single`; a ≥ 60 s throughput window under a 1 Hz util/HBM sampler; MDAnalysis read-back |
| outcome | `InsufficientInstanceCapacity: Insufficient capacity.` twice ([`spawn-errors.txt`](results/b1-c2-no-capacity/spawn-errors.txt)). The first, at 01:05:39, was the fourth `g6.2xlarge` refusal in 10 minutes. The retry, at 19:11:53, asked for `g6.4xlarge`, the size gpu-gromacs C0's fallback had placed on six minutes earlier, with `resources.instance_type` the only change. Neither was retried |

The assertions are registered here, so they stand before any run. C2 must show:

- `testInstallation` reports `CUDA - Successfully computed forces` and `All differences are within
  tolerance`. That is the tool's own cross-platform check at its own bound (median 1e-4).
- The context runs on `CUDA`.
- The NVE drift is below 1e-5 relative over 20 ps (20,000 steps) at `mixed`. That is the CPU recipe's bound,
  unchanged. `single` is reported, not asserted.
- MDAnalysis reads back 1,728 atoms, 100 frames, OpenMM's box and the 3.820 Å lattice spacing.
- The driver (`nvidia-smi`, a version number) and the CUDA pieces are recorded with separate
  labels. Those pieces are `nvrtcVersion` from the env's `libnvrtc` and `cuDriverGetVersion` from
  the host's `libcuda`.
