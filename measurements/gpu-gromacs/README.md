# GROMACS on GPUs: A10G, L4, L40S, the offload stages, MPS packing, and the CPU leg

> **On one 21,087-atom SPC water box at 25,000 steps, L4 ran 392.759 ns/day, L40S 489.703 and A10G
> 287.294. The best CPU box, `c8a` at 8 threads, ran 160.513.** None of the GPUs is saturated by
> one job: the mean utilisation is 24–35%. Packing four jobs onto one L4 with MPS takes the
> aggregate from 430.1 to 758.2 ns/day, and it is flat after two.

The data behind [Do you need a GPU, and which one](../../patterns/gpu-tradeoff.md). 2026-09-15 to
-21. The GPU rows use NGC `nvcr.io/hpc/gromacs@sha256:d1ed1e13321d…` (GROMACS 2023.2, `avx2_256`),
run through `spawn launch` on the Deep Learning Base OSS Nvidia Driver AMI. At the time `spawn task run`
could not provision a GPU AMI (spawn#601; fixed in spawn 0.111.0, 2026-09-17). Every GPU `docker run` is `--privileged --gpus all`, the fix for
the systemd/cgroup-v2 device reset. The system comes from `gmx solvate -cs spc216 -box 6 6 6` (7,029
SOL, as `run1-a10g/smoke-check.txt` prints), with PME, 1.0 nm cut-offs, 2 fs, h-bond constraints and
V-rescale at 300 K.

## One job per card — `results/tradeoff/g6`, `g6e`, `run2-a10g-offload`

| card | instance | ns/day | GPU util mean / max | plateau ¹ | peak mem | $/hr ² | $/ns |
|---|---|---|---|---|---|---|---|
| **L4** | `g6.2xlarge` ³ | **392.759** | 35.1 / 86% | 51% | 222 MB | 0.978 | **0.0598** |
| L40S | `g6e.2xlarge` ³ | 489.703 | 29.8 / 61% | 41% | 463 MB | 2.242 | 0.1099 |
| A10G | `g5.2xlarge` | 287.294 | 24.4 / 74% | 47.5% | 287 MB | 1.212 | 0.1012 |

¹ Median over the active window, from the first to the last sample at or above half the series'
90th-percentile sample ([the record's rule](../../practices/measurement-record.md), derived from the
committed `gpu_util*.csv`). These runs last 9–15 s, so the series has 11–19 samples and swings 0–86% within the
active window. No row here has a steady plateau. ² The rates the
[pattern page](../../patterns/gpu-tradeoff.md) used. The artifacts carry no price. ³ Size from the pattern page. The `host.log` names the card,
not the instance, and these two runs' configs are not in the bucket. The A10G size is printed by RUN 2.

The flags are `-nb gpu -pme gpu -update gpu -ntmpi 1 -ntomp 8`. GROMACS refuses explicit GPU
tasks it cannot run, so a completed run is evidence the offload happened. Only the A10G runs also
capture `md.log`'s own assignment lines (`1 GPU selected`, `PP:0,PME:0`, `PME tasks will do all
aspects on the GPU`).

**The A10G "~60%" is a different run.** `run1-a10g/` (2026-09-15, `-nb gpu` alone, 50,000 steps)
ran 465.827 ns/day with a visible plateau of 55–68% over its last ten samples (median 59). The
287.294 row is RUN 2's full-offload config at 25,000 steps. The two are not comparable in
absolute terms, because PME tuning amortises over the longer run and the A10Gs were different
physical cards.

## Which stage the GPU is for — `results/run2-a10g-offload/`

One A10G, one box, four configs, 25,000 steps each:

| config | flags | ns/day | util mean / max |
|---|---|---|---|
| all on GPU | `-nb gpu -pme gpu -update gpu` | **287.294** | 24.4 / 74% |
| PME on CPU | `-nb gpu -pme cpu -update gpu` | 111.991 | 11.5 / 53% |
| update on CPU | `-nb gpu -pme gpu -update cpu` | 245.067 | 26.9 / 45% |
| all on CPU | `-nb cpu` | 44.371 | 0.3 / 29% |

Full offload is 6.47× the CPU-only run on the same 8 vCPU. Moving PME alone to the CPU costs
2.57×. Moving the update costs 1.17×. GROMACS 2023 under `-nb gpu` alone already offloads PME and
the update (RUN 1's `md.log`), so a stage's contribution is measured by forcing it off.

## Packing one L4 with MPS — `results/mps-l4/`

| N jobs | ntomp each | per-system ns/day | aggregate ns/day | util mean | plateau ¹ | peak mem | $/ns ² |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 430.1 | 430.1 | 27% | 45% | 250 MB | 0.0546 |
| **2** | 4 | 372.5 | **744.9** | 82% | 94% | 463 MB | **0.0315** |
| 3 | 2 | 252.5 | 757.4 | 91% | 99.5% | 676 MB | 0.0310 |
| 4 | 2 | 189.6 | 758.2 | 94% | 100% | 888 MB | 0.0310 |

`MPS=on` (`nvidia-cuda-mps-control -d`, inside the privileged container). Per-system throughput
falls 2.27× from N = 1 to 4, while the aggregate rises 1.76×. The aggregate gains 73.2% from 1 to
2 jobs, then 1.7% and 0.1%. *Util mean* is the series mean; the plateau is the same rule as above.

## The CPU leg — `results/tradeoff/cpu-*`

Same `.mdp` and solvate, `-nb cpu -ntomp 8`, conda-forge GROMACS 2026.3, 25,000 steps:

| box | arch | ns/day | | box | arch | ns/day |
|---|---|---|---|---|---|---|
| `c8a` | x86_64 | **160.513** | | `c6a` | x86_64 | 63.130 |
| `c7a` | x86_64 | 110.572 | | `c8i` | x86_64 | 63.106 |
| `c9g` | aarch64 | 67.047 | | `c6i` | x86_64 | 56.092 |
| `c7i` | x86_64 | 66.412 | | `c8g` | aarch64 | 50.711 |
| `c5` | x86_64 | 44.997 | | `c7g` | aarch64 | 43.992 |

**Weaker than the GPU rows, and read it that way:** the instance *size* is not recorded (8 OpenMP
threads; the cfgs for these runs are not in the bucket). Every completed row but `cpu-c8g3` ran
`condaforge/miniforge3:latest` (the x86 rows and Graviton3/5, `cpu-c7g` and `cpu-c9g`, per each
`host.log`) and installed GROMACS at run time, a tag and a solve rather than a pin. Only `cpu-c8g3` ran a pinned
image (`quay.io/aarchsci/md@sha256:1ee941664add…`). `cpu-c8g` and `cpu-c8g2` failed `no-gmx-on-path`
and are kept as failures. `cpu_canary.sh` in the bucket was re-uploaded on 2026-09-16 08:26, after
the `c7a`, `c7i` and `c8g3` runs on 09-15, so it is the later revision. The GPU and CPU legs
are different builds (NGC 2023.2 vs conda-forge 2026.3). The NGC image never completed a CPU-only
run, so any GPU-vs-CPU multiple carries the build difference too.

## Not captured, and a failure

- **Blackwell: placed, then failed.** `tradeoff/g7` (2026-09-21, `g7.2xlarge`, NVIDIA RTX PRO 4500
  Blackwell Server Edition) pulled the image and allocated 263–269 MB, but every utilisation sample
  is 0 and the result is `status: FAIL reason: mdrun`. `mdrun.log` was not uploaded, so the cause
  is not known. This was a capacity watch that fired, not a missing card.
- **Acquisition.** The H100 (`p5.4xlarge`) and `g7e` watches are in `cfg/` (`p5_*`, `hunt_g7e_*`,
  `g7e_*`). They prove the attempts were armed, not their outcome. No result prefix exists for p5
  or g7e, and the no-capacity outcome, along with the CPU and L40S placement times, lives in
  `lagotto history`, not in S3.
- **Driver and CUDA versions.** Not in any `host.log`.

Scripts: `gpu_canary.sh` (RUN 1), `gpu_canary2.sh` (RUN 2), `gpu_measure.sh` (g6, g6e and g7),
`gpu_mps.sh` (MPS) and `cpu_canary.sh`, plus the launch configs in `cfg/`. Artifacts copied verbatim
from `s3://cookbook-942542972736-us-west-2/{runs,inputs}/gpu/`.

## December 2026, B1 canary (#125): conda-forge's CUDA build under `spawn task run`

**The gate before B2 did not pass.** On the container path the GPU was never usable, and the
fallback could not be placed: `g6.2xlarge` was refused for capacity three times. C1 did pass: the
CUDA build runs CPU-only, so B2's GROMACS CPU legs can be the same binary. 2026-12-19 (UTC), spawn
0.178.0, us-west-2, on-demand, $0.1445 spent of B1's $1.70.

**What ran.** GROMACS 2026.3 `mpi_openmpi_cuda_h56f47eb_0` from
[`md-f7ed8789d24e-cuda129-gromacs`](../../envs-x86_64/md-f7ed8789d24e-cuda129-gromacs.linux-64.lock):
280 packages, written by `scripts/lock_env_x86.py gromacs --cuda 12.9 --build
gromacs=mpi_openmpi_cuda* --drop ambertools --drop lammps`. Its header lists every build that
differs from the CPU twin. 123 of the 280 packages are identical to it. The build is CUDA 12.9
(`CUDA runtime: 12.90`), and `CUDA targets` include `89-real`, a native cubin for the L4, and
`120`. The lock was installed offline into micromamba `sha256:9a2239d0…`, the `linux/amd64`
manifest. Its `2.9.0-debian13` tag now points at `843c3635…`, but the digest still resolves. The
DLAMI is pinned in `placement.ami` as `ami-08fbb02d44c187ac9` (Deep Learning Base OSS Nvidia Driver
GPU AMI (Amazon Linux 2023) 20261215), and C0's instance booted that ImageId. The system is
September's box, built once by C0 with this build: `.mdp` verbatim, 21,087 atoms, 200,000 steps.
The tpr is pinned in [`tpr.sha256`](results/b1-c0-container/tpr.sha256) and staged at
`inputs/gpu-gromacs/spc21087.tpr`.

**Why two of the env's packages are dropped.** The CUDA gromacs depends on the whole `cuda-toolkit
>=12.9,<13`. That pulls in `nsight-compute` 2025.2, which pins `krb5 <1.22`, while `libcurl >=8.21`
needs `krb5 >=1.22.2`. ambertools 26.0 needs that libcurl through `libnetcdf 4.10.1`, and lammps
`cuda129` needs it directly. So neither co-solves with the CUDA gromacs. The solver's own message
blames something else: `nothing provides __glibc >=2.38 needed by lammps-…_mpi_openmpi_7`. LAMMPS
`cuda129` does solve without the CUDA gromacs (249 packages), so B4 needs its own lock. A gromacs
package that depended on the CUDA runtime libraries instead of the toolkit would remove the
conflict.

**Staging.** 2.61 GB in total. 123 packages were copied server-side from the CPU twin's identical
objects. The other 157 (2,406 MB) were streamed from conda-forge through a sha256 check into S3,
with no local copy. The lock went up last.

| task | spec | instance | outcome | EC2 window | $ |
|---|---|---|---|---|---|
| C0 | [`b1-c0.task.json`](b1-c0.task.json): container, `--gpus all` | `g6.2xlarge`, us-west-2c | **failed**: the GPU was never usable | 242 s | 0.0657 |
| C0, fallback (i) | [`b1-c0-privileged.task.json`](b1-c0-privileged.task.json): host command, `docker run --privileged` | `g6.2xlarge` | **no capacity**, 3 attempts at 00:56:08, 00:57:14 (us-west-2c) and 01:04:16 | — | 0 |
| C1 | [`b1-c1.task.json`](b1-c1.task.json): container, no GPU | `c8a.4xlarge`, us-west-2a | **pass** | 329 s | 0.0788 |
| C2 | [gpu-openmm](../gpu-openmm/README.md) | `g6.2xlarge` | **no capacity** | — | 0 |

The windows are in [`billed-windows.txt`](results/billed-windows.txt). The refusals are verbatim in
[`spawn-errors.txt`](results/b1-c0-privileged-no-capacity/spawn-errors.txt). The second refusal
said capacity was available "by not specifying an Availability Zone", which the first had just
done. Each attempt is three `RunInstances` calls within 3–6 s, according to CloudTrail. That is
the SDK retrying the 500, not a search across zones.

### The B1 gate

| part | result | evidence |
|---|---|---|
| the GPU persists past 60 s | **FAIL** | container path: `Failed to initialize NVML: Unknown Error` at the first call and at the last, 43 s apart, with 0 samples. Fallback: not placed |
| md.log quotes the offload lines | **FAIL** | mdrun refused: `GPU detection failed: no CUDA-capable device is detected` |
| the driver is captured | **FAIL** | nvidia-smi could not initialise. GROMACS read `CUDA driver: 13.50`, which is the driver's CUDA API level, not its version. The AMI's release notes give 620.70.10, which is inferred, not captured |
| the bucket check passes | pass | C0: all 29 run objects and both tprs. Two are empty by design (the MPS logs). C1: 14 of 14 |

### C0: the container path never saw the GPU — `results/b1-c0-container/`

The container started at 00:50:43. The offline install took 60 s. The script's first GPU call,
about 65 s after the start, already failed:

```
Failed to initialize NVML: Unknown Error                       (nvidia-smi -L, start and end)
Running on 1 node with total 4 cores, 8 processing units (GPU detection failed: no CUDA-capable device is detected)
Inconsistency in user input:
Update task can not run on the GPU, because the following condition(s) were
not satisfied:
  Compatible GPUs must have been found.
```

**The last message blames the user's `-update gpu`. The flag is not the cause.** In September the
GPU was visible at container start and lost about 2 s in. This run cannot say whether the GPU was
ever visible, because the first call came after the install. Its cause is therefore not
established. `libcuda` was mounted: GROMACS read the driver's version through it. The spawn
wrapper runs `docker run --rm --user … --gpus all` and has no TaskSpec field for `--privileged`
or CDI (`pkg/taskproto/wrapper.go:590-593`, `:668`). `nvidia-cuda-mps-control -d` returned 0, but
no server ever started: `Cannot find MPS control daemon process`. The fallback task runs two
unprivileged probes beside the privileged run: one as the instance uid, as spawn runs it, and one
as root. They show whether the loss happens at start, partway through, or only for a non-root uid.
They have not run.

The in-task `driver_captured` check **passed falsely**. nvidia-smi prints its NVML error on stdout,
and a non-empty string satisfied the check. `b1_c0_gpu.sh` now requires a version number. C0 ran
the previous revision (`8bee2d60…`, commit 40a5344e); the specs pin the current one (`21007c6d…`).

### C1: yes, the same binary runs CPU-only — `results/b1-c1/`

| check | assertion | observed |
|---|---|---|
| same build as C0 | conda-meta holds `gromacs-2026.3-mpi_openmpi_cuda_h56f47eb_0` | `gromacs-2026.3-mpi_openmpi_cuda_h56f47eb_0.json`; `cuda-cudart-12.9.37`, `libcufft-11.4.0.6`, `openmpi-5.0.11-hee33aa4_1` |
| no GPU on the box | no `/dev/nvidia*` | `ls: cannot access '/dev/nvidia*'` |
| completes CPU-only | rc 0; 200,001 steps; no `GPU selected` line | rc 0, 200001 steps; `GPU detection failed: No valid CUDA driver found`, `CUDA driver: 0.0` |
| atoms conserved | `cpu.gro` 21,087 | 21087 |
| temperature | 280–330 K (a path band) | 300.019 K |
| step-0 control | fourier-spacing 0.12 → 0.16 moves Epot by more than 1e-5 | 7.869e-05 |

C1 ran 1 rank × 16 OpenMP threads (`-nb cpu -pme cpu -update cpu -resethway`) at **221.428
ns/day**. mdrun took 158.2 s, on 15.82 average cores. The CUDA package ships only `SSE2`,
`AVX_256` and `AVX2_256` binaries, and so does the CPU twin's
([`b0-gromacs-simd-dirs.txt`](results/b0-gromacs-simd-dirs.txt)). So on c8a, md.log reports
`Likely fastest SIMD instructions supported by all nodes: AVX_512` while it ran AVX2_256 on both
builds. A CPU number here describes this build, not GROMACS's best on Zen 5. Step-0 potential
energy on the CPU is -178904.578125 kJ/mol at fourier-spacing 0.12 and -178918.656250 at 0.16. The
GPU half of the plan's < 1e-5 fixed point has not been measured. The control shows that the bound
would detect a PME-grid change.

**Measured for re-costing B2.** Fixed overhead on `g6.2xlarge` was about 199 s. Boot took 50 s,
staging 2.6 GB took 7 s, toolkit configure plus docker restart 9 s, the pull 3 s, the install 60 s,
stage-out 5 s, and wrapper end to termination 65 s. On `c8a.4xlarge` it was about 162 s. That box
spent 15 s booting, 32 s on the dnf install of docker, and 50 s on the env install. The #125 plan
costed 6 and 4 minutes. The GPU rates for this build are unmeasured.

Scripts: [`b1_c0_gpu.sh`](b1_c0_gpu.sh) (C0, either path), [`b1_c0_host.sh`](b1_c0_host.sh)
(fallback (i), with the unprivileged probes) and [`b1_c1_cpu.sh`](b1_c1_cpu.sh). The artifacts were
copied verbatim from `s3://cookbook-942542972736-us-west-2/runs-x86_64/gpu-gromacs/b1-*`. Already
filed: spawn#1756. It reproduces for a pinned `g6.2xlarge` with no `resources.gpus`: the dry-run
prints `[container (docker run)]` while the launch adds `--gpus all` (`build.go:214` versus
`plan.go:135`). Not filed yet: the container path has no GPU-privilege or CDI option, and
`--dry-run` never prints `placement.availability_zone`, although `build.go:55` honours it.
