# GROMACS on GPUs: A10G, L4, L40S, the offload stages, MPS packing, and the CPU leg

> **On one 21,087-atom SPC water box at 25,000 steps, L4 ran 392.759 ns/day, L40S 489.703 and A10G
> 287.294. The best CPU box, `c8a` at 8 threads, ran 160.513.** None of the GPUs is saturated by
> one job: the mean utilisation is 24–35%. Packing four jobs onto one L4 with MPS takes the
> aggregate from 430.1 to 758.2 ns/day, and it is flat after two.
>
> **December (B2, #125), conda-forge GROMACS 2026.3 CUDA on pinned bytes: an L4 runs the same box at
> 771.426 ns/day at a 90% plateau ($0.0304/ns) and an RTX PRO 4500 at 1578.424 ($0.0383/ns); the GPU
> step-0 potential is still 1.258e-5 from the CPU's, against a 1e-5 bound, a property of the build's
> float32 short-range kernels against its CPU path.**
>
> **Cross-region watches (2026-12-22) landed the last two cards in us-east-2.** The RTX PRO 6000 runs the box at
> 2159.242 ns/day alone, but packing four MPS jobs makes it the cheapest nanosecond measured for that box ($0.0204).
> The quarter-L4 (`g6f`) runs at a quarter of the L4's speed for half its price. DCGM cannot profile that vGPU,
> so tach falls back to device-only metrics there.
>
> **B5 (2026-12-24), benchRIB at 2.1M atoms: the L4 is still the cheapest nanosecond ($2.65), and a 64-vCPU CPU box
> runs faster than it (10.228 against 8.852 ns/day).** The RTX PRO 6000 is the fastest card (24.256), the H100
> the dearest per ns. The update runs on the host for this topology, so the big cards read `starved`. September's
> benchRIB never ran because the staged "tpr" was the mpinat zip.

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

**On the retry, the privileged fallback met the gate, with one failed check.** On the container
path the GPU was never usable. The fallback, a host-command task that runs `docker run
--privileged` itself, was refused for `g6.2xlarge` capacity a fourth time. It then placed on
`g6.4xlarge`, the same L4 with 16 vCPU instead of 8, and ran the CUDA build on the card at
**925.497 ns/day**. Its two unprivileged probes saw the GPU at container start and lost it 13–14 s
later, one second after a host systemd reload. One scripted check failed: its window was sized
too short. C1 passed: the CUDA build runs CPU-only, so B2's GROMACS CPU legs can be the same
binary. C2 was refused again. 2026-12-19 (UTC), spawn 0.178.0, us-west-2, on-demand, $0.2540
spent of B1's $1.70.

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
| C0, fallback (i) | [`b1-c0-privileged.task.json`](b1-c0-privileged.task.json): host command, `docker run --privileged` | `g6.2xlarge` | **no capacity**, 4 attempts at 00:56:08, 00:57:14 (us-west-2c), 01:04:16 and 19:03:46 | — | 0 |
| C0, fallback (i) | the same spec with `resources.instance_type` `g6.4xlarge` | `g6.4xlarge`, us-west-2a | **completed**; one check failed (window too short) | 298 s | 0.1095 |
| C1 | [`b1-c1.task.json`](b1-c1.task.json): container, no GPU | `c8a.4xlarge`, us-west-2a | **pass** | 329 s | 0.0788 |
| C2 | [gpu-openmm](../gpu-openmm/README.md) | `g6.2xlarge`, then `g6.4xlarge` | **no capacity** at 01:05:39 and 19:11:53 | — | 0 |

The windows are in [`billed-windows.txt`](results/billed-windows.txt). The refusals are verbatim in
[`spawn-errors.txt`](results/b1-c0-privileged-no-capacity/spawn-errors.txt). The second refusal
said capacity was available "by not specifying an Availability Zone", which the first had just
done. Each attempt is three `RunInstances` calls within 3–6 s, according to CloudTrail. That is
the SDK retrying the 500, not a search across zones.

**The retry, 18 hours later.** It made two changes before launching:

- The cost cap went from $0.20 to $0.40. The GPU rate was unmeasured, so a slow card could have
  been killed at 12 minutes of `g6.2xlarge`.
- The "root" probe was not root. The image's default user is `mambauser`, so the probe now
  passes `--user 0:0`, and both probes print their uid first. `b1_c0_host.sh` is repinned to
  `e4a8ad82…`.

`g6.2xlarge` was refused once more. `g6.4xlarge` was then tried once, as approved for the canary
only. Its host has twice the vCPU and memory, but the card and the script's thread counts are the
same, so the L4 rates below are for an L4 driven by 8 threads.

### The B1 gate

| part | container path | fallback (i), `g6.4xlarge` | evidence |
|---|---|---|---|
| the GPU persists past 60 s | **FAIL** | **pass** | Container path: `Failed to initialize NVML: Unknown Error` at the first call and at the last, 43 s apart, with 0 samples. Fallback: the MPS window holds 82 samples with 0 NVML errors over 81.2 s of mdrun, and GPU 0 is listed at start and 154 s after the first call. The scripted check on the solo window **failed**, for its length (below) |
| md.log quotes the offload lines | **FAIL** | **pass** | Container path: `GPU detection failed: no CUDA-capable device is detected`. Fallback: `1 GPU selected for this run.`, `PP:0,PME:0`, `PME tasks will do all aspects on the GPU`, `PP task will update and constrain coordinates on the GPU` |
| the driver is captured | **FAIL** | **pass** | Container path: nvidia-smi could not initialise; 620.70.10 was inferred from the AMI's release notes. Fallback: nvidia-smi reports 620.70.10. The CUDA runtime, 12.9, and the driver's CUDA ceiling, 13.5, are recorded separately |
| the bucket check passes | pass | **pass** | C0: all 29 run objects and both tprs, two empty by design (the MPS logs). Fallback: 35 of 35, one empty by design (`mps-start.txt`: `nvidia-cuda-mps-control -d` prints nothing when it starts). C1: 14 of 14 |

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
no server ever started: `Cannot find MPS control daemon process`. The fallback's unprivileged
probes, below, show when the loss happens.

The in-task `driver_captured` check **passed falsely**. nvidia-smi prints its NVML error on stdout,
and a non-empty string satisfied the check. `b1_c0_gpu.sh` now requires a version number. C0 ran
the previous revision (`8bee2d60…`, commit 40a5344e); the specs pin the current one (`21007c6d…`).

### C0, fallback (i): `--privileged` keeps the GPU; without it the GPU goes at a systemd reload — `results/b1-c0-privileged/`

The host script configured the toolkit, restarted docker and pulled the image. It then started
three containers within 2 s of each other, all with `--gpus all`:

- a probe with spawn's own flags (`--user 1000:1000`);
- a probe as root (`--user 0:0`);
- the run: the same image, lock and `b1_c0_gpu.sh` as the first C0, plus `--privileged`.

[`host.txt`](results/b1-c0-privileged/host.txt) holds both probe summaries and the host journal.

| UTC | event |
|---|---|
| 19:05:39 | uid 1000 probe starts: `GPU 0: NVIDIA L4 (UUID: GPU-0217b711-…)` |
| 19:05:40 | root probe starts: `GPU 0: NVIDIA L4`. The privileged container starts |
| 19:05:52 | host journal: `systemd[1]: Reloading.` |
| 19:05:53 | **both probes:** `Failed to initialize NVML: Unknown Error`, for every sample from here to the end (160 and 159 samples) |
| 19:05:55–58 | four more `Reloading.` lines |
| 19:05:58 | the privileged container's first GPU call (after an 18 s install): GPU 0 listed, driver read |
| 19:06:27–19:08:31 | the privileged container samples the GPU at 1 Hz through both mdrun windows: 125 samples, 0 NVML errors |

**So the GPU is visible when an unprivileged container starts, and is gone after the host's next
systemd reload, as root as well as uid 1000.** Root losing it too rules out device-node
permissions. The privileged container lived through the same reloads and kept the card. That
matches September's loss about 2 s in, which `--privileged` also fixed. Which process issued the reloads is not in the
journal lines the script kept. The first C0's call at +65 s came after the point where these
probes had already lost the GPU.

| check | assertion | observed |
|---|---|---|
| GPU at start and end | `nvidia-smi -L` lists GPU 0; the end is > 60 s after the first call | listed both times, 154 s apart |
| driver | nvidia-smi reports a version number | 620.70.10 |
| CUDA build | `gmx -version`: `GPU support: CUDA` | CUDA; `CUDA runtime: 12.90` |
| tpr built | `box.gro` 21,087 atoms | 21087 |
| step-0 control on the GPU | fourier-spacing 0.12 → 0.16 moves Epot by more than 1e-5 | 7.860e-05 |
| one job completes | rc 0; 200,001 steps; 1 MPI process; `solo.gro` 21,087 atoms | rc 0, 200001, 1, 21087 |
| temperature | 280–330 K (a path band) | 300.015 K |
| offload | md.log: `GPU selected`, PME and the update `on the GPU` | the four lines quoted in the gate |
| **GPU sampled through the one-job run** | ≥ 60 samples, 0 NVML errors, ≥ 60 s of mdrun | **FAIL**: 43 samples, 0 errors, 42.9 s |
| MPS, N = 2, completes | 200,001 steps each | 200001 / 200001 |

**The failed check is a sizing miss, not a device loss, and it is reported as a failure.**
`NSTEPS = 200000` was sized from September's 393 ns/day (NGC 2023.2). This build ran 925.497, so
mdrun finished in 42.9 s. The gate's bound is the record's: ≥ 60 samples, 0 NVML errors, ≥ 60 s of
mdrun, and GPU 0 listed at start and end. The same task's MPS window meets it, with 82 samples, 0
errors and 81.2 s. B2 sizes its windows from this rate.

**Rates, for re-costing B2.**

- **One job**, 1 rank × 8 OpenMP threads: **925.497 ns/day**. The plateau is 91% (mean 78.8%), and
  HBM peaks at 218 MiB of 23,034. mdrun used 7.13 average cores.
- **Two jobs under MPS**, 4 threads each: 445.701 + 451.370 = **897.071 ns/day** aggregate. The
  plateau is 96%, and HBM peaks at 457 MiB.

MPS was running: the control log shows server 1170 with both mdrun clients attached. In the
privileged container it started, and on the container path it did not. A second job **lost 3%**
of throughput where September's NGC 2023.2 gained 73% (51% plateau). One job already holds the L4
at 91%. The card ran at its 72 W power limit in both windows: median 71.6 W and 71.7 W, with the SM
clock at a median 1,605 and 1,470 MHz against 2,040 at idle.

The same binary on `c8a.4xlarge` (C1, 16 threads) ran 221.428, so the L4 is 4.18× faster. At
the rates spawn printed, that is $0.0343 per ns on `g6.4xlarge` against $0.0935 on
`c8a.4xlarge`.

September's L4 ran 392.759. This rate differs from it in three things at once: the version
(2023.2 → 2026.3), the run length (25,000 → 200,000 steps, with `-resethway`) and the host (8 → 16
vCPU). Read it as this build's rate, not as an upgrade's speedup. The first CUDA step 0 (`mdrun -nsteps 0` plus `gmx energy`) took 8.9 s and the
second 6.5 s. The build carries a native `89-real` cubin.

**Driver and CUDA, each under its own label** ([`gpu-host.txt`](results/b1-c0-privileged/gpu-host.txt),
[`gmx-version.txt`](results/b1-c0-privileged/gmx-version.txt)):

- driver 620.70.10, from nvidia-smi;
- the CUDA runtime the binary used, 12.9 (`CUDA runtime: 12.90`, nvcc 12.9.86);
- the driver's CUDA ceiling, 13.5, from the banner's `CUDA UMD Version: 13.5`. GROMACS reads the
  same ceiling as `CUDA driver: 13.50`.

Driver 620's banner renamed `CUDA Version` to `CUDA UMD Version` and added `KMD Version`. So the
script's ceiling parse came back empty, and the value is read from the committed file.

**Step 0, GPU against CPU: 1.266e-5 relative, which fails the plan's < 1e-5.** The GPU gives
-178902.3125 kJ/mol and C1's CPU gives -178904.578125. The whole difference is in `Coulomb (SR)`:
-3.32545e+05 against -3.32547e+05 in the two md.logs. `LJ (SR)` and `Coul. recip.` agree to the
six digits md.log prints.

This task rebuilt the tpr instead of reading the staged one. The two files differ in exactly 4
bytes, which are the big-endian LD random seeds grompp printed: `ebb7f7b9` = -340265031 here, and
`efeffcfb` = -269484805 in C0's staged copy. The seed drives the thermostat, not the step-0
potential, but that is an argument, not a run. B2's GPU step 0 reads the staged tpr. The plan
justified the bound as "about 80 ulp", and this gap is about 106 float32 ulp. The control moved
the GPU's Epot by 7.860e-05, 6.2× the gap.

**Fixed overhead, host-command path, `g6.4xlarge`.** The EC2 window was 298 s, and the GPU script
ran for 154 s of it. The rest:

| phase | s |
|---|---|
| boot, `RunInstances` to wrapper start | 47 |
| stage-in, 2.6 GB | 6 |
| toolkit configure, docker restart and pull | 13 |
| env install | 18 (60 on `g6.2xlarge`) |
| stage-out | 6 |
| wrapper end to `TerminateInstances` | 50 |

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
GPU half, from the fallback above, is 1.266e-5 away, which fails the plan's < 1e-5. The control
shows that the bound would detect a PME-grid change.

**Measured for re-costing B2.** Fixed overhead on `g6.2xlarge` was about 199 s. Boot took 50 s,
staging 2.6 GB took 7 s, toolkit configure plus docker restart 9 s, the pull 3 s, the install 60 s,
stage-out 5 s, and wrapper end to termination 65 s. On `c8a.4xlarge` it was about 162 s. That box
spent 15 s booting, 32 s on the dnf install of docker, and 50 s on the env install. The #125 plan
costed 6 and 4 minutes. The fallback's host-command path on `g6.4xlarge` spent about 144 s
outside its script, and its GPU rates are above.

Scripts: [`b1_c0_gpu.sh`](b1_c0_gpu.sh) (C0, either path), [`b1_c0_host.sh`](b1_c0_host.sh)
(fallback (i), with the unprivileged probes) and [`b1_c1_cpu.sh`](b1_c1_cpu.sh). The artifacts were
copied verbatim from `s3://cookbook-942542972736-us-west-2/runs-x86_64/gpu-gromacs/b1-*`, without the
two tprs, whose sha256 are in each `tpr.sha256`. Filed: spawn#1758, the container path's missing
GPU-privilege or CDI option; the fallback's probe timeline answers the question it left open.
Also filed: spawn#1756. It reproduces for a pinned `g6.2xlarge` with no `resources.gpus`: the dry-run
prints `[container (docker run)]` while the launch adds `--gpus all` (`build.go:214` versus
`plan.go:135`). Not filed yet: `--dry-run` never prints `placement.availability_zone`, although
`build.go:55` honours it.

## December 2026, B2 (#125): the step-0 re-check, the card ladder, MPS and the same-binary CPU leg

Every B2 GPU task is the B1 fallback made the template: a host-command `spawn task run` whose
[`b2_host.sh`](b2_host.sh) runs each pinned image under `docker run --privileged --gpus all`
(spawn#1758), with the DLAMI pinned (`ami-08fbb02d44c187ac9`). The in-container scripts share
[`b2_in_lib.sh`](b2_in_lib.sh): a check ladder, a 1 Hz `nvidia-smi` sampler per tool invocation,
stopped by PID, and the window rule B1 missed (≥ 60 samples, 0 NVML errors, ≥ 60 s of tool wall).
2026-12-20 (UTC), spawn 0.178.0, us-west-2, on-demand.

### Step 1: the step-0 fixed point on the staged tpr — still 1.258e-5, so it still fails — `results/b2-step0/`

[`b2-step0.task.json`](b2-step0.task.json), [`b2_step0.sh`](b2_step0.sh). The GPU half now reads
the staged tpr that C1 read (pin `d29eee7c…`), so both halves see the same bytes.
**The gap did not close:**

| check | assertion | observed |
|---|---|---|
| the tpr | the staged one, by pin | `d29eee7cc9bee43e…` |
| control | fourier-spacing 0.12 → 0.16 moves the GPU's Epot by more than 1e-5 | 7.930e-05 |
| **GPU vs C1's CPU** | \|ΔE\|/\|E\| < 1e-5, the plan's bound, unchanged | **FAIL: 1.258e-05** (GPU −178902.328125, C1 −178904.578125 kJ/mol) |

So the 4-byte LD-seed difference was not the cause: B1's rebuilt tpr gave 1.266e-5. The task also
ran six diagnostics in the same container, reported and not asserted:

| step 0 | Epot, kJ/mol | from C1's CPU value |
|---|---|---|
| GPU, a second call | −178902.453125 | 6.99e-7 from the first GPU call |
| the same binary CPU-only on this box, 16 threads | −178904.578125 | **0** (bit-identical to c8a) |
| the same, 8 threads | −178904.843750 | 1.485e-6 from 16 threads |
| GPU nonbonded, PME on the CPU | −178902.609375 | 1.100e-5 |
| GPU, tabulated Ewald correction forced | −178902.203125 | 1.328e-5 |
| GPU, analytical Ewald correction forced | −178902.562500 | 1.127e-5 |

[`step0-terms.txt`](results/b2-step0/gmx-step0/step0-terms.txt) has every term. `Coul. recip.` agrees
to 5e-4 kJ/mol (5132.3496 against 5132.3491). `Coulomb (SR)` differs by 2.06 kJ/mol (−332544.59
against −332546.66) and `LJ (SR)` by 0.19. **So the gap is in the short-range kernels**, the
GPU's 8×4 against the CPU's AVX2_256, and in neither PME, the seed, the host nor the Ewald-correction
variant. `g6.2xlarge` was refused at 02:27Z and the task ran on `g6.4xlarge` in us-west-2a: 240 s,
$0.0882.

**The fail is a property of this build, not of the run.** This build's GPU float32 short-range
kernels and its CPU path differ by 2.06 kJ/mol in `Coulomb (SR)`, 6.2e-6 of that term. Each scale
below is relative to \|Epot\|, the bound's own denominator:

- the whole gap is 2.25 kJ/mol, 1.258e-5;
- the GPU-to-GPU noise floor is 7e-7, 0.125 kJ/mol between two calls on one card, so the gap is 18×
  it;
- reduction order moves the CPU path by 1.5e-6 (8 against 16 threads), and the gap is 8.5× that.

So the difference comes back on every call, and a second run would not close it. \|Epot\| is 54% of
\|`Coulomb (SR)`\| because the terms cancel, which is why the bound reads the same difference as
1.258e-5. Nothing is re-normalised: the bound stays at 1e-5 as registered, and the check stays a
recorded fail (Scott, #125 decision 1, 2026-12-20). A GPU-vs-CPU step-0 check on this build would
need a bound justified by the two kernels' float32 accumulation. The plan's "about 80 ulp" argument
does not justify one.

### Step 3: the first B2 runs on an L4 — `results/b2-l4/`, `results/b2-l4M/`

[`b2-l4.task.json`](b2-l4.task.json) and [`b2-l4M.task.json`](b2-l4M.task.json), both on
`g6.2xlarge` (us-west-2d), [`b2_gmx.sh`](b2_gmx.sh). S is B1's staged 21,087-atom box. M is benchMEM,
81,743 atoms, by the [gromacs](../../recipes/gromacs/README.md) recipe's pin (`5099268b…`). Both
card-series step counts are fixed for every card: 1,250,000 steps (2.5 ns) for S and 400,000 (0.8 ns)
for M, sized for ≥ 60 s on the fastest card the batch could place. One rank, 8 OpenMP threads,
`-resethway`.

**benchMEM cannot update on the GPU.** The first M run stopped at once: `Update task can not run on
the GPU, because the following condition(s) were not satisfied: The number of coupled constraints is
higher than supported in the GPU LINCS code.` The script's fallback looked for that line in md.log,
but mdrun prints it to stderr, so the fallback never fired and every M row in `b2-l4` **failed**
(kept as evidence). `b2-l4M` re-ran M with `-update cpu`: nonbonded and PME on the GPU, the update on
the CPU. Every later M row is that configuration.

| run | ns/day | plateau | HBM peak | $/hr | $/ns |
|---|---|---|---|---|---|
| S, 1,250,000 steps | **771.426** | 90% | 218 MiB | 0.9776 | 0.0304 |
| M, 400,000 steps, `-update cpu` | **161.495** | 55% | 250 MiB | 0.9776 | 0.1453 |

S held the card at 90%, as in B1. **This L4 is 17% slower than B1's** (925.497), on the same card
and binary at the same 8 threads. B1 ran on `g6.4xlarge` for 200,000 steps. That was not the host:
`g6.4xlarge` at B2's 1,250,000 steps ran S at 751.792 ([below](#the-l4-on-g64xlarge--resultsb2w-g6-4xl)).
The host shows only in M, where the update runs on the CPU. Every card row below is a `.2xlarge`.

### MPS on the L4: a knee at N = 2 for S; M keeps climbing to N = 4

Per-job steps were sized from each size's own solo rate to about 70 s: 320,000 for S and 70,000 for M.
Threads per job are 8/N (2 at N = 3).

| N | S per-job ns/day | **S aggregate** | S plateau | M aggregate | M plateau | HBM, S / M |
|---|---|---|---|---|---|---|
| 1 | 760.230 | 760.230 | 91% | 161.832 | 55% | 246 / 278 MiB |
| 2 | 431.220, 435.411 | **866.631** | 99% | 187.314 | 63% | 457 / 521 MiB |
| 3 | 281.0–286.3 | 851.262 | 100% | 198.102 | 65% | 668 / 760 MiB |
| 4 | 174.6–177.7 | 701.621 | 100% | **210.680** | 75% | 878 / 1,002 MiB |

**S gains 14% at N = 2 and then falls**, 19% from N = 2 to 4, where four jobs share 4 physical
cores at 2 threads each. B1 lost 3% at N = 2, on the 16-vCPU host and at 200,000 steps; which of the
two differences moves the knee is not separated. **M, a 55% plateau, gains 30% by N = 4** and has
not flattened. MPS was serving every
job (one `NEW CLIENT` per job in each `control.log`). In `$/ns`, the best S rung is 0.0271 and the best
M rung 0.1114, against 0.0309 and 0.1450 for one job.

### The card ladder: L4, L40S, RTX PRO 4500 — `results/b2-l40s/`, `results/b2-rtx4500/`

One task per card runs all three codes ([`b2-rtx4500.task.json`](b2-rtx4500.task.json),
[`b2-l40s.task.json`](b2-l40s.task.json)), each a `.2xlarge` (8 vCPU), so the card is the variable.
September's `g7` failure (`FAIL reason: mdrun`, NGC 2023.2) does not reproduce: this build carries
`sm_120` code, and both sizes completed on the Blackwell RTX PRO 4500 with the offload lines quoted.

| card | instance | S ns/day | S plateau | S $/ns | M ns/day | M plateau | M $/ns | HBM S / M |
|---|---|---|---|---|---|---|---|---|
| L4 | `g6.2xlarge` | 771.426 | 90% | **0.0304** | 161.495 | 55% | **0.1453** | 218 / 250 MiB |
| L40S | `g6e.2xlarge` | 1417.639 | 83% | 0.0380 | 181.019 | 45% | 0.2973 | 461 / 495 MiB |
| RTX PRO 4500 | `g7.2xlarge` | **1578.424** | 83% | 0.0383 | **279.124** | 54% | 0.2167 | 291 / 323 MiB |

The L4 is the cheapest nanosecond at both sizes. The record derives each row's binding resource, and for every single GROMACS job it is the host CPU (7.6–7.8 of 8 vCPU busy), not the card. Busy is not binding for S, though: twice the host gave S nothing, and gave M 15–18% ([below](#the-l4-on-g64xlarge--resultsb2w-g6-4xl)). The bigger cards are 1.84× and 2.05× faster on S and
about 25% dearer per ns. M is where the host shows: with the update on the CPU, the L40S, whose host is
the same 4-core EPYC 7R13 as the L4's, gains only 1.12× and costs 2.05× per ns, while the RTX PRO
4500 (a Xeon 6975P-C host) gains 1.73×. HBM use is about 1% of every card. The RTX PRO 6000
(`g7e.2xlarge`) was refused in every us-west-2 zone twice, so its MPS ladder, which was to measure the
"N ≈ 6–10" extrapolation, did not run; the L40S landed on the second pass.

### The same binary CPU-only — `results/b2-c8a/`

[`b2-c8a.task.json`](b2-c8a.task.json), `c8a.4xlarge`, 1 rank × 16 threads, `-nb cpu -pme cpu -update
cpu`, at the L4 MPS series' N = 1 step counts, so each pair is the same work:

| size | c8a.4xlarge ns/day | $/ns | L4 (N = 1, same steps) ns/day | $/ns | L4 multiple |
|---|---|---|---|---|---|
| S, 320,000 steps | 243.583 | 0.0850 | 760.230 | 0.0309 | 3.12× |
| M, 70,000 steps | 66.672 | 0.3104 | 161.832 | 0.1450 | 2.43× |

All checks passed (steps, atoms, the 280–330 K band, no GPU on the box, the same conda-meta build).
The step-0 potential of benchMEM on the GPU (update on the CPU) and CPU-only, same binary and box,
differs by 3.591e-06 on the L4, 2.718e-06 on the L40S and 6.503e-06 on the RTX PRO 4500. That is reported, not asserted: M
has no fourier-spacing control tpr.

### Acquisition, spend and what was not run

**A refused task got one pass: an unpinned `spawn task run`, then (from the Amber suite on) one try
pinned to each us-west-2 zone** (spawn#1757: task run has no zone fallback of its own), and no loop
beyond that. 34 tries were refused
([`b2-no-capacity.txt`](results/b2-no-capacity.txt), the record's `no-capacity` rows). Three times an
unpinned refusal was followed by a pinned zone that placed, so a single unpinned try under-reports
what is available.

| card | instance | outcome |
|---|---|---|
| L4 | `g6.2xlarge` (`g6.4xlarge` for step 0) | placed for every task, after 1 to 4 refusals for three of them |
| L40S | `g6e.2xlarge` | refused in all five placements at 05:00Z; placed in us-west-2c on one later pass at 06:38Z |
| RTX PRO 4500 | `g7.2xlarge` | placed first try |
| RTX PRO 6000 | `g7e.2xlarge` | **refused in all five placements, twice** (05:20Z and 06:59Z): no row, no N = 8 MPS ladder |
| ¼ L4 | `g6f.2xlarge` | **refused in all five placements, twice** (07:01Z and 07:07Z): no row |

Spend, from CloudTrail's RunInstances → TerminateInstances window × the rate spawn printed
([`billed-windows.txt`](results/billed-windows.txt)), **$5.2057 for the batch**, against a $15
ceiling. The combined card tasks are counted once:

| task | instance | EC2 window | $ |
|---|---|---|---|
| step 0 (GROMACS) | `g6.4xlarge` | 240 s | 0.0882 |
| Amber build | `c7a.8xlarge` | 1,650 s | 0.7527 |
| Amber test suite | `g6.2xlarge` | 775 s | 0.2105 |
| OpenMM L4 | `g6.2xlarge` | 958 s | 0.2602 |
| Amber L4 (+ OpenMM FactorIX) | `g6.2xlarge` | 1,440 s | 0.3910 |
| GROMACS L4 (+ OpenMM FactorIX, Amber single points) | `g6.2xlarge` | 1,736 s | 0.4714 |
| GROMACS L4 M re-run (+ Amber single points) | `g6.2xlarge` | 1,435 s | 0.3897 |
| RTX PRO 4500, three codes | `g7.2xlarge` | 1,137 s | 0.7959 |
| L40S, three codes | `g6e.2xlarge` | 1,260 s | 0.7847 |
| GROMACS CPU leg | `c8a.4xlarge` | 568 s | 0.1360 |
| Amber CPU leg, first try (a script pin was stale, so it stopped before running anything) | `c8a.4xlarge` | 88 s | 0.0211 |
| Amber CPU leg | `c8a.4xlarge` | 2,008 s | 0.4809 |
| OpenMM CPU leg | `c8a.4xlarge` | 1,768 s | 0.4234 |

**The scripts here are their last revision.** Each spec pins, by sha256, the revision its task ran.
Earlier tasks ran earlier revisions, which differed in: the GROMACS fallback reading stderr and the
per-size update flag; the MPS client count (`NEW CLIENT`, not `New client`); Amber's three dpkg
passes, `auto` rank count and the reworked single points (pinned grid, the cut-8 control); and
OpenMM's torsion repair, Reference per-force energies, the cross-code checks and the nvrtc lookup. None
changed a timed configuration that had already run; the M runs' `-update cpu` is recorded as its own
variant.

**The B2 specs' pass line was too weak, and is now stricter; nothing is re-run for it.** Every B2 task
above ran with the last line `! grep -qh '^status: FAIL' /tmp/out/*/smoke-check.txt`. B3 found that
this line passes when the glob matches nothing, so a leg that never wrote a smoke check would have
passed (gpu-relion's first canary did exactly that). The committed `b2-*.task.json` now pass only if each
leg's own `smoke-check.txt` reads `status: PASS`. A stricter pass condition cannot turn a recorded fail
into a pass, so no row needs a re-run. The bucket shows no B2 leg was a false green: every leg that ran
has its smoke check (20 legs: 7 PASS, 13 recorded FAIL), and each first line is the one these pages state
([`b2-leg-status.txt`](results/b2-leg-status.txt)). The two legs listed as missing there belong to
`g6f` and `g7e`, which never placed. `b2-amber-build`, `b2-suite` and `b2-step0` end on the container's
exit code, not on that line.

## B2 follow-ups (#125, 2026-12-20): `g6.4xlarge`, the RTX PRO 6000 and the quarter-L4, all refused

Scott's decisions 4 and 5 asked for three GROMACS rows. **None could be placed, so this section has no
new rate:**

- **The L4 on `g6.4xlarge`**, S and M at B2's binary and step counts, at 8 threads (B2's) and then
  16. It tests whether the host's 4 physical cores bound the `g6.2xlarge` rows.
- **One retry of the RTX PRO 6000** (`g7e.2xlarge`). It was to run B2's three codes, now with ApoA1,
  and the GROMACS MPS ladder N = 1, 2, 4, 8. Per-job steps were to be split so that each rung is the
  same total work (`G_MPS_SPLIT`; [`b2_gmx.sh`](b2_gmx.sh)).
- **One retry of the quarter-L4** (`g6f.2xlarge`), with the spawn#1579 workaround (`placement.ami`
  plus `resources.gpus`).

The specs are [`b2f-g6-4xl.task.json`](b2f-g6-4xl.task.json), [`b2f-rtx6000.task.json`](b2f-rtx6000.task.json)
and [`b2f-g6f.task.json`](b2f-g6f.task.json). Each now starts with a fail-fast `nvidia-smi -L` guard, and
each passes only on every leg's own `status: PASS`.

| task | instance | placements tried (UTC) | outcome |
|---|---|---|---|
| L4 host test (it also carried the OpenMM and Amber L4 legs until those placed on `g6.2xlarge`) | `g6.4xlarge` | unpinned, then us-west-2a–d at 08:11–08:13Z; the same again at 09:47–09:48Z | **refused in all 10** |
| RTX PRO 6000 retry | `g7e.2xlarge` | unpinned, then us-west-2a–d at 09:00–09:01Z | **refused in all 5** |
| quarter-L4 retry | `g6f.2xlarge` | unpinned, then us-west-2a–d at 08:59–09:00Z | **refused in all 5** |

Every refusal is a dated row, verbatim, in [`b2f-no-capacity.txt`](results/b2f-no-capacity.txt), and
none cost anything. That makes three passes refused in every zone for the RTX PRO 6000 and `g6f`, then
a 48-hour hosted watch each ([below](#watch-outcomes-and-spend)), so the "N ≈ 6–10 to fill a big card"
extrapolation is still unmeasured. The host question went to a
hosted lagotto watch, which landed `g6.4xlarge` that evening ([below](#the-l4-on-g64xlarge--resultsb2w-g6-4xl)).
The B3 RELION task was refused `g6.4xlarge` in every zone the same morning ([gpu-relion](../gpu-relion/README.md)).

**Spend for all the follow-ups: $0.9544 of the $5 approved** ([`billed-windows.txt`](results/billed-windows.txt)).
It went on three tasks, all OpenMM and Amber ([gpu-openmm](../gpu-openmm/README.md),
[gpu-amber](../gpu-amber/README.md)).

## Hosted lagotto watches for the capacity-blocked legs (#125, 2026-12-20)

Six legs were refused in every us-west-2 zone: GROMACS on `g6.4xlarge`, the RTX PRO 6000 (`g7e.2xlarge`),
the quarter-L4 (`g6f.2xlarge`), L40S ApoA1 ([gpu-openmm](../gpu-openmm/README.md)), and RELION on 1×L4 and
4×L4 ([gpu-relion](../gpu-relion/README.md)). Each is now a hosted `lagotto watch --action spawn
--until-landed` (lagotto 0.78.0), us-west-2 only, the exact instance type, no group. A watch's spawn action
takes a launch config, not a TaskSpec, so [`watch_run.sh`](watch_run.sh) runs the leg's own task-run spec on
the launch path. It checks the spec against its pin and the box against the spec's type and AMI, stages
the inputs, runs the command, and stages `/tmp/out` to the spec's own prefix. It also uploads
`launch-command.log`, `launch-phases.txt` and `launch-completion.json` beside the outputs on every exit
path, and through `pre_stop` on a TTL or cost-limit kill. One `*.lagotto.yaml` per leg pins the runner and
the staged spec by sha256 ([`stage-watch.sh`](stage-watch.sh)). The instances run as
`cookbook-gpu-watch-instance`, which can read `inputs/*` and write only the legs' own prefixes.

**tach.** Each GPU container in these legs runs under [tach](https://github.com/scttfrdmn/tach) v0.1.2.
That is the release binary `tach_linux_amd64`, `3f620de4…`, attested by its own release workflow at
`6c2b3c93`. tach records DCGM usage at 1 Hz with `--profile hpc`. [`tach_host.sh`](tach_host.sh) starts
`nvidia-dcgm` and records the raw dcgmi canary the maintainer asked for (DCGM 4.8 is unvalidated by tach,
tach#76). It then runs `tach -- sleep 30` and uses tach only if that canary has ≥ 25 samples per GPU,
`sample_coverage` ≥ 0.9, and `dcp: true`, or no profiling metrics listed at all (a vGPU, tach#8). If tach
cannot start a container, the container runs without it. The 1 Hz `nvidia-smi` series inside each
container is unchanged and stays the record's `util_series`.

### The L4 on `g6.4xlarge` — `results/b2w-g6-4xl/`

[`b2w-g6-4xl.task.json`](b2w-g6-4xl.task.json) is `b2f-g6-4xl` without its OpenMM and Amber legs, plus
tach. Its watch landed on the first poll, at 20:17:57Z in us-west-2a, after a 43.7 s wait. Both
containers passed (`status: PASS`, every check row PASS, 300.0 K at both sizes), every file is in the
bucket, and the instance terminated itself. B2's binary and step counts ran at 8 threads, as on
`g6.2xlarge`, and then at 16. It billed 1,574 s, **$0.5785** at $1.3232/hr ([`billed-windows.txt`](results/billed-windows.txt)).

| host | threads | S ns/day | S plateau | M ns/day (`-update cpu`) | M plateau | $/hr | S $/ns | M $/ns |
|---|---|---|---|---|---|---|---|---|
| `g6.2xlarge` (8 vCPU, 4 cores; B2) | 8 | **771.426** | 90% | 161.495 | 55% | 0.9776 | **0.0304** | **0.1453** |
| `g6.4xlarge` (16 vCPU, 8 cores) | 8 | 751.792 | 93.0% | 186.297 | 69.0% | 1.3232 | 0.0422 | 0.1705 |
| `g6.4xlarge` | 16 | 764.406 | 93.0% | **190.454** | 71.0% | 1.3232 | 0.0415 | 0.1667 |

**The host bounds M, not S.** S is 2.5% slower on the bigger host at 8 threads and gains 1.7% at 16.
That is within card-to-card spread, and the card held a 93% plateau throughout. M, with the update on the
CPU, is 15.4% faster with 8 physical cores and 17.9% faster at 16 threads. **The 8-vCPU host is still
the cheaper nanosecond at both sizes**, so the speed costs money. B1's 925.497 ns/day on `g6.4xlarge`
came from a 200,000-step run and does not reproduce at 1,250,000 steps on the same instance type.

**tach (DCGM 4.8, `--profile hpc`), one window per container, S then M.** The 30 s canary passed:
31 samples, `sample_coverage` 1, `dcp: true`. `fp64_active`, `tensor_imma_active` and
`tensor_hmma_active` are unsupported on the L4 and were dropped. The maintainer's raw twelve-field
`dcgmi dmon` failed on the L4 with `Feature not supported` (`tach/dcgm-raw/`).

| tach | 8 threads | 16 threads |
|---|---|---|
| verdict / findings | `oversized memory` / `memory_headroom` only | the same |
| `busy_fraction` | 0.950 | 0.953 |
| means: sm_active / sm_occupancy / dram_active / fp32_active / tensor_active | 0.587 / 0.398 / 0.002 / 0.167 / 0.000 | 0.603 / 0.408 / 0.002 / 0.171 / 0.000 |
| peak `fb_used` | 250 of 23,034 MiB | 250 of 23,034 MiB |
| `sample_coverage`, gaps | 1, none; no `partial_sampling` | 1, none |
| energy, per ns (3.3 ns, `tach annotate`) | 48,290 J (counter); 210.9 s, 14,633 J, $0.0775 per ns | 47,760 J; 207.1 s, 14,473 J, $0.0761 per ns |

A container window mixes S, M and the 19–22 s of env install and setup before S. [`tach_slice.py`](tach_slice.py) cuts tach's
samples at each run's own `nvidia-smi` timestamps ([`slices.txt`](results/b2w-g6-4xl/tach/slices.txt)):

| run (8 / 16 threads) | sm_active | sm_occupancy | fp32_active | power | J per ns (sampled power) |
|---|---|---|---|---|---|
| S | 0.804 / 0.814 | 0.536 / 0.543 | 0.245 / 0.248 | 71.6 / 71.5 W | 8,229 / 8,168 |
| M, `-update cpu` | 0.463 / 0.479 | 0.320 / 0.331 | 0.119 / 0.123 | 70.3 / 70.7 W | 33,420 / 32,917 |

This is the first real HPC code tach has read (tach#6). It reports GROMACS's mixed precision as FP32
work, with no tensor and almost no DRAM activity. It finds no starvation and no low occupancy at either
size. S keeps 80% of the SMs active, and M only 46–48% while the CPU does the update, at the same
~71 W against the L4's 72 W limit. Its one finding is memory, 250 MiB of 22.5 GiB, so a smaller or
sliced card would hold this system.

### The CPU canaries — `results/w0-*`, all on `c7i.large`, $0.0297

| canary | what it proves | outcome |
|---|---|---|
| [`w0-canary`](w0-canary.task.json) | the role reads a file and an 80-file directory; Docker runs a pinned image as the host user; stage-out and the completion record | `status: OK` (`w0/smoke-check.txt`); uid 1000 = host; 80 = 80 |
| [`w0-kill`](w0-kill.task.json) | a 6-minute TTL kills a `sleep 3600`; `pre_stop` stages the partial output and a record | `state: killed` at 19:57:42Z, 5 m 50 s after the command started; the partial file is in the bucket |
| [`w0-canary2`](w0-canary2.task.json) | the runner's minimum-uptime hold; `tach_host.sh` on the DLAMI with no GPU | `status: OK`: lagotto recorded `spawned`, with no relaunch; DCGM 4.8.0 found 0 GPUs, tach refused, `TACH_OK=0`, and the container tach could not start ran once without it |

All four instances terminated themselves ([`billed-windows.txt`](results/billed-windows.txt)).

**lagotto relaunched a finished job.** `w0-canary` ran in 2 minutes and terminated itself at 19:53:17Z.
The poller confirms a landing only at its next poll. At 19:55:45Z it found the instance terminated and
recorded `landing_failed`, `Client.UserInitiatedShutdown`, "terminated before it landed". The
`--until-landed` watch then launched the same job again (`i-06f2211e…`). That run overwrote the first one's
outputs at the same prefix, so `results/w0-canary/` holds the relaunch. Cancelling the watch stopped it.
A GPU leg that failed fast would have been relaunched once per poll, so the runner now holds every exit
path until 480 s of uptime. `w0-canary2` shows the fix. Its runner finished at 64 s of uptime, the
instance was still running at the next poll (`spawned`, `landed_at` set), and it terminated at 547 s. A
leg that runs its course is past 480 s anyway. A fast failure costs one hold instead of a relaunch per
poll.

### Watch outcomes and spend

| leg | card | watch | outcome | where, when | EC2 window | $ | cap |
|---|---|---|---|---|---|---|---|
| GROMACS S+M (`b2w-g6-4xl`) | L4, `g6.4xlarge` | `w-ae1480e6` | **landed**, first poll, `status: PASS` | us-west-2a, 2026-12-20T20:17:57Z | 1,574 s | 0.5785 | 1.30 |
| RELION 1×L4 (`b3-l4x1`) | L4, `g6.4xlarge` | `w-52a44148` | **landed**, first poll, `status: OK` | us-west-2c, 20:17:57Z | 554 s | 0.2036 | 1.90 |
| RELION 4×L4 (`b3-l4x4`) | 4× L4, `g6.12xlarge` | `w-55342c10` | **landed** after 20 refusals, `status: OK` | us-west-2c, 21:58:14Z | 560 s | 0.7158 | 2.80 |
| OpenMM ApoA1 (`b2f-l40s`) | L40S, `g6e.2xlarge` | `w-bd38a633` | **landed** after 27 refusals, `status: PASS` | us-west-2a, 22:32:31Z | 553 s | 0.3444 | 0.80 |
| LAMMPS + PyTorch (`b4w-l40s`) | L40S, `g6e.2xlarge` | `w-ae499c09` | **landed** after 35 refusals; LAMMPS PASS, PyTorch FAIL: identities (SVD) | us-west-2a, 2026-12-21T02:57:54Z | 855 s | 0.5325 | 1.50 |
| B2's three codes (`b2f-rtx6000`) | RTX PRO 6000, `g7e.2xlarge` | `w-eaa6d849` | **never landed**: 574 polls, 0 matches | — | — | 0 | 3.70 |
| B2's three codes (`b2f-g6f`) | ¼ L4, `g6f.2xlarge` | `w-71d37820` | **never landed**: 574 polls, 0 matches | — | — | 0 | 1.60 |
| LAMMPS + PyTorch (`b4-rtx6000`) | RTX PRO 6000, `g7e.2xlarge` | `w-50575e99` | **never landed**: 530 polls, 0 matches | — | — | 0 | 2.25 |

The three that never landed were disarmed at the deadline, 2026-12-22T20:08Z. Each is a dated
no-capacity row, with its watch's last error verbatim
([`watch-no-capacity.txt`](results/watch-no-capacity.txt)). Each poll tried every us-west-2 zone with a
default subnet. The poller's match history was exported before the last watch was cancelled
([`watch-history/`](results/watch-history/)), because lagotto's idle teardown deletes it. The same
export holds a `g7e.2xlarge` watch group run by another session in this account, outside this batch.
Two of its members landed in us-east-2c at 2026-12-21T06:02Z and in us-east-1a at 06:27Z, while
us-west-2 refused every poll. So the RTX PRO 6000 was obtainable that night, in another region.

**Spend: B2 $0.9526 of $8.84** (canaries $0.0297, GROMACS $0.5785, L40S ApoA1 $0.3444). **B3 $0.9194
of $6.25. B4 $0.5325 of its $5.74**, both codes in one task. Every instance terminated itself. Each
watch leg's first landing on a card was also its tach canary. Only the L40S landed twice, and its second
landing did not repeat the canary.

## Cross-region watch groups: the RTX PRO 6000 and the quarter-L4 (#125, 2026-12-22)

After 48 hours of us-west-2 refusals, Scott approved us-east-1 and us-east-2 for these two cards only.
Each of the three legs left (`b2f-rtx6000`, `b2f-g6f`, and B4's `b4-rtx6000` in
[gpu-pytorch](../gpu-pytorch/README.md)) became a lagotto watch group (lagotto 0.78.0) with one member
per region. The first member to land wins. Each member uses its region's copy of the same DLAMI build,
20261215: `ami-08fbb02d44c187ac9`, `ami-0357de377c971b7e8` and `ami-050e00dacdde7bbc9`. All three were
checked for owner 898082745236, x86_64 and the image name.

- **One table holds a whole group.** A group is a single item in the watches table, and a member claims
  it before it launches (lagotto `pkg/watcher/group.go`). Members stored in different regions' tables
  could therefore not exclude each other. All twelve members (nine, then three for `g6f`'s second attempt) live in us-west-2's table and pick their
  region with `--regions`. us-west-2's poller launches into us-east-1 and us-east-2, because its
  `ec2:RunInstances` grant is not region-scoped. Another session's `g7e` group in this account works
  the same way. The pollers deployed in us-east-1 and us-east-2 poll empty tables.
- **`--group` refuses `--until-landed`**, so each member carries `--ttl 48h` instead. The runner still
  holds every exit to 480 s of uptime (lagotto#392), because a group also releases its slot when a
  launch dies before the next poll.
- **How the configs were made.** The us-west-2 member is the committed config, unchanged.
  [`stage-watch.sh`](stage-watch.sh) derives the two east members: the same spec with `placement.ami`
  set to the region's AMI, so that `watch_run.sh`'s box check holds, and the config with region, AMI,
  name and leg rewritten. [`results/watch-xregion/`](results/watch-xregion/) holds the derived configs,
  the arm log with each config's sha256, the staged shas and all twelve dry runs.
- **Staging crossed regions.** The bucket stays in us-west-2, so an east box stages its inputs
  cross-region: 4.04 GB in 40–45 s for each B2 leg, at about $0.02/GB. No staging throughput is read
  from these rows. Tool timings are unaffected.
- **Two gaps.** `watch_run.sh` reads its tags from us-west-2, so `launch-instance-tags.txt` is empty on an
  east box. The tags were read in us-east-2 instead (`instance-tags-read-in-us-east-2.txt`). The dry
  runs also warn that no out-of-band TTL reaper covers us-east-1 or us-east-2, so only spored enforces
  the TTL and cost limit there. Every east instance's termination was checked in its own region.

| leg | card | group | landed | where | EC2 window | $ | cap |
|---|---|---|---|---|---|---|---|
| `b2f-g6f` a1 | ¼ L4, `g6f.2xlarge` | `cookbook-125-b2f-g6f` | first poll, 20:38:13Z; **failed before any code** (below) | us-east-2a | 577 s | 0.0761 | 1.60 |
| `b2f-g6f` a2 | ¼ L4, `g6f.2xlarge` | `cookbook-125-b2f-g6f-a2` | first poll, 20:50:43Z, after us-west-2 and us-east-1 refused | us-east-2a | 6,157 s | 0.8124 | 1.60 |
| `b2f-rtx6000` | RTX PRO 6000, `g7e.2xlarge` | `cookbook-125-b2f-rtx6000` | 25th poll, 22:38:42Z | us-east-2c | 1,546 s | 1.4443 | 3.70 |
| `b4-rtx6000` ([gpu-pytorch](../gpu-pytorch/README.md), [gpu-lammps](../gpu-lammps/README.md)) | RTX PRO 6000, `g7e.2xlarge` | `cookbook-125-b4-rtx6000` | 32nd poll, 23:13:24Z | us-east-2c | 1,060 s | 0.9902 | 2.25 |

Prices are spawn's live on-demand rates, $0.475/hr (`g6f.2xlarge`) and $3.3631/hr (`g7e.2xlarge`),
the same in all three regions. Every landing self-terminated
([`billed-windows.txt`](results/billed-windows.txt)), and each group cancelled its other members on the
next poll. Every landing was in us-east-2, even though us-east-1 and us-west-2 were polled in the same
sweeps. The groups' status and match history were exported before teardown
([`watch-xregion/`](results/watch-xregion/)). No watch is left armed.

**Spend.** The B2 legs cost **$2.3328** of their $7.89 ceiling: $0.8885 for `g6f` and $1.4443 for the
RTX PRO 6000. The B4 leg cost **$0.9902** of $5.21. Each figure is compute only. Cross-region transfer
adds about $0.02/GB on top: 4.04 GB for each of the three B2 landings and 6.04 GB for B4's, about
$0.36 in all.

### `g6f` a1: the GPU guard ran before the DLAMI swapped drivers — `results/b2f-g6f-a1/`

The spec's fail-fast `nvidia-smi -L` guard failed with no GPU visible, so no code ran. This was
diagnosed live over SSM, read-only ([`ssm/`](results/b2f-g6f-a1/ssm/)):

1. The DLAMI boots the open `nvidia.ko` (620.70.10), which refuses the card: `The NVIDIA vGPU
   0000:31:00.0 (PCI ID: 10de:27b8) installed in this system is not supported by open nvidia.ko`.
2. Its `nvidia-kmod-load.service` then swaps in the GRID driver (`nvidia-open-grid` 580.196.11). It
   finished 2 min 44 s after launch, 41 s after the command had started.
3. After the swap the card is an `NVIDIA L4-6Q` (6,144 MiB, licensed RTX Virtual Workstation). DCGM
   had started before the swap and still listed 0 GPUs until it was restarted.

The a2 spec ([`b2f-g6f.task.json`](b2f-g6f.task.json)) waits for the loader first, with
`sudo systemctl start nvidia-kmod-load.service` (a no-op once it has finished). It then restarts
`nvidia-dcgm` and writes under `g6f/a2/`, beside a1's outputs. Nothing else changed. In a2 the wait
returned 12 s after the command started, and DCGM saw the GPU.

### `g6f` a2: Amber and GROMACS pass; OpenMM cannot load its kernels — `results/b2f-g6f/`

| code | S ns/day | $/ns | M ns/day | $/ns | the L4 on `g6.2xlarge` ($/ns S / M) | outcome |
|---|---|---|---|---|---|---|
| GROMACS (S 21k, M benchMEM `-update cpu`) | 179.375 | 0.0636 | 39.538 | 0.2883 | 0.0304 / 0.1453 | `status: PASS` |
| Amber (JAC, FactorIX; [gpu-amber](../gpu-amber/README.md)) | 133.64 | 0.0853 | 56.33 | 0.2024 | 0.0263 / 0.0830 | `status: PASS` |
| OpenMM (JAC, ApoA1; [gpu-openmm](../gpu-openmm/README.md)) | — | — | — | — | 0.0203 / 0.0920 | **FAIL**: `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` |

- **A quarter of the card runs at 0.15–0.25 of its speed and costs half as much per hour.** That makes
  it 2.0–3.2× the full L4's $/ns in all four measured pairs. It is still cheaper per ns than the
  `c8a.4xlarge` CPU leg in all four pairs ($0.0850, $0.3104, $0.2419, $1.0705).
- **Every check held** for GROMACS and Amber. Amber's single points at the pinned grid were SPFP
  1.020e-06 and 1.403e-06 from `pmemd.MPI`, DPFP 0. GROMACS step 0, GPU vs CPU, was 4.077e-06
  (reported).
- **OpenMM** compiles its kernels at run time with the env's NVRTC 13.4. The GRID driver tops out at
  CUDA 13.0 (`cuDriverGetVersion` 13000), against 13050 under the 620.70.10 driver every other card
  ran, so the module is refused. GROMACS (CUDA 12.9) and Amber (CUDA 12.8) are compiled ahead of time
  and ran on the same box. The fail is recorded. Fixing it would mean re-locking the env against an
  older NVRTC.
- **`utilization.gpu` on a time-sliced vGPU is not a busy fraction.** It reads 0% in 63–64% of 1 Hz
  samples while the run advances at a steady rate (means 18.1–21.8%), so the plateau rule would derive
  0. The series are committed but are not the rows' `util_series`.

**tach on the vGPU: the device-only fallback, validated on real hardware (tach#8).** On the restarted
host engine, `dcgmi discovery -l` lists `1 GPU found (Active)` (`NVIDIA L4-6Q`). `dcgmi profile -l -i 0`
fails with `Profiling is not supported for this group of GPUs or GPU`. The raw
`dcgmi dmon -e 1002,155,156,203,252 -c 3` fails with `-36: Profiling is not supported`: field 1002
alone sinks the watch. Without 1002 the same dmon prints rows, with power (155) and energy (156) `N/A`
([`tach/dcgm-raw/`](results/b2f-g6f/tach/dcgm-raw/), [`ssm/3-*`](results/b2f-g6f-a1/ssm/)). tach 0.1.2
behaves as tach#8 asks:

- it prints the fallback warning;
- its CSV has no `*_active` columns;
- it records `dcp: false`;
- its verdict is `oversized memory; device-level only` with no `starved`, even on an idle 30 s canary.

Its warning blames the wrong thing: "needs a datacenter GPU and nv-hostengine running as root". The
L4 is a datacenter GPU and the host engine runs as root; the cause is the vGPU. Power is blank in every
sample, yet tach reports `energy 0.0 J (power-integral)`, a zero rather than "unavailable". Over the
GROMACS container (3,064 s, coverage 0.998), `gpu_util_pct` averaged 19.0 and `fb_used` peaked at
245 MiB of 6,144.

### The RTX PRO 6000 — `results/b2f-rtx6000/`

Amber and OpenMM passed. GROMACS failed one check: the N = 8 MPS rung's sampling window was 59.4 s,
under the 60 s bound (below). DCGM 4.8's canary was clean on this card: every raw `dcgmi` read
returned rc 0, and tach's 30 s canary had `dcp: true` and coverage 1.

| code | S ns/day | plateau | $/ns | M ns/day | plateau | $/ns | vs the L4: speed S / M, $/ns S / M |
|---|---|---|---|---|---|---|---|
| GROMACS | 2159.242 | 73% | 0.0374 | 255.644 | 31% | 0.3157 | 2.80× / 1.58×, 1.23× / 2.17× |
| Amber | 1582.51 | 79% | 0.0510 | **845.29** | 83% | 0.0955 | 1.78× / 2.99×, 1.94× / 1.15× |
| OpenMM | 2321.070 | 94% | 0.0348 | 976.947 | 95% | **0.0826** | 2.01× / 3.83×, 1.71× / **0.90×** |

**Unpacked, the L4 is still the cheaper ns in five of these six pairs.** OpenMM's ApoA1 is the
exception: at $0.0826 it is the cheapest ApoA1 ns of the four cards, below the L40S's $0.0853. The
RTX PRO 6000 is also the fastest FactorIX of the five cards. HBM peaks were 587, 755 and 587 MiB for
S, and 621, 961 and 669 MiB for M, of 97,887 MiB.

**MPS packing: N = 4 is the knee, and it makes this the cheapest GROMACS S nanosecond in the batch.**
The ladder covers the 21,087-atom box with about 1,250,000 steps per rung, split evenly over N jobs at
8/N threads.

| N | aggregate ns/day | plateau | $/ns | tach sm_active / sm_occupancy | power | J per ns |
|---|---|---|---|---|---|---|
| 1 | 2145.752 | 74% | 0.0376 | 0.469 / 0.198 | 275.8 W | 11,741 |
| 2 | 2856.934 | 88% | 0.0283 | 0.671 / 0.306 | 352.1 W | 11,388 |
| 4 | 3953.307 | 96% | **0.0204** | 0.782 / 0.365 | 405.9 W | **9,925** |
| 8 | 4007.526 | 98% | **0.0201** | 0.859 / 0.420 | 481.8 W | 10,990 |

- At N = 4 the card does 1.84× its solo rate, at $0.0204 per ns. That is below the L4's best MPS rung
  ($0.0271 at N = 2) and its solo $0.0304.
- From N = 4 to N = 8, `sm_active` rises by 0.077 and power by 76 W, yet throughput gains only 1.4% and
  energy per ns rises 11%. DCGM sees the SMs filling while the work does not grow, a contention signal
  that `utilization.gpu`, already at 96–98%, cannot show.
- These are the first tach readings under MPS. They were sliced per rung from the container's 1 Hz
  series ([`tach/slices.txt`](results/b2f-rtx6000/tach/slices.txt)).
- **The recorded fail.** The per-job steps were split from the solo rate, so the window shrank as
  packing raised the aggregate. All eight jobs completed at N = 8, but the window was 0.6 s short. The
  bound is kept.

Over the whole GROMACS container under tach (755.8 s, 13.44 ns across S, M and the ladder), the verdict
was `oversized memory` with `fp64_unused` and `memory_headroom`. `fb_used` peaked at 4,673 MiB, and
the energy counter read 195,438 J. Solo S keeps only 43% of the SMs active, against the L4's 80%: a
21k-atom box is too small for this card unless it is packed.

## B5 (#125, 2026-12-24): benchRIB, the large size, on five cards and a 64-vCPU CPU leg

B5 runs the large and extra-large systems: GROMACS's benchRIB (2,136,412 atoms) here, Amber's Cellulose
(408,609) and STMV (1,067,095) in [gpu-amber](../gpu-amber/README.md), and OpenMM's STMV in
[gpu-openmm](../gpu-openmm/README.md). One spec per card carries all three codes, so each box boots once.
The B2 scripts were extended rather than copied, with every new setting defaulting to B2's behaviour:
[`b2_gmx.sh`](b2_gmx.sh) gains L, MPI ranks (`G_NP`), a per-run timeout and the memory wall;
[`tach_host.sh`](tach_host.sh) pins tach v0.1.3 (`106d91c3…`) and takes a profile. [`stage-b5.sh`](stage-b5.sh)
stages them under `inputs/gpu-b5/` and the watch legs through [`stage-watch.sh`](stage-watch.sh), now
parametrized; [`watch_run.sh`](watch_run.sh) is unchanged. The canary, the CPU leg and the L4 ran by direct
`spawn task run`. The L40S, RTX PRO 6000, quarter-L4 and H100 went straight to hosted lagotto watches.

### benchRIB, and why September never read it

A fresh download of `https://www.mpinat.mpg.de/benchRIB` is a 57,476,346-byte zip, sha256 `39acb014a79e…`.
**The September bucket copy that every arm64 rung was given as `benchRIB.tpr` has the same sha256: it was the zip
itself** (signature `PK\x03\x04`), which is why each `run.log` there stops before the tpr is read
([gromacs-scaling](../gromacs-scaling/README.md)). The tpr inside it is 119,739,352 bytes, sha256
`d8ad9ec4395d…`, written by GROMACS 4.6.2; B5 stages that one to `inputs/gromacs/benchRIB.tpr` and pins it in
[`b2_gmx.sh`](b2_gmx.sh). This build reads it: `gmx dump` gives natoms = 2136412, dt = 0.004 (4 fs, virtual
sites) and nsteps = 10000.

**The GPU update is refused for this topology**, as for benchMEM: "Virtual sites are not supported", plus
non-connecting, coupled and triangle constraints. The L4 leg fell back to `-update cpu` by itself
(`l4-L.update-gpu-refused.out`); the later cards pass `G_UPDATE_L=cpu` from the start. Every card therefore
runs nonbonded and PME on the GPU and the update on the host.

### The canary — [`b5-canary.task.json`](b5-canary.task.json), `results/b5-canary/`

`c8a.4xlarge`, CPU only, $0.1504. The three new code paths once each, cheaply: benchRIB for 400 steps at 4
ranks × 4 threads (`status: PASS`, 3.457 ns/day, 2,136,412 atoms out, 303.7 K), STMV for 1,000 steps in
`pmemd.MPI` at 16 ranks (1.38 ns/day) and for 20 steps in OpenMM's CPU platform (the System loads with no
torsion to repair). It sized the 64-vCPU leg below.

### The card ladder at 2.1M atoms — 8,000 steps (32 ps) on every member

| card | instance | $/hr | ns/day | plateau | HBM peak | $/ns | vs the L4: speed, $/ns |
|---|---|---|---|---|---|---|---|
| — (64 AMD vCPU, 16 ranks × 4 threads, the same binary CPU-only) | `c8a.16xlarge` | 3.4486 | 10.228 | — | — | 8.0921 | 1.16×, 3.05× |
| L4 | `g6.2xlarge` | 0.9776 | 8.852 | 61% | 1,064 MiB | **2.6505** | — |
| L40S | `g6e.2xlarge` | 2.2421 | 13.307 | 41% | 1,343 MiB | 4.0438 | 1.50×, 1.53× |
| ¼ L4 (`L4-6Q` vGPU) | `g6f.2xlarge` | 0.475 | 3.052 | — | 1,061 of 6,144 MiB | 3.7353 | 0.345×, 1.41× |
| RTX PRO 6000 | `g7e.2xlarge` | 3.3631 | **24.256** | 34.5% | 1,433 MiB | 3.3276 | 2.74×, 1.26× |
| H100 (16 vCPU, 16 threads) | `p5.4xlarge`, Spot | 4.8312 (6.88 on demand) | **14.635** | 50% | 1,439 MiB | 7.9227 (11.2825 on demand) | 1.65×, 2.99× (4.26×) |

- **The L4 is the cheapest benchRIB nanosecond, and a 64-vCPU CPU box is faster than it.** The c8a.16xlarge
  runs 1.16× the L4's rate for 3.05× its cost per ns. The CPU leg is the same `gmx_mpi` as every GPU row,
  so this is `same-binary`; md.log confirms 16 MPI processes × 4 OpenMP threads.
- **No size here makes the L40S the cheaper GROMACS ns:** 1.25×, 2.05× and 1.53× the L4's $/ns at S, M and L.
  With the update on the CPU, the 8-vCPU host is part of every step, and tach reads the L40S as `starved`
  (below).
- **The RTX PRO 6000 is the fastest benchRIB, on an 8-vCPU host:** 24.256 ns/day, 2.74× the L4, 1.82× the L40S and
  1.66× the H100, at 1.26× the L4's $/ns. Of the bigger cards it comes closest to the L4 per ns, and it is the only
  GPU here faster than the 64-vCPU CPU box by more than 1.5× (2.37×).
- **The H100 is the dearest benchRIB nanosecond:** 14.635 ns/day, 1.10× the L40S, at 2.99× the
  L4's $/ns on Spot and 4.26× at the on-demand rate, where it also costs more per ns than the 64-vCPU CPU box
  ($11.28 against $8.09). It ran 16 threads on its 16 vCPUs, so its host is twice the .2xlarge cards'; tach
  still reads it `starved`, its SMs 17% active.
- **The quarter-L4 has no memory wall at this size.** benchRIB peaks at 1,061 MiB on its 6 GiB, as on the full
  L4 (1,064). The pre-registered out-of-memory outcome did not occur ([`b5-memory-wall`](record.toml)). It runs
  0.345× the L4 for 0.49× its price, so 1.41× its $/ns: closer than at S (2.09×) and M (1.98×), and still
  cheaper per ns than the 64-vCPU CPU leg (0.46×).
- `utilization.gpu` on the vGPU is not a busy fraction (plateau rule 0, mean 21.6%), as in B2, so that row has
  no plateau.

**tach v0.1.3 (`--profile hpc`), sliced to each run's window ([`tach_slice.py`](tach_slice.py)):**

| card | sm_active | sm_occupancy | fp32_active | dram_active | power | container verdict |
|---|---|---|---|---|---|---|
| L4 | 0.376 | 0.288 | 0.100 | 0.189 | 58.9 W | `oversized memory` |
| L40S | 0.166 | 0.125 | 0.047 | 0.047 | 119.5 W | `underutilized; oversized memory` (`starved`, `memory_headroom`) |
| ¼ L4 | — | — | — | — | — | `oversized memory; device-level only` (`dcp` false, energy `none`) |
| RTX PRO 6000 | 0.151 | 0.084 | 0.045 | 0.031 | 161.3 W | `underutilized; oversized memory` (`starved`, `fp64_unused`, `memory_headroom`) |
| H100 | 0.172 | 0.102 | 0.058 | 0.031 | 194.8 W | `underutilized; oversized memory` (`starved`, `fp64_unused`, `memory_headroom`) |

The big cards' SMs are 15–17% active over the benchRIB run: a 2.1M-atom system with the update on the host leaves
them waiting on it. All three read `starved`, the H100 with twice the host threads too. That is why the cards that
run Amber and OpenMM 3.3–6.3× the L4 at this size are 1.50–2.74× here, and why the L4 stays the cheapest GROMACS ns.

### Size moves the crossover for Amber and OpenMM, not for GROMACS

The cheapest nanosecond at each size, one job per card, at on-demand rates. The H100's Spot rate is in brackets; it
never changes the order. S and M are B2's rows; L and XL are B5's.

| code | S (21–24k atoms) | M (82–92k) | L (409k–2.1M) | XL (1.07M) |
|---|---|---|---|---|
| GROMACS | L4 $0.0304 | L4 $0.1453 | L4 $2.6505 (benchRIB; next RTX PRO 6000 $3.3276, 64-vCPU CPU $8.0921) | — |
| Amber | L4 $0.0263 | L4 $0.0830 (L40S $0.0890) | **L40S** $0.2852 (RTX PRO 6000 $0.2911, L4 $0.4112) | **RTX PRO 6000** $0.6990 (L40S $0.7565, L4 $1.2689, H100 $1.7660 [Spot $1.2401]) |
| OpenMM | L4 $0.0203 | **RTX PRO 6000** $0.0826 (L40S $0.0853, L4 $0.0920) | — | **RTX PRO 6000** $0.7147 (L40S $0.7852, L4 $1.3110, H100 $2.3572 [Spot $1.6553]) |

**Utilisation rising with size moves the crossover only where the code can use the bigger card.** Amber and
OpenMM hold every card at 95–100% at L and XL, and the bigger cards' speed multiple over the L4 grows from 1.3–2.0×
at S to 3.8–6.3× at XL, so the premium per hour buys more than it costs from ~90k atoms (OpenMM) or ~400k (Amber).
GROMACS at M and L runs its update on the 8-vCPU host (the GPU update is refused for both topologies), so the
bigger cards wait on it: their plateaus fall to 34–50% and tach reads them `starved`. Memory never binds an MD job
here: STMV peaks at 4.1 GB and benchRIB at 1.4 GB, so even the quarter-L4's 6 GiB holds benchRIB.

### Acquisition and spend

All four watches were armed at 00:53Z on 2026-12-24 ([`watch-b5/arm.txt`](results/watch-b5/arm.txt), dry runs and
derived configs beside it). Every landing self-terminated, every group cancelled its other members, and no watch is
left armed. The match history and the groups' status were exported before teardown ([`watch-b5/`](results/watch-b5/)).

| leg | card | watch | landed | where | EC2 window | $ |
|---|---|---|---|---|---|---|
| canary (`task run`) | — | — | placed first try | us-west-2c | 628 s | 0.1504 |
| CPU legs (`task run`) | — | — | placed first try | us-west-2d | 929 s | 0.8899 |
| L4 (`task run`) | L4, `g6.2xlarge` | — | placed first try | us-west-2d | 2,130 s | 0.5784 |
| `b5-g6f` | ¼ L4 | group `cookbook-125-b5-g6f`, 3 regions | 1 min after arming | us-east-2a | 1,296 s | 0.1710 |
| `b5-l40s` | L40S | `w-8a7ce897`, us-west-2 | 7 min after arming | us-west-2c | 1,183 s | 0.7368 |
| `b5-h100` | H100, `p5.4xlarge` | group `cookbook-125-b5-h100`, 6 members | **Spot**, 3 min after the group gained its east members, after 1 h of us-west-2 refusals (on-demand and Spot) | us-east-2b | 1,908 s | 2.5605 at $4.8312/hr Spot (3.6464 at on-demand) |
| `b5-rtx6000` | RTX PRO 6000 | group `cookbook-125-b5-rtx6000`, 3 regions | 1 h 35 min after arming | us-west-2d | 860 s | 0.8034 |

**Spend: $5.8904 compute of the $21.30 ceiling**, plus about $0.25 of inter-region transfer for the two east
landings, which staged 2.73 GB (`g6f`) and 9.6 GB (H100) from the us-west-2 bucket
([`b5-billed-windows.txt`](results/b5-billed-windows.txt)). Scott approved cross-region members for the H100 after its
us-west-2 pair had found nothing for an hour. The four east members joined the existing group at 01:53Z, so one
landing still won. No B5 leg went unrun, so there is no no-capacity row.
