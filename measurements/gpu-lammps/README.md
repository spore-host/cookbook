# LAMMPS on GPUs: conda-forge's KOKKOS CUDA build of the recipe's 22 Jul 2025 release

> **On the recipe's 128,000-atom rhodopsin, one L4 runs LAMMPS' KOKKOS CUDA build at 3.790 ns/day,
> slower than the same version's CPU build on 16 Zen 5 cores (4.296), and at $8.38 per ns against
> $4.82.** The GPU reproduces the CPU's step-0 energies to 1.204e-12 in every term and upstream's
> committed reference to 2.89e-05. It ran only after `cuda-cudart` was added to the env and KOKKOS was
> given half neighbour lists, and its KOKKOS kernels are compiled for compute capability 5.0. The L40S
> (placed by a hosted lagotto watch) runs 7.466 ns/day, 1.74× the CPU build, and still costs more per ns
> ($7.207 against $4.82). The RTX PRO 6000 (a cross-region watch, us-east-2) runs 9.458 ns/day at $8.534:
> faster again, and dearer per ns than the L40S.
>
> **B5 (2026-12-24): the H100 runs 11.909 ns/day, the fastest card, at $9.74 per ns on Spot. The CPU build stays the
> cheapest.** tach counts its FP64 pipe at 0.029: KOKKOS double is not FP64-bound. Its finding, `fp64_unmeasured`,
> is wrong on a card that counts FP64.

## December 2026, B4 (#125)

The build is conda-forge `lammps-2025.07.22-cuda129_py314_h1d14a1a_mpi_openmpi_6`, the recipe's
version and MPI flavour with KOKKOS on CUDA (`KOKKOS package API: CUDA Serial`, double precision,
Kokkos 4.6.2). It is installed offline from its own lock,
[`md-f7ed8789d24e-cuda129-lammps`](../../envs-x86_64/md-f7ed8789d24e-cuda129-lammps.linux-64.lock):
252 packages, 188 identical to the recipe's CPU twin, LAMMPS the same version and feedstock build
number (6). It cannot share the GROMACS CUDA lock ([gpu-gromacs](../gpu-gromacs/README.md) B1). Every
GPU task is a host command on the B2 template ([`b2_host.sh`](../gpu-gromacs/b2_host.sh); spawn#1758)
that runs the pinned micromamba image under `docker run --privileged --gpus all`. The workload is
[`b4_lmp.sh`](b4_lmp.sh), with its step-0 checks in [`b4_lmp_check.py`](b4_lmp_check.py). It uses the
[lammps recipe](../../recipes/lammps/README.md)'s deck, verbatim. 2026-12-20 (UTC), spawn 0.179.0,
us-west-2, on-demand, DLAMI `ami-08fbb02d44c187ac9`, driver 620.70.10.

### Getting KOKKOS to run: three attempts and a diagnostic on the L4

| attempt | what happened | evidence |
|---|---|---|
| a1 | `lmp` does not load: `error while loading shared libraries: libcudart.so.12: cannot open shared object file` | `results/b4-l4-a1/` |
| a2 | `cuda-cudart` 12.9.79 added to the lock (`lock_env_x86.py --add`). KOKKOS starts, warns `running kernels compiled for compute capability 5.0 on device with compute capability 8.9`, JITs for 130 s, then aborts in Verlet setup: `cudaDeviceSynchronize() error( cudaErrorIllegalAddress): an illegal memory access was encountered`, in `AtomKokkos::map_set_device` | `results/b4-l4-a2/` |
| diag | [`b4_lmp_diag.sh`](b4_lmp_diag.sh), four KOKKOS runs on the same card. `bench/in.lj` runs (100 steps, 0.21 s). The recipe's deck without the canary's `atom_modify map hash` stops at input: `ERROR: Dihedral_style charmm/kk requires half neighbor list`. The same with `map array`. With `map hash` and `CUDA_LAUNCH_BLOCKING=1`, the same illegal address in `map_set_device` | `results/b4-l4diag/` |
| a3 | `-pk kokkos newton on neigh half` (the package's documented half-list form) and no `atom_modify map` line: **pass** | `results/b4-l4/` |

So KOKKOS runs on the L4 despite the build's compute-capability-5.0 code. What stopped it was the
package's missing run dependency, a deck setting that KOKKOS on the GPU rejects (`map hash`), and the
GPU's default full neighbour list, which `dihedral_style charmm/kk` refuses. The first JIT costs 43.3 s
of the canary's process (5.5 s warm, with the cache kept across the task's invocations).

**Root causes, read from the package (not filed):**

- **The CUDA runtime is linked but not declared.** `liblammps.so.0` links `libcudart.so.12` and
  `libcuda.so.1`. The feedstock's `meta.yaml` has no `cuda-cudart-dev` in `host:`, so nothing
  run-exports `cuda-cudart`, and a solved env cannot load the binary.
- **KOKKOS is compiled for one old architecture.** `Kokkos_OPT_ARGS=-DKokkos_ARCH_MAXWELL50=ON` for
  CUDA 12 (`meta.yaml`), so every current card runs `compute_50` PTX through the driver's JIT.
- **No cuFFT.** `WARNING: Using default KISS FFT with Kokkos GPU backends may give suboptimal
  performance`: PPPM's FFTs run in KOKKOS' KISS FFT.
- `atom_modify map hash` under KOKKOS on the GPU aborts as above. That may be the compute-capability-5.0
  code or LAMMPS itself; this run cannot tell which.

### The checks on the L4 — `results/b4-l4/`

`g6.4xlarge` (the same L4; `g6.2xlarge` was refused), us-west-2c. KOKKOS on 1 GPU, 1 MPI rank:

| check | assertion | observed |
|---|---|---|
| the build | the lock's lammps cuda129 build, `lmp -h` loads | `cuda129_py314_h1d14a1a_mpi_openmpi_6`; `KOKKOS package API: CUDA Serial`, `precision: double` |
| offload | LAMMPS' own log: `KOKKOS mode … enabled`, `will use up to 1 GPU(s) per node`, `pair lj/charmm/coul/long/kk` with `kokkos_device` lists | all three |
| **upstream's committed reference** | step 0 of the 32,000-atom system on the GPU, every term within 1e-4 of `bench/log.15Jul25.rhodo.fixed.g++.1`; PPPM `grid = 25 32 32`, `G = 0.24883488` ([lammps-real](../lammps-real/README.md)'s identity) | 2.89e-05; both PPPM parameters |
| **GPU vs CPU, same binary** | the recipe's 128,000 atoms at step 0, KOKKOS on the GPU vs the binary's plain CPU styles on the same box, every term, < 1e-8 relative (the plan's bound: double precision) | **1.204e-12** (`E_vdwl`) |
| its control | the CPU styles at PPPM accuracy 1e-5 instead of 1e-4 must move some term past 1e-8 | 2.240e-01 (`E_coul`) |
| GPU vs the CPU twin | the 32,000-atom system at step 0 vs lammps-real's AMD values (the CPU build, 10 decimals), < 1e-8 | 6.531e-13 |
| the recipe's deck | 128,000 atoms, 1000 steps, ranks as launched (1), final T 280–330 K (a path band) | 128000, 1000, 1, 299.8249 K |
| timed run | the same deck at 7,000 steps; ≥ 60 s window, 0 NVML errors | 7000 steps, 328 samples over 327.8 s |

The CPU reference on this box ran on **one** rank, not the box's 16: GNU `nproc` honours
`OMP_NUM_THREADS`, which the script had already set to 1. A fixed point does not depend on the rank
count, and the c8a run below has 16 ranks. `pair_modify table 0` is reported: it moves `Press` by
2.287e-05 on the CPU, and the GPU agrees with the CPU at table 0 to 1.513e-12.

### The card ladder: the L4, the L40S through a watch, the RTX PRO 6000 through a cross-region watch

| card | instance | ns/day | plateau | HBM peak | $/hr | $/ns |
|---|---|---|---|---|---|---|
| L4 | `g6.4xlarge` | 3.790 | 94% | 1,050 MiB (5% of 23,034) | 1.3232 | 8.379 |
| L40S | `g6e.2xlarge` | **7.466** | 88.0% | 1,461 MiB (3% of 46,068) | 2.2421 | **7.207** |
| RTX PRO 6000 | `g7e.2xlarge`, us-east-2c | **9.458** | 89% | 1,721 MiB (2% of 97,887) | 3.3631 | 8.534 |

The L40S and RTX PRO 6000 tasks carried both codes
([`b4-l40s.task.json`](../gpu-pytorch/b4-l40s.task.json), [`b4-rtx6000.task.json`](../gpu-pytorch/b4-rtx6000.task.json)),
at the L4's 7,000 steps, so that they can go to a lagotto watch unchanged. On the L4 the timed run
spends 74% of its loop in `Pair`, 14% in `Kspace` and 5% in `Neigh`, on one host core (avg_cores 1.00). The 7,000 steps
come from the L4's own 1000-step rate (3.859 ns/day × 300 s, rounded up), so a card up to 5.4× faster
still has a window over 60 s. The $/ns uses the rate spawn printed for `g6.4xlarge`.

**The L40S, `results/b4-l40s/`.** Its watch ([`b4w-l40s.lagotto.yaml`](../gpu-pytorch/b4w-l40s.lagotto.yaml),
on the launch path in [gpu-gromacs](../gpu-gromacs/README.md#hosted-lagotto-watches-for-the-capacity-blocked-legs-125-2026-12-20))
was refused 35 times and landed at 02:57:54Z on 2026-12-21 in us-west-2a, 3 h 0 min after arming. The
LAMMPS leg passed (`status: PASS`). The PyTorch leg in the same task failed its SVD identity
([gpu-pytorch](../gpu-pytorch/README.md)). The instance terminated itself. Every check above holds on
the L40S:

| check | L40S |
|---|---|
| upstream's committed reference, step 0 of the 32,000 atoms, < 1e-4 | 2.89e-05; PPPM grid 25 32 32, G 0.24883488 |
| GPU vs CPU, same binary, 128,000 atoms at step 0, < 1e-8 | **2.997e-12** (PotEng) |
| its control (PPPM 1e-5 vs 1e-4, CPU styles), > 1e-8 | 2.240e-01 (E_coul) |
| GPU vs lammps-real's AMD values, 32,000 atoms, < 1e-8 | 6.531e-13 |
| the recipe's deck | 128000, 1000, 1, 300.1657 K |
| timed run | 7000 steps, 171 samples over 170.1 s, 300.8964 K |

The L40S is 1.97× the L4 and 14% cheaper per ns, so for LAMMPS the bigger card is the cheaper GPU
nanosecond. Both are dearer than the CPU twin. The loop is 62% `Pair`, 24% `Kspace` and 5% `Neigh`, so
the FFT's share grows on the faster card (KISS FFT, no cuFFT). The kernels are still compute
capability 5.0 code on an 8.9 card. The task, both codes, billed 855 s, **$0.5325** at $2.24208/hr
([`billed-windows.txt`](results/billed-windows.txt)); B4 has now spent $1.9890 of $7.20.

**The RTX PRO 6000, `results/b4-rtx6000/`.** us-west-2 refused it for 48 hours (530 polls to
2026-12-22T20:07Z). It then went to a cross-region watch group with one member each in us-west-2,
us-east-1 and us-east-2
([gpu-gromacs](../gpu-gromacs/README.md#cross-region-watch-groups-the-rtx-pro-6000-and-the-quarter-l4-125-2026-12-22)).
It landed in us-east-2c at 23:13:24Z on 2026-12-22, on the 32nd poll. Staging read the us-west-2 bucket
cross-region. The LAMMPS leg passed (`status: PASS`), and every check above held again: upstream's
reference 2.89e-05, GPU vs CPU **2.997e-12**, the control 2.240e-01, the AMD values 6.531e-13, and the
recipe's deck at 300.6994 K. The timed run took 7000 steps, 135 samples over 134.8 s, at 299.2914 K.

The card runs 2.50× the L4 and 1.27× the L40S, but costs 1.18× the L40S per ns ($8.534 against $7.207),
so the L40S stays the cheapest GPU nanosecond for LAMMPS. The CPU twin ($4.82) beats all three cards.
The loop is 65% `Pair`, 20% `Kspace` and 5% `Neigh`. KOKKOS warns of compute capability 5.0 kernels on
a 12.0 device, so this card too runs PTX that the driver JIT-compiles. tach (`hpc`) gave
`FP64 need unknown on this GPU; oversized memory`: `sm_active` 0.511, `sm_occupancy` 0.128, busy
fraction 0.949, `fb_used` peak 1,720 MiB. The task, both codes, billed 1,060 s, **$0.9902**. B4 has now
spent $2.9792 of $7.20.

### CPU legs on `c8a.4xlarge` — `results/b4-c8a/`, `results/b4-c8a-twin/`

**The same binary does not run without a GPU.** On `c8a.4xlarge`: `lmp: error while loading shared
libraries: libcuda.so.1: cannot open shared object file`. `libcuda.so.1` is the NVIDIA driver's
library, which the DLAMI provides and a CPU box does not, so the CPU leg is the recipe's CPU twin
(`md-f7ed8789d24e`, `cpu_py314_h0d75907_mpi_openmpi_6`): **same version, other build**.

| box | build | ranks | ns/day (7,000 steps) | $/hr | $/ns |
|---|---|---|---|---|---|
| L4, `g6.4xlarge` | cuda129, KOKKOS | 1 + 1 GPU | 3.790 | 1.3232 | 8.379 |
| `c8a.4xlarge` | the CPU twin | 16 | **4.296** | 0.8622 | **4.817** |

**On this workload the L4 is 0.88× the same version on 16 Zen 5 cores, at 1.74× the cost per ns.**
For scale, the recipe's Graviton4 `c8g.4xlarge` runs 3.656 ns/day at 16 ranks. The twin's run held
every recipe check: 16 MPI tasks from LAMMPS' own count, 128,000 atoms, 1000 steps and a final
299.9369 K. It also held upstream's reference (2.89e-05) and agreed with lammps-real's values to
1.414e-13. **Against the GPU, 128,000 atoms at step 0, every term agrees to 2.690e-12**, computed from the
two committed `s0-values.tsv`. That is the same-version-other-build fixed point.

The first c8a task ran the twin on one rank (the `nproc` bug above). Its 1000-step deck took 516.6 s,
and the cost limit stopped the task at $0.45. Its CUDA-binary leg is the load failure quoted above, and
its single-rank checks are kept in `results/b4-c8a/`.

### tach (DCGM) — `results/*/tach/`, `results/*/tach-canary/`

[tach](https://github.com/scttfrdmn/tach) v0.1.2 (release binary, sha256 `3f620de4…`, attestation
verified) ran on the host around each timed window ([`b4_host.sh`](../gpu-pytorch/b4_host.sh)). The
container marks the window's start and end, and the host wraps a wait on those marks. One docker run
carries several configurations, so tach wraps each configuration rather than the whole docker run. The
DLAMI ships DCGM 4.8.0, which tach has not validated (tach#76), so every GPU box first ran the
maintainer's canary: `dcgmi --version`,
`dcgmi profile -l -i 0`, a raw 5-sample `dcgmi dmon` and `tach --profile hpc -- sleep 30`. On the L4 it
gave 31 rows, `dcp: true` and `sample_coverage` 1. `unsupported_fields` listed `fp64_active`,
`tensor_imma_active` and `tensor_hmma_active`, and the raw dmon with those fields answered `Error
setting watches. Result: -6: Feature not supported`. The L40S box did not repeat the canary: it had
already run on that card type's first landing ([gpu-openmm](../gpu-openmm/README.md), the same three
fields unsupported), one canary per card ([`b4_watch.sh`](../gpu-pytorch/b4_watch.sh)).

| window | verdict, findings | busy_fraction | sm_active | sm_occupancy | dram_active | fp32 / fp64 / tensor | fb_used peak | coverage, gaps | energy | per ns |
|---|---|---|---|---|---|---|---|---|---|---|
| L4 timed, 7,000 steps | `FP64 need unknown on this GPU; oversized memory`; `fp64_unmeasured`, `memory_headroom` | 0.973 | 0.802 | 0.305 | 0.051 | 0 / unsupported / 0 | 1,050 MiB | 1, none | 23,046.949 J | $8.597, 1,646,211 J |
| L4 recipe deck, 1000 steps | the same | 0.852 | 0.692 | 0.263 | 0.047 | 0 / unsupported / 0 | 1,044 MiB | 1, none | 3,301.482 J | — |
| L40S timed, 7,000 steps | the same | 0.959 | 0.617 | 0.219 | 0.031 | 0 / unsupported / 0 | 1,460 MiB | 1, none | 25,299.039 J | $7.568, 1,807,074 J |
| L40S recipe deck, 1000 steps | the same | 0.774 | 0.490 | 0.173 | 0.026 | 0 / unsupported / 0 | 1,456 MiB | 1, none | 3,929.137 J | $9.184 |

The SMs are busy (0.80 on the L4, 0.62 on the L40S) with no FP32 or tensor activity and almost no DRAM traffic. That is a
double-precision code on an FP64-poor card. Neither Ada card can count FP64 work, so tach says `fp64_unmeasured` rather than `fp64_required`. (B5's H100, which does count it, puts the FP64 pipe at 0.029 under 0.55 SM activity, so most of that busy time is not FP64 arithmetic: [below](#b5-125-2026-12-24-the-h100-and-tachs-fp64-reading).) It does not say `fp64_unused`, which would be a tach bug on this double-precision code. tach's per-ns figure
($8.597) times the whole tool window. The table's $8.379 uses LAMMPS' own loop time. The diagnostic's
four short windows read `starved`, as JIT-then-stop runs should. a2 died before its first window. The 1000-step
window was not annotated with its work: the script wrote it under the wrong name, which was fixed for
the card runs.

### Acquisition and spend

| task | spec | outcome | EC2 window | $ |
|---|---|---|---|---|
| a1, `g6.4xlarge` | [`b4-l4.task.json`](b4-l4.task.json), with the lock before `--add cuda-cudart` | failed: `libcudart.so.12` | 177 s | 0.0651 |
| a2, `g6.4xlarge` | the same, cudart added, the canary's `map hash` deck | failed: illegal address | 299 s | 0.1099 |
| diag, `g6.4xlarge` | [`b4-l4diag.task.json`](b4-l4diag.task.json) | diagnostic | 360 s | 0.1323 |
| a3, `g6.4xlarge` | [`b4-l4.task.json`](b4-l4.task.json) | **pass** | 658 s | 0.2419 |
| c8a a1 | [`b4-c8a.task.json`](b4-c8a.task.json) | killed at its cost limit (one-rank twin) | 1,879 s | 0.4500 |
| c8a twin | [`b4-c8a-twin.task.json`](b4-c8a-twin.task.json) | **pass** | 448 s | 0.1073 |
| L4 on `g6.2xlarge`; L40S, RTX PRO 6000 | `b4-l4.task.json`; the two card tasks | no capacity: 2 placements; 10 | — | 0 |
| RTX PRO 6000 + PyTorch, `g7e.2xlarge`, us-east-2c | `b4-rtx6000.task.json`, a cross-region watch group | **pass** (PyTorch: identities fail) | 1,060 s | 0.9902 (both codes) |

LAMMPS' share is **$1.1065**. All of B4, both codes, cost $1.4565 of its $7.20 ceiling. a1 and a2 ran
earlier versions of `b4_lmp.sh`. Their pins are in each one's `as-run-pins.txt`. a1 predates tach and
never reached the GPU. Each pass's outputs are in the bucket: 67 objects for a3 and 36 for the twin,
listed in each `bucket-listing.txt`. The first c8a task also staged `data.rhodo` out again through the
deck's symlink. Later runs remove the link.

The windows are in [`billed-windows.txt`](results/billed-windows.txt) and the refusals in
[`no-capacity.txt`](results/no-capacity.txt).

## B5 (#125, 2026-12-24): the H100, and tach's FP64 reading

B4's deck and steps on the H100 (`p5.4xlarge`, 16 vCPU), carried by the B5 H100 leg
([`b5-h100.task.json`](../gpu-gromacs/b5-h100.task.json)), unchanged [`b4_lmp.sh`](b4_lmp.sh). A cross-region watch
group landed it on Spot in us-east-2b ([gpu-gromacs](../gpu-gromacs/README.md#b5-125-2026-12-24-benchrib-the-large-size-on-five-cards-and-a-64-vcpu-cpu-leg)),
so staging read the us-west-2 bucket cross-region. Every B4 check passed (`status: PASS`): the KOKKOS canary,
the step-0 energies against the CPU styles, upstream's reference, the recipe deck and the timed run.

| card | instance | ns/day (7,000 steps) | plateau | HBM peak | $/hr | $/ns |
|---|---|---|---|---|---|---|
| H100 | `p5.4xlarge`, Spot, us-east-2b | **11.909** | 79% | 1,631 MiB (2% of 81,559) | 4.8312 Spot (6.88 on demand) | 9.736 (13.865 on demand) |

- **The fastest card, and still not the cheapest LAMMPS ns.** 3.14× the L4 and 1.60× the L40S, but $9.74 per ns
  on Spot and $13.87 on demand, against the L40S's $7.207 and the c8a CPU twin's $4.817, which stays the cheapest.
  The loop is Pair 47.49%, Kspace 35.93%, Neigh 4.70% on one host core.
- **tach (v0.1.3, `--profile hpc`) over the timed window reads `FP64 need unknown on this GPU; oversized memory`**
  (`fp64_unmeasured`, `memory_headroom`): busy-sample `sm_active` 0.554, `sm_occupancy` 0.145, `fp64_active` 0.029,
  `fp32_active` 0, `tensor_active` 0, DRAM 0.013. tach#50 expected `fp64_required` from `fp64_active` here. **It did
  not fire, and that is the measurement:** the FP64 pipe is counted on the H100 and KOKKOS double keeps it 3% busy,
  under the 0.05 threshold.
- **The finding it gave instead is a tach bug, by tach#50's own rule.** `fp64_unmeasured` should mean FP64 cannot
  be observed on this GPU, and its text says so ("this GPU's counters do not show FP64 work"). On an H100 that is
  false. In tach v0.1.3, `summary.go:273` sets the condition from busy SMs and idle pipes without asking whether
  `fp64_active` is supported. The same flag also suppresses `low_occupancy` (`summary.go:312`), whose condition
  this window meets (`sm_active` ≥ 0.50, occupancy < 0.25, no pipe ≥ 0.40). So the reading that fits the counters,
  a low-occupancy kernel mix with the FP64 pipe lightly used, is the one tach did not print. This is a recorded
  fail ([`b5-tach-fp64-lammps`](record.toml), [`tach50/smoke-check.txt`](../gpu-pytorch/results/b5-h100/tach50/smoke-check.txt)).
  The real FP64 case, Amber DPFP, read `fp64_required` from `fp64_active` 0.434 on the same box
  ([gpu-amber](../gpu-amber/README.md)).
- **Read across cards, the FP64 counter measures FP64 work (tach#89, tach#90).** On a 1:64 part `fp64_active` is a
  fraction of a full-rate pipe, not of the card's own FP64 units: tach's saturating FP64 kernel reads 1/64 on an RTX
  5090, the RTX PRO 6000's GB202 silicon. So B4's RTX PRO 6000 reading, 0.00595, puts its FP64 units ~38% busy:
  a partial limit, not a saturating one, as the L4 → L40S step (1.97×, against ~3× in FP64 peak) also suggests. The
  deck fixes the FP64 work per ns, so the cards must agree on it: the RTX PRO 6000's reading implies ≈0.7 TFLOP/s at
  9.458 ns/day, and the H100's 0.029 implies ≈0.8 at that rate if it is a fraction of the H100's own ≈34 TFLOP/s
  pipe, ≈1.5 if its counter tops out at 0.5. This favours own-pipe on the H100 but does not measure it: it rests
  on datasheet clocks and equal FP64 instruction counts on sm_90 and sm_120.

