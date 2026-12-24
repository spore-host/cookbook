# Amber `pmemd.cuda` on L4 and L40S: saturated compute, idle memory, and a 36-second cold start

> **On an 18,310-atom TIP3P box, a 250,000-step run held 91% GPU utilisation on an L4 (544.62
> ns/day) and 88% on an L40S (768.51), using 386 MB of 23,034 and 653 MB of 46,068.** The first
> run on a fresh instance spends 36 s before the GPU does anything. The second starts in 1 s.
>
> **December (B2, #125): Amber 26 rebuilt with MPI and CUDA passes its own CUDA test suite by its
> own rules, runs the Amber20 suite's JAC at 891.53 ns/day on an L4 ($0.0263/ns) and 1294.68 on an
> RTX PRO 4500 ($0.0467/ns), packs 33% more onto one L4 from a 92% plateau, and starts cold in 3 s.**
> With FactorIX's PME grid pinned, DPFP on the L4 equals `pmemd.MPI` in every digit (the follow-up).
>
> **B5 (2026-12-24): at Cellulose (409k atoms) and STMV (1.07M) the bigger cards become the cheaper nanosecond.**
> The L40S's $/ns falls from 1.76× the L4's at JAC to 0.60× at STMV, and the RTX PRO 6000 runs STMV at 115.48 ns/day
> for $0.6990, the cheapest. The H100 is not the cheapest even on Spot, but it runs DPFP at 0.42× its SPFP rate, and
> tach reads that as FP64-bound.

Amber 26 `pmemd.cuda_SPFP`, built from Scott's licensed source in `nvidia/cuda:12.8.1-devel` and
run natively on the Deep Learning Base OSS Nvidia Driver AMI (Amazon Linux 2023), through `spawn
launch`, because the build runs natively rather than in a container (`spawn task run` gained GPU
support the day before, in spawn 0.111.0, spawn#601). 2026-09-18. The data behind [Do you need a GPU, and which
one](../../patterns/gpu-tradeoff.md). The licensed build is not redistributable, so it stays in the
private bucket. Its numbers are publishable.

Workload ([`md.in`](md.in)): 25,000 steps (250,000 for the long run), dt 2 fs, PME, 10 Å cut,
SHAKE, Langevin at 300 K, built with `tleap`. Inputs, not committed (`inputs/amber/` in the
bucket): `sys.prmtop` sha256 `1be2c133d6f0b6b6c5936c77af6ad20322139714ae3d1c58c17791ae60792bab`,
`sys.rst7` `6579ae10c7adf4506dd2bb5cf4e8168d69210d35d8024c179341f3161c33f604`.

## Cold, warm, long — `results/g6-firm/` (L4) and `results/g6e-firm/` (L40S)

[`amber_firm.sh`](amber_firm.sh) runs three phases on one fresh instance:

| card | phase | steps | ns/day | wall, measured / Amber's | to first GPU activity | active samples, mean | peak mem |
|---|---|---|---|---|---|---|---|
| L4 | cold | 25,000 | 556.24 | 56.8 / 16 s | **36 s** | 8, 83% | 386 MB |
| L4 | warm | 25,000 | 553.69 | 8.3 / 8 s | **1 s** | 8, 91% | 386 MB |
| L4 | **long** | 250,000 | **544.62** | 79.8 / 80 s | 0 s | 80, **91%** (peak 92) | 386 MB |
| L40S | cold | 25,000 | 770.67 | 58.3 / 14 s | 34 s | 5, 88% | 653 MB |
| L40S | warm | 25,000 | 762.24 | 6.2 / 7 s | 1 s | 6, 88% | 653 MB |
| L40S | **long** | 250,000 | **768.51** | 56.7 / 56 s | 0 s | 57, **88%** (peak 89) | 653 MB |

`~/.nv/ComputeCache` is absent before the cold run and 68K after it, so some JIT ran. But the
build configured native code for the L4's SM8.9 (`Configuring for SM7.0 … SM8.9, SM9.0, SM10.0 and
SM12.0`, `runs/amber/build.log`), so the 36 s is not a missing cubin, and its cause is not
established. A root volume restored lazily from its snapshot, paid on the first read of the CUDA
libraries, is another candidate. In the long runs every
sample after the first is at or above 90% (L4) or 86% (L40S). The plateau is unambiguous there, as
it is not in the short runs.

On memory, 386 / 23,034 MB is **1.68%** of the L4, and 653 / 46,068 MB is **1.42%** of the L40S.

## The run that looked fine — `results/g6n1/` vs `results/g6n2/`

| run | `ntwr` | ns/day | util mean / max | compute wall |
|---|---|---|---|---|
| `g6n1` | −1 (a restart file every step) | 32.04 | 5.7 / 14% | 187.0 s |
| `g6n2` | 25000 (one at the end) | **561.25** | 9.6 / 92% | 65.7 s |

Both report `status: OK`. `g6n1` measured restart-file writes rather than the L4, and only the
utilisation shows it. The committed `md.in` (uploaded 15:54) is the fixed one: `g6n1` finished at
15:52 and `g6n2` at 15:57. `g6n2`'s 9.6% mean against seven samples at 90–92% is the startup
artifact the firm-up run then measured (Amber's own wall is 16 s of 65.7).

## The failures on the way — kept as evidence

| run | card | what failed |
|---|---|---|
| `g5b` | A10G | `missing-libs: libgfortran.so.5`. The CUDA-devel image that built the binary does not run it |
| `g6` | L4 | `libemil.so: cannot open shared object file`. The build's RPATH is absolute |
| `g6d` | L4 | `No space left on device` with the root volume at 75G/75G, from the `ntwr=-1` restart writes |

**Not captured:** driver version, the A10G and H100 results (an A10G `cfg/amber_g5.yaml` and two
`cfg/amberbig_p5_*.yaml` watches exist, but no p5 result prefix does), and the build itself.
`runs/amber/build.log` and `build3.log` stay in the bucket, because they are compile output of
licensed source. Scripts: `amber_measure.sh` (container runs), `amber_measure_native.sh` (`g6n*`),
`amber_firm.sh` (firm-up). Artifacts copied verbatim from
`s3://cookbook-942542972736-us-west-2/{runs,inputs}/amber/`.

## December 2026, B2 (#125): Amber 26 rebuilt with MPI and CUDA, its own test suite, then the timings

**The rebuild worked first time, carries native code for every card in the plan, and passes Amber's
own CUDA test suite by the suite's own rules.** It also settles the September cold start: the
binary has a native `sm_89` cubin and no PTX at all, so a JIT cannot have been the 36 s.
2026-12-20 (UTC), spawn 0.178.0, us-west-2, on-demand.

### The build — [`b2-amber-build.task.json`](b2-amber-build.task.json), `results/b2-build/`

A host-command task on `c7a.8xlarge` (nvcc needs no GPU), [`b2_amber_build.sh`](b2_amber_build.sh)
and [`b2_amber_build_in.sh`](b2_amber_build_in.sh). The source is the same licensed `pmemd26`
tarball as September (sha256 `0478ccce…`, private bucket). It is built as root in the pinned
`nvidia/cuda:12.8.1-devel-ubuntu24.04` (`linux/amd64` `sha256:4b9ed5fa…`), because Amber 26's cmake
requires CUDA `>= 7.5` and `< 12.9` and the 20261215 DLAMI ships only CUDA 13.2–13.5.

| | |
|---|---|
| configuration | `-DMPI=TRUE -DCUDA=TRUE -DINSTALL_TESTS=TRUE -DPMEMD_ONLY=TRUE -DCOMPILER=GNU`, the rest as September ([`cmake-summary.txt`](results/b2-build/build/cmake-summary.txt)) |
| toolchain | nvcc 12.8.93, gcc and gfortran 13.3.0, cmake 3.28.3, Open MPI 4.1.6 from Ubuntu 24.04 ([`toolchain.txt`](results/b2-build/build/toolchain.txt)) |
| CPU flags | `-O3 -march=x86-64 -mtune=generic`: portable, so the tree built on Zen 4 runs on the g6 hosts' Zen 3 and on c8a ([`build-flags.txt`](results/b2-build/build/build-flags.txt)) |
| compile | `make -j32 install`, rc 0, 1,206 s; the task's EC2 window was 1,650 s, **$0.7527** |
| native code | `cuobjdump`: 37 cubins each for `sm_70, 75, 80, 86, 89, 90, 100, 120`, and **no PTX**, in all four CUDA binaries ([`cubins.txt`](results/b2-build/build/cubins.txt)) |
| tree | 2.4 GB with its `test/`, 674,597,134 B tarred, sha256 `521cc71a…`, private bucket only. `libgfortran.so.5` and `libquadmath.so.0` are copied into its `lib/` |
| runtime image | the pinned `nvidia/cuda:12.8.1-runtime-ubuntu24.04` (`sha256:828c4d87…`). `ldd` finds every library for all six binaries in it ([`runtime-check.txt`](results/b2-build/build/runtime-check.txt)). The .debs it lacks (Open MPI, tcsh, make, gawk, python3, …) were downloaded *in that image* and staged with their sha256 ([`debs.sha256`](results/b2-build/build/debs.sha256)), so every run installs them offline |

Every run mounts the tree at `/amber/pmemd26`, the path it was built for, so its absolute RPATH and
its absolute `pmemd.cuda -> /amber/pmemd26/bin/pmemd.cuda_SPFP` symlink resolve. pmemd links Amber's
own bundled BLAS and LAPACK, not OpenBLAS.

Two things went wrong, both reported:

- **The offline install of the .debs needs more than one pass.** `dpkg -i *.deb` takes the files in
  name order, so a package whose `Pre-Depends` sorts after it is refused: `gawk` (on `libmpfr6`) and
  `python3-minimal` on the first pass, `python3` (on `python3-minimal`) on the second. The suite task
  ran two passes and its `debs_offline_install` check **failed** on `python3` alone; the `python3`
  binary, gawk and csh were all present, so the suite ran. The timing tasks run three passes.
- **ambermd.org could not be reached** from the build box (`curl: (7) Failed to connect to
  ambermd.org:443`), so the task did not re-stage the Amber20 benchmark suite. Every B2 run reads the
  copy [openmm-mdanalysis-real](../openmm-mdanalysis-real/README.md) staged on AWS in October, by its
  pin (`7fee3a02…`, 74,935,770 B). That copy is now the only one this project can reach.

### Amber's own CUDA test suite on an L4 — [`b2-suite.task.json`](b2-suite.task.json), `results/b2-suite/`

Run the way the tree ships it ([`b2_amber_suite.sh`](b2_amber_suite.sh)): from `$AMBERHOME/test`,
`test_amber_cuda_serial.sh <PREC_MODEL>` with `PMEMDHOME` set, which runs `make -k test.cuda.serial2`.
Each of the 230 `Run.*` scripts under `test/cuda` diffs its output against a saved `GPU_<PREC>` file
with `dacdif`, at that test's own tolerance, and the runner counts the passes, the "possible FAILURE"
lines and the program errors. **The bound is the runner's own pass rule**, read from the script:
DPFP, which it calls the testing mode, passes only if every failure is one the tests mark as ignorable
and nothing errors. SPFP passes if failures do not outnumber passes and nothing errors, because, the
runner says, SPFP is more sensitive (it quotes about 230 passes and 90 failures as typical on sm7).

| precision | comparisons passed | possible FAILURE (ignorable) | program errors | the runner's rule | wall |
|---|---|---|---|---|---|
| **DPFP** | 325 | 8 (8) | 0 | **pass** | 323.0 s |
| **SPFP** | 199 | 134 (14) | 0 | **pass** | 235.5 s |

`g6.2xlarge`, us-west-2c, driver 620.70.10. The logs and diffs are licensed output and stay in the
private bucket. [`suite-SPFP-outcomes.txt`](results/b2-suite/amber-suite/suite-SPFP-outcomes.txt)
lists every comparison by name.

**The 120 SPFP failures that are not ignorable are all in features the timed runs do not use**, so
the Amber timing rows go ahead: thermodynamic integration (`gti` and its lambda tests, about 85 of them), virtual sites (14),
GaMD and aMD, TIP4P-Ew and TIP5P water under NPT, the middle-scheme integrator, Generalized Born,
NMR restraints on GB, constant pH and redox, and one CHARMM minimisation. The timed runs are PME, NVE,
TIP3P, SHAKE and the default integrator, and the suite's tests of exactly that pass in SPFP:
`jac/Run.jac`, every `dhfr/Run.dhfr*` variant, and the 4,096-water PME boxes, NVE included. DPFP
passes everything it does not mark ignorable.

### The first Amber run on an L4 — [`b2-l4.task.json`](b2-l4.task.json), `results/b2-l4/amber-l4/`

[`b2_amber.sh`](b2_amber.sh), in the pinned runtime image, on `g6.2xlarge` (us-west-2a). Workload:
the suite's JAC (DHFR, 23,558 atoms, the S size) and FactorIX (90,906 atoms, M), each by its own
`mdin.GPU` (NVE, 4 fs on the suite's hydrogen-mass-repartitioned topologies, SHAKE, 9 Å, PME) with
three edits: `nstlim` for the window, `ntwx=0`, and `ntwr=nstlim`. The I/O guard is asserted on every
run: exactly one restart file, no trajectory. JAC runs 550,000 steps (2.2 ns) and FactorIX 200,000
(0.8 ns), the same on every card, sized for ≥ 60 s on the fastest one.

| run | ns/day | plateau | HBM peak | window | mean T |
|---|---|---|---|---|---|
| JAC, 550,000 steps | **891.53** | 92% | 326 MiB | 213.8 s | 295.49 K |
| FactorIX, 200,000 steps | **282.54** | 96% | 532 MiB | 245.7 s | 301.44 K |
| FactorIX, 60,000 steps (the CPU leg's comparator) | 281.08 | 96% | 532 MiB | 74.7 s | 301.35 K |

Every check held: NSTEP reached, one restart and no trajectory, `CUDA Capable Devices Detected: 1`
and `CUDA Device Name: NVIDIA L4` in each mdout, the 280–330 K band (a path band), and the window.

**The 36-second cold start does not reproduce.** The task's first CUDA process was a 10,000-step JAC
run. It reached the GPU in 3 s against 1 s for the next run, and 1 s with `CUDA_CACHE_DISABLE=1`.
Amber's own wall times were 7, 4 and 4 s. With native cubins and no PTX, a JIT could not have been
the 36 s, and this route reads the tree from tmpfs and the CUDA libraries from a freshly pulled image
(2.8 GB read in 0.59 s), which takes away the lazily restored DLAMI root disk that September read them
from. Which of the two was the cause is still not separated; what is measured is that this route does
not pay it.

### MPS on the L4: Amber gains 33% at N = 3, from a 92% plateau

Per-job `nstlim` 190,000, sized from the solo rate to about 70 s, one CPU core per job:

| N | per-job ns/day | aggregate ns/day | plateau | HBM peak |
|---|---|---|---|---|
| 1 | 874.80 | 874.80 | 92% | 356 MiB |
| 2 | 544.74, 544.17 | 1088.91 | 100% | 677 MiB |
| 3 | 392.76, 383.76, 383.00 | **1159.52** | 100% | 998 MiB |
| 4 | 289.00 to 289.52 | 1157.14 | 100% | 1,318 MiB |

The plan's prediction was little gain from a 91% plateau. **It is wrong:** a second job adds 24.5%, a
third 6.5% more, and the fourth nothing. `utilization.gpu` is the fraction of time a kernel is
running, not the fraction of the card in use, so a 92% plateau is not saturation. The MPS server
started and served every job (`NEW CLIENT` once per job in each `control.log`).

### The GPU-reproduces-CPU fixed point: single points on the same bytes — `*/sp-terms.txt`

The single point is [openmm-mdanalysis-real](../openmm-mdanalysis-real/README.md)'s `sp.in` (one-step
minimisation of the restart geometry, `ntc=1, ntf=2`, 9 Å, `vdwmeth=0`), on `pmemd.cuda_SPFP`,
`pmemd.cuda_DPFP` and `pmemd.MPI` from the same tree, on the same box. The plan's bounds:
SPFP vs CPU < 1e-5, DPFP vs CPU < 1e-8, on the sum of the printed terms.

**The first try compared two methods.** At each binary's defaults, JAC agrees (SPFP 1.020e-06; DPFP
**0** — every printed digit), but FactorIX's DPFP **failed**, 3.902e-07 from the CPU. Its cause is in
the mdouts: pmemd.cuda chose a 144×84×80 PME grid where pmemd.MPI chose 144×90×80, and the whole
difference is in `EEL`. Pinning one grid needed two more L4 runs, because the two builds accept
different grids: pmemd.cuda refuses 90 (`nfft2 must be a multiple of 4 with prime factors of only
2,3,5,7`) and pmemd.MPI dies **with no message** on 84, which has a factor of 7
(`results/b2-l4sp/`, `results/b2-l4sp2/`). 144×96×80 suits both, and the RTX PRO 4500 task ran it:

| system | SPFP vs pmemd.MPI | DPFP vs pmemd.MPI | where |
|---|---|---|---|
| JAC (64³ on all three) | 1.020e-06 | 0 | L4, RTX PRO 4500 |
| FactorIX at the builds' own grids | 1.793e-06 | **FAIL: 3.902e-07** (a grid difference) | L4 |
| FactorIX, 144×96×80 pinned | **1.403e-06** | **0** | RTX PRO 4500, and the L4 in the follow-up below |

**The follow-up re-ran the grid-pinned FactorIX point on the L4** (`results/b2f-l4/`, below). DPFP
equals pmemd.MPI there too, so the L4's default-grid fail stays recorded with its cause, a grid choice,
and is not a DPFP error. **SPFP gives the same single point on every card**, in every printed digit of
every term, for JAC and for FactorIX at the default grid, as SPFP's fixed-point accumulation is meant to make it
(an integer sum does not depend on the order the card adds it in). pmemd.cuda prints `WARNING: pmemd cuda supports order = 4 only, set order = 4` for an
`order=5` input and runs at 4, so the order-5 point is CPU-only.

**The controls.** Two pre-registered controls **failed to exceed** the 1e-5 bound, which shows PME is
accurate, not that the bound sees nothing: interpolation order 4 → 5 moved the CPU's EPtot by
5.429e-07 (JAC) and 4.845e-07 (FactorIX), and a grid coarsened to 0.75× moved it 8.536e-06 and
9.239e-06. A cutoff of 8 Å instead of 9, added after those, moves it 3.179e-03 and 2.908e-03, so the
bound does detect a change of method.

**Cross-code.** `pmemd.MPI` at order 5 reproduces the committed `sander` single point of
openmm-mdanalysis-real on JAC in **every printed digit of all seven terms** (BOND 458.7319 … EEL
−91601.9738, 1-4 EEL 6697.6910). Against OpenMM's Reference platform on the same bytes, the bonded
terms agree within the plan's 1e-6: bond 1.46e-08, angle 4.08e-09, torsion 1.90e-07 on JAC, and bond
5.65e-09, angle 7.18e-09 on FactorIX. OpenMM cannot load FactorIX's torsions as Amber reads them, so there is no FactorIX torsion
comparison. [gpu-openmm](../gpu-openmm/README.md) now shows how Amber reads them: a negative periodicity
chains the next parameter types, which reproduces pmemd's `DIHED` of 11202.7843 kcal/mol exactly.

### B2 follow-up (#125): FactorIX DPFP on the L4 with the grid pinned — `results/b2f-l4/amber-b2f-l4sp/`

The single-point block of the fixed-point section above ([`b2_amber.sh`](b2_amber.sh), `A_SP=1`), run on an L4 in the OpenMM
follow-up's task ([`b2f-l4.task.json`](../gpu-openmm/b2f-l4.task.json), `g6.2xlarge`, us-west-2c,
2026-12-20, spawn 0.179.0, driver 620.70.10). pmemd.MPI ran 8 ranks on the same box, from the same tree
and the same runtime image.

| check | assertion | observed |
|---|---|---|
| **FactorIX DPFP, 144×96×80 on both binaries** | \|ΔE\|/\|E\| < 1e-8 against pmemd.MPI | **pass: 0.000e+00** (−278037.5430 on both, every printed term equal) |
| FactorIX SPFP, the same grid | < 1e-5 | 1.403e-06, the L40S's and the RTX PRO 4500's value |
| JAC DPFP and SPFP, 64³ | < 1e-8 and < 1e-5 | 0.000e+00 and 1.020e-06 |
| the registered control, cut 9 → 8 Å on pmemd.MPI | moves EPtot by more than 1e-5 | 3.179e-03 (JAC), 2.908e-03 (FactorIX) |
| FactorIX DPFP at each binary's own grid | reported, the recorded fail's cause | 3.902e-07 again: pmemd.cuda 144×84×80, pmemd.MPI 144×90×80 |

The 0.75× grid moved EPtot by 8.536e-06 and 9.239e-06 again (reported). The block took 64 s of the
task's 721 s EC2 window. The task's cost, $0.1958, is shared with OpenMM's ApoA1 rows
([gpu-openmm](../gpu-openmm/README.md)).

**The 8 Å cutoff is the registered control for every Amber single point from here on** (Scott, #125
decision 2, 2026-12-20). [`b2_amber.sh`](b2_amber.sh) asserts it: the CPU's EPtot at cut 8 Å must
move more than 1e-5 from cut 9 Å on the pinned grid. It reports the 0.75× grid without asserting it.
The two B2 controls that fell short stay recorded fails. They were registered, so they were not
dropped after the fact.

### The card ladder: L4, L40S, RTX PRO 4500 — `results/b2-l40s/`, `results/b2-rtx4500/`

In the combined card tasks ([`b2-l40s.task.json`](../gpu-gromacs/b2-l40s.task.json),
[`b2-rtx4500.task.json`](../gpu-gromacs/b2-rtx4500.task.json)), each a `.2xlarge`. Every check held, as
on the L4, including the grid-pinned single points (SPFP 1.403e-06, DPFP 0 on FactorIX on both cards).

| card | instance | JAC ns/day | plateau | $/ns | FactorIX ns/day | plateau | $/ns | HBM JAC / FactorIX |
|---|---|---|---|---|---|---|---|---|
| L4 | `g6.2xlarge` | 891.53 | 92% | **0.0263** | 282.54 | 96% | **0.0830** | 326 / 532 MiB |
| L40S | `g6e.2xlarge` | 1163.28 | 89% | 0.0463 | **604.41** | 92% | 0.0890 | 603 / 809 MiB |
| RTX PRO 4500 | `g7.2xlarge` | **1294.68** | 82% | 0.0467 | 532.77 | 88% | 0.1135 | 409 / 615 MiB |

On JAC the bigger cards are 1.30× and 1.45× faster and 76–78% dearer per ns. On FactorIX, four times
the atoms, the L40S is 2.14× the L4 and only 7% dearer per ns, and the RTX PRO 4500 1.89× and 37%
dearer: the larger system closes most of the gap, and the L4 is still the cheaper nanosecond. The RTX
PRO 6000 and the quarter-L4 `g6f` were refused in every us-west-2 zone, twice each in B2 and once more in
the follow-ups. Both landed in us-east-2 on 2026-12-22 through cross-region watch groups (below).

### The RTX PRO 6000 and the quarter-L4, through cross-region watches — `results/b2f-rtx6000/`, `results/b2f-g6f/`

Both cards were landed in us-east-2 by a lagotto watch group, with the B2 specs unchanged. Their
staging crossed regions ([gpu-gromacs](../gpu-gromacs/README.md#cross-region-watch-groups-the-rtx-pro-6000-and-the-quarter-l4-125-2026-12-22)).
Every check held on both. The grid-pinned single points were SPFP 1.020e-06 (JAC) and 1.403e-06
(FactorIX) from `pmemd.MPI`, and DPFP 0, as on the other three cards.

| card | instance | JAC ns/day | plateau | $/ns | FactorIX ns/day | plateau | $/ns | HBM JAC / FactorIX |
|---|---|---|---|---|---|---|---|---|
| RTX PRO 6000 | `g7e.2xlarge`, $3.3631/hr | **1582.51** | 79% | 0.0510 | **845.29** | 83% | 0.0955 | 755 / 961 MiB |
| ¼ L4 (`L4-6Q` vGPU) | `g6f.2xlarge`, $0.475/hr | 133.64 | — | 0.0853 | 56.33 | — | 0.2024 | 322 / 528 MiB |

- **The RTX PRO 6000** is the fastest card for both systems: 1.78× the L4 on JAC and 2.99× on
  FactorIX. The L4 is still the cheaper nanosecond, by 1.94× and 1.15×.
- **The quarter-L4** runs at 0.15× and 0.20× of the L4's speed for half the hourly price, so it costs
  3.2× and 2.4× the L4 per ns. It is still cheaper per ns than the CPU leg below.
- **The quarter-L4 has no plateau.** On a time-sliced vGPU, `utilization.gpu` reads 0% in 63% of
  samples while the run advances steadily (mean 19.8% and 21.2%), so no plateau is derived for it.
- **tach.** On the RTX PRO 6000, tach read `sm_active` 0.328 over the JAC run and 0.534 over
  FactorIX ([`slices.txt`](results/b2f-rtx6000/tach/slices.txt)). It reported fp64_unused and
  memory_headroom over the container (`fp64_active` 0.0004, FP64 units ~3% busy on this 1:64 card, where
  tach#90 makes `fp64_unused` unreliable). On the vGPU it could read only device-level fields.

### The CPU leg: pmemd.MPI from the same tree — [`b2-c8a.task.json`](b2-c8a.task.json), `results/b2-c8a/`

`c8a.4xlarge`, 16 MPI ranks, the same runtime image, mdins and step counts as the L4's comparators
(JAC 190,000 steps, the MPS N = 1 rung; FactorIX 60,000). The rank count Amber reports, `Running
AMBER/MPI version on 16 MPI task`, is asserted on both runs, as are NSTEP, the I/O guard and the band.

| system | c8a.4xlarge ns/day | $/ns | L4 ns/day (same steps) | $/ns | L4 multiple |
|---|---|---|---|---|---|
| JAC, 190,000 steps | 85.56 | 0.2419 | 874.80 | 0.0268 | **10.22×** |
| FactorIX, 60,000 steps | 19.33 | 1.0705 | 281.08 | 0.0835 | **14.54×** |

The two legs are the same version but not the same code path: pmemd.MPI computes in double precision
and picks its own PME grid, so this is `same-version-other-build`. Its single points equal pmemd.MPI's on the GPU hosts in every printed digit, on three different CPUs
(EPYC 7R13 under the L4, Xeon 6975P-C under the RTX PRO 4500, EPYC 9R45 here).

**The B2 specs' pass line.** The B2 tasks here ran with `! grep -qh '^status: FAIL'` over a glob, which passes
when no smoke check exists. The committed specs now require each leg's own `status: PASS`. That is stricter,
so nothing is re-run. The bucket shows every B2 leg wrote its smoke check, and none was a false green
([gpu-gromacs](../gpu-gromacs/README.md), `results/b2-leg-status.txt` there).

## B5 (#125, 2026-12-24): Cellulose and STMV, where the bigger card starts to pay

The suite's two large systems by their own NVE `mdin.GPU` (4 fs, SHAKE, 9 Å), with `nstlim` set and the I/O
guard on: Cellulose (408,609 atoms) at 50,000 steps and STMV (1,067,095) at 20,000, `pmemd.cuda_SPFP`, the
same B2 tree and runtime image. [`b2_amber.sh`](b2_amber.sh) gains the two sizes, `A_PREC` (the timed runs'
binary) and `A_SP_SYSTEMS`; the single points pin a grid both builds accept (Cellulose 288×128×128, STMV
240×240×240). One spec per card carries all three MD codes ([gpu-gromacs](../gpu-gromacs/README.md#b5-125-2026-12-24-benchrib-the-large-size-on-five-cards-and-a-64-vcpu-cpu-leg)).

| card | instance | Cellulose ns/day | plateau | $/ns | STMV ns/day | plateau | $/ns | HBM Cellulose / STMV |
|---|---|---|---|---|---|---|---|---|
| — (`pmemd.MPI`, 64 ranks) | `c8a.16xlarge`, $3.4486/hr | — | — | — | 3.27 | — | 25.3108 | — |
| L4 | `g6.2xlarge`, $0.9776/hr | 57.06 | 99% | 0.4112 | 18.49 | 100% | 1.2689 | 1,514 / 3,706 MiB |
| L40S | `g6e.2xlarge`, $2.2421/hr | 188.71 | 98% | **0.2852** | 71.13 | 99% | **0.7565** | 1,791 / 3,983 MiB |
| RTX PRO 6000 | `g7e.2xlarge`, $3.3631/hr | **277.29** | 95% | 0.2911 | **115.48** | 97% | **0.6990** | 1,943 / 4,135 MiB |
| H100 | `p5.4xlarge`, Spot $4.8312/hr ($6.88 on demand) | 242.81 | 96% | 0.4775 (0.6800) | 93.50 | 98% | 1.2401 (1.7660) | 1,901 / 4,093 MiB |
| H100, `pmemd.cuda_DPFP` | the same box, 10,000 steps | — | — | — | 39.06 | 99% | 2.9685 (4.2273) | — / 4,531 MiB |

- **The bigger card becomes the cheaper Amber nanosecond between 91k and 409k atoms.** The L40S's $/ns against
  the L4's: 1.76× at JAC, 1.07× at FactorIX, **0.69×** at Cellulose and **0.60×** at STMV. Its speed multiple
  climbs with size, 1.30×, 2.14×, 3.31×, 3.85×, while both cards stay at 98–100% plateaus. A small system
  cannot use the bigger card; a large one can, and then its hourly premium buys more than it costs.
- **The RTX PRO 6000 is the fastest Amber card at this size and the cheapest STMV ns:** 4.86× (Cellulose) and
  6.25× (STMV) the L4, 1.14× and 1.24× the H100, at $0.6990 per STMV ns, 0.92× the L40S's and 0.55× the L4's.
  On Cellulose the L40S stays the cheaper ns by 2% ($0.2852 against $0.2911).
- **The H100 is not the cheapest ns, even on Spot.** It runs Cellulose 4.26× and STMV 5.06×
  the L4, and 1.29–1.31× the L40S. On Spot its STMV nanosecond ($1.24) about equals the L4's ($1.27); at the
  on-demand rate it is 1.39× the L4's and 2.33× the L40S's.
- **Double precision is where the H100 differs.** `pmemd.cuda_DPFP` runs STMV at 39.06 ns/day, 0.418× its SPFP
  rate, a 2.4× cost for full double precision on a 1:2-FP64 card. tach reads it `FP64-bound hardware choice;
  oversized memory` (`fp64_required`): busy-sample `fp64_active` 0.434 with `tensor_active` 0, the FP64 pipe as
  tach#50 expects for real FP64 work. The SPFP container on the same card reads `fp64_unused`. DPFP was not timed
  on the 1:64-FP64 cards; their DPFP single points are below.
- **The CPU leg.** 64 ranks run STMV at 3.27 ns/day (`Running AMBER/MPI version on 64 MPI task`, 4,000 steps,
  sized from the canary's 1.38 at 16 ranks). The L4 is 5.65× faster at 1/19.9 the cost per ns; the L40S
  21.75× faster at 1/33.5. The CPU code path is double precision: `same-version-other-build`.
- **Every check held** on both cards and on the CPU leg: NSTEP, one restart and no trajectory, the offload
  block, the windows (95–381 s), 310–319 K.
- **The fixed points hold at a million atoms.** Grid pinned, SPFP is 1.591e-06 (Cellulose) and 7.444e-07
  (STMV) from `pmemd.MPI`, and DPFP 0, against bounds of 1e-5 and 1e-8, on every card that ran them. STMV's SPFP single point is −3330155.8278 kcal/mol on the L4, the L40S and the H100
  alike, to every printed digit: SPFP accumulates forces in fixed point, so the sum does not depend on the card. The registered control (cut 8 Å) moves
  the CPU EPtot 7.627e-03 and 3.524e-03. At each binary's own grid DPFP is 1.226e-07 and 1.052e-07 away,
  because the two builds pick different grids (Cellulose 270×125×125 against 256×128×128; STMV 240×225×225
  against 224×224×240): a method difference, reported as in B2. The coarse-grid control is 1.173e-05 and
  5.044e-06, reported.
- **tach v0.1.3** (`--profile hpc`, sliced per run): on the L4 `sm_active` 0.942 / 0.957 with `sm_occupancy`
  0.652 / 0.690 and DRAM 0.348 / 0.466; on the L40S 0.817 / 0.869. The L4 container reads `oversized memory`
  (B2's quarter-L4 container, device-only, read `oversized memory; device-level only`). The RTX PRO 6000's slices
  are 0.708 / 0.823, and its container reads `fp64_unmeasured` as the L40S's does, although this card does count
  FP64: `fp64_active` 0.00182, which on a 1:64 part is a fraction of a full-rate pipe (tach#90), so its FP64 units
  are ~12% busy. SPFP is not FP64-bound, and tach's rule for `fp64_unmeasured` is about busy SMs that no counted
  pipe explains. On the H100, SPFP's
  slices are 0.733 / 0.827 `sm_active`, 429 / 490 W, and DPFP's 0.877 at 517.8 W; the DPFP container's verdict
  is `FP64-bound hardware choice; oversized memory`.
  The L40S container reads `FP64 need unknown on this GPU; oversized memory` (`fp64_unmeasured`): busy SMs,
  every measured pipe under 0.10 (`fp32_active` 0.094), and no `fp64_active` on Ada, so tach says it cannot
  tell rather than calling the work FP32. Which instructions the SMs are busy with is not measured here
  (SPFP's integer fixed-point accumulation is one untested candidate).

