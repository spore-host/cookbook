# OpenMM on GPUs: the comp-chem x86 twin's CUDA platform, the same binary as its CPU leg

> **On the Amber20 suite's JAC (23,558 atoms, 4 fs NVE), one L4 runs OpenMM 8.6.1 at 1156.426
> ns/day, a 98% plateau and $0.0203 per ns, and the RTX PRO 4500 at 1822.956 and $0.0332.** Four jobs
> packed onto the L4 with MPS add 25% from a 98% plateau. OpenMM cannot load the suite's FactorIX
> topology, so the M size is ApoA1 (92,224 atoms) from OpenMM's own benchmarks: 255.039 ns/day at a 100%
> plateau on the L4 ($0.0920/ns), 544.551 on the RTX PRO 4500 ($0.1111/ns), and 22.7× the same binary
> on 16 Zen 5 cores. **On ApoA1 the bigger cards win**: the L40S at 630.622 ns/day and $0.0853, and the RTX PRO
> 6000 (landed in us-east-2 by a cross-region watch) at 976.947 and $0.0826, the cheapest ApoA1 nanosecond.
> The quarter-L4 (`g6f`) could not run OpenMM: its GRID driver is older than the env's NVRTC.
>
> **B5 (2026-12-24): on STMV (1.07M atoms) the RTX PRO 6000 runs 112.944 ns/day at $0.7147, the cheapest ns, and the
> L4 costs 1.83× that.** The single point holds at 1e-5. Its tolerance control no longer moves a million-atom energy
> enough (2.426e-07), so that check is a recorded fail.

## December 2026, B2 (#125) — `results/b2-*`

Every task is a host command that runs the pinned micromamba image under `docker run --privileged
--gpus all` ([gpu-gromacs](../gpu-gromacs/README.md) B1, spawn#1758), with the
[`comp-chem-1243f25ebfec`](../../envs-x86_64/comp-chem-1243f25ebfec.linux-64.lock) lock installed
offline: `openmm-8.6.1-py313h85d92b1_0`, its CUDA platform built on CUDA 13.4 (`libnvrtc.so.13` 13.4
in the env), against driver 620.70.10 (CUDA ceiling 13.5, from `cuDriverGetVersion` 13050). The
scripts are [`b2_omm.sh`](b2_omm.sh) and [`b2_omm.py`](b2_omm.py). The workload is the Amber20 suite's
JAC by [openmm-mdanalysis-real](../openmm-mdanalysis-real/README.md)'s production protocol (4 fs on the
suite's HMR topology, SHAKE on bonds to H at 1e-6, 9 Å, PME at OpenMM's defaults, NVE from the
restart), the same bytes Amber runs in [gpu-amber](../gpu-amber/README.md). JAC runs 550,000 steps
(2.2 ns) on every card. 2026-12-20 (UTC), spawn 0.178.0, us-west-2, on-demand.

### The first run on an L4 — [`b2-l4.task.json`](b2-l4.task.json), `results/b2-l4/`

`g6.2xlarge`, us-west-2a, after the unpinned request was refused. This was B1's C2, finally placed.

| check | assertion | observed |
|---|---|---|
| OpenMM's own cross-platform check | `testInstallation`: CUDA computes forces, and "All differences are within tolerance" | pass; median force differences Reference vs CPU 6.30486e-06, Reference vs CUDA 6.73639e-06, CPU vs CUDA 7.38005e-07 |
| the recipe's argon NVE on CUDA | drift < 1e-5 over 20 ps at `Precision=mixed` (the CPU recipe's bound) | 6.42e-07 (`single`: 1.29e-06, reported) |
| the recipe's MDAnalysis read-back | 1,728 atoms, 100 frames, the box, 3.820 Å spacing | all four |
| JAC on CUDA | the context's platform is `CUDA`; 23,558 atoms; 280–330 K at the last step (a path band); ≥ 60 s window | `CUDA`, `NVIDIA L4`, mixed; 23558; 295.45 K; 168 samples over 167.9 s |
| **single point, same binary** | CUDA (mixed) vs the CPU platform, JAC's potential at the restart geometry, < 1e-5 | **7.022e-07** (−305870.1414587223 against −305870.3562536839 kJ/mol) |
| its control | CUDA at `ewaldErrorTolerance` 5e-3 instead of 5e-4 must move the energy past 1e-5 | 1.876e-04 |
| **cross-code, bonded terms** | OpenMM's Reference platform against Amber's `pmemd.MPI` on the same bytes, < 1e-6 (the plan's bound) | bond 1.46e-08, angle 4.08e-09, torsion 1.90e-07 (`results/b2-l4m2/`) |

JAC ran **1156.426 ns/day** at a **98%** plateau, 220 MiB of HBM (1% of 23,034), and one CPU core.
That is $0.0203 per ns at $0.9776/hr. The JAC energy drifts by 8.788e-04 over 2.2 ns; the suite's own
README calls this protocol one with bad energy conservation, so it is reported, not asserted.

### MPS on the L4: 25% more from a 98% plateau

Per-job steps 240,000, sized from the solo rate to about 70 s of stepping. Each job builds its context,
then waits at a file barrier, so all N step together:

| N | per-job ns/day | aggregate ns/day | plateau | HBM peak |
|---|---|---|---|---|
| 1 | 1128.727 | 1128.727 | 98% | 248 MiB |
| 2 | 665.003, 665.095 | 1330.098 | 100% | 461 MiB |
| 3 | 465.2–465.4 | 1395.908 | 100% | 674 MiB |
| 4 | 353.0–353.3 | **1412.532** | 100% | 909 MiB |

The aggregate rises 17.8%, 4.9% and 1.2% per added job, so it is flattening by N = 4, at $0.0166 per
ns. A 98% plateau still left room: `utilization.gpu` is the fraction of time a kernel runs, not the
fraction of the card in use. The MPS server started once per rung and served every job
([`mps-clients.txt`](results/b2-l4/omm-l4/mps-clients.txt); the script's own count printed 0, a
case-sensitive match for `New client` that driver 620's `NEW CLIENT` never meets).

### FactorIX: OpenMM refuses the suite's topology — **failed**, so FactorIX is not OpenMM's M size

`openmm.OpenMMException: PeriodicTorsionForce: periodicity must be positive`, at Context creation, on
every platform (`results/b2-l4/omm-l4/l4-M.log`). FactorIX.prmtop, titled "Converted old-style
topology", gives 5 of its 54 dihedral types a negative periodicity (−4, −4, −4, −2, −2), and **1,555
of its 16,824 dihedral entries** use them. OpenMM's reader rounds each periodicity with `int(0.5 + n)`
(`amber_file_parser.py`, `getDihedrals`), which truncates toward zero, so it reports them as −3 and −1
(\|k\| up to 14.644 kJ/mol). A repair that sets k = 0 terms to periodicity 1 did not apply to any of
them (`results/b2-l4m/`). Giving each its absolute value lets the system load and run, at 307.120
ns/day on the L4 (`results/b2-l4m2/`). **But the cross-code check fails**: OpenMM's torsion energy is
then 3393.0193 kcal/mol where `pmemd.MPI`, on the same bytes, has 11202.7843 (6.97e-01). Bond and angle
agree (5.65e-09 and 7.18e-09). The repaired run is a different force field, so its rows are kept as
diagnostics and are not a card-ladder size. The card tasks ran JAC only.

**How Amber reads a negative periodicity** ($0: [`factorix_torsions.py`](factorix_torsions.py),
[`b2f-factorix-torsions.txt`](results/b2f-factorix-torsions.txt)). pmemd 26's prmtop reader
(`prmtop_dat.F90`, subroutine `duplicate_dihedrals`, run before the parameters are set up) treats it as
the old multi-term convention. The entry also takes the term at the **next parameter index**, then the
next, until a type with a positive periodicity, and every term is then used at \|n\|. Here each chain
ends at type 36, which has n = 1 and k = 0. pmemd computes the 1-4 pair only for a type whose
periodicity is positive, so each chain gets one 1-4, as in OpenMM. Recomputed from the prmtop and
inpcrd alone, that rule gives pmemd's `DIHED` in every printed digit. The script's other readings
miss it:

| reading of a negative periodicity | torsion energy, kcal/mol |
|---|---|
| pmemd.MPI and pmemd.cuda_DPFP on the same bytes ([gpu-amber](../gpu-amber/README.md); SPFP 11202.7847) | 11202.7843 |
| the next types chained until a positive one, the rule above | **11202.7843** |
| each entry's own term at \|n\| (4 and 2) | 1338.6415 |
| OpenMM's rounding, then \|n\| (3 and 1), B2's repair | 3393.0193 (the same as OpenMM's Reference platform) |
| negative entries dropped | 955.2024 |

B2's repair was wrong twice over: it took \|n\| of a misrounded value, and \|n\| alone loses the
chained terms. OpenMM refuses such prmtops on purpose. The maintainers closed openmm#3391 rather than
guess at a reading they could not pin down. This is that reading, and `getDihedrals` could expand the
chain the same way. Until it does, OpenMM's FactorIX size is ApoA1, below.

### The card ladder: L4, L40S, RTX PRO 4500 — `results/b2-l40s/`, `results/b2-rtx4500/`

In the combined card tasks ([`b2-l40s.task.json`](../gpu-gromacs/b2-l40s.task.json),
[`b2-rtx4500.task.json`](../gpu-gromacs/b2-rtx4500.task.json)). Every check above held again on each
card: `testInstallation` (CPU vs CUDA 7.36978e-07 and 7.70169e-07), argon 6.42e-07 and 6.66e-07, the
single point 7.025e-07 and 7.513e-07, and the bonded cross-code terms.

| card | instance | JAC ns/day | plateau | HBM peak | $/hr | $/ns |
|---|---|---|---|---|---|---|
| L4 | `g6.2xlarge` | 1156.426 | 98% | 220 MiB | 0.9776 | **0.0203** |
| L40S | `g6e.2xlarge` | 1720.085 | 96% | 463 MiB | 2.2421 | 0.0313 |
| RTX PRO 4500 | `g7.2xlarge` | **1822.956** | 96% | 291 MiB | 2.52 | 0.0332 |

1.49× and 1.58× faster, 54% and 64% dearer per ns. The RTX PRO 6000 and the quarter-L4 `g6f` were refused
in every us-west-2 zone, twice each in B2 and once more in the follow-ups, then by a 48-hour hosted lagotto watch
([gpu-gromacs](../gpu-gromacs/README.md#watch-outcomes-and-spend)). Both landed in us-east-2 on 2026-12-22 through cross-region watch groups
([below](#the-rtx-pro-6000-and-the-quarter-l4-through-cross-region-watches--resultsb2f-rtx6000-resultsb2f-g6f)).

### The same binary CPU-only — [`b2-c8a.task.json`](b2-c8a.task.json), `results/b2-c8a/`

`c8a.4xlarge`, the CPU platform at 16 threads (the context's own `Threads` property reads 16), JAC at
the L4 MPS series' 240,000 steps, so the pair is the same work:

| box | platform | JAC ns/day | $/hr | $/ns |
|---|---|---|---|---|
| L4, `g6.2xlarge` (MPS N = 1) | CUDA, mixed | 1128.727 | 0.9776 | 0.0208 |
| `c8a.4xlarge` | CPU, 16 threads | 50.623 | 0.8622 | 0.4088 |

**The L4 is 22.3× the same binary on 16 Zen 5 cores**, and a twentieth of the cost per nanosecond. The
CPU run used 11.96 cores on average. Its checks held: 23,558 atoms, 295.79 K at the last step, no
GPU on the box, the same conda-meta build, and the bonded cross-code terms. For scale,
openmm-mdanalysis-real ran the same protocol on 32 threads of `c8a.8xlarge` at 55.3 ns/day.

## B2 follow-ups (#125): ApoA1 as the M size — `results/b2f-*`

**Why ApoA1.** Scott's decision 3 (2026-12-20) made it the M size, because OpenMM will not load FactorIX
(above). It is `examples/benchmarks/apoa1.pdb` from openmm/openmm at tag 8.6.1. The pinned binary reports
`8.6.1.dev-b399af4`, which is that tag's commit. The file is 9,142,346 bytes, git blob `3c286590…` and
sha256 `900cdb7a…` ([`inputs.sha256`](inputs.sha256)). It was streamed from GitHub into the bucket with
no local copy and re-hashed from there. The protocol is that benchmark's own `apoa1pme`:

- amber14 `protein.ff14SB` + `lipid17` + `tip3p`;
- PME at 0.9 nm, HBonds, hydrogen mass 1.5 amu, 4 fs;
- `LangevinMiddleIntegrator` at 300 K and 1/ps, constraint tolerance 1e-5;
- velocities drawn at 300 K, seeded with 2026 here, as is the integrator.

It runs 250,000 steps (1.0 ns) on every card. [`b2_omm.py`](b2_omm.py) and [`b2_omm.sh`](b2_omm.sh) are
the revised scripts. 2026-12-20 (UTC), spawn 0.179.0, us-west-2, on-demand. These are the same assertions
as JAC's. The bonded cross-code check is absent, because ApoA1 has no Amber counterpart:

| check | assertion | observed |
|---|---|---|
| the input | `apoa1.pdb` by its pin; 92,224 ATOM/HETATM records | pass on every box |
| completes | rc 0, finite energies; the context's platform is `CUDA` (`CPU` with `Threads` 16 on c8a) | all rows |
| atoms | the System holds 92,224 particles | 92224 |
| temperature | 280–330 K at the last step (a path band) | 300.01 K (L4), 301.63 K (RTX PRO 4500), 301.12 K (c8a) |
| window | ≥ 60 samples, 0 NVML errors, ≥ 60 s per GPU configuration | the shortest is 102 samples over 101.8 s |
| **single point, same binary** | CUDA (mixed) vs the CPU platform at the PDB geometry, < 1e-5 | **5.687e-07** (L4), 5.986e-07 (RTX PRO 4500) |
| its control | CUDA at `ewaldErrorTolerance` 5e-3 instead of 5e-4 must move the energy past 1e-5 | 3.955e-04 on both |

The total energy changes by about a quarter over a run (2.473e-01 on the L4; reported, not asserted). Under a Langevin thermostat,
started from the PDB geometry with fresh velocities, total energy is not a conserved quantity. CUDA in
double precision is 1.410e-07 from the Reference platform.

| card | instance | ApoA1 ns/day | plateau | HBM peak | $/hr | $/ns |
|---|---|---|---|---|---|---|
| L4 | `g6.2xlarge` | 255.039 | 100% | 300 MiB | 0.9776 | **0.0920** |
| L40S | `g6e.2xlarge` | **630.622** | 95.0% | 543 MiB | 2.2421 | **0.0853** |
| RTX PRO 4500 | `g7.2xlarge` | **544.551** | 95% | 371 MiB | 2.52 | 0.1111 |
| RTX PRO 6000 | `g7e.2xlarge`, us-east-2 (2026-12-22, [below](#the-rtx-pro-6000-and-the-quarter-l4-through-cross-region-watches--resultsb2f-rtx6000-resultsb2f-g6f)) | **976.947** | 95% | 669 MiB | 3.3631 | **0.0826** |

**At four times the atoms, the bigger cards gain more, and the L40S becomes the cheaper nanosecond.** It
runs 2.47× the L4 here against 1.49× on JAC, and costs 7% less per ns against 54% more. That is the first
card pair in this batch where the L4 is not the cheapest ns. The RTX PRO 4500 runs 2.14× the L4 here
against 1.58× on JAC, and still costs 21% more per ns, against 64%. The L4 holds a 100% plateau. Each
job uses one host core (avg_cores 0.99–1.00) and about 1% of the card's memory.

**The same binary on the CPU platform** ([`b2f-c8a.task.json`](b2f-c8a.task.json)), against the L4's
70,000-step comparator in the same task. The count was fixed before either ran, about 70 s on an L4:

| box | platform | ApoA1 ns/day, 70,000 steps | $/hr | $/ns |
|---|---|---|---|---|
| L4, `g6.2xlarge` | CUDA, mixed | 252.405 | 0.9776 | 0.0930 |
| `c8a.4xlarge` | CPU, 16 threads | 11.133 | 0.8622 | 1.8587 |

The L4 is **22.7×** the CPU platform and a twentieth of the cost per ns, as on JAC (22.3×). The CPU run
used 13.30 cores, 2173.0 s of stepping, and the CPU platform agrees with Reference to 1.344e-07.

**Acquisition and spend.** The task specs are [`b2f-l4.task.json`](b2f-l4.task.json) (the L4 task,
which also ran gpu-amber's grid-pinned single points), [`b2f-rtx4500.task.json`](b2f-rtx4500.task.json),
[`b2f-l40s.task.json`](b2f-l40s.task.json) and [`b2f-c8a.task.json`](b2f-c8a.task.json). Each refused task
got one unpinned try and then one try per zone, and one later pass after that, B2's rule. The refusals
are dated, verbatim, in [`b2f-no-capacity.txt`](results/b2f-no-capacity.txt).

| task | outcome | EC2 window | $ |
|---|---|---|---|
| L4, `g6.2xlarge` | refused in all five placements at 08:09–08:10Z; placed unpinned on the later pass (09:48Z, us-west-2c) | 721 s | 0.1958 |
| RTX PRO 4500, `g7.2xlarge` | placed first try (us-west-2c) | 294 s | 0.2058 |
| CPU leg, `c8a.4xlarge` | placed first try (us-west-2a) | 2,308 s | 0.5528 |
| L40S, `g6e.2xlarge` | refused in all five placements at 08:53Z and again at 09:59Z; then a hosted lagotto watch, refused 27 times, landed at 22:32:31Z in us-west-2a (8,111.7 s after arming) | see below | — |

**The L40S through a hosted lagotto watch — `results/b2f-l40s/`.** The spec is
[`b2f-l40s.task.json`](b2f-l40s.task.json) plus tach, run on the launch path
([`b2f-l40s.lagotto.yaml`](b2f-l40s.lagotto.yaml); mechanism in
[gpu-gromacs](../gpu-gromacs/README.md#hosted-lagotto-watches-for-the-capacity-blocked-legs-125-2026-12-20)).
Its leg passed (`status: PASS`), every file is in the bucket, and the instance terminated itself after
553 s, **$0.3444** at $2.24208/hr ([`billed-windows.txt`](results/billed-windows.txt)), 195 s of it the
runner's minimum-uptime hold. It passes the same assertions as the other cards: 92,224 particles, platform `CUDA`, 302.86 K at the last
step, 149 samples over 148.3 s, a single point 5.682e-07 from the CPU platform, and its control at
3.955e-04.

tach 0.1.2 on DCGM 4.8 (`--profile hpc`) ran over the whole container: 183.8 s, the run plus the single
points. Its 30 s canary had 31 samples, `sample_coverage` 1 and `dcp: true`. `fp64_active`,
`tensor_imma_active` and `tensor_hmma_active` are unsupported on the L40S and were dropped, and the raw
twelve-field `dcgmi dmon` failed with `Feature not supported`.

| tach, `omm-b2f-l40s` | container (busy samples) | the 250,000-step run's window ([`tach_slice.py`](../gpu-gromacs/tach_slice.py)) |
|---|---|---|
| verdict / findings | `oversized memory` / `memory_headroom` only (1.0 of 45.0 GiB) | — |
| `busy_fraction` | 0.751 | — |
| sm_active / sm_occupancy / dram_active / fp32_active / tensor_active | 0.572 (0.761) / 0.198 (0.264) / 0.053 (0.070) / 0.088 (0.117) / 0.000 | 0.708 / 0.245 / 0.065 / 0.108 / 0.000 |
| peak `fb_used`, power | 987 of 46,068 MiB; 183.5 W mean | 542 MiB; 209.2 W |
| `sample_coverage`, gaps | 1, none; no `partial_sampling` | — |
| energy, per ns | 33,833 J (counter); 183.8 s, 33,833 J, $0.1145 per ns over the container (`tach annotate --work 1.0`) | 30,849 J per ns (sampled power) |

The L40S keeps 71% of its SMs active through the run while `utilization.gpu` reads 95%, at 209 W of a
350 W limit, using 1% of its memory.

The CPU leg ran before the stricter pass line below. It ended on the old line, and its own smoke check
reads `status: PASS`. Every later task ran the stricter line.

**The B2 specs' pass line.** The B2 tasks here ran with `! grep -qh '^status: FAIL'` over a glob, which passes
when no smoke check exists. The committed specs now require each leg's own `status: PASS`. That is stricter,
so nothing is re-run. The bucket shows every B2 leg wrote its smoke check, and none was a false green
([gpu-gromacs](../gpu-gromacs/README.md), `results/b2-leg-status.txt` there).

## The RTX PRO 6000 and the quarter-L4, through cross-region watches — `results/b2f-rtx6000/`, `results/b2f-g6f/`

Both cards landed in us-east-2 on 2026-12-22, each through a lagotto watch group, with the B2 spec
unchanged. Staging crossed regions
([gpu-gromacs](../gpu-gromacs/README.md#cross-region-watch-groups-the-rtx-pro-6000-and-the-quarter-l4-125-2026-12-22)).

**The RTX PRO 6000 (`g7e.2xlarge`, $3.3631/hr): every check held.** The checks were `testInstallation`
(CPU vs CUDA 7.72479e-07), argon 6.66e-07, and the single points 7.524e-07 (JAC) and 5.992e-07 (ApoA1),
with their controls at 1.876e-04 and 3.955e-04.

| system | ns/day | plateau | HBM peak | $/ns | the L4's $/ns |
|---|---|---|---|---|---|
| JAC | **2321.070** | 94% | 587 MiB | 0.0348 | **0.0203** |
| ApoA1 | **976.947** | 95% | 669 MiB | **0.0826** | 0.0920 |

ApoA1 on this card is the cheapest ApoA1 nanosecond of the four cards measured, below the L40S's
$0.0853. It is 3.83× the L4's speed at 0.90× its cost per ns. On JAC the L4 stays cheaper, by 1.71×.

tach, over the container, gave `FP64 need unknown on this GPU; oversized memory`. The 225.4 s window
covered testInstallation, argon, both systems and the single points, with coverage 1 and an
`fb_used` peak of 1,235 of 97,887 MiB. Sliced per run, `sm_active` was 0.478 (JAC) and 0.687
(ApoA1), and `sm_occupancy` was 0.074 and 0.160
([`slices.txt`](results/b2f-rtx6000/tach/slices.txt)).

**The quarter-L4 (`g6f.2xlarge`, $0.475/hr): failed, and the failure is recorded.** OpenMM's CUDA
platform compiles its kernels at run time with the env's NVRTC 13.4. The DLAMI swaps in the GRID driver
(580.196.11) for the vGPU, and that driver tops out at CUDA 13.0 (`cuDriverGetVersion` 13000). Every
other card ran 620.70.10, which reports 13050. So `testInstallation` gives `CUDA - Error computing forces
with CUDA platform: Error loading CUDA module: CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)`, and both runs
exit within 6 s. GROMACS and Amber are compiled ahead of time (CUDA 12.9 and 12.8), and both ran on the
same box. A fix would mean re-locking the env against NVRTC ≤ 13.0, which would be a pin swap, so it
was not tried. tach read the 52 s container device-only: `oversized memory; device-level only`.

## B1 (#125): the canary that never placed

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

## B5 (#125, 2026-12-24): STMV, a million atoms — `results/b5-*`

The suite's STMV (1,067,095 atoms, the bytes Amber runs), by the JAC protocol (4 fs, HBonds, 0.9 nm, PME,
NVE from the suite's restart), 20,000 steps at CUDA mixed precision. OpenMM reads this prmtop with nothing to
repair: no torsion has a periodicity ≤ 0 (the canary, on the CPU platform, then every card).
[`b2_omm.sh`](b2_omm.sh) gains the size and `O_SP_PLATFORMS`; STMV's single points skip the single-threaded
Reference platform. One spec per card carries all three MD codes
([gpu-gromacs](../gpu-gromacs/README.md#b5-125-2026-12-24-benchrib-the-large-size-on-five-cards-and-a-64-vcpu-cpu-leg)).

| card | instance | STMV ns/day | plateau | $/ns | HBM | vs the L4: speed, $/ns |
|---|---|---|---|---|---|---|
| L4 | `g6.2xlarge`, $0.9776/hr | 17.896 | 100% | 1.3110 | 918 MiB | — |
| L40S | `g6e.2xlarge`, $2.2421/hr | 68.53 | 100% | 0.7852 | 1,163 MiB | 3.83×, 0.60× |
| RTX PRO 6000 | `g7e.2xlarge`, $3.3631/hr | **112.944** | 100% | **0.7147** | 1,287 MiB | 6.31×, **0.55×** |
| H100 | `p5.4xlarge`, Spot $4.8312/hr ($6.88 on demand) | 70.048 | 100% | 1.6553 (2.3572) | 1,257 MiB | 3.91×, 1.26× (1.80×) |

- **The bigger cards' advantage grows with size:** the L40S runs 1.49×, 2.47× and 3.83× the L4 at JAC, ApoA1 and
  STMV, so 1.54×, 0.93× and 0.60× its $/ns; the RTX PRO 6000 2.01×, 3.83× and 6.31×, so 1.71×, 0.90× and **0.55×**.
  For OpenMM the crossover to the bigger card is between 24k and 92k atoms, and at a million atoms the RTX PRO 6000
  is the cheapest ns (0.91× the L40S's).
- **The H100 buys 2% over the L40S, and is 0.62× the RTX PRO 6000, for 2.1× the L40S's $/ns on Spot.** STMV runs 70.048 ns/day against the L40S's 68.53;
  per ns that is $1.66 on Spot and $2.36 on demand, against $0.79. tach reads its container `oversized memory`
  (`fp64_unused`), SMs 65% active over the run.
- **The single point holds:** CUDA mixed is 9.820e-07 from the CPU platform on the same binary, against 1e-5,
  on the L4, L40S and H100, and 1.020e-06 on the RTX PRO 6000, whose host's CPU platform gives a slightly different
  reference. CUDA double is −14039345.288 kJ/mol, mixed −14039336.703, CPU −14039350.489.
- **The registered control fails at this size, and the fail is kept.** Loosening `ewaldErrorTolerance` from
  5e-4 to 5e-3 moves STMV's Epot by only 2.426e-07, against the 1e-5 it must exceed (it moved JAC 1.876e-04 and
  ApoA1 3.955e-04). At a million atoms that change no longer shows that the bound could see a method change,
  so `sp-STMV-control-tol` is FAIL on all four cards and the legs' status is FAIL on it alone; every timed-run check
  passed. Amber's cut-8 Å control (decision 2) is the kind that still moves a large system.
- **tach v0.1.3** (`--profile hpc`), sliced to the run: L4 `sm_active` 0.868, `sm_occupancy` 0.476, DRAM 0.433;
  L40S 0.664 / 0.343 / 0.245; RTX PRO 6000 0.593 / 0.220 / 0.130; H100 0.649 / 0.272 / 0.123. The L4, L40S and H100
  containers read `oversized memory`; the RTX PRO 6000's reads `underutilized; oversized memory` (`starved`): its timed run
  is 88 s of a 199 s container, the rest env install, System builds and single points, so the card was idle in 68%
  of the container's samples.

