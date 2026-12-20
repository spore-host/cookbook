# OpenMM on GPUs: the comp-chem x86 twin's CUDA platform, the same binary as its CPU leg

> **On the Amber20 suite's JAC (23,558 atoms, 4 fs NVE), one L4 runs OpenMM 8.6.1 at 1156.426
> ns/day, a 98% plateau and $0.0203 per ns, and the RTX PRO 4500 at 1822.956 and $0.0332.** Four jobs
> packed onto the L4 with MPS add 25% from a 98% plateau. OpenMM cannot load the suite's FactorIX
> topology, so there is no M row.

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

### FactorIX: OpenMM refuses the suite's topology — **failed**, so OpenMM has no M size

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
in every us-west-2 zone, twice each ([gpu-gromacs](../gpu-gromacs/README.md)).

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

**The B2 specs' pass line.** The B2 tasks here ran with `! grep -qh '^status: FAIL'` over a glob, which passes
when no smoke check exists. The committed specs now require each leg's own `status: PASS`. That is stricter,
so nothing is re-run. The bucket shows every B2 leg wrote its smoke check, and none was a false green
([gpu-gromacs](../gpu-gromacs/README.md), `results/b2-leg-status.txt` there).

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
