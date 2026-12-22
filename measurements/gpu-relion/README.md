# RELION on GPUs: B3 (#125), NGC's CUDA build of relion-real's Refine3D

> **One L4 refines the tutorial's 4,452 particles in 234.3 s, at a third of the CPU leg's compute
> $/result** ($0.0861 against $0.2548). Four L4s take 109.8 s and cost 1.63× more per refinement.
> Every relion-real assertion holds on both. They landed through hosted lagotto watches after task
> run's refusals. The same-digest CPU leg needs the image's entrypoint bypassed: it refuses a box with no GPU.

This is the GPU leg of [relion](../../recipes/relion/README.md) under the #125 plan. Its CPU rows,
on bioconda's 5.1.0 on three chips, are in [relion-real](../relion-real/README.md). The workload,
inputs, flags, seed and assertions are relion-real's, by pin. The task is relion-real's
`Refine3D/job019`: 4,452 β-galactosidase particles, box 256, D2, run to convergence, then
post-processed with the depositors' mask and MTF and compared with the depositors' own output.

## December 2026, B3 — `results/b3-*`

Every task is a host command, not a container task. The B2 template
([`b2_host.sh`](../gpu-gromacs/b2_host.sh), staged under this dir's own prefix by the same pin)
runs the image under `docker run --privileged`, adding `--gpus all` on a GPU box, because
`spawn task run`'s container path loses the GPU at a systemd reload (spawn#1758). The scripts are
[`b3_host.sh`](b3_host.sh), [`b3_relion.sh`](b3_relion.sh) (inside the image) and
[`b3_report.py`](b3_report.py) (reported values only). relion-real's own
[`check.py`](../relion-real/check.py) and [`inputs.sha256`](../relion-real/inputs.sha256) carry
every assertion, unchanged and checked against their pins. The host runs `check.py` after the
container exits. The runs used spawn 0.179.0 in us-west-2, on demand, on 2026-12-20 (UTC).

```sh
measurements/gpu-relion/stage-inputs.sh "$(make -s print-bucket)"   # the three scripts; the data is relion-real's prefix
spawn task run --spec <(sed "s|\${COOKBOOK_BUCKET}|$(make -s print-bucket)|g" measurements/gpu-relion/b3-c8a.task.json) --wait
```

**The image** is `nvcr.io/hpc/relion@sha256:cfdff40e…`. That is the `linux/amd64` entry of the
`5.0.0` tag's manifest list, which also has an arm64 entry. It holds five builds,
`/usr/local/relion/sm60`, `sm70`, `sm80`, `sm86` and `sm90`, and its entrypoint `nventry` picks one
from the GPU it finds. Every build links `libcudart.so.12.3.101` and Open MPI 4.1.2rc4. **Its own
`run.out` says `RELION version: 5.0-beta-3-commit-6331fe`.** That is not 5.0's release, and not the
depositors' `5.0-alpha-2-commit-f424a5` either. So the plan's "the depositors' version" holds only
to the minor version. It prints `Precision: BASE=double, CUDA-ACC=single`, as the depositors'
build did. Its `--help` lists no `--cpu` kernels.

### The same digest, CPU-only — [`b3-c8a.task.json`](b3-c8a.task.json), `results/b3-c8a/`

**The entrypoint refuses a box without a GPU, and the error blames GPU passthrough**
([`probe-nventry.log`](results/b3-c8a/probe-nventry.log)):

```
level=error msg="Failed to verify GPU driver: Failed to detect host CUDA driver version: nvml init failed: NVML Not Initialized, unable to determine error!"
level=fatal msg="Please double check that GPU passthrough is enabled: `--nv` (Singularity), `--gpus all` (Docker)"
```

Nothing is wrong with the binary. With `--entrypoint /usr/bin/env` and the `sm86` build's `bin/`
and `lib/` put first on `PATH` and `LD_LIBRARY_PATH`, every library resolves without `libcuda`.
The CUDA build then runs CPU-only. Its Open MPI warns once that CUDA-aware support is disabled.
The binary is `/usr/local/relion/sm86/bin/relion_refine_mpi`, `693c9b4e…`. On an sm_89 L4, nventry
hands over the `sm60` build, not `sm86` (below).

`c8a.16xlarge` ran 9 ranks × 8 threads, relion-real's AMD layout and flags, without `--gpu`:

| assertion (relion-real's `check.py`) | bound | observed |
|---|---|---|
| MPI layout, from RELION's own `run.out` | exactly the ranks × threads launched | 9 × 8 |
| converged, and RELION marked the job successful | `Refinement has converged, stopping now` + `RELION_JOB_EXIT_SUCCESS` | both |
| every particle in, every particle out | 4,452 = 4,452, same image names | 4,452 |
| **half-set split equals the depositors', particle for particle** | 4,452 of 4,452, seed 1697716706 | 4,452 (2,220 / 2,232) |
| **control: their half-maps through this build's `relion_postprocess`** | 129 shells × 8 columns, max\|diff\| ≤ 1e-6; resolution and B-factor equal | **0.000e+00**, 3.153109 Å, −31.39202 |
| our map, post-processed the same way | > Nyquist (2.489 Å) and ≤ 4.0 Å | 3.153109 Å |
| a CPU-only run of the CUDA build | no `/dev/nvidia0` in the container; no device-mapping line in `run.out` | none; 0 |
| the staged inputs | relion-real's 40 pins | 40 of 40 |

The refinement is a path, so these are reported and not asserted:

| reported | this run | the depositors' (4 GPUs, 5 × 6) |
|---|---|---|
| iterations | 15 | 16 |
| final resolution, masked / unmasked | 3.153109 / 3.793783 Å | 3.153109 / 3.793783 Å |
| auto B-factor | −32.17095 | −31.39202 |
| corrected gold-standard FSC against theirs | max\|diff\| 0.0277, at 2.508 Å | — |
| map-to-map FSC against their final map | ≥ 0.681 to Nyquist | — |

relion-real's default-path runs were 0.034 and ≥ 0.665 on the same two comparisons.

| build | instance | refine wall | billed | EC2 window | peak | `avg_cores` | $/hr | compute $/result | billed $/result |
|---|---|---|---|---|---|---|---|---|---|
| NGC 5.0-beta-3 CUDA, CPU-only | `c8a.16xlarge` | **266.0 s** | 340 s | 389 s | 20.24 GiB | 47.36 | 3.4486 | **0.2548** | **0.3257** |
| bioconda 5.1.0 ([relion-real](../relion-real/README.md)) | `c8a.16xlarge` | 384 s | 470 s | 521 s | 24.2 GiB | 48.22 | 3.4486 | 0.368 | 0.450 |

On the same box and layout, **NGC's build is 1.44× faster than bioconda's 5.1.0**. The NGC run
took 15 iterations and the bioconda run 16, so per iteration the gain is 1.35×. Two different
versions and two different builds are not one variable, so the cause is not separated. *Billed*
is spawn's window, wrapper start to stage-out done, as in relion-real. Boot took 16 s, staging
0.92 GB took 3.2 s, the dnf install of Docker 39 s, the pull 7 s and the entrypoint probe 11 s.
Post-processing and the map FSC ran for 13 s after the refinement, and termination took 33 s. The
plan costed this leg at $0.63; it billed $0.3726 by its EC2 window.

### Run to run, the NGC build's 9 × 8 refinement is a path

The first canary, `results/b3-c8a-a1/`, used the same digest, binary, seed and layout on the same
instance type, in the same zone. It took **14 iterations against 15**, with an auto B-factor of
−31.08073 against −32.17095. Both landed on 3.153109 Å. Their `run_data.star` files differ
(`38e0530a…` and `2357617e…`), and so do the maps. In relion-real, bioconda's x86 build at 9 × 8
reproduced byte for byte twice on Intel, and AMD matched it exactly. This build at 9 × 8 did not
reproduce. That is n = 2. Before relying on a refinement with this image, compare two runs'
`run_data.star`.

### The first canary's smoke check never ran — `results/b3-c8a-a1/`, **failed**

The refinement completed, but relion-real's `check.py` never ran. The container ran as root, so it
created `/tmp/out/c8a` as root, and the host user then hit `Permission denied` on `check.txt`,
`report.txt` and `smoke-check.txt` ([`command.log`](results/b3-c8a-a1/command.log), lines 52–57). **The task still reported `state:
completed, exit_code: 0`.** The B2 template's last line, `! grep -qh '^status: FAIL'
/tmp/out/*/smoke-check.txt`, succeeds when the glob matches nothing. B3 now hands the directory
back to the host user after the container exits, and it passes only on `grep -qx 'status: OK'` of
the leg's own smoke check. The a1 numbers above come from its in-task digests and RELION's own
outputs, and they are never a verdict. It cost $0.3726.

### The GPU legs were not placed by task run — `results/b3-no-capacity.txt`

| leg | instance | layout (pre-registered) | outcome |
|---|---|---|---|
| 1×L4 | `g6.4xlarge` (16 vCPU) | 3 ranks × 6 threads, `--gpu "0:0"` (two followers on one card) | refused unpinned and in us-west-2a, b, c and d, 08:17:02–08:17:44Z |
| 4×L4, the depositors' shape | `g6.12xlarge` (48 vCPU) | 5 ranks × 6 threads, `--gpu "0:1:2:3"` | refused unpinned and in us-west-2a, b, c and d, 08:18:21–08:19:01Z |

Each refusal pinned to a zone named the other three as available. Each leg got one unpinned try
and one pass over the zones, with no second pass (spawn#1757: task run has no zone fallback). Both
then went to hosted lagotto watches, and both landed (below).

The GPU assertions stand before any run, in [`b3_relion.sh`](b3_relion.sh), beside relion-real's
table above:

- the offload, in RELION's own words: `run.out`'s `Thread t on follower f mapped to device d`
  lines must number followers × threads (12 and 24), and they must name exactly the launched
  devices. The depositors' `run.out` prints the same block (`Follower 1 will distribute threads
  over devices 0`).
- a 1 Hz `nvidia-smi` series per launched device, ≥ 60 samples and 0 NVML errors.
- the driver, captured on the host and in the container.
- the GPUs still visible after the run.

Landing on the depositors' 3.153109 Å is reported, not asserted. Their reference is itself a
single-precision GPU path.

### 1×L4 through a hosted lagotto watch — [`b3-l4x1.task.json`](b3-l4x1.task.json), `results/b3-l4x1/`

The watch ([`b3-l4x1.lagotto.yaml`](b3-l4x1.lagotto.yaml); mechanism in
[gpu-gromacs](../gpu-gromacs/README.md#hosted-lagotto-watches-for-the-capacity-blocked-legs-125-2026-12-20))
was armed at 20:17:15Z and landed on its first poll, at 20:17:57Z in us-west-2c, after a 41.3 s wait.
The spec is the one task run was refused, plus tach around the container. Its leg passed (`status: OK`)
and every file is in the bucket. The instance terminated itself.

**On the L4 the entrypoint hands over the `sm60` build**, binary `83c20ead…`, not `sm86`. It still
runs `CUDA-ACC=single`.

| assertion | bound | observed |
|---|---|---|
| relion-real's `check.py`: MPI layout, convergence, particles, split, control, our resolution | as in the CPU table | 3 × 6; converged; 4,452 of 4,452 (2,220 / 2,232); **0.000e+00**, 3.153109 Å, −31.39202; 3.18464 Å |
| the offload, in RELION's own words | 2 followers × 6 threads = 12 `mapped to device` lines, devices {0} | 12, {0} |
| a 1 Hz series per device, and the card after the run | ≥ 60 samples, 0 NVML errors; 1 card | 235 samples, 0 errors; 1 card |
| the staged inputs | relion-real's 40 pins | 40 of 40 |

Reported, not asserted (a path): 16 iterations, as the depositors' run took. The masked resolution is
3.18464 Å against their 3.153109 Å; the unmasked 3.793783 Å equals theirs; the B-factor is −33.24317.
The corrected FSC differs from theirs by at most 0.0073 (at 3.122 Å), and the map-to-map FSC against
their final map is ≥ 0.879 to Nyquist. `run_data.star` is `f6cd6006…`.

| leg | instance | refine wall | billed | $/hr | compute $/result | billed $/result |
|---|---|---|---|---|---|---|
| NGC CUDA build, 1×L4, 3 × 6 | `g6.4xlarge` | **234.3 s** | 554 s (EC2) | 1.3232 | **0.0861** | 0.2036 |
| the same digest, CPU-only, 9 × 8 | `c8a.16xlarge` | 266.0 s | 340 s (spawn) | 3.4486 | 0.2548 | 0.3257 |

The L4 is 1.14× faster and costs a third as much per refinement in compute. Its billed window is EC2's,
launch to terminate. That covers the 36 s boot, 8.4 s staging 0.93 GB, the 14 s pull, a 37 s tach
setup, and 111 s of the runner's minimum-uptime hold, which task run does not have. The host held
20.4 GB of HBM at peak (20,388 of 23,034 MiB), with a 1 Hz `utilization.gpu` plateau of 94.0% and a
mean of 71.0%.

**tach says the L4 is underfilled.** tach 0.1.2 on DCGM 4.8 measured the whole container, 260.8 s.
Its 30 s canary passed: 31 samples, `sample_coverage` 1, `dcp: true`, and `fp64_active`,
`tensor_imma_active` and `tensor_hmma_active` unsupported on the L4. The maintainer's raw `dcgmi dmon`
of all twelve fields failed on the L4 with `Feature not supported` (`tach/dcgm-raw/`).

| tach, `relion-l4x1` | value |
|---|---|
| verdict / findings | `underutilized` / `starved`: SM active 0.20, idle in 27% of samples |
| `busy_fraction` | 0.725 |
| means, whole run (busy samples) | sm_active 0.200 (0.274), sm_occupancy 0.050 (0.067), dram_active 0.019 (0.022), fp32_active 0.018 (0.024), tensor_active 0.000; fp64 not measurable |
| peak `fb_used` | 20,387 of 23,034 MiB |
| `sample_coverage`, gaps | 1, none; no `partial_sampling` |
| energy, per refinement | 11,934 J (counter); 260.8 s, 11,934 J and $0.0958 per refinement (`tach annotate --work 1`) |

A kernel ran in 94% of seconds, yet a quarter of the SMs were active when busy. `utilization.gpu`
counts time with a kernel resident, not how full the card is. Two followers on one card leave the L4
mostly idle, and 89% of its memory is in use, so a card's memory, not its SMs, would bound packing more
followers onto it.

### 4×L4, the depositors' shape — [`b3-l4x4.task.json`](b3-l4x4.task.json), `results/b3-l4x4/`

The `g6.12xlarge` watch was refused 20 times. It landed at 21:58:14Z in us-west-2c, 1 h 41 min
(6,057.0 s) after arming. The leg passed (`status: OK`), its files are in the bucket, and the instance
terminated itself. Boot took 33 s, staging 0.93 GB 8.2 s and the pull 13 s. It runs 5 ranks × 6
threads, one follower per card, on the same `sm60` binary.

| assertion | bound | observed |
|---|---|---|
| relion-real's `check.py` | as in the CPU table, at 5 × 6 | 5 × 6; converged; 4,452 of 4,452 (2,220 / 2,232); **0.000e+00**, 3.153109 Å, −31.39202; 3.153109 Å |
| the offload | 4 followers × 6 threads = 24 `mapped to device` lines, devices {0 1 2 3} | 24, {0 1 2 3} |
| a 1 Hz series per device, and the cards after the run | ≥ 60 samples per device, 0 errors; 4 cards | 110 on each, 0 errors; 4 cards |

Reported (a path): 15 iterations against the depositors' 16. Both resolutions equal theirs (3.153109 Å
masked, 3.793783 Å unmasked), and the B-factor is −31.50038. The corrected FSC differs by at most 0.0229
(at 2.508 Å), and the map-to-map FSC is ≥ 0.706 to Nyquist.

| leg | instance | refine wall | billed (EC2) | $/hr | compute $/result | billed $/result | speed-up | per-refinement cost |
|---|---|---|---|---|---|---|---|---|
| 1×L4, 3 × 6 | `g6.4xlarge` | 234.3 s | 554 s | 1.3232 | **0.0861** | **0.2036** | 1 | 1 |
| 4×L4, 5 × 6 | `g6.12xlarge` | **109.8 s** | 560 s | 4.6016 | 0.1404 | 0.7158 | 2.13× | 1.63× |

The 4×L4 billed window holds 228 s ($0.29) of the runner's minimum-uptime hold. Its leg finished at
252 s of uptime, and the hold exists only because lagotto relaunches a job it has not yet seen running
([gpu-gromacs](../gpu-gromacs/README.md#the-cpu-canaries--resultsw0--all-on-c7ilarge-00297)).

**Four cards buy 2.13×, not 4×, and cost 63% more per refinement.** The layouts differ by design (two
followers on one card against one per card), so this is the shape a user would choose, not a
one-variable scaling curve. The 1 Hz `utilization.gpu` plateaus were 44.0, 45.5, 49.0 and 44.0% per
card.

| tach, `relion-l4x4` (140.4 s, 4 GPUs) | value |
|---|---|
| verdict / findings | `underutilized` / `starved`: SM active 0.09, idle in 58% of samples |
| `busy_fraction` | 0.42–0.43 per card |
| means per card, whole run (busy) | sm_active 0.087–0.088 (0.198–0.203), sm_occupancy 0.022, dram_active 0.011, fp32_active 0.007–0.008, tensor_active 0.000 |
| peak `fb_used` | 21,480 of 23,034 MiB per card |
| `sample_coverage`, gaps | 1, none; no `partial_sampling`; the 30 s canary had 31 samples on each of 4 GPUs |
| energy, per refinement | 22,870 J for 4 cards (counter); 140.4 s, 22,870 J and $0.1795 per refinement |

Per card it is the same picture as 1×L4, only idler. A fifth of the SMs are active when busy, and the
cards are idle in more than half the samples. Four cards spent 1.92× the energy of one (22,870 against
11,934 J) for 2.13× the speed.

### Spend — [`billed-windows.txt`](results/billed-windows.txt)

**$0.7452 of the $7 ceiling**, both CPU tasks by their EC2 windows (389 s each at $3.4486/hr).
The ten refusals launched nothing. **The watches spent $0.9194 of their $6.25**: 1×L4 $0.2036 (554 s
at $1.3232/hr) and 4×L4 $0.7158 (560 s at $4.6016/hr). B3's total is $1.6646.
