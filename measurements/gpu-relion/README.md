# RELION on GPUs: B3 (#125), NGC's CUDA build of relion-real's Refine3D

> **No GPU row yet: `g6.4xlarge` (1×L4) and `g6.12xlarge` (4×L4) were refused in every us-west-2
> zone on 2026-12-20, ten dated tries.** The same-digest CPU leg ran: NGC's CUDA build, run CPU-only
> on `c8a.16xlarge`, refines the tutorial's 4,452 particles in 266.0 s ($0.3257 billed) to the
> depositors' 3.153109 Å, once you bypass the image's entrypoint, which refuses to start without a GPU.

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
The binary is `/usr/local/relion/sm86/bin/relion_refine_mpi`, `693c9b4e…`. `sm86` is the build
that an sm_89 L4 would most plausibly be handed. Whether nventry hands it that build is still
untested, because no L4 was placed.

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

### The GPU legs were not placed — `results/b3-no-capacity.txt`

| leg | instance | layout (pre-registered) | outcome |
|---|---|---|---|
| 1×L4 | `g6.4xlarge` (16 vCPU) | 3 ranks × 6 threads, `--gpu "0:0"` (two followers on one card) | refused unpinned and in us-west-2a, b, c and d, 08:17:02–08:17:44Z |
| 4×L4, the depositors' shape | `g6.12xlarge` (48 vCPU) | 5 ranks × 6 threads, `--gpu "0:1:2:3"` | refused unpinned and in us-west-2a, b, c and d, 08:18:21–08:19:01Z |

Each refusal pinned to a zone named the other three as available. Each leg got one unpinned try
and one pass over the zones, with no second pass (spawn#1757: task run has no zone fallback). So
there is no GPU $/result and no 1×L4-against-4×L4 scaling here. Nothing about either is
established.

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

### Spend — [`billed-windows.txt`](results/billed-windows.txt)

**$0.7452 of the $7 ceiling**, both CPU tasks by their EC2 windows (389 s each at $3.4486/hr).
The ten refusals launched nothing.
