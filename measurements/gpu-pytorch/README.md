# PyTorch on GPUs: conda-forge's 2.14.1 cuda129 build, the recipe's version, and the same binary on a CPU

> **One L4 trains a fixed 86.6M-parameter decoder at 45,371 tokens/s (bf16 autocast, batch 32), $0.0081 per
> million tokens. That is 38× the same binary on 16 Zen 5 cores and a twenty-fifth of the cost per token.
> The card is full from batch 8, so a bigger batch buys no speed, and memory is the wall: batch 64 runs out
> of the L4's 22 GiB.** The recipe's identities hold on the card except the SVD's, which failed on both runs
> (1.010e-13, then 1.559e-13, against the recipe's 1e-13). The cause is cuSOLVER's default Jacobi driver.
> The fail is recorded, not loosened. **The L40S (placed by a hosted lagotto watch) runs 3.33× the L4 at
> half its cost per token ($0.00412 per million at batch 16), and its wall is batch 128.** Its SVD misses by
> the same 1.559e-13.
> **The RTX PRO 6000 (landed in us-east-2 by a cross-region watch) is the cheapest token: 1131.066 Mtok/hr at
> batch 256, $0.00297 per million, and the only ladder that keeps climbing past batch 8.** Its SVD misses too
> (1.444e-13).
>
> **B5 (2026-12-24): the H100 trains 1754.847 Mtok/hr at batch 128, 1.55× the RTX PRO 6000. On Spot ($4.8312/hr) that
> is the cheapest token, $0.00275; on demand it is $0.00392, dearer than the RTX PRO 6000.** Batch 256 runs out of
> its 80 GB. The SVD misses as on every card.

## December 2026, B4 (#125)

The build is conda-forge `pytorch-2.14.1-cuda129_generic_py314_h176d184_200` (libtorch
`cuda129_generic_hca2a637_200`, cuDNN 9.10.2, cuBLAS 12.9.3, MAGMA 2.10.0). That is the recipe's version, and
its feedstock build 0 matches the recipe's CPU build (`cpu_generic_…_0`). It is installed offline from
[`single-cell-957f8c9c38e0-cuda129-pytorch`](../../envs-x86_64/single-cell-957f8c9c38e0-cuda129-pytorch.linux-64.lock),
the recipe's `single-cell` twin with that one build swapped. The lock has 552 packages, and 510 of the 533
arm64 versions are identical. PyTorch comes into `single-cell` through `spatialdata` and is not declared,
so `lock_env_x86.py --build` now accepts a locked but undeclared package. Every GPU task is a host command
on the B2 template ([`b2_host.sh`](../gpu-gromacs/b2_host.sh); spawn#1758). 2026-12-20 (UTC), spawn
0.179.0, us-west-2, on-demand, DLAMI `ami-08fbb02d44c187ac9`, driver 620.70.10 (CUDA ceiling 13.5), CUDA
runtime 12.9.

Two scripts:

- [`b4_torch.py`](b4_torch.py) is the [pytorch recipe](../../recipes/pytorch/README.md)'s
  [`identities.py`](../../recipes/pytorch/identities.py) on a device, at the recipe's bounds. TF32 is off,
  and `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set for determinism. On the card it adds three things: the
  logistic optimum against the same binary's CPU optimum, the training path on the card against the CPU
  (reported), and the CUDA kernels torch.profiler saw.
- [`b4_ladder.py`](b4_ladder.py) is the memory ladder: a fixed decoder-only transformer with 12 pre-LN
  blocks, d_model 768, sequence 1024, vocabulary 1024 and 86,628,864 parameters. It uses AdamW and bf16
  autocast, and each sequence follows a planted successor permutation, so the loss can fall. The batch
  doubles from 8 until a rung runs out of memory. That first OOM is the wall, recorded and not retried.
  Each rung is its own process and its own ≥ 60 s window (65 s of timed steps after 3 warm-up steps).

### The L4 — `results/b4-l4/`, `results/b4-l4id/`

`g6.4xlarge` for the ladder (`g6.2xlarge` was refused), us-west-2c:

| batch | tokens/s | Mtok/hr | plateau | HBM peak (nvidia-smi) | torch max allocated | $/Mtok |
|---|---|---|---|---|---|---|
| 8 | 44,680.2 | 160.849 | 100% | 4,830 MiB | 4,299 MiB | 0.00823 |
| 16 | 45,204.8 | 162.737 | 100% | 7,656 MiB | 7,004 MiB | 0.00813 |
| 32 | **45,370.9** | **163.335** | 100% | 13,330 MiB | 12,447 MiB | **0.00810** |
| 64 | **out of memory**: `CUDA out of memory. Tried to allocate 256.00 MiB. GPU 0 has a total capacity of 22.08 GiB of which 68.19 MiB is free` | | | 22,546 MiB | 22,259 MiB | — |

Each rung's loss fell from 6.8 (ln 1024 = 6.93) to 0.0036, 0.024 and 0.0118: the planted successor table
was learned. Every rung used the same 86,628,864 parameters and one host core. **Throughput is flat from
batch 8 (+1.5% to batch 32) at a 100% plateau, so the card is saturated before memory binds**. Batch 32 holds
2.8× batch 8's HBM for 1.5% more tokens, and batch 64 does not fit.

**The recipe's identities on the L4** (fp64, TF32 off; the ladder task, then `b4-l4id` on `g6.2xlarge`,
us-west-2c, after `b4_torch.py` stopped hiding its later checks behind its first failure):

| check | bound (the recipe's) | L4, CUDA |
|---|---|---|
| gradcheck + gradgradcheck, 7 cases; a 0.1%-wrong backward rejected | all `True` | 7 of 7; rejected |
| closed-form gradient, Hessian, `nn.LSTMCell` | `< 1e-13`, `< 1e-14`, `< 1e-14` | 0, 0, 2.220e-16 |
| solve backward error; eigh; cholesky; lstsq (`gels`, the only CUDA driver) | `< 1e-14`, `< 1e-13`, `< 1e-14`, `< 1e-13` | 2.004e-16, 2.713e-15, 2.438e-16, 2.042e-16 |
| **svd: ‖USVᵀ−A‖/‖A‖, ‖UᵀU−I‖** | **`< 1e-13`** | **failed both times**: 1.010e-13 on the first run, then 9.270e-14 and **1.559e-13** |
| logistic MLE vs statsmodels and sklearn; score equation | `< 1e-6`; `< 1e-7` | 3.545e-09; 5.090e-10 |
| **logistic: the card's optimum vs the same binary's CPU optimum** | **`< 1e-6`** (a convex fixed point) | **5.551e-17** |
| OLS by LBFGS vs lstsq; MLP held-out MSE / σ²; the linear control | `< 1e-8`; 0.8–1.5; `> 3` | 3.822e-10; 1.1830; 17.43 |
| same seed, deterministic algorithms, twice on the card | bit-identical | identical; a different seed differs by 1.396 |
| offload: the device torch used; kernels in torch.profiler's list | the CUDA device | `NVIDIA L4`, `sm_89`; `cutlass_80_tensorop_d884gemm` (FP64 tensor-op GEMM), `getrf`, `pytorch_flash::flash_fwd_kernel` |

**The SVD miss is the default cuSOLVER driver's, not the GPU's.** The script reconstructs with each
driver and reports the residual, without asserting it. The default path gives the same number as `gesvdj`
(9.270e-14), while `gesvd` gives 4.652e-15 and `gesvda` 1.965e-15, against the recipe's 2.8e-15 on the
CPU. The default's two runs also differ (1.010e-13, then 9.270e-14). The recipe's bound is about
2.3 n·ε for n = 200, and it stays. The training path on the card differs from the CPU's from the first
step (max parameter difference 1.431e-06 after 300 epochs). It is a path, so only its held-out score is
compared, and that is the same, 1.1830. Reported throughput: fp64 GEMM 401.8 GFLOP/s, fp32 13,222.9 and
bf16 77,293.1.

### Same binary, CPU only — `results/b4-c8a/`

**The CUDA build runs on a GPU-less `c8a.4xlarge`.** `torch.cuda.is_available()` is `False` there, and
the run uses the binary's CPU path (`AVX512`, OpenBLAS 0.3.34 `Cooperlake`). Every identity of the recipe
holds at the recipe's bounds, at the recipe's x86 values: SVD reconstruction 2.808e-15, the logistic fit
3.545e-09 from statsmodels and sklearn, held-out MSE 1.1830 σ², seeded training bit-identical, and 1
thread equal to 16. The ladder's batch 8 ran 120 s of timed steps:

| box | device | batch 8 tokens/s | Mtok/hr | $/hr | $/Mtok |
|---|---|---|---|---|---|
| L4, `g6.4xlarge` | CUDA, bf16 autocast | 44,680.2 | 160.849 | 1.3232 | 0.00823 |
| `c8a.4xlarge` | CPU, 16 threads, bf16 autocast | 1,185.6 | 4.268 | 0.8622 | 0.2020 |

**The L4 is 37.7× the same binary on 16 Zen 5 cores, at a twenty-fifth of the cost per token.** The CPU
rung used 15.79 cores. Its loss fell from 6.8008 to 4.3795 in 18 steps.

### The card ladder

| card | instance | outcome |
|---|---|---|
| L4 | `g6.4xlarge` | above |
| L40S | `g6e.2xlarge` | refused (21:37–21:38Z), then a hosted lagotto watch: below |
| RTX PRO 6000 | `g7e.2xlarge` | refused (21:39Z), then a hosted lagotto watch: 530 polls, 2026-12-20T23:57Z to 2026-12-22T20:07Z, never landed; then a cross-region watch group, landed in us-east-2c: below |

The two card tasks ([`b4-l40s.task.json`](b4-l40s.task.json), [`b4-rtx6000.task.json`](b4-rtx6000.task.json))
carry the LAMMPS leg too. On 2026-12-20 at 23:57Z both went to hosted lagotto watches, on the launch path in
[gpu-gromacs](../gpu-gromacs/README.md#hosted-lagotto-watches-for-the-capacity-blocked-legs-125-2026-12-20):
[`b4w-l40s.lagotto.yaml`](b4w-l40s.lagotto.yaml), capped at $1.50, and
[`b4-rtx6000.lagotto.yaml`](b4-rtx6000.lagotto.yaml), capped at $2.25. Each cap is about 2× a 20-minute
estimate from the L4 windows. `b4w-l40s` is `b4-l40s` without its DCGM canary
([`b4_watch.sh`](b4_watch.sh)), because the L40S canary had already passed on that card's first landing.

**The L40S, `results/b4-l40s/`.** It was refused 35 times and landed at 02:57:54Z on 2026-12-21 in
us-west-2a, 3 h 0 min after arming. The LAMMPS leg in the same task passed ([gpu-lammps](../gpu-lammps/README.md)).
This leg ran its ladder and failed its identities (`status: FAIL: identities`), on the SVD alone, as on
the L4. The instance terminated itself, and every file is in the bucket. 8 threads, one host core busy:

| batch | tokens/s | Mtok/hr | plateau | HBM peak (nvidia-smi) | torch max allocated | $/hr | $/Mtok |
|---|---|---|---|---|---|---|---|
| 8 | 146,094.0 | 525.938 | 99.0% | 5,225 MiB | 4,299 MiB | 2.2421 | 0.00426 |
| 16 | **151,291.0** | **544.648** | 100.0% | 8,095 MiB | 7,003 MiB | 2.2421 | **0.00412** |
| 32 | 148,554.3 | 534.795 | 100.0% | 13,613 MiB | 12,447 MiB | 2.2421 | 0.00419 |
| 64 | 150,774.0 | 542.787 | 100.0% | 24,719 MiB | 23,284 MiB | 2.2421 | 0.00413 |
| 128 | **out of memory**: `Tried to allocate 512.00 MiB. GPU 0 has a total capacity of 44.44 GiB of which 394.38 MiB is free` | | | 45,113 MiB | 44,485 MiB | | — |

**The bigger card is the cheaper token.** The L40S runs 3.33× the L4's best rung (544.648 against 163.335
Mtok/hr) for 1.69× the price, so it costs 0.51× as much per token. Like the L4, it is flat from batch 8
(+3.6% at its best), and its memory moves the wall from batch 64 to 128. Each rung trained (loss 6.8 to
0.0027, 0.0004, 0.0001 and 0.0016) on the same 86,628,864 parameters.

The identities match the L4's on every check. The SVD again fails at 9.270e-14 and 1.559e-13, the L4's
second run to every printed digit. `gesvd` gives 3.389e-15 and `gesvda` 1.965e-15. Solve is 2.016e-16,
logistic 3.545e-09 and 5.551e-17 from the CPU optimum, MLP 1.1830, and the same seed is bit-identical.
Reported throughput: fp64 GEMM 910.5 GFLOP/s, fp32 49,143.1 and bf16 248,869.7.

**The RTX PRO 6000, `results/b4-rtx6000/`.** On 2026-12-22, after us-west-2 had refused it for 48 hours,
the same spec went to a cross-region lagotto watch group. That group had one member each in us-west-2,
us-east-1 and us-east-2
([gpu-gromacs](../gpu-gromacs/README.md#cross-region-watch-groups-the-rtx-pro-6000-and-the-quarter-l4-125-2026-12-22)).
The us-east-2 member landed in us-east-2c at 23:13:24Z, on the 32nd poll, 2 h 35 min after arming.
Staging read the us-west-2 bucket cross-region, so no staging time is read from it. The LAMMPS leg passed
([gpu-lammps](../gpu-lammps/README.md)). This leg ran its ladder and failed its identities on the SVD
alone (`status: FAIL: identities`), as on the other two cards. The instance terminated itself, and every
file is in the bucket. It ran 8 threads, with one host core busy, at $3.3631/hr:

| batch | tokens/s | Mtok/hr | plateau | HBM peak (nvidia-smi) | torch max allocated | $/Mtok |
|---|---|---|---|---|---|---|
| 8 | 246,892.3 | 888.812 | 99.0% | 5,447 MiB | 4,300 MiB | 0.00378 |
| 16 | 292,782.5 | 1054.017 | 99.0% | 8,305 MiB | 7,003 MiB | 0.00319 |
| 32 | 288,704.6 | 1039.336 | 100.0% | 13,863 MiB | 12,446 MiB | 0.00324 |
| 64 | 301,336.0 | 1084.81 | 100.0% | 24,909 MiB | 23,285 MiB | 0.00310 |
| 128 | 309,290.1 | 1113.444 | 100.0% | 47,611 MiB | 45,178 MiB | 0.00302 |
| 256 | **314,184.9** | **1131.066** | 100.0% | 92,627 MiB | 89,115 MiB | **0.00297** |
| 512 | **out of memory**: `Tried to allocate 3.00 GiB. GPU 0 has a total capacity of 95.03 GiB of which 1.66 GiB is free` | | | 95,613 MiB | 95,925 MiB | — |

**The biggest card is the cheapest token, and the only one whose ladder climbs.** Its best rung is
6.92× the L4's and 2.08× the L40S's, at 1.50× the L40S's price, so it costs 0.72× the L40S's and 0.37×
the L4's per token. The L4 and L40S are flat from batch 8. This card gains 27% from batch 8 to 256, and
tach shows why: batch 8 is `occupancy-limited` (`low_occupancy`, `sm_occupancy` 0.172), and
`sm_active` climbs from 0.578 to 0.906 by batch 256. Every rung trained the same 86,628,864 parameters
(final loss 0.0032, 0.0025, 0.0, 0.0, 0.0013, 0.011).

The identities match the other cards on every check except the SVD's digits. The SVD fails at 1.036e-13
and 1.444e-13. `gesvd` gives 3.866e-15 and `gesvda` 2.347e-15, so the failure is the default driver's
path again. Solve is 2.747e-16, logistic 3.545e-09 and 6.939e-17 from the CPU optimum, and the same seed
is bit-identical.

### tach (DCGM) — `results/*/tach/`, `results/*/tach-canary/`

[tach](https://github.com/scttfrdmn/tach) v0.1.2 (release binary, sha256 `3f620de4…`, attestation
verified) ran on the host with its default `triage` profile around each window
([`b4_host.sh`](b4_host.sh): the container marks each window's start and end, and the host wraps a wait on
them). The DCGM 4.8 canary on each box ran first, as described in [gpu-lammps](../gpu-lammps/README.md).

On the L4 the canary gave 31 rows, `dcp: true` and `sample_coverage` 1 on both boxes, with
`fp64_active`, `tensor_imma_active` and `tensor_hmma_active` unsupported. Every window had coverage 1 and
no sampling gaps:

| window | verdict, findings | busy_fraction | sm_active | sm_occupancy | dram_active | fp32 | tensor | fb_used peak | energy | per Mtok |
|---|---|---|---|---|---|---|---|---|---|---|
| batch 8 | `oversized memory`; `memory_headroom` | 0.944 | 0.868 | 0.439 | 0.634 | 0.019 | 0.366 | 4,830 MiB | 4,846.035 J | $0.00877, 1,666 J |
| batch 16 | `busy (SM active 0.89); no bottleneck flagged` | 0.944 | 0.889 | 0.443 | 0.655 | 0.020 | 0.395 | 7,656 MiB | 4,881.037 J | $0.00865, 1,655 J |
| batch 32 | `busy (SM active 0.90); no bottleneck flagged` | 0.945 | 0.903 | 0.434 | 0.637 | 0.021 | 0.428 | 13,330 MiB | 5,008.378 J | $0.00881, 1,680 J |
| batch 64 (OOM) | `underutilized`; `starved` | 0.167 | 0.046 | 0.023 | 0.059 | 0.001 | 0.022 | 22,546 MiB | 192.411 J | — |
| identities | `underutilized; tensor cores idle; oversized memory`; `starved`, `tensor_idle`, `memory_headroom` | 0.059 | 0.028 | 0.005 | 0.001 | 0.002 | 0.000 | 730 MiB | 1,194.157 J | — |

On the L40S (its canary ran on b2f-l40s and was not repeated), every window again had coverage 1 and no
gaps:

| L40S window | verdict, findings | busy_fraction | sm_active | sm_occupancy | dram_active | fp32 | tensor | fb_used peak | energy | per Mtok |
|---|---|---|---|---|---|---|---|---|---|---|
| batch 8 | `oversized memory`; `memory_headroom` | 0.944 | 0.801 | 0.372 | 0.550 | 0.016 | 0.302 | 5,224 MiB | 20,928.844 J | $0.004537, 2,202 J |
| batch 16 | `oversized memory`; `memory_headroom` | 0.944 | 0.819 | 0.409 | 0.627 | 0.016 | 0.316 | 8,094 MiB | 21,809.707 J | $0.004379, 2,215 J |
| batch 32 | `busy (SM active 0.85); no bottleneck flagged` | 0.944 | 0.852 | 0.467 | 0.678 | 0.015 | 0.301 | 13,612 MiB | 22,039.176 J | $0.004474, 2,280 J |
| batch 64 | `busy (SM active 0.88); no bottleneck flagged` | 0.944 | 0.876 | 0.488 | 0.684 | 0.015 | 0.311 | 24,718 MiB | 22,487.222 J | $0.004450, 2,288 J |
| batch 128 (OOM) | `underutilized`; `starved` | 0.333 | 0.173 | 0.096 | 0.144 | 0.003 | 0.061 | 45,114 MiB | 703.48 J | — |

Per token the L40S spends 1.3× the L4's energy (2,202–2,288 J per Mtok against 1,655–1,680), at 298–316 W
against the L4's 72 W limit, and it is still cheaper per token. Its tensor pipes are 30–32% active
against the L4's 37–43%.

On the RTX PRO 6000 the box ran its own DCGM 4.8 canary: 32 rows, `dcp: true`, `sample_coverage` 1 and
no unsupported fields. The idle window read `underutilized; oversized memory`. Every window had coverage
1 and no gaps:

| RTX PRO 6000 window | verdict, findings | busy_fraction | sm_active | sm_occupancy | dram_active | fp32 | tensor | fb_used peak | energy | per Mtok |
|---|---|---|---|---|---|---|---|---|---|---|
| batch 8 | `occupancy-limited; oversized memory`; `low_occupancy`, `fp64_unused`, `memory_headroom` | 0.776 | 0.578 | 0.172 | 0.312 | 0.012 | 0.247 | 5,446 MiB | 29,888.932 J | $0.004890, 1,862 J |
| batch 16 | `oversized memory`; `fp64_unused`, `memory_headroom` | 0.844 | 0.682 | 0.213 | 0.423 | 0.016 | 0.322 | 8,304 MiB | 32,004.553 J | $0.003718, 1,681 J |
| batch 32 | `oversized memory`; `fp64_unused`, `memory_headroom` | 0.943 | 0.805 | 0.285 | 0.590 | 0.017 | 0.350 | 13,862 MiB | 32,901.627 J | $0.003420, 1,752 J |
| batch 64 | `busy (SM active 0.85); no bottleneck flagged`; `fp64_unused` | 0.944 | 0.849 | 0.314 | 0.626 | 0.017 | 0.362 | 24,908 MiB | 34,952.466 J | $0.003325, 1,784 J |
| batch 128 | `busy (SM active 0.89); no bottleneck flagged`; `fp64_unused` | 0.944 | 0.895 | 0.331 | 0.636 | 0.017 | 0.366 | 47,610 MiB | 36,384.107 J | $0.003266, 1,803 J |
| batch 256 | `busy (SM active 0.91); no bottleneck flagged`; `fp64_unused` | 0.945 | 0.906 | 0.338 | 0.650 | 0.018 | 0.373 | 92,626 MiB | 37,568.938 J | $0.003288, 1,837 J |
| batch 512 (OOM) | `underutilized`; `starved`, `fp64_unused` | 0.200 | 0.053 | 0.019 | 0.050 | 0.001 | 0.024 | 95,609 MiB | 471.300 J | — |

Per token this card spends about the L4's energy (1,681–1,862 J per Mtok, against 1,655–1,680) at 5–7×
its power (356–522 W, energy over each window, against the L4's 72 W limit). Its
sm_active is the only one that keeps rising through the ladder.

The tensor pipes are 37–43% active, DRAM 63–65%, and sm_active rises only from 0.87 to 0.90 between
batches 8 and 32, which matches the flat tokens/s. tach's per-Mtok dollars time the whole rung process,
including Python start-up, model build and warm-up, so they are 6–9% above the table's $0.0081, which
times the steps alone. Batch 8 still flags `memory_headroom`: it uses a fifth of the card, and the next
rungs show that more memory buys no speed.

### Acquisition and spend

| task | spec | outcome | EC2 window | $ |
|---|---|---|---|---|
| L4 ladder + identities, `g6.4xlarge` | [`b4-l4.task.json`](b4-l4.task.json) | ladder pass; identities **fail** (svd 1.010e-13) | 480 s | 0.1764 |
| CPU leg, `c8a.4xlarge` | [`b4-c8a.task.json`](b4-c8a.task.json) | **pass** | 388 s | 0.0929 |
| L4 identities again, `g6.2xlarge` | [`b4-l4-ident.task.json`](b4-l4-ident.task.json) | identities **fail** (svd ‖UᵀU−I‖ 1.559e-13); offload pass | 297 s | 0.0807 |
| L40S, RTX PRO 6000 | the card tasks | no capacity, 10 placements | — | 0 |
| RTX PRO 6000 + LAMMPS, `g7e.2xlarge` | [`b4-rtx6000.task.json`](b4-rtx6000.task.json), a hosted lagotto watch | no capacity: 530 polls in 44 h, disarmed at the deadline | — | 0 |
| RTX PRO 6000 + LAMMPS, `g7e.2xlarge`, us-east-2c | the same spec, a cross-region watch group (`placement.ami` set to us-east-2's DLAMI) | ladder pass; identities **fail** (svd 1.444e-13); LAMMPS pass | 1,060 s | 0.9902 (both codes) |
| L40S + LAMMPS, `g6e.2xlarge` | [`b4w-l40s.task.json`](b4w-l40s.task.json), a hosted lagotto watch | ladder pass; identities **fail** (svd 1.559e-13); LAMMPS pass | 855 s | 0.5325 (both codes) |

PyTorch's share is **$0.3500**. All of B4 cost $1.4565 of its $7.20 ceiling ([gpu-lammps](../gpu-lammps/README.md)
has the rest). The refusals are dated and verbatim in [`no-capacity.txt`](results/no-capacity.txt): seven
L4 placements and ten card placements. The windows are in [`billed-windows.txt`](results/billed-windows.txt).
The first L4 task ran the earlier `b4_torch.py` and `b4_torch.sh` (`26bff175…`, `08070f33…`, in git at
`4d20ea20`). They stopped at the first failure; the ladder script was the same. Bucket check: 56 objects for
the L4 task, 33 for the identities rerun and 13 for the CPU leg (`bucket-listing.txt` in each).

## B5 (#125, 2026-12-24): the H100 — `results/b5-h100/`

B4's identities and memory ladder, unchanged ([`b4_torch.sh`](b4_torch.sh), [`b4_ladder.py`](b4_ladder.py)), on the
H100 (`p5.4xlarge`, 16 vCPU), carried by the B5 H100 leg ([`b5-h100.task.json`](../gpu-gromacs/b5-h100.task.json)). A
cross-region watch group landed it on Spot in us-east-2b at $4.8312/hr
([gpu-gromacs](../gpu-gromacs/README.md#b5-125-2026-12-24-benchrib-the-large-size-on-five-cards-and-a-64-vcpu-cpu-leg)).
tach v0.1.3 brackets each window at `--profile triage` ([`b4_host.sh`](b4_host.sh)); the windows' summaries are
re-annotated at the Spot rate (`*.annotated.summary.json`). tach#50's synthetic matmul trio is not run here: the
tach maintainer ran it on an H100 with DCGM 4.8.0.

| batch | tokens/s | Mtok/hr | plateau | HBM peak (nvidia-smi) | torch max allocated | $/Mtok Spot (on demand) | tach verdict |
|---|---|---|---|---|---|---|---|
| 8 | 346,920.4 | 1248.913 | 99.0% | 5,497 MiB | 4,299 MiB | 0.00387 (0.00551) | `oversized memory` |
| 16 | 404,542.8 | 1456.354 | 99.0% | 8,355 MiB | 7,003 MiB | 0.00332 (0.00472) | `oversized memory` |
| 32 | 443,298.1 | 1595.873 | 100.0% | 13,765 MiB | 12,448 MiB | 0.00303 (0.00431) | `oversized memory` |
| 64 | 463,107.3 | 1667.186 | 100.0% | 24,831 MiB | 23,287 MiB | 0.00290 (0.00413) | `busy (SM active 0.84); no bottleneck flagged` |
| 128 | **487,457.6** | **1754.847** | 100.0% | 47,533 MiB | 45,179 MiB | **0.00275** (0.00392) | `busy (SM active 0.90); no bottleneck flagged` |
| 256 | **out of memory**: `Tried to allocate 768.00 MiB. GPU 0 has a total capacity of 79.19 GiB of which 485.25 MiB is free` | | | | | — | `underutilized` (`starved`, 3.9 s) |

- **On Spot the H100 is the cheapest token measured; on demand it is not.** Its best rung, 1754.847 Mtok/hr at batch
  128, is 1.55× the RTX PRO 6000's best (1131.066 at batch 256). At the Spot rate that is $0.00275 per Mtok, below
  the RTX PRO 6000's $0.00297. At the on-demand $6.88 it is $0.00392, 1.32× the RTX PRO 6000's.
- **Memory binds one rung earlier than on the RTX PRO 6000.** Batch 128 peaks at 47.5 GB of 80; batch 256 needs
  more than the H100 has, and the RTX PRO 6000's 96 GB held it (92.6 GB). The ladder climbs 41% from batch 8 to
  128; tach's busy-sample `tensor_active` rises from 0.212 to 0.353 and `sm_active` from 0.721 to 0.968.
- **The identities: every check holds but the SVD's digits,** as on the other three cards: 1.010e-13 and
  1.068e-13 against 1e-13 with the default driver (gesvdj; `gesvd` 3.947e-15, `gesvda` 2.052e-15). Solve is
  2.058e-16, the logistic optimum 3.545e-09 from statsmodels and 5.551e-17 from the same binary's CPU optimum, and
  the same seed is bit-identical. The leg's status is `FAIL: identities` on the SVD alone
  ([`b5-h100-svd`](record.toml)). The identities window reads `underutilized; oversized memory`: FP64 checks on
  small matrices leave the card idle.

