# Do you need a GPU, and which one — matching the SKU to the workload

> **A GPU sells compute and memory bundled in a fixed ratio, and you pay for both whether your code uses them or not.** Small-system MD is compute-bound with a sub-gigabyte footprint, so the biggest cards are the wrong *ratio*, not merely more than you need. This is the same mistake made on-prem — the cloud just prices it per hour instead of burying it in a capital purchase.

Two readers ask this question and they need different answers: one is **cost-bound** ($/result), the other **deadline-bound** (time to answer). They can point opposite ways, so both are reported here. Rate × wall, billed-vs-compute, and the cross-build trap are [cost per result](cost-per-result.md)'s job; this page is about accelerators and the fraction of one you actually use.

## Measured: GROMACS and Amber on the same cards

Water boxes of about 20k atoms: GROMACS on 21,087 SPC atoms at 25,000 steps ([measured](../measurements/gpu-gromacs/README.md)), Amber on 18,310 TIP3P atoms at 250,000 ([measured](../measurements/gpu-amber/README.md)). GROMACS ran 392.8 ns/day on an L4, 489.7 on an L40S and 287.3 on an A10G. Amber ran 544.6 on the L4 and 768.5 on the L40S, at a steady 91% and 88% of the card and $0.043 and $0.070 per ns. Read utilisation as a plateau from a 1 Hz series, not a mean, because a mean over a short run is dominated by startup and can mislead in either direction.

**On small MD systems the faster card is the worse buy per result.** On Amber, L40S computes 1.41× faster than L4 and costs 1.62× more per result. That stops holding as the work grows (below). The newest mid-card beat the older bigger one outright: L4 is both faster *and* cheaper than A10G.

**Amber saturates a mid-range GPU; GROMACS 2023.2 did not, and 2026.3 does.** `pmemd.cuda` holds 88–91% on both cards and is ~1.4× faster than GROMACS here, so for Amber a faster card buys real speedup and the decision is honestly price-per-result. One NGC GROMACS 2023.2 job averaged 24–35% of the card and never settled into a plateau in a 25,000-step run. The conda-forge 2026.3 CUDA build holds an L4 at a 90% plateau on the same box over 1,250,000 steps, but only 55% on the 82k-atom benchMEM, whose update has to run on the CPU ([measured](../measurements/gpu-gromacs/README.md)). The build and the system decide it, not the code's name.

**December's pinned builds mostly say the same about price.** On the same bytes, an L40S or an RTX PRO 4500 (Blackwell) computes 1.12–2.47× faster than an L4 for GROMACS, Amber and OpenMM at ~20k and ~90k atoms. In eleven of those twelve pairs it costs 7–105% more per nanosecond. The exception is OpenMM's 92k-atom ApoA1 on the L40S, 2.47× faster and 7% cheaper per ns. At ~90k atoms the crossover to the bigger card has begun for OpenMM, but not for Amber or GROMACS ([GROMACS](../measurements/gpu-gromacs/README.md), [Amber](../measurements/gpu-amber/README.md), [OpenMM](../measurements/gpu-openmm/README.md)). On bigger work in two other codes the L40S is the cheaper result outright: LAMMPS' 128k-atom rhodopsin (double-precision KOKKOS) runs 1.97× the L4 at 14% less per ns, and an 86.6M-parameter bf16 decoder trains at 3.33× the L4 at half the cost per token ([LAMMPS](../measurements/gpu-lammps/README.md), [PyTorch](../measurements/gpu-pytorch/README.md)). Measured one job at a time, the RTX PRO 6000 is cheaper than the L4 only on ApoA1 ($0.0826/ns, the cheapest ApoA1 nanosecond measured); in the other five pairs the L4 still wins. Going smaller does not pay either: a quarter-L4 (`g6f`, a vGPU slice) runs at 0.15–0.25 of the L4's speed for half its price, so 2.0–3.2× the L4's $/ns ([GROMACS](../measurements/gpu-gromacs/README.md#cross-region-watch-groups-the-rtx-pro-6000-and-the-quarter-l4-125-2026-12-22)). Measure the L4 and the next card up on your own size before assuming either way.

## The binding constraint decides — and memory usually isn't it

Amber uses **1.7% of an L4's HBM** (386 MB of 23,034). On an H200 the same run would touch **0.3% of 141 GB**. But "96% of memory wasted" is the wrong complaint: that memory is **unusable, not merely unused** — once compute saturates, extra memory buys nothing. Report effective cost against whichever resource *binds*; the other is stranded by construction, because you cannot buy L4 compute with 4 GB of HBM.

So the SKU's memory:compute ratio has to match the workload's. H100/H200 are memory-heavy parts built for memory-**bound** work (LLM weights, KV cache). Pointing one at a 20k-atom trajectory is paying for the wrong ratio. Memory becomes the binding constraint only when a single system genuinely doesn't fit, or when many co-resident replicas have compute to feed them.

## Fill the card before buying a bigger one

Nobody runs one system. Packing concurrent jobs onto one GPU with NVIDIA MPS converts idle silicon into throughput. With GROMACS on one L4 ([measured](../measurements/gpu-gromacs/README.md)), 1, 2, 3 and 4 jobs give aggregates of 430.1, 744.9, 757.4 and 758.2 ns/day, and the mean utilisation climbs from 27% to 94%.

Per-system throughput **degrades 2.3×** while aggregate **recovers 1.76×** and cost per result falls **42%**. The knee is sharp at **N=2**: past it you are slicing a saturated card into thinner pieces — latency lost, no throughput gained. Same shape as the CPU [scaling knee](sizing.md), one resource over: pack until saturation, then stop.

This is what makes the big-card question answerable, and it is now measured. On an RTX PRO 6000, 1, 2, 4 and 8 GROMACS jobs on the 21k-atom box give 2,145.8, 2,856.9, 3,953.3 and 4,007.5 ns/day. **The knee is N = 4, at $0.0204 per ns: the cheapest small-system nanosecond measured**, below the L4's best packed rung ($0.0271). From N = 4 to 8, DCGM (tach) shows the SMs filling from 0.78 to 0.86 while throughput gains 1.4% and energy per ns rises 11%, which `utilization.gpu`, already at 96–98%, cannot show ([measured](../measurements/gpu-gromacs/README.md)). So a big card can be the cheapest result, but only when you keep it packed. An H100/H200 is justified when you can keep it that full — or when one system is large enough to need the memory — and not otherwise.

**A high plateau is not a full card.** `utilization.gpu` is the fraction of time a kernel is running, not the fraction of the chip in use. On one L4, packing still added 25% to OpenMM from a 98% plateau and 33% to Amber from 92%, while GROMACS 2026.3 gained 14% at N = 2 and then lost 19% by N = 4, four jobs on 4 host cores ([OpenMM](../measurements/gpu-openmm/README.md), [Amber](../measurements/gpu-amber/README.md), [GROMACS](../measurements/gpu-gromacs/README.md)). Measure the packing curve; the plateau only says whether the card is ever idle.

## Time to answer is not compute time

A deadline-bound reader should note that wall clock has four parts: **acquisition + boot + setup + compute**, and only the last one appears in a benchmark.

- **Acquisition is the term no rate card shows.** Every CPU type here placed first-try in ~25 s. GPUs needed a capacity watch across multiple regions; L40S was catchable only in a third region, and the newest cards went unobtained for hours. A card you cannot get is infinitely slow, and that risk rises with card size.
- **Setup can dominate a short job.** A first Amber run in September spent **36 s before touching the GPU** ([measured](../measurements/gpu-amber/README.md)) against 8 s of actual MD; the second run in the same instance started in **1 s**. In December, rebuilt with native cubins and no PTX and run from a container with the tree on tmpfs, the first run took **3 s** and the second 1 s. So it was not a JIT, and the September route (native, on a lazily restored DLAMI root disk) is the one that paid it; which part of that route is not separated.

That kind of cost is per *fresh* instance, so it scales with campaign shape, not job count: a thousand one-job instances pay it a thousand times. Measure the first-run cost on your own card and route before designing around it; if it holds, packing many jobs into one instance pays it once.

## What to take away

1. **Check utilization before buying capability.** A plateau under ~50% means the answer is packing or a smaller card, not a bigger one.
2. **Match the ratio.** Compute-bound with a small footprint → the cheapest card that saturates. Memory-bound → pay for HBM.
3. **Price the wait.** Include acquisition and setup, and remember an unobtainable card has infinite time-to-answer.
4. **Two axes, stated separately** — $/result and time-to-answer genuinely disagree here, and which one rules is the reader's constraint, not ours.

Numbers here are the small- and medium-system rungs; utilization rises with system size, which moves the crossover. H100 rows are pending capacity. The RTX PRO 6000 and the quarter-L4 were refused in us-west-2 for 48 hours and then landed in us-east-2 through a cross-region watch group ([measured](../measurements/gpu-gromacs/README.md)). The Blackwell `g7` that failed in GROMACS `mdrun` in September ran GROMACS, Amber and OpenMM cleanly in December on builds with `sm_120` code ([measured](../measurements/gpu-gromacs/README.md)).
