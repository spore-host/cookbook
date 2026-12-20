#!/usr/bin/env python3
"""B4 (#125): one rung of the PyTorch memory ladder -- a fixed decoder-only transformer trained at one batch
size, timed for at least SEC seconds of steady stepping. b4_torch.sh doubles the batch until a rung runs
out of memory; that first OOM is the wall, recorded and never retried.

    python3 -u b4_ladder.py --dev cuda|cpu --batch B --sec 65 --out rung.json

The model and data are fixed by the seed, so every card computes the same per-step work:
  * 12 pre-LN blocks, d_model 768, 12 heads, MLP 3072 (GELU), causal F.scaled_dot_product_attention,
    sequence 1024, vocabulary 1024, tied input/output embedding, GPT-2's N(0, 0.02) initialisation:
    86,628,864 parameters (counted in-run, and asserted equal across rungs and cards by the caller);
  * AdamW (lr 6e-4 after 10 linear warm-up steps, betas 0.9/0.95, weight decay 0.1), bf16 autocast, the
    weights and optimiser state in float32;
  * data: every sequence follows a fixed random permutation of the vocabulary from a random start token,
    so each token's successor is determined and the loss can fall from ln(1024) = 6.93 toward 0. A finite,
    falling loss is the smoke check that the rung trained; the throughput is tokens/s over the timed steps.
Exit 0 = the rung ran; 3 = out of memory (the wall); anything else = a failure. The JSON is written on
every path.
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="cuda")
ap.add_argument("--batch", type=int, required=True)
ap.add_argument("--sec", type=float, default=65.0)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261220)
ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
a = ap.parse_args()
V, S, DM, NL, NH, FF = 1024, 1024, 768, 12, 12, 3072
OUT = {"dev": a.dev, "batch": a.batch, "seq": S, "vocab": V, "d_model": DM, "layers": NL, "heads": NH,
       "dtype": "bf16 autocast, fp32 master weights", "sec_target": a.sec, "status": "started"}


def dump(code):
    with open(a.out, "w") as fh:
        json.dump(OUT, fh, indent=1, sort_keys=True)
    print(json.dumps({k: OUT[k] for k in OUT if k != "losses"}, sort_keys=True))
    sys.exit(code)


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:
    OUT["status"] = "import failed: %s" % exc
    dump(1)

torch.set_num_threads(a.threads)
OUT["threads"] = a.threads
OUT["torch"] = torch.__version__
OUT["torch_cuda"] = str(torch.version.cuda)
if a.dev == "cuda":
    OUT["device_name"] = torch.cuda.get_device_name(0)
    OUT["mem_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2 ** 20


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DM), nn.LayerNorm(DM)
        self.qkv, self.proj = nn.Linear(DM, 3 * DM), nn.Linear(DM, DM)
        self.fc, self.out = nn.Linear(DM, FF), nn.Linear(FF, DM)

    def forward(self, x):
        b, s, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, NH, DM // NH).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, s, DM))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, DM), nn.Embedding(S, DM)
        self.blocks = nn.ModuleList(Block() for _ in range(NL))
        self.lnf = nn.LayerNorm(DM)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok(idx) + self.pos.weight[: idx.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        return self.lnf(x) @ self.tok.weight.T          # tied output embedding


dev = torch.device(a.dev)
oom_types = (torch.cuda.OutOfMemoryError,) if hasattr(torch.cuda, "OutOfMemoryError") else ()
try:
    torch.manual_seed(a.seed)
    model = LM().to(dev)
    OUT["parameters"] = sum(p.numel() for p in model.parameters())
    gen = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(V, generator=gen)
    # successor table: T[t][v] = perm applied t times to v, so a sequence is T[:, start]
    T = torch.empty(S + 1, V, dtype=torch.long)
    T[0] = torch.arange(V)
    for t in range(1, S + 1):
        T[t] = perm[T[t - 1]]
    T = T.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 10))

    def batch():
        start = torch.randint(0, V, (a.batch,), generator=gen).to(dev)
        seq = T[:, start].T                               # (batch, S+1)
        return seq[:, :-1], seq[:, 1:]

    def step():
        x, y = batch()
        with torch.autocast(device_type=a.dev, dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        return loss.item()                                # a sync per step: the timing is wall time

    losses = []
    t_w = time.perf_counter()
    for _ in range(3):                                    # warm-up: allocator, cuBLAS/cuDNN heuristics
        losses.append(step())
    OUT["warmup_s"] = round(time.perf_counter() - t_w, 3)
    t0 = time.perf_counter()
    n = 0
    while True:
        losses.append(step())
        n += 1
        el = time.perf_counter() - t0
        if el >= a.sec and n >= 5:
            break
    OUT.update(status="ok", steps_timed=n, t_timed_s=round(el, 3), tokens_timed=n * a.batch * S,
               tokens_per_s=round(n * a.batch * S / el, 1), mtok_per_hr=round(n * a.batch * S / el * 3600 / 1e6, 3),
               step_s=round(el / n, 5), losses=[round(x, 5) for x in losses],
               loss_first5=round(sum(losses[:5]) / 5, 4),
               loss_last=round(sum(losses[-max(5, len(losses) // 10):]) / max(5, len(losses) // 10), 4),
               loss_finite=all(math.isfinite(x) for x in losses), ln_vocab=round(math.log(V), 4))
    if a.dev == "cuda":
        OUT["max_memory_allocated_mib"] = torch.cuda.max_memory_allocated() // 2 ** 20
        OUT["max_memory_reserved_mib"] = torch.cuda.max_memory_reserved() // 2 ** 20
    dump(0)
except oom_types as exc:
    OUT.update(status="oom", error=str(exc).splitlines()[0][:300])
    if a.dev == "cuda":
        OUT["max_memory_allocated_mib"] = torch.cuda.max_memory_allocated() // 2 ** 20
        OUT["max_memory_reserved_mib"] = torch.cuda.max_memory_reserved() // 2 ** 20
    dump(3)
except RuntimeError as exc:
    oom = "out of memory" in str(exc).lower()
    OUT.update(status="oom" if oom else "error", error="%s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
    dump(3 if oom else 1)
except Exception as exc:
    OUT.update(status="error", error="%s: %s" % (type(exc).__name__, str(exc)[:300]))
    dump(1)
