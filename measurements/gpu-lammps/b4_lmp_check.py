#!/usr/bin/env python3
"""B4 (#125): LAMMPS step-0 fixed points from this task's run-0 logs (b4_lmp.sh wrote them).

    b4_lmp_check.py <dir> <gpu|cpu>

Prints check lines in b2_in_lib.sh's format ("name PASS|FAIL|---- detail", name without spaces) and
writes s0-values.tsv (every term of every run-0 log, %.17g as LAMMPS printed it). Never raises: a missing
log is a FAIL line, not a traceback.

The pre-registered bounds (the #125 plan, section 6):
  * upstream's committed reference, bench/log.15Jul25.rhodo.fixed.g++.1 at patch_22Jul2025, step 0 of the
    32,000-atom system, PPPM grid 25 32 32 and g_ewald 0.24883488: every term within 1e-4, one unit in the
    reference's last printed digit (lammps-real's identity, unchanged);
  * GPU (KOKKOS, double) vs the same binary's CPU styles, the recipe's 128,000 atoms, every term < 1e-8
    relative: double precision, so a reordered sum is ~1e-12..1e-10 while one missing term is ~1e-3;
  * its control: the CPU styles at PPPM accuracy 1e-5 instead of 1e-4 (a different mesh and Ewald split)
    must move some term past 1e-8, or the bound cannot see a method difference;
  * the 32,000-atom system vs the CPU twin's values (envs-x86_64/md-f7ed8789d24e, the same LAMMPS version
    from the CPU build, lammps-real's AMD run, 10 decimals): every term < 1e-8 relative.
"""
import os
import re
import sys

D, MODE = sys.argv[1], sys.argv[2]
TERMS = ["KinEng", "PotEng", "E_bond", "E_angle", "E_dihed", "E_impro", "E_vdwl", "E_coul", "E_long", "Press", "Volume"]
REF = {"KinEng": 21444.8313, "PotEng": -46801.0370, "E_bond": 2537.9940, "E_angle": 10921.3742,
       "E_dihed": 5211.7865, "E_impro": 213.5116, "E_vdwl": -2307.8634, "E_coul": 207025.8934,
       "E_long": -270403.7333, "Press": -149.3300, "Volume": 307995.0335}
REF_GRID, REF_G = "25 32 32", "0.24883488"
# measurements/lammps-real/results/5k/amd/results.tsv (c8a.16xlarge, the CPU twin), ref_step0_*
TWIN = {"KinEng": 21444.8312841475, "PotEng": -46801.0370262907, "E_bond": 2537.9940105865,
        "E_angle": 10921.3742085767, "E_dihed": 5211.7864995514, "E_impro": 213.5115854455,
        "E_vdwl": -2307.8634154552, "E_coul": 207025.8933711358, "E_long": -270403.7332861313,
        "Press": -149.3299953678, "Volume": 307995.0335}


def line(name, ok, detail):
    st = "----" if ok is None else ("PASS" if ok else "FAIL")
    print("%-34s %s  %s" % (name, st, detail))


def text(f):
    try:
        return open(os.path.join(D, f), encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def step0(log):
    """The step-0 row of a `thermo_style custom` run 0, as {column: float}; {} if absent."""
    lines = text(log).splitlines()
    for i, ln in enumerate(lines):
        t = ln.split()
        if t and t[0] == "Step" and i + 1 < len(lines):
            try:
                return dict(zip(t, (float(x) for x in lines[i + 1].split())))
            except ValueError:
                return {}
    return {}


def worst_rel(a, b):
    """max over TERMS of |a-b|/|b|, the term, and whether every term was present and finite."""
    w, wt, ok = -1.0, "none", True
    for k in TERMS:
        if k not in a or k not in b or b[k] != b[k] or a[k] != a[k]:
            ok = False
            continue
        r = abs(a[k] - b[k]) / abs(b[k]) if b[k] != 0 else (0.0 if a[k] == 0 else float("inf"))
        if r > w:
            w, wt = r, k
    return w, wt, ok


def per_term(a, b):
    return " ".join("%s:%.2e" % (k, abs(a[k] - b[k]) / abs(b[k])) for k in TERMS if k in a and k in b and b[k])


logs = sorted(f for f in os.listdir(D) if f.startswith("s0-") and f.endswith(".log"))
vals = {f[:-4]: step0(f) for f in logs}
with open(os.path.join(D, "s0-values.tsv"), "w") as fh:
    fh.write("run\t" + "\t".join(TERMS) + "\n")
    for k, v in sorted(vals.items()):
        fh.write(k + "\t" + "\t".join(repr(v.get(t, float("nan"))) for t in TERMS) + "\n")

base = "s0-base-kk" if MODE == "gpu" else "s0-base-cpu"
b = vals.get(base, {})
lb = text(base + ".log")
g = re.search(r"G vector \(1/distance\) = (\S+)", lb)
grid = re.search(r"^\s+grid = (\d+ \d+ \d+)", lb, re.M)
miss = [k for k in REF if k not in b]
dev = max((abs(b[k] - REF[k]) for k in REF if k in b), default=float("inf"))
ok = not miss and dev <= 1e-4 and bool(grid) and grid.group(1) == REF_GRID and bool(g) and g.group(1) == REF_G
line("base-vs-upstream-reference", ok, "%s: max |term - reference| %.2e (bound 1e-4); grid %s (want %s); g_ewald %s (want %s)%s" % (
    base, dev, grid.group(1) if grid else "missing", REF_GRID, g.group(1) if g else "missing", REF_G,
    "; missing " + ",".join(miss) if miss else ""))
w, wt, ok = worst_rel(b, TWIN)
line("base-vs-cpu-twin", ok and w < 1e-8, "%s vs lammps-real's CPU twin (AMD, 10 decimals): worst %.3e in %s (bound 1e-8); %s" % (base, w, wt, per_term(b, TWIN)))

cpu = vals.get("s0-128k-cpu", {})
ctl = vals.get("s0-128k-cpu-pppm1e-5", {})
w, wt, ok = worst_rel(ctl, cpu)
line("control-pppm1e-5-vs-1e-4", ok and w > 1e-8, "the CPU styles at PPPM 1e-5 vs 1e-4, 128,000 atoms: worst %.3e in %s (must exceed 1e-8); %s" % (w, wt, per_term(ctl, cpu)))
t0 = vals.get("s0-128k-cpu-table0", {})
w, wt, ok = worst_rel(t0, cpu)
line("observed-table0-vs-table12", None, "CPU styles, pair_modify table 0 vs the default table 12: worst %.3e in %s; %s" % (w, wt, per_term(t0, cpu)))
if MODE == "gpu":
    kk = vals.get("s0-128k-kk", {})
    w, wt, ok = worst_rel(kk, cpu)
    line("step0-gpu-vs-cpu-same-binary", ok and w < 1e-8, "KOKKOS on the GPU vs the CPU styles, 128,000 atoms, every term: worst %.3e in %s (bound 1e-8); %s" % (w, wt, per_term(kk, cpu)))
    kt = vals.get("s0-128k-kk-table0", {})
    w, wt, ok = worst_rel(kt, t0)
    line("observed-gpu-vs-cpu-table0", None, "both at pair_modify table 0: worst %.3e in %s; %s" % (w, wt, per_term(kt, t0)))
    line("observed-s0-128k-kk", None, " ".join("%s=%r" % (k, kk.get(k)) for k in TERMS))
line("observed-s0-128k-cpu", None, " ".join("%s=%r" % (k, cpu.get(k)) for k in TERMS))
