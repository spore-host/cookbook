"""B3 (#125): what the run did against the depositors' own result, REPORTED, never asserted.

    python3 -u b3_report.py <out dir> <tag> "<launched devices>"      (cwd-independent; reads /tmp/proj)

relion-real's check.py carries every assertion. This prints the path quantities beside it: the gold-standard
FSC curves against the depositors', the map-to-map FSC to Nyquist, iterations, B-factor, the run_data.star
digest against relion-real's x86 one, and each device's 1 Hz plateau by the record's rule. A description of
the run must never be able to fail it, so every block is guarded.
"""
import hashlib
import os
import re
import sys

D, TAG = sys.argv[1], sys.argv[2]
DEVS = sys.argv[3].split() if len(sys.argv) > 3 else []
P = "/tmp/proj"
NYQ = 2 * 1.244531
X86_RUN_DATA = "b8d0cd0c9bb109d77a5650afa9ba59d5a7d09fd4294dbcce281caba6dd1c4ee5"   # relion-real Intel 9x8 = AMD 9x8


def rep(k, v):
    print(f"      {k:<44} {v}")


def star(path):
    blocks, name, cols, rows, scal, in_loop = {}, None, [], [], {}, False

    def close():
        if name is not None:
            blocks[name] = (scal, cols, rows)
    for line in open(path):
        s = line.strip()
        if s.startswith("data_"):
            close()
            name, cols, rows, scal, in_loop = s, [], [], {}, False
        elif s.startswith("loop_"):
            in_loop = True
        elif s.startswith("_rln"):
            p = s.split()
            if in_loop:
                cols.append(p[0])
            elif len(p) > 1:
                scal[p[0]] = p[1]
        elif s and not s.startswith("#") and in_loop and cols:
            rows.append(s.split())
    close()
    return blocks


try:
    ours = star(f"{P}/PostProcess/job101/postprocess.star")
    dep = star(f"{P}/PostProcess/job021/postprocess.star")
    _, oc, orows = ours["data_fsc"]
    _, dc, drows = dep["data_fsc"]
    rep("fsc_shells_ours_theirs", f"{len(orows)} / {len(drows)}")
    for c in ("_rlnFourierShellCorrelationCorrected", "_rlnFourierShellCorrelationMaskedMaps",
              "_rlnFourierShellCorrelationUnmaskedMaps"):
        if c in oc and c in dc and len(orows) == len(drows):
            io, jd, ir = oc.index(c), dc.index(c), oc.index("_rlnAngstromResolution")
            d = [(abs(float(a[io]) - float(b[jd])), float(a[ir])) for a, b in zip(orows, drows)]
            w = max(d)
            rep(f"max|ours-theirs| {c[4:]}", f"{w[0]:.4f} (at {w[1]:.3f} A), over {len(d)} shells")
    for k in ("_rlnFinalResolution", "_rlnBfactorUsedForSharpening"):
        a, b = ours["data_general"][0].get(k), dep["data_general"][0].get(k)
        rep(f"{k[4:]} ours vs theirs", f"{a} vs {b}")
except Exception as e:
    rep("fsc_vs_depositors", f"unreadable: {e!r}")

try:
    rows = []
    for _, cols, rr in star("/tmp/xfsc.txt").values():
        if "_rlnAngstromResolution" in cols and "_rlnFourierShellCorrelation" in cols:
            ia, iff = cols.index("_rlnAngstromResolution"), cols.index("_rlnFourierShellCorrelation")
            rows = [(float(r[ia]), float(r[iff])) for r in rr if len(r) == len(cols)]
    to_nyq = [f for r, f in rows if r >= NYQ - 1e-6 and r > 0]
    rep("map_to_map_fsc_vs_depositors_map", f"min {min(to_nyq):.3f} over {len(to_nyq)} shells to Nyquist ({NYQ:.3f} A)"
        if to_nyq else f"{len(rows)} shells parsed")
except Exception as e:
    rep("map_to_map_fsc", f"unreadable: {e!r}")

try:
    out = open(f"{P}/Refine3D/job100/run.out", errors="replace").read()
    it = re.findall(r"Auto-refine: Iteration=\s*(\d+)", out)
    rep("iterations", f"{it[-1] if it else '?'} (depositors' 4-GPU run: 16; relion-real x86 9x8: 16)")
    m = re.search(r"Precision:\s*(.*)", out)
    rep("precision", m.group(1).strip() if m else "not printed")
    m = re.search(r"RELION version:\s*(\S+)", out)
    rep("relion_version", m.group(1) if m else "not printed")
except Exception as e:
    rep("run_out", f"unreadable: {e!r}")

try:
    h = hashlib.sha256(open(f"{P}/Refine3D/job100/run_data.star", "rb").read()).hexdigest()
    rep("run_data_star_sha256", f"{h} ({'==' if h == X86_RUN_DATA else '!='} relion-real's x86 9x8 b8d0cd0c...)")
except Exception as e:
    rep("run_data_star_sha256", f"unreadable: {e!r}")

# the record's plateau rule: active window = first..last sample >= half the series' 90th-percentile
# sample; plateau = that window's median (>= 5 samples). gen_catalog derives the record's value from
# the same committed CSV; this line is only the in-task view of it.
try:
    csv = os.path.join(D, f"util-{TAG}.csv")
    per = {}
    if os.path.exists(csv):
        for line in open(csv):
            p = [x.strip() for x in line.split(",")]
            if len(p) < 7 or p[0].startswith("timestamp") or not p[2].endswith("%"):
                continue
            per.setdefault(p[1], []).append((float(p[2].rstrip(" %")), float(p[3].split()[0]),
                                             float(p[5].split()[0]) if p[5].split()[0].replace(".", "", 1).isdigit() else 0.0))
    for dev in sorted(per):
        u = [x[0] for x in per[dev]]
        thr = 0.5 * sorted(u)[max(0, -(-9 * len(u) // 10) - 1)]
        act = [i for i, x in enumerate(u) if x >= thr]
        w = sorted(u[act[0]:act[-1] + 1]) if act else []
        pl = (w[(len(w) - 1) // 2] + w[len(w) // 2]) / 2 if len(w) >= 5 else float("nan")
        pw = [x[2] for x in per[dev][act[0]:act[-1] + 1]] if act else [0]
        rep(f"gpu{dev}_util", f"plateau {pl:.1f}%  mean {sum(u) / len(u):.1f}%  active {len(w)}/{len(u)} s  "
            f"hbm_peak {int(max(x[1] for x in per[dev]))} MiB  power_mean_active {sum(pw) / len(pw):.1f} W"
            f"{'' if dev in DEVS else '  (NOT a launched device)'}")
    if DEVS and not per:
        rep("gpu_util", "no samples")
except Exception as e:
    rep("gpu_util", f"unreadable: {e!r}")
