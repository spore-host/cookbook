"""B5 (#125): tach's FP64 findings on real FP64 work on the H100, against what tach#50 expects, host side
(python3 -I, stdlib only).

    python3 -I b5_tach50.py OUT_DIR > OUT_DIR/tach50/smoke-check.txt

Reads tach v0.1.3 summaries from OUT_DIR/tach/: the Amber DPFP container (tach_host.sh, --profile hpc) and the
LAMMPS timed window (b4_lmp.sh's markers, --profile hpc). On an H100 both should give fp64_required, from
fp64_active (scalar FP64 pipes, not DGEMM on the tensor cores). fp64_unused on that work, or fp64_unmeasured
where the counters exist, is a tach bug (tach#50). tach#50's synthetic matmul trio is not run here: the tach
maintainer ran it on an H100 with DCGM 4.8.0 (coordinator, 2026-12-24). The pipe means are reported, not bounded.
Nothing here can fail the run: a missing summary is a FAIL line, never an exception.
"""
import json
import os
import sys

OUT = sys.argv[1]
T = os.path.join(OUT, "tach")
FAILS = []
LINES = []


def chk(name, ok, detail):
    LINES.append("%-34s %s  %s" % (name, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(name)


def rep(name, detail):
    LINES.append("%-34s ----  %s" % (name, detail))


def load(fname):
    try:
        return json.load(open(os.path.join(T, fname)))
    except Exception as e:  # a describe-only miss: reported as a FAIL line by the caller
        return {"_error": "%s: %s" % (fname, e.__class__.__name__)}


def busy(s, f):
    e = (s.get("entities") or [{}])[0]
    return ((e.get("busy_fields") or {}).get(f) or {}).get("mean")


def summary_line(s):
    e = (s.get("entities") or [{}])[0]
    return "verdict '%s'; findings %s; busy_fraction %s; busy means sm_active %s sm_occupancy %s fp64_active %s tensor_active %s hmma %s imma %s fp32_active %s dram %s; coverage %s; dcp %s; unsupported %s" % (
        s.get("verdict"), [f.get("code") for f in s.get("findings") or []], e.get("busy_fraction"),
        busy(s, "sm_active"), busy(s, "sm_occupancy"), busy(s, "fp64_active"), busy(s, "tensor_active"),
        busy(s, "tensor_hmma_active"), busy(s, "tensor_imma_active"), busy(s, "fp32_active"), busy(s, "dram_active"),
        s.get("sample_coverage"), s.get("dcp"), s.get("unsupported_fields"))


CASES = [  # label, summary file, must contain, must not contain
    ("amber-dpfp", "amber-dpfp-h100.csv.summary.json", ["fp64_required"], ["fp64_unused", "fp64_unmeasured"]),
    ("lammps-timed", "lmp-h100-timed.csv.summary.json", ["fp64_required"], ["fp64_unused", "fp64_unmeasured"]),
]
for label, fname, want, refuse in CASES:
    s = load(fname)
    if "_error" in s:
        chk(label + "-summary", False, "no tach summary (%s)" % s["_error"])
        continue
    codes = [f.get("code") for f in s.get("findings") or []]
    chk(label + "-summary", s.get("dcp") is True and (s.get("sample_coverage") or 0) >= 0.9,
        "tach %s profile %s, dcp %s, coverage %s" % (s.get("tach_version"), s.get("profile"), s.get("dcp"), s.get("sample_coverage")))
    for c in want:
        chk("%s-has-%s" % (label, c), c in codes, "findings %s" % codes)
    for c in refuse:
        chk("%s-not-%s" % (label, c), c not in codes, "findings %s (%s here would be a tach bug, tach#50)" % (codes, c))
    rep(label + "-reading", summary_line(s))
    f = [x.get("text") for x in s.get("findings") or [] if x.get("code", "").startswith("fp64")]
    if f:
        rep(label + "-fp64-text", " | ".join(f)[:400])
print("status: %s" % ("PASS" if not FAILS else "FAIL: " + " ".join(FAILS)))
print("task: B5 tach#50 on the H100: tach v0.1.3 FP64 findings on Amber DPFP and LAMMPS (double) (b5_tach50.py)")
print("--- checks ---")
print("\n".join(LINES))
