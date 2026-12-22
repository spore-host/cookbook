# #125: slice a tach CSV by the windows of the in-container 1 Hz nvidia-smi series (first..last timestamp of each util CSV):
# per-configuration means of tach's DCGM fields, and energy by integrating tach's sampled power over the window.
# Usage: tach_slice.py TACH_CSV PRICE_PER_HOUR UTIL_CSV[:NS] ...   (NS = simulated ns in that window, for J/ns and $/ns)
import csv, sys
from datetime import datetime, timezone
rows = list(csv.DictReader(open(sys.argv[1])))
price = float(sys.argv[2])
def ts_tach(s): return datetime.fromisoformat(s.replace("Z", "+00:00")[:26] + "+00:00" if "." in s else s.replace("Z", "+00:00"))
def ts_smi(s): return datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
F = ["sm_active", "sm_occupancy", "dram_active", "fp32_active", "tensor_active", "power_w", "fb_used_mib"]
for arg in sys.argv[3:]:
    path, _, ns = arg.partition(":")
    t = [ts_smi(l.split(",")[0]) for l in open(path) if l[:1].isdigit()]
    a, b = t[0], t[-1]
    sel = [r for r in rows if r["entity_type"] == "GPU" and a <= ts_tach(r["timestamp"]) <= b]
    out = {}
    for f in F:
        v = [float(r[f]) for r in sel if r.get(f) not in ("", None)]
        out[f] = (sum(v) / len(v) if f != "fb_used_mib" else max(v)) if v else float("nan")
    p = [(ts_tach(r["timestamp"]), float(r["power_w"])) for r in sel if r.get("power_w")]
    j = sum((p[i + 1][0] - p[i][0]).total_seconds() * (p[i][1] + p[i + 1][1]) / 2 for i in range(len(p) - 1))
    w = (b - a).total_seconds()
    line = "%s window %.1f s, %d tach samples: sm_active %.3f sm_occupancy %.3f dram %.3f fp32 %.3f tensor %.3f power %.1f W fb_peak %d MiB; energy %.0f J (power integral)" % (
        path.split("/")[-1], w, len(sel), out["sm_active"], out["sm_occupancy"], out["dram_active"], out["fp32_active"], out["tensor_active"], out["power_w"], out["fb_used_mib"], j)
    if ns:
        ns = float(ns); line += "; per ns %.0f J, $%.4f (window x $%s/hr)" % (j / ns, w * price / 3600 / ns, price)
    print(line)
