# B4 (#125), host side of every GPU task, sourced after b2_host.sh: tach v0.1.2 (DCGM; scttfrdmn/tach, the
# release binary by sha256) around each timed GPU configuration. Defines functions only; nothing here can fail
# the run.
#
# One docker run carries a leg's several configurations (LAMMPS: env install, run-0 checks, the recipe deck,
# the timed run; PyTorch: the identities, then one ladder rung per batch size), so tach wraps each
# CONFIGURATION's window rather than the whole docker run. The container touches /tmp/tach-mark/<cfg>.start
# and <cfg>.end around the same window its 1 Hz nvidia-smi sampler covers (b4_lmp.sh, b4_torch.sh), and the
# host runs `tach --profile P --label <cfg> -- <wait for <cfg>.end>` for it. A configuration never waits on
# tach: if dcgmi cannot read the GPU, tach exits before its command, that is recorded in tach/, and the
# configuration has run anyway (on its nvidia-smi CSV alone). After the leg, each configuration's work (ns or
# Mtok, from the tool's own output, written to <cfg>.work by the container) goes in by `tach annotate`.
#
# The DLAMI ships DCGM 4.8.0, which tach has not validated (tach#76), so every GPU box first runs the
# maintainer's canary into tach-canary/: dcgmi --version, dcgmi profile -l -i 0, a raw 5-sample dmon of the
# profiling fields, then `tach --profile hpc -- sleep 30`. Missing rows, or dcp false while profile -l lists
# the fields, is a tach bug: tach is then not used on that box (TACH_USE=0) and the legs run without it.
TACH=/tmp/tach_linux_amd64
TM=/tmp/tach-mark
TACH_USE=0

tach_setup() {
  local C=$OUT/tach-canary T
  chmod +x "$TACH" 2>/dev/null
  mkdir -p "$TM" "$OUT/tach" "$C" && chmod 1777 "$TM"
  T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  case "$(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/instance-type)" in
    g6.2xlarge) TACH_PRICE=0.9776 ;; g6.4xlarge) TACH_PRICE=1.3232 ;; g6e.2xlarge) TACH_PRICE=2.2421 ;;
    g7e.2xlarge) TACH_PRICE=3.3631 ;; *) TACH_PRICE=0 ;;
  esac
  {
    echo "# tach setup $(date -u +%FT%TZ); price_per_hour $TACH_PRICE (spawn's on-demand us-west-2 rate for this type)"
    sha256sum "$TACH"
    echo "--- systemctl cat nvidia-dcgm || systemctl cat dcgm ---"
    systemctl cat nvidia-dcgm 2>&1 || systemctl cat dcgm 2>&1
    echo "--- sudo systemctl --now enable nvidia-dcgm ---"
    sudo systemctl --now enable nvidia-dcgm 2>&1
    systemctl is-active nvidia-dcgm 2>&1
  } > "$OUT/tach/setup.txt" 2>&1
  if ! dcgmi discovery -l > "$C/dcgmi-discovery.txt" 2>&1; then
    echo "--- dcgmi could not reach a host engine after systemctl; sudo nv-hostengine ---" >> "$OUT/tach/setup.txt"
    sudo nv-hostengine >> "$OUT/tach/setup.txt" 2>&1
    sleep 3
    dcgmi discovery -l > "$C/dcgmi-discovery.txt" 2>&1
  fi
  # the maintainer's canary, raw: each command's own output to its own file, nothing piped through it
  "$TACH" version > "$C/tach-version.txt" 2>&1
  dcgmi --version > "$C/dcgmi-version.txt" 2>&1
  dcgmi profile -l -i 0 > "$C/dcgmi-profile-l.txt" 2>&1
  dcgmi dmon -e 1002,1003,1004,1005,1006,1007,1013,1014,250,252,155,156 -d 1000 -c 5 > "$C/dcgmi-dmon.txt" 2>&1
  ( cd "$C" && "$TACH" --profile hpc --label tach-canary --csv "$C/tach-canary.csv" -- sleep 30 > "$C/tach-canary.log" 2>&1; echo "rc=$?" > "$C/tach-canary.rc" )
  python3 - "$C" > "$C/verdict.txt" 2>&1 <<'PY'
import csv, json, os, sys
c = sys.argv[1]
try:
    s = json.load(open(os.path.join(c, "tach-canary.csv.summary.json")))
except Exception as exc:
    print("TACH_USE=0 reason: no summary (%s)" % type(exc).__name__); sys.exit()
rows = {}
try:
    for r in csv.DictReader(open(os.path.join(c, "tach-canary.csv"))):
        k = (r.get("entity_type"), r.get("entity_id"))
        rows[k] = rows.get(k, 0) + 1
except Exception as exc:
    rows = {"unreadable": str(exc)}
prof = open(os.path.join(c, "dcgmi-profile-l.txt"), errors="replace").read()
listed = "1002" in prof or "SM Active" in prof or "sm_active" in prof.lower()
print("rows_per_entity %s" % rows)
print("dcp %s  sample_coverage %s  samples_expected %s  sampling_gaps %s" % (s.get("dcp"), s.get("sample_coverage"), s.get("samples_expected"), s.get("sampling_gaps")))
print("unsupported_fields %s" % s.get("unsupported_fields"))
print("verdict %s  findings %s" % (s.get("verdict"), [f.get("code") for f in s.get("findings") or []]))
print("notes %s" % s.get("notes"))
bad = []
if not rows or any(isinstance(v, int) and v < 25 for v in rows.values()) or not all(isinstance(v, int) for v in rows.values()):
    bad.append("rows missing (want ~30 per GPU for 30 s at 1 s)")
if s.get("dcp") is not True and listed:
    bad.append("dcp is not true while dcgmi profile -l lists the profiling fields")
if (s.get("sample_coverage") or 0) < 0.9:
    bad.append("sample_coverage %s < 0.9" % s.get("sample_coverage"))
print("TACH_USE=%d%s" % (0 if bad else 1, (" reason: " + "; ".join(bad)) if bad else ""))
PY
  grep -q '^TACH_USE=1' "$C/verdict.txt" && TACH_USE=1
  hlog "tach setup: nvidia-dcgm $(systemctl is-active nvidia-dcgm 2>&1), price $TACH_PRICE; canary $(cat "$C/tach-canary.rc" 2>/dev/null) $(grep '^TACH_USE' "$C/verdict.txt")"
}

# tach_watch_start LEG PROFILE: a background loop that starts one tach per <LEG>-*.start marker
tach_watch_start() {
  local leg=$1 prof=$2
  TW_PID=""
  [ "$TACH_USE" = 1 ] || { hlog "tach: not used for $leg (see tach-canary/verdict.txt)"; return; }
  rm -f "$TM/STOP.$leg"
  (
    pids=""
    while [ ! -e "$TM/STOP.$leg" ]; do
      for f in "$TM/$leg"-*.start; do
        [ -e "$f" ] || continue
        c=$(basename "$f" .start)
        [ -e "$TM/$c.tach" ] && continue
        : > "$TM/$c.tach"
        ( "$TACH" --profile "$prof" --label "$c" --price-per-hour "$TACH_PRICE" --csv "$OUT/tach/$c.csv" \
            -- bash -c "until [ -e '$TM/$c.end' ]; do sleep 0.2; done" > "$OUT/tach/$c.tach.log" 2>&1
          echo "$c rc=$? $(date -u +%FT%TZ)" >> "$OUT/tach/tach-rc.txt" ) &
        pids="$pids $!"
        echo "$c started $(date -u +%FT%TZ)" >> "$OUT/tach/tach-rc.txt"
      done
      sleep 0.3
    done
    for p in $pids; do wait "$p"; done
  ) > /dev/null 2>&1 &
  TW_PID=$!
}

# tach_watch_stop LEG: end any window the container left open, wait for its tach runs, annotate the work
tach_watch_stop() {
  local leg=$1 f c w u
  for f in "$TM/$leg"-*.start; do
    [ -e "$f" ] || continue
    c=$(basename "$f" .start)
    [ -e "$TM/$c.end" ] || { : > "$TM/$c.end"; hlog "tach: $c had no end marker (the container stopped inside it); ended by the host"; }
  done
  : > "$TM/STOP.$leg"
  [ -n "$TW_PID" ] && wait "$TW_PID" 2>/dev/null
  for f in "$TM/$leg"-*.work; do
    [ -e "$f" ] || continue
    c=$(basename "$f" .work)
    read -r w u < "$f"
    [ -s "$OUT/tach/$c.csv.summary.json" ] && "$TACH" annotate --work "$w" --unit "$u" --price-per-hour "$TACH_PRICE" \
      "$OUT/tach/$c.csv.summary.json" >> "$OUT/tach/annotate.log" 2>&1
  done
  python3 - "$OUT/tach" "$leg" >> "$OUT/tach/summaries.tsv" 2>> "$OUT/tach/annotate.log" <<'PY'
import glob, json, os, sys
d, leg = sys.argv[1:3]
for p in sorted(glob.glob(os.path.join(d, leg + "-*.csv.summary.json"))):
    try:
        s = json.load(open(p))
    except Exception as exc:
        print("%s\tunreadable %s" % (os.path.basename(p), exc)); continue
    e = (s.get("entities") or [{}])[0]
    f = e.get("fields", {})
    m = lambda k: (f.get(k) or {}).get("mean")
    print("\t".join(str(x) for x in (s.get("label"), "verdict=%s" % s.get("verdict"),
          "findings=%s" % ",".join(x.get("code", "") for x in s.get("findings") or []),
          "busy_fraction=%s" % e.get("busy_fraction"), "sm_active=%s" % m("sm_active"), "sm_occupancy=%s" % m("sm_occupancy"),
          "dram_active=%s" % m("dram_active"), "fp32=%s" % m("fp32_active"), "fp64=%s" % m("fp64_active"),
          "tensor=%s" % m("tensor_active"), "fb_used_max=%s" % (f.get("fb_used_mib") or {}).get("max"),
          "coverage=%s" % s.get("sample_coverage"), "gaps=%s" % json.dumps(s.get("sampling_gaps") or []),
          "energy_j=%s" % s.get("energy_joules"), "work=%s %s" % (s.get("work"), s.get("unit")),
          "per_unit=%s" % json.dumps(s.get("per_unit") or {}, sort_keys=True),
          "unsupported=%s" % ",".join(s.get("unsupported_fields") or []))))
PY
  hlog "tach: $leg $(grep -c " rc=" "$OUT/tach/tach-rc.txt" 2>/dev/null) runs ended; $(grep -c "^$leg-" "$OUT/tach/summaries.tsv" 2>/dev/null) summaries"
}
