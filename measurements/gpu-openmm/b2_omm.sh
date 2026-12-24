# B2 (#125): OpenMM 8.6.1 from the comp-chem x86 twin (envs-x86_64/comp-chem-1243f25ebfec, the lock the
# recipe verified CPU-only), on one card or CPU-only: the same binary on both, the plan's cleanest pair.
# Sourced after the env twin installs, with b2_in_lib.sh. Settings: O_TAG, O_MODE (gpu|cpu), O_RUNS
# ("S:steps M:steps", the card series), O_MPS_S ("1 2 3 4", per-job steps sized from the S solo rate to
# ~70 s), O_ARGON / O_TESTINSTALL / O_SP (1 to run), O_SP_SYSTEMS, O_THREADS (CPU platform threads).
# S is the Amber20 suite's JAC; M is ApoA1 from OpenMM's own benchmark inputs (B2 follow-up, #125 decision 3:
# OpenMM refuses the suite's FactorIX, whose B2 rows stay as diagnostics).
# B5 (#125) adds XL, the suite's STMV (1,067,095 atoms; no negative or zero periodicities in its prmtop), the
# same bytes Amber runs, and O_SP_PLATFORMS (the single points' platforms; default every one b2_omm.py knows).
D=/tmp/out/omm-$O_TAG; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"; : > "$D/rows.txt"
PY="python3 -u /tmp/b2_omm.py"
export O_OUTDIR=$D
PLAT=CUDA; [ "$O_MODE" = cpu ] && PLAT=CPU
export O_THREADS=${O_THREADS:-16}
ls /var/tmp/env/conda-meta/ | grep -E '^(openmm|cuda-nvrtc|cuda-version|libcufft)-[0-9]' > "$D/build.txt"
chk same_build $(grep -q '^openmm-8.6.1-py313h85d92b1_0.json$' "$D/build.txt"; echo $?) "$(tr '\n' ' ' < "$D/build.txt")"
W=/var/tmp/suite; mkdir -p "$W"; cd "$W"
echo "7fee3a02f85f0eb1d07b6eb8902516947f29774ac870dbe17a7cb134d916f401  /tmp/Amber20_Benchmark_Suite.tar.gz" | sha256sum -c --quiet
chk suite_pinned $? "Amber20_Benchmark_Suite.tar.gz 7fee3a02... (openmm-mdanalysis-real's pin)"
tar xzf /tmp/Amber20_Benchmark_Suite.tar.gz PME/Topologies/JAC.prmtop PME/Coordinates/JAC.inpcrd PME/Topologies/FactorIX.prmtop PME/Coordinates/FactorIX.inpcrd \
  PME/Topologies/STMV.prmtop PME/Coordinates/STMV.inpcrd
cd "$D"
declare -A SYS=([S]=JAC [M]=ApoA1 [XL]=STMV) ATOMS=([S]=23558 [M]=92224 [XL]=1067095)
if [[ " $O_RUNS ${O_SP_SYSTEMS:-} " == *" M:"* ]] || [[ " ${O_SP_SYSTEMS:-} " == *" ApoA1 "* ]]; then
  echo "900cdb7a2d9a90f4cbd1de43e9562566cb281a92e8696ce5a87f95a4bb2cb88e  /tmp/apoa1.pdb" | sha256sum -c --quiet
  chk apoa1_pinned $? "apoa1.pdb 900cdb7a... (openmm/openmm 8.6.1 examples/benchmarks, git blob 3c286590...)"
  n=$(grep -cE '^(ATOM|HETATM)' /tmp/apoa1.pdb)
  chk atoms-ApoA1-pdb $([ "$n" = 92224 ]; echo $?) "apoa1.pdb ATOM/HETATM records $n want 92224"
fi
if [ "$O_MODE" = gpu ]; then
  gpu_capture
  { ls -l "$CONDA_PREFIX"/lib/plugins/libOpenMMCUDA.so; ldd "$CONDA_PREFIX"/lib/plugins/libOpenMMCUDA.so | grep -E 'cuda|nvrtc|cufft'; } > "$D/cuda-plugin.txt" 2>&1
  python3 -u -c "
import ctypes
def v(lib, fn, two):
    try:
        L = ctypes.CDLL(lib); a, b = ctypes.c_int(), ctypes.c_int()
        (getattr(L, fn)(ctypes.byref(a), ctypes.byref(b)) if two else getattr(L, fn)(ctypes.byref(a)))
        return '%d.%d' % (a.value, b.value) if two else str(a.value)
    except Exception as e:
        return 'unavailable: %s' % e
import glob, os
nv = sorted(glob.glob(os.path.join(os.environ.get('CONDA_PREFIX', '/var/tmp/env'), 'lib', 'libnvrtc.so*')))
print('nvrtc (env, the runtime compiler the CUDA platform uses):', v(nv[0] if nv else 'libnvrtc.so', 'nvrtcVersion', True), nv[0] if nv else '')
print('cuDriverGetVersion (host libcuda, the driver CUDA ceiling):', v('libcuda.so.1', 'cuDriverGetVersion', False))
" > "$D/cuda-versions.txt" 2>&1
  rep cuda_versions "$(tr '\n' ';' < "$D/cuda-versions.txt")"
else
  { command -v nvidia-smi && nvidia-smi -L; ls /dev/nvidia*; } > "$D/no-gpu.txt" 2>&1
  chk no_gpu_on_box $(! grep -q '^GPU 0' "$D/no-gpu.txt"; echo $?) "$(tr '\n' ' ' < "$D/no-gpu.txt" | cut -c1-120)"
fi
if [ "${O_TESTINSTALL:-0}" = 1 ]; then
  python3 -u -m openmm.testInstallation > "$D/testinstall.txt" 2>&1; RC_TI=$?
  [ "$O_MODE" = gpu ] && chk testinstall_cuda_forces $(grep -qE '^[0-9]+ CUDA - Successfully computed forces' "$D/testinstall.txt"; echo $?) "$(grep -E '^[0-9]+ CUDA ' "$D/testinstall.txt")"
  chk testinstall_within_tol $([ $RC_TI = 0 ] && grep -q 'All differences are within tolerance' "$D/testinstall.txt"; echo $?) "rc $RC_TI; $(grep -E ' vs\. ' "$D/testinstall.txt" | tr '\n' ';')"
fi
if [ "${O_ARGON:-0}" = 1 ] && [ "$O_MODE" = gpu ]; then
  mkdir -p "$D/argon"; $PY argon "$D/argon" > "$D/argon/argon.log" 2>&1
  python3 -u - "$D/argon" >> "$D/checks.txt" 2>&1 <<'PYEOF'
import json, os, sys, numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
d = sys.argv[1]
try:
    o = json.load(open(os.path.join(d, "argon.json"))); m = o["mixed"]
except Exception as e:
    print("%-34s FAIL  argon.json unreadable: %s" % ("argon_ran", e)); sys.exit(1)
def check(l, ok, detail): print("%-34s %s  %s" % (l, "PASS" if ok else "FAIL", detail))
check("argon_platform_cuda", m["platform"] == "CUDA", m["platform"])
check("argon_nve_conserved_mixed", m["drift_rel"] < 1e-5, "%.2e rel over 20 ps  want < 1e-5 (the CPU recipe's bound)" % m["drift_rel"])
print("%-34s ----  %.2e rel at Precision=single, not asserted" % ("argon_nve_single", o["single"]["drift_rel"]))
u = mda.Universe(os.path.join(d, "top.pdb"), os.path.join(d, "traj.dcd"))
check("argon_mda_atoms", len(u.atoms) == m["n_atoms"] == 1728, "%d == OpenMM %d want 1728" % (len(u.atoms), m["n_atoms"]))
check("argon_mda_frames", len(u.trajectory) == 100, "%d want 100" % len(u.trajectory))
u.trajectory[0]
check("argon_mda_box", abs(float(u.dimensions[0]) - m["box_a"]) < 1e-2, "%.3f want %.3f A" % (float(u.dimensions[0]), m["box_a"]))
p = mda.Universe(os.path.join(d, "top.pdb"))
dd = np.sort(distance_array(p.atoms.positions[:1], p.atoms.positions)[0])
check("argon_lattice_spacing", abs(float(dd[1]) - m["nn_a"]) < 1e-2, "%.3f want %.3f A" % (float(dd[1]), m["nn_a"]))
PYEOF
  grep -qE '^argon_[a-z_]+ +FAIL' "$D/checks.txt" && FAILS="$FAILS argon"
fi
# one timed run: SIZE STEPS TAG -> row
orun() {
  local sz=$1 st=$2 tag=$3 rc
  [ "$O_MODE" = gpu ] && smp_start "$tag" || { SMP_T0=$(date +%s.%N); SMP_C0=$(cpu_usec); }
  $PY run "${SYS[$sz]}" "$st" "$PLAT" "$D/$tag.json" > "$D/$tag.log" 2>&1; rc=$?
  if [ "$O_MODE" = gpu ]; then smp_stop; else
    SMP_T1=$(date +%s.%N); SMP_C1=$(cpu_usec)
    SMP_WALL=$(awk -v a="$SMP_T0" -v b="$SMP_T1" 'BEGIN{printf "%.1f", b-a}')
    SMP_AVGC=$(awk -v a="$SMP_C0" -v b="$SMP_C1" -v w="$SMP_WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
  fi
  read -r NS STW T PLATN NAT FIN DRIFT <<< "$(python3 -u -c "
import json; r = json.load(open('$D/$tag.json'))
print('%.3f %.1f %.2f %s %d %s %.3e' % (r['ns_per_day'], r['wall_s'], r['temperature_end_k'], r['platform'], r['n_atoms'], r['finite'], r['drift_rel']))" 2>/dev/null)"
  chk "$tag-completed" $([ "$rc" = 0 ] && [ "$FIN" = True ]; echo $?) "rc $rc  $st steps  ns/day $NS (stepping ${STW}s; process ${SMP_WALL}s)  avg_cores $SMP_AVGC  energies finite $FIN"
  chk "$tag-platform" $([ "$PLATN" = "$PLAT" ]; echo $?) "context platform $PLATN want $PLAT $( [ "$O_MODE" = cpu ] && echo "Threads $(python3 -c "import json;print(json.load(open('$D/$tag.json'))['properties'].get('Threads'))" 2>/dev/null)")"
  chk "$tag-atoms" $([ "$NAT" = "${ATOMS[$sz]}" ]; echo $?) "$NAT want ${ATOMS[$sz]}"
  chk "$tag-temperature-band" $(awk -v t="$T" 'BEGIN{exit !(t>280 && t<330)}'; echo $?) "T at the last step $T K want 280..330 (a path band)"
  if [ "$sz" = M ]; then
    rep "$tag-energy-change" "$DRIFT rel over $st steps (reported, not a conservation quantity: LangevinMiddleIntegrator, OpenMM's benchmark protocol)"
  else
    rep "$tag-nve-drift" "$DRIFT rel over $st steps (reported: the suite's own README says this protocol has bad energy conservation)"
  fi
  rep "$tag-zero-periodicity" "$(python3 -c "import json;print(json.load(open('$D/$tag.json')).get('zero_periodicity_torsions'))" 2>/dev/null) (torsions with periodicity <= 0; those with k == 0 set to 1, energy-neutral)"
  if [ "$O_MODE" = gpu ]; then
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s process wall (want >= 60, 0, >= 60)"
    rep "$tag-util" "$(plat "$SMP_CSV")"
  fi
  echo "$tag size=$sz steps=$st N=1 ns_day=$NS step_wall_s=$STW wall_s=$SMP_WALL avg_cores=$SMP_AVGC rc=$rc T=$T $( [ "$O_MODE" = gpu ] && plat "$SMP_CSV")" >> "$D/rows.txt"
  LAST_NS=$NS
}
for r in $O_RUNS; do orun "${r%%:*}" "${r##*:}" "${O_TAG}-${r%%:*}"; [ "${r%%:*}" = S ] && S_NS=$LAST_NS; [ "${r%%:*}" = M ] && M_NS=$LAST_NS; done
# the CPU leg's comparator for M: the same system sized to ~70 s on this card, from the rate just measured
# O_SHORT_M=1 sizes it from the M rate; a larger number is the step count itself (fixed before the CPU leg ran)
if [ "${O_SHORT_M:-0}" != 0 ] && [ -n "$M_NS" ]; then
  if [ "$O_SHORT_M" = 1 ]; then
    PJM=$(awk -v r="$M_NS" 'BEGIN{s = r / 86400 * 70 / 4e-6; s = int((s + 9999) / 10000) * 10000; if (s < 10000) s = 10000; print s}')
    rep m_short_steps "$PJM (from the M rate $M_NS ns/day, ~70 s)"
  else
    PJM=$O_SHORT_M; rep m_short_steps "$PJM (fixed, the CPU leg's count; the M rate here is $M_NS ns/day)"
  fi
  orun M "$PJM" "${O_TAG}-Mshort"
fi
if [ -n "$O_MPS_S" ] && [ "$O_MODE" = gpu ]; then
  PJ=$(awk -v r="${S_NS:-0}" 'BEGIN{s = r / 86400 * 70 / 4e-6; s = int((s + 9999) / 10000) * 10000; if (s < 10000) s = 10000; print s}')
  rep mps_per_job_steps "$PJ (from the solo S rate ${S_NS} ns/day, sized to ~70 s of stepping per job)"
  for n in $O_MPS_S; do
    tag=${O_TAG}-mpsS-n$n; PIDS=""; ok=0; per=""; agg=0
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe-$tag CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log-$tag
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" "$D/$tag-barrier"
    nvidia-cuda-mps-control -d > "$D/$tag.mps-start.txt" 2>&1
    smp_start "$tag"
    for i in $(seq 1 "$n"); do
      $PY run JAC "$PJ" CUDA "$D/$tag-j$i.json" "$D/$tag-barrier" "$n" > "$D/$tag-j$i.log" 2>&1 &
      PIDS="$PIDS $!"
    done
    for p in $PIDS; do wait "$p"; done
    smp_stop
    echo quit | nvidia-cuda-mps-control > /dev/null 2>&1
    cp "$CUDA_MPS_LOG_DIRECTORY/control.log" "$D/$tag.mps-control.log" 2>/dev/null
    for i in $(seq 1 "$n"); do
      x=$(python3 -c "import json;r=json.load(open('$D/$tag-j$i.json'));print('%.3f' % r['ns_per_day'] if r['finite'] else 'nan')" 2>/dev/null)
      [ -n "$x" ] && [ "$x" != nan ] && ok=$((ok + 1))
      per="$per $x"; agg=$(awk -v a="$agg" -v b="$x" 'BEGIN{printf "%.3f", a+b}')
    done
    clients=$(grep -oiE 'new client [0-9]+' "$D/$tag.mps-control.log" 2>/dev/null | awk '{print $3}' | sort -u | wc -l | tr -d ' ')
    chk "$tag-all-completed" $([ $ok = "$n" ]; echo $?) "$ok of $n jobs at $PJ steps; per-job ns/day$per; aggregate $agg; wall ${SMP_WALL}s; MPS clients $clients"
    chk "$tag-window" $(win_ok; echo $?) "$SMP_N samples, $SMP_BAD error lines, ${SMP_WALL}s"
    rep "$tag-util" "$(plat "$SMP_CSV")"
    echo "$tag size=S steps=$PJ N=$n per_job=[$per ] ns_day=$agg wall_s=$SMP_WALL avg_cores=$SMP_AVGC mps_clients=$clients $(plat "$SMP_CSV")" >> "$D/rows.txt"
  done
fi
if [ "${O_SP:-0}" = 1 ]; then
  for S in ${O_SP_SYSTEMS:-JAC FactorIX}; do $PY sp "$S" "$D/sp-$S.json" > "$D/sp-$S.log" 2>&1; done
  python3 -u - "$D" "$O_MODE" >> "$D/checks.txt" 2>&1 <<'PYEOF'
import json, os, sys
d, mode = sys.argv[1], sys.argv[2]
for S in os.environ.get("O_SP_SYSTEMS", "JAC FactorIX").split():
    try:
        r = json.load(open(os.path.join(d, "sp-%s.json" % S)))
    except Exception as e:
        print("%-34s FAIL  %s" % ("sp-%s" % S, e)); continue
    e = {k: v.get("epot_kj") for k, v in r.items() if isinstance(v, dict)}
    rel = lambda a, b: abs(a - b) / abs(b) if a is not None and b is not None else float("nan")
    def check(l, ok, detail): print("%-34s %s  %s" % (l, "PASS" if ok else "FAIL", detail))
    if mode == "gpu":
        g, c = e.get("cuda_mixed"), e.get("cpu")
        ctl = rel(e.get("cuda_mixed_tol5e-3"), g)
        check("sp-%s-control-tol" % S, ctl > 1e-5, "CUDA ewaldErrorTolerance 5e-4 -> 5e-3 moves Epot %.3e (must exceed 1e-5)" % ctl)
        x = rel(g, c)
        check("sp-%s-cuda-vs-cpu" % S, x < 1e-5, "CUDA mixed %s vs CPU %s kJ/mol: %.3e want < 1e-5 (same binary)" % (g, c, x))
        print("%-34s ----  CUDA double %s (%.3e from Reference), CUDA mixed %.3e from Reference, CPU %.3e from Reference" % (
            "sp-%s-vs-reference" % S, e.get("cuda_double"), rel(e.get("cuda_double"), e.get("reference")),
            rel(g, e.get("reference")), rel(c, e.get("reference"))))
    else:
        print("%-34s ----  CPU %s Reference %s kJ/mol: %.3e" % ("sp-%s-cpu-vs-reference" % S, e.get("cpu"), e.get("reference"), rel(e.get("cpu"), e.get("reference"))))
    # cross-code, bonded terms: OpenMM's Reference platform (double) against pmemd.MPI's single point on the same
    # bytes (B2 L4 amber-l4/sp-terms.txt, ntf=2 so bonds to H are omitted on both sides), the plan's < 1e-6 rel
    PM = {"JAC": {"HarmonicBondForce": 458.7319, "HarmonicAngleForce": 1240.8415, "PeriodicTorsionForce": 1009.5200},
          "FactorIX": {"HarmonicBondForce": 1107.1363, "HarmonicAngleForce": 2925.2468, "PeriodicTorsionForce": 11202.7843}}
    bf = (r.get("reference") or {}).get("by_force_kj")
    for fc, ref in PM.get(S, {}).items():   # ApoA1 has no Amber counterpart, so no cross-code term
        o = bf.get(fc) / 4.184 if bf and fc in bf else None
        x = rel(o, ref)
        check("xcode-%s-%s" % (S, fc.replace("Harmonic", "").replace("Force", "").lower()), x < 1e-6,
              "OpenMM Reference %s vs pmemd.MPI %.4f kcal/mol: %.2e want < 1e-6" % ("%.4f" % o if o is not None else None, ref, x))
    print("%-34s ----  %s" % ("sp-%s-torsion-repair" % S, (r.get("cpu") or {}).get("zero_periodicity_torsions")))
PYEOF
  grep -qE '^(sp|xcode)-[A-Za-z-]+ +FAIL' "$D/checks.txt" && FAILS="$FAILS sp"
fi
[ "$O_MODE" = gpu ] && nvidia-smi -L > "$D/gpus-end.txt" 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B2 OpenMM 8.6.1 comp-chem twin, $O_TAG ($PLAT), runs [$O_RUNS] mps S [$O_MPS_S] argon ${O_ARGON:-0} testInstallation ${O_TESTINSTALL:-0} sp ${O_SP:-0}"
  [ "$O_MODE" = gpu ] && echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  hbm_total_mib: $HBM_TOTAL  $(tr '\n' ' ' < "$D/cuda-versions.txt")"
  echo "memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- rows ---"; cat "$D/rows.txt"
  echo "--- checks ---"; cat "$D/checks.txt"
  [ -s "$D/testinstall.txt" ] && { echo "--- testInstallation ---"; cat "$D/testinstall.txt"; }
} > "$D/smoke-check.txt"
cat "$D/smoke-check.txt"
[ -z "$FAILS" ]
