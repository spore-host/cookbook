# B1 canary C2 (#125): OpenMM 8.6.1 from the comp-chem x86 twin (envs-x86_64/comp-chem-1243f25ebfec,
# the lock the recipe already verified CPU-only on c8i/c8a) on one L4, under `spawn task run`.
# Zero new pins: the question is whether the CUDA platform that lock already carries loads and agrees
# with the CPU and Reference platforms (OpenMM's own testInstallation, at its own tolerance), and
# whether recipes/openmm-mdanalysis's NVE identity holds on it at the CPU recipe's bound.
# Sourced after the env twin installs. set +e and a check ladder; smoke-check.txt on every path.
set +e
cd /tmp
export HOME=/tmp TMPDIR=/tmp LC_ALL=C
FAILS=""
chk() {
  if [ "$2" = 0 ]; then printf '%-28s PASS  %s\n' "$1" "$3"; else printf '%-28s FAIL  %s\n' "$1" "$3"; FAILS="$FAILS $1"; fi >> /tmp/checks.txt
}
: > /tmp/checks.txt

# --- 0. the GPU and the driver (host side) ---
T_GPU0=$(date +%s)
nvidia-smi -L > /tmp/gpus-start.txt 2>&1; RC_L0=$?
chk gpu_visible_at_start $([ $RC_L0 = 0 ] && grep -q '^GPU 0' /tmp/gpus-start.txt; echo $?) "$(head -1 /tmp/gpus-start.txt)"
{ echo "# host side: nvidia-smi (the driver's own tool, injected by the NVIDIA container toolkit)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id --format=csv
  echo "# nvidia-smi banner: its 'CUDA Version' is the DRIVER's ceiling, not the runtime the binary used"
  nvidia-smi
} > /tmp/gpu-host.txt 2>&1
nvidia-smi -q > /tmp/gpu-host-q.txt 2>&1
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
DRV_CEIL=$(awk -F'CUDA Version: ' 'NF>1{split($2,a," "); print a[1]; exit}' /tmp/gpu-host.txt)
# a version, not merely a non-empty line: under an NVML failure nvidia-smi prints its error on stdout,
# and the first C0 counted "Failed to initialize NVML: Unknown Error" as a captured driver
chk driver_captured $(echo "$DRIVER" | grep -qE '^[0-9]+\.[0-9]+'; echo $?) "driver $DRIVER  (driver CUDA ceiling $DRV_CEIL)  $GPUNAME"

# --- 1. what the CUDA plugin links, and OpenMM's own cross-platform check ---
{ ls -l "$CONDA_PREFIX"/lib/plugins/libOpenMMCUDA.so; ldd "$CONDA_PREFIX"/lib/plugins/libOpenMMCUDA.so | grep -E 'cuda|nvrtc|cufft'; } > /tmp/cuda-plugin.txt 2>&1
python3 -u -m openmm.testInstallation > /tmp/testinstall.txt 2>&1; RC_TI=$?
chk testinstall_cuda_forces $(grep -qE '^[0-9]+ CUDA - Successfully computed forces' /tmp/testinstall.txt; echo $?) "$(grep -E '^[0-9]+ CUDA ' /tmp/testinstall.txt)"
chk testinstall_within_tol $([ $RC_TI = 0 ] && grep -q 'All differences are within tolerance' /tmp/testinstall.txt; echo $?) "rc $RC_TI; $(grep -E ' vs\. ' /tmp/testinstall.txt | tr '\n' ';')"

# --- 2. the recipe's NVE on CUDA (mixed; single reported), then a >= 60 s throughput window ---
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv -lms 1000 > /tmp/util.csv 2>&1 &
SMI=$!
CPU0=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null); W0=$(date +%s.%N)
python3 -u - > /tmp/omm-run.log 2>&1 <<'PYEOF'
import json, time, ctypes, numpy as np, openmm as mm
from openmm import unit, app
out = {"plugin_load_failures": [str(x) for x in mm.Platform.getPluginLoadFailures()],
       "platforms_loaded": [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())],
       "openmm_version": str(getattr(getattr(mm, "version", None), "version", "unknown"))}
# The CUDA runtime pieces the plugin uses (nvrtc, from the env) and the driver API version (libcuda, from
# the host), each read from the library itself and labelled separately; a describe-only line never fails the run.
def ver(lib, fn, two):
    try:
        L = ctypes.CDLL(lib); a, b = ctypes.c_int(), ctypes.c_int()
        (getattr(L, fn)(ctypes.byref(a), ctypes.byref(b)) if two else getattr(L, fn)(ctypes.byref(a)))
        return "%d.%d" % (a.value, b.value) if two else str(a.value)
    except Exception as e:
        return "unavailable: %s" % e
out["nvrtc_version"] = ver("libnvrtc.so", "nvrtcVersion", True)
out["cuda_driver_api_version"] = ver("libcuda.so.1", "cuDriverGetVersion", False)

def build():
    n = 12; sp = 0.382; L = n * sp
    sig = 0.34*unit.nanometer; eps = 0.996*unit.kilojoule_per_mole; m = 39.948*unit.amu
    system = mm.System()
    boxv = unit.Quantity([mm.Vec3(L,0,0), mm.Vec3(0,L,0), mm.Vec3(0,0,L)], unit.nanometer)
    system.setDefaultPeriodicBoxVectors(*boxv)
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(1.0*unit.nanometer); nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.9*unit.nanometer)
    top = app.Topology(); chain = top.addChain(); Ar = app.Element.getBySymbol("Ar"); pos = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                system.addParticle(m); nb.addParticle(0.0, sig, eps)
                res = top.addResidue("AR", chain); top.addAtom("Ar", Ar, res)
                pos.append(mm.Vec3(i*sp, j*sp, k*sp))
    system.addForce(nb); top.setPeriodicBoxVectors(boxv)
    return system, top, unit.Quantity(pos, unit.nanometer), L, sp

def nve(precision, write):
    system, top, positions, L, sp = build()
    plat = mm.Platform.getPlatformByName("CUDA")
    sim = app.Simulation(top, system, mm.VerletIntegrator(1*unit.femtosecond), plat, {"Precision": precision})
    sim.context.setPositions(positions)
    if write:
        app.PDBFile.writeFile(top, positions, open("top.pdb", "w"))
    sim.context.setVelocitiesToTemperature(100*unit.kelvin, 12345)
    def etot():
        s = sim.context.getState(getEnergy=True)
        return (s.getKineticEnergy() + s.getPotentialEnergy()).value_in_unit(unit.kilojoule_per_mole)
    NSTEP, STRIDE = 20000, 200
    e0 = etot()
    if write:
        sim.reporters.append(app.DCDReporter("traj.dcd", STRIDE))
    t = time.time(); sim.step(NSTEP); dt = time.time() - t
    eN = etot()
    props = {}
    for p in plat.getPropertyNames():
        try:
            props[p] = plat.getPropertyValue(sim.context, p)
        except Exception as e:
            props[p] = "unavailable: %s" % e
    return sim, {"n_atoms": system.getNumParticles(), "e0": e0, "eN": eN, "drift_rel": abs(eN - e0) / abs(e0),
                 "drift_per_step": abs(eN - e0) / abs(e0) / NSTEP, "box_a": L*10, "nn_a": sp*10,
                 "n_frames_expected": NSTEP // STRIDE, "ps": NSTEP*0.001, "wall_s": dt,
                 "platform": sim.context.getPlatform().getName(), "properties": props}

sim, out["mixed"] = nve("mixed", True)
del sim
_, out["single"] = nve("single", False)
# throughput window: the same mixed-precision system, stepped in 5,000-step chunks until >= 60 s
sim, _ = nve("mixed", False)
steps, t0 = 0, time.time()
while time.time() - t0 < 60:
    sim.step(5000); steps += 5000
sim.context.getState(getEnergy=True)   # a host sync, so the clock covers the GPU's work
dt = time.time() - t0
out["throughput"] = {"precision": "mixed", "steps": steps, "wall_s": dt, "ns_per_day": steps * 1e-6 / dt * 86400}
json.dump(out, open("omm.json", "w"), indent=1)
m = out["mixed"]
print(f"OpenMM {out['openmm_version']} on {m['platform']} ({m['properties'].get('DeviceName')}, {m['properties'].get('Precision')}): "
      f"NVE drift {m['drift_rel']:.2e} mixed, {out['single']['drift_rel']:.2e} single; "
      f"throughput {out['throughput']['ns_per_day']:.1f} ns/day over {dt:.1f} s")
PYEOF
RC_PY=$?
W1=$(date +%s.%N); CPU1=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null)
kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
WALL=$(awk -v a=$W0 -v b=$W1 'BEGIN{printf "%.1f", b-a}')
AVGC=$(awk -v a="$CPU0" -v b="$CPU1" -v w="$WALL" 'BEGIN{if(w>0 && b>a) printf "%.2f", (b-a)/1e6/w}')
chk omm_script_completed $([ $RC_PY = 0 ] && [ -s /tmp/omm.json ]; echo $?) "rc $RC_PY  $(tail -1 /tmp/omm-run.log)"

# --- 3. the recipe's checks, read back by MDAnalysis, on the CUDA run ---
python3 -u - >> /tmp/checks.txt 2>&1 <<'PYEOF'
import json, sys, numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
o = json.load(open("omm.json")); m = o["mixed"]; fail = []
def check(l, ok, detail):
    print(f"{l:28s} {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok: fail.append(l)
check("platform_cuda", m["platform"] == "CUDA", f"{m['platform']}  want CUDA (loaded: {','.join(o['platforms_loaded'])})")
check("nve_conserved_mixed", m["drift_rel"] < 1e-5,
      f"{m['drift_rel']:.2e} rel over {m['ps']:.0f} ps ({m['drift_per_step']:.1e}/step)  want < 1e-5 (the CPU recipe's bound)")
print(f"{'nve_single (reported)':28s} ----  {o['single']['drift_rel']:.2e} rel at Precision=single, not asserted")
u = mda.Universe("top.pdb", "traj.dcd")
check("mda_atoms_eq_openmm", len(u.atoms) == m["n_atoms"] == 1728, f"{len(u.atoms)}  == OpenMM {m['n_atoms']}  want 1728")
check("mda_frames", len(u.trajectory) == m["n_frames_expected"], f"{len(u.trajectory)}  want {m['n_frames_expected']}")
u.trajectory[0]
check("mda_box_eq_openmm", abs(float(u.dimensions[0]) - m["box_a"]) < 1e-2, f"{float(u.dimensions[0]):.3f}  want {m['box_a']:.3f} A")
p = mda.Universe("top.pdb")
d = np.sort(distance_array(p.atoms.positions[:1], p.atoms.positions)[0])
check("lattice_spacing_decode", abs(float(d[1]) - m["nn_a"]) < 1e-2, f"{float(d[1]):.3f}  want {m['nn_a']:.3f} A")
sys.exit(1 if fail else 0)
PYEOF
grep -q ' FAIL ' /tmp/checks.txt && FAILS="$FAILS recipe-checks"

NSAMP=$(awk -F', ' '$1 !~ /^timestamp/ && $3 ~ /^[0-9]+ %$/' /tmp/util.csv | wc -l | tr -d ' ')
NBAD=$(awk -F', ' '$1 !~ /^timestamp/ && $3 !~ /^[0-9]+ %$/' /tmp/util.csv | wc -l | tr -d ' ')
chk gpu_sampled_through_run $([ "$NBAD" = 0 ] && [ "$NSAMP" -ge 60 ]; echo $?) "$NSAMP samples, $NBAD error lines over ${WALL}s"
nvidia-smi -L > /tmp/gpus-end.txt 2>&1; RC_L1=$?; T_END=$(date +%s)
chk gpu_visible_at_end $([ $RC_L1 = 0 ] && grep -q '^GPU 0' /tmp/gpus-end.txt && [ $((T_END - T_GPU0)) -gt 60 ]; echo $?) "$(head -1 /tmp/gpus-end.txt)  $((T_END - T_GPU0)) s after the first GPU call"

{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B1 C2, OpenMM comp-chem x86 twin on CUDA, spawn task run (no --privileged)"
  echo "gpu: $GPUNAME  driver: $DRIVER (host nvidia-smi)  driver_cuda_ceiling: $DRV_CEIL (nvidia-smi banner)"
  python3 -u -c "
import json; o = json.load(open('/tmp/omm.json')); m = o['mixed']
print('openmm:', o['openmm_version'], ' nvrtc (env, the runtime compiler the CUDA platform uses):', o['nvrtc_version'],
      ' cuDriverGetVersion (host libcuda):', o['cuda_driver_api_version'])
print('cuda_platform_properties:', json.dumps(m['properties']))
print('plugin_load_failures:', o['plugin_load_failures'])
print('throughput:', json.dumps(o['throughput']))
" 2>&1
  echo "python_wall_s: $WALL  avg_cores: $AVGC  memory_peak_bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) (container-wide)"
  echo "--- checks ---"; cat /tmp/checks.txt
  echo "--- testInstallation (verbatim) ---"; cat /tmp/testinstall.txt
  echo "--- CUDA plugin ---"; cat /tmp/cuda-plugin.txt
} > /tmp/smoke-check.txt
cat /tmp/smoke-check.txt
[ -z "$FAILS" ]
