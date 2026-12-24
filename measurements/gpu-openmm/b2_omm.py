"""B2 (#125): OpenMM 8.6.1 (the comp-chem x86 twin) on the Amber20 suite's JAC and FactorIX, the same bytes
Amber runs, by openmm-mdanalysis-real's production protocol (4 fs on the suite's HMR topologies, SHAKE on
bonds to H at 1e-6, 9 A cutoff, PME at OpenMM's defaults, NVE from the suite's restarts). The M size is
ApoA1 (92,224 atoms, openmm/openmm 8.6.1 examples/benchmarks/apoa1.pdb, staged by sha256), by that
benchmark's own apoa1pme protocol: amber14 ff14SB + lipid17 + TIP3P, PME at 0.9 nm, HBonds, hydrogen mass
1.5 amu, 4 fs, LangevinMiddleIntegrator at 300 K and 1/ps, constraint tolerance 1e-5, velocities at 300 K.

    python3 -u b2_omm.py run SYS STEPS PLATFORM OUT.json [BARRIER_DIR N]   timed NVE window
    python3 -u b2_omm.py sp SYS OUT.json                                    single points, every platform
    python3 -u b2_omm.py argon OUT_DIR                                      the recipe's argon NVE (B1 C2)

Nothing here asserts; b2_omm.sh does, from the JSON, so a check can never discard a finished run. Every
value printed goes through str(), so a version tuple cannot raise (version-print-kills-the-run).
"""
import json
import os
import sys
import time

import openmm as mm
from openmm import app, unit

KJ = unit.kilojoule_per_mole
SUITE = "/var/tmp/suite/PME"
DT_FS = 4.0


def rec(*a):
    print(*[str(x) for x in a], flush=True)


def props_of(plat, ctx):
    out = {}
    for p in plat.getPropertyNames():
        try:
            out[p] = plat.getPropertyValue(ctx, p)
        except Exception as e:  # a describe-only line never fails the run
            out[p] = "unavailable: %s" % e
    return out


def platform(name):
    p = mm.Platform.getPlatformByName(name)
    if name == "CUDA":
        return p, {"Precision": os.environ.get("O_PRECISION", "mixed"), "DeviceIndex": "0"}
    if name == "CPU":
        return p, {"Threads": os.environ.get("O_THREADS", "16")}
    return p, {}


APOA1 = os.environ.get("O_APOA1", "/tmp/apoa1.pdb")
_APOA1 = {}


def build_apoa1(tol=None):
    """ApoA1 by OpenMM's benchmark.py (apoa1pme). The ForceField template match is the slow part, so the
    System is built once per process and copied; a tolerance is the NonbondedForce's own setting."""
    import copy
    if "system" not in _APOA1:
        pdb = app.PDBFile(APOA1)
        ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/lipid17.xml", "amber14/tip3p.xml")
        _APOA1["pdb"] = pdb
        _APOA1["system"] = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                                           constraints=app.HBonds, hydrogenMass=1.5 * unit.amu)
    system = copy.deepcopy(_APOA1["system"])
    if tol is not None:
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce):
                f.setEwaldErrorTolerance(tol)
    return None, _APOA1["pdb"], system


def build(S, tol=None):
    if S == "ApoA1":
        ZERO_PER.clear()
        r = build_apoa1(tol)
        json.dump(zero_per(), open(os.path.join(os.environ.get("O_OUTDIR", "/tmp"), "torsion-repair-%s.json" % S), "w"))
        return r
    prm = app.AmberPrmtopFile("%s/Topologies/%s.prmtop" % (SUITE, S))
    crd = app.AmberInpcrdFile("%s/Coordinates/%s.inpcrd" % (SUITE, S))
    kw = {} if tol is None else {"ewaldErrorTolerance": tol}
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds, **kw)
    system.setDefaultPeriodicBoxVectors(*crd.boxVectors)
    # FactorIX.prmtop makes OpenMM refuse the System at Context creation ("PeriodicTorsionForce:
    # periodicity must be positive", B2 L4, twice). This repair is a DIAGNOSTIC, not Amber's reading: pmemd
    # reads a negative periodicity as "this torsion continues with the next parameter type, until a positive
    # one" (pmemd 26 prmtop_dat.F90, duplicate_dihedrals), and OpenMM's reader has already rounded the value
    # with int(0.5 + p), which takes -4 to -3 and -2 to -1. A negative one is given its absolute value here
    # and a zero one with k == 0 (which contributes nothing) is given 1, so the System loads; every change is
    # counted, and b2_omm.sh compares the torsion energy with pmemd's DIHED on the same bytes.
    ZERO_PER.clear()
    for f in system.getForces():
        if isinstance(f, mm.PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                a, b, c, d, per, ph, k = f.getTorsionParameters(i)
                if per < 1:
                    kv = k.value_in_unit(KJ)
                    ZERO_PER.append([per, kv])
                    if os.environ.get("O_TORSION_FIX", "1") == "1" and (per < 0 or kv == 0.0):
                        f.setTorsionParameters(i, a, b, c, d, abs(per) if per < 0 else 1, ph, k)
    json.dump(zero_per(), open(os.path.join(os.environ.get("O_OUTDIR", "/tmp"), "torsion-repair-%s.json" % S), "w"))
    return prm, crd, system


ZERO_PER = []


def zero_per():
    return {"n": len(ZERO_PER), "n_negative": sum(1 for p, k in ZERO_PER if p < 0), "n_zero": sum(1 for p, k in ZERO_PER if p == 0),
            "n_zero_nonzero_k": sum(1 for p, k in ZERO_PER if p == 0 and k != 0.0),
            "periodicities": sorted({p for p, k in ZERO_PER}), "max_abs_k_kj": max([abs(k) for p, k in ZERO_PER], default=0.0)}


def epot(ctx):
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)


def run(S, steps, plat_name, out, barrier=None, n=1):
    t0 = time.perf_counter()
    prm, crd, system = build(S)
    plat, pr = platform(plat_name)
    if S == "ApoA1":                                 # benchmark.py's apoa1pme: Langevin NVT, its seedless calls seeded
        seed = int(os.environ.get("O_SEED", "2026"))
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, DT_FS * unit.femtosecond)
        integ.setRandomNumberSeed(seed)
        integ.setConstraintTolerance(1e-5)
        ctx = mm.Context(system, integ, plat, pr)
        ctx.setPositions(crd.positions)
        ctx.setVelocitiesToTemperature(300 * unit.kelvin, seed)
    else:
        integ = mm.VerletIntegrator(DT_FS * unit.femtosecond)
        integ.setConstraintTolerance(1e-6)
        ctx = mm.Context(system, integ, plat, pr)
        ctx.setPositions(crd.positions)
        ctx.setVelocities(crd.velocities)
        ctx.applyConstraints(1e-6)
        ctx.applyVelocityConstraints(1e-6)
    integ.step(10)                                   # kernels compiled and the first steps run before the clock
    s = ctx.getState(getEnergy=True)
    e0 = (s.getKineticEnergy() + s.getPotentialEnergy()).value_in_unit(KJ)
    setup = time.perf_counter() - t0
    if barrier:                                      # MPS: every job starts stepping together
        open(os.path.join(barrier, "ready-%d" % os.getpid()), "w").close()
        while len([f for f in os.listdir(barrier) if f.startswith("ready-")]) < n:
            time.sleep(0.05)
    t1 = time.perf_counter()
    integ.step(steps)
    s = ctx.getState(getEnergy=True)                 # a host sync: the clock covers the GPU's work
    dt = time.perf_counter() - t1
    ke = s.getKineticEnergy().value_in_unit(KJ)
    e1 = ke + s.getPotentialEnergy().value_in_unit(KJ)
    dof = 3 * system.getNumParticles() - system.getNumConstraints() - 3
    temp = 2 * ke * 1000 / (dof * 8.314462618)
    r = {"system": S, "steps": steps, "platform": ctx.getPlatform().getName(), "properties": props_of(plat, ctx),
         "n_atoms": system.getNumParticles(), "n_constraints": system.getNumConstraints(),
         "setup_s": setup, "wall_s": dt, "ns_per_day": steps * DT_FS * 1e-6 / dt * 86400,
         "etot_start_kj": e0, "etot_end_kj": e1, "drift_rel": abs(e1 - e0) / abs(e0), "temperature_end_k": temp,
         "finite": all(x == x and abs(x) < 1e30 for x in (e0, e1, temp)), "openmm_version": str(mm.version.version),
         "integrator": integ.__class__.__name__,
         "zero_periodicity_torsions": zero_per()}
    json.dump(r, open(out, "w"), indent=1)
    rec("%s %s %d steps: %.2f ns/day over %.1f s; T_end %.1f K; drift %.2e; %s" %
        (S, r["platform"], steps, r["ns_per_day"], dt, temp, r["drift_rel"], r["properties"].get("DeviceName", "")))


def sp(S, out):
    """The step-0 potential energy at the restart geometry, the same System on every platform."""
    r = {"system": S}
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    want = os.environ.get("O_SP_PLATFORMS", "").split()   # B5: STMV skips the single-threaded Reference platform
    for tag, pname, prec, tol in (("cuda_mixed", "CUDA", "mixed", None), ("cuda_double", "CUDA", "double", None),
                                  ("cpu", "CPU", None, None), ("reference", "Reference", None, None),
                                  ("cuda_mixed_tol5e-3", "CUDA", "mixed", 5e-3), ("cpu_tol5e-3", "CPU", None, 5e-3)):
        if pname not in names or (want and tag not in want):
            continue
        try:
            _, crd, system = build(S, tol)
            plat, pr = platform(pname)
            if prec:
                pr["Precision"] = prec
            t0 = time.perf_counter()
            ctx = mm.Context(system, mm.VerletIntegrator(DT_FS * unit.femtosecond), plat, pr)
            ctx.setPositions(crd.positions)
            r[tag] = {"epot_kj": epot(ctx), "s": time.perf_counter() - t0, "zero_periodicity_torsions": zero_per()}
            if tag == "reference" and S != "ApoA1":   # the bonded terms by force class, for the cross-code check against pmemd
                for fi, f in enumerate(system.getForces()):
                    f.setForceGroup(fi % 32)
                ctx.reinitialize(preserveState=True)
                r[tag]["by_force_kj"] = {f.__class__.__name__: ctx.getState(getEnergy=True, groups={fi % 32}).getPotentialEnergy().value_in_unit(KJ)
                                         for fi, f in enumerate(system.getForces())}
            del ctx
        except Exception as e:
            r[tag] = {"error": str(e)[:300]}
        rec(S, tag, json.dumps(r[tag]))
    json.dump(r, open(out, "w"), indent=1)


def argon(outdir):
    """recipes/openmm-mdanalysis's 1,728-atom argon fluid, 20 ps NVE on CUDA at mixed (and single)."""
    def build_ar():
        n, spc = 12, 0.382
        L = n * spc
        sig, eps, m = 0.34 * unit.nanometer, 0.996 * unit.kilojoule_per_mole, 39.948 * unit.amu
        system = mm.System()
        boxv = unit.Quantity([mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L)], unit.nanometer)
        system.setDefaultPeriodicBoxVectors(*boxv)
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(1.0 * unit.nanometer); nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.9 * unit.nanometer)
        top = app.Topology(); chain = top.addChain(); Ar = app.Element.getBySymbol("Ar"); pos = []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    system.addParticle(m); nb.addParticle(0.0, sig, eps)
                    res = top.addResidue("AR", chain); top.addAtom("Ar", Ar, res)
                    pos.append(mm.Vec3(i * spc, j * spc, k * spc))
        system.addForce(nb); top.setPeriodicBoxVectors(boxv)
        return system, top, unit.Quantity(pos, unit.nanometer), L, spc
    out = {}
    for prec, write in (("mixed", True), ("single", False)):
        system, top, positions, L, spc = build_ar()
        plat = mm.Platform.getPlatformByName("CUDA")
        sim = app.Simulation(top, system, mm.VerletIntegrator(1 * unit.femtosecond), plat, {"Precision": prec})
        sim.context.setPositions(positions)
        if write:
            app.PDBFile.writeFile(top, positions, open(os.path.join(outdir, "top.pdb"), "w"))
            sim.reporters.append(app.DCDReporter(os.path.join(outdir, "traj.dcd"), 200))
        sim.context.setVelocitiesToTemperature(100 * unit.kelvin, 12345)
        st = lambda: sim.context.getState(getEnergy=True)
        e0 = (st().getKineticEnergy() + st().getPotentialEnergy()).value_in_unit(KJ)
        sim.step(20000)
        eN = (st().getKineticEnergy() + st().getPotentialEnergy()).value_in_unit(KJ)
        out[prec] = {"n_atoms": system.getNumParticles(), "drift_rel": abs(eN - e0) / abs(e0), "box_a": L * 10, "nn_a": spc * 10,
                     "n_frames_expected": 100, "platform": sim.context.getPlatform().getName(),
                     "properties": props_of(plat, sim.context)}
        del sim
    json.dump(out, open(os.path.join(outdir, "argon.json"), "w"), indent=1)
    rec("argon NVE drift mixed %.2e single %.2e on %s" % (out["mixed"]["drift_rel"], out["single"]["drift_rel"], out["mixed"]["platform"]))


if __name__ == "__main__":
    rec("openmm", mm.version.version, "platforms", ",".join(mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())),
        "plugin_load_failures", [str(x)[:120] for x in mm.Platform.getPluginLoadFailures()])
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], *(sys.argv[6:7] or [None]), n=int(sys.argv[7]) if len(sys.argv) > 7 else 1)
    elif mode == "sp":
        sp(sys.argv[2], sys.argv[3])
    elif mode == "argon":
        argon(sys.argv[2])
