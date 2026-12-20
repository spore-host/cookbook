"""FactorIX's torsion energy under each reading of a negative DIHEDRAL_PERIODICITY (B2 follow-up, #125).

    aws s3 cp s3://$COOKBOOK_BUCKET/inputs/openmm-mdanalysis-real/amber20/Amber20_Benchmark_Suite.tar.gz - \
      | python3 -I factorix_torsions.py > results/b2f-factorix-torsions.txt

Reads the suite tarball (pin 7fee3a02...) from stdin and writes nothing to disk. The energy of every dihedral
entry is k (1 + cos(n phi - phase)) at FactorIX.inpcrd's geometry, in kcal/mol, which is what pmemd prints as
DIHED and what OpenMM's PeriodicTorsionForce computes. The readings differ only in which terms an entry carries:

    chain      pmemd 26 (prmtop_dat.F90, duplicate_dihedrals): a negative periodicity means the entry also takes
               the term at the next parameter index, and so on until a positive periodicity; then |n|
    abs        each entry's own term at |n|
    openmm     OpenMM 8.6.1's int(0.5 + n) (amber_file_parser.py getDihedrals), then |n|: what B2's repair ran
    dropped    the negative-periodicity entries left out
"""
import math
import sys
import tarfile
from collections import Counter

import numpy as np

SYS = "FactorIX"
tf = tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz")
prm = crd = None
for m in tf:
    if m.name == "PME/Topologies/%s.prmtop" % SYS:
        prm = tf.extractfile(m).read().decode()
    elif m.name == "PME/Coordinates/%s.inpcrd" % SYS:
        crd = tf.extractfile(m).read().decode()
    if prm and crd:
        break
sys.stdin.buffer.read()   # drain the stream, so the producer exits 0

flags, width, cur = {}, {}, None
for line in prm.splitlines():
    if line.startswith("%FLAG"):
        cur = line.split()[1]
        flags[cur] = []
    elif line.startswith("%FORMAT"):
        spec = line.split("(")[1].split(")")[0]          # 5E16.8, 10I8, 20a4
        width[cur] = int("".join(c for c in spec.lstrip("0123456789")[1:].split(".")[0] if c.isdigit()))
    elif not line.startswith("%") and cur:
        flags[cur].append(line)


def field(name):
    w = width[name]
    return [l[i:i + w].strip() for l in flags[name] for i in range(0, len(l), w) if l[i:i + w].strip()]


natom = int(field("POINTERS")[0])
vals = [float(l[i:i + 12]) for l in crd.splitlines()[2:] for i in range(0, len(l), 12) if l[i:i + 12].strip()]
X = np.array(vals[:3 * natom]).reshape(natom, 3)
per = np.array([float(x) for x in field("DIHEDRAL_PERIODICITY")])
k = np.array([float(x) for x in field("DIHEDRAL_FORCE_CONSTANT")])
ph = np.array([float(x) for x in field("DIHEDRAL_PHASE")])
q = np.array([int(x) for x in field("DIHEDRALS_INC_HYDROGEN") + field("DIHEDRALS_WITHOUT_HYDROGEN")]).reshape(-1, 5)
a, b, c, d = (np.abs(q[:, j]) // 3 for j in range(4))
t = q[:, 4] - 1


def dihedral():
    b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
    b1 /= np.linalg.norm(b1, axis=1)[:, None]
    v = b0 - (b0 * b1).sum(1)[:, None] * b1
    w = b2 - (b2 * b1).sum(1)[:, None] * b1
    return np.arctan2((np.cross(b1, v) * w).sum(1), (v * w).sum(1))


phi = dihedral()   # a dihedral's atoms are bonded, and the restart keeps each molecule whole (no image needed)
neg = per[t] < 0


def term(tt, n):
    return k[tt] * (1 + np.cos(n * phi - ph[tt]))


def chain():
    tot = 0.0
    for e in range(len(q)):
        tt = t[e]
        while True:
            tot += k[tt] * (1 + math.cos(abs(per[tt]) * phi[e] - ph[tt]))
            if per[tt] > 0 or tt + 1 >= len(per):
                break
            tt += 1
    return tot


quads = Counter((abs(x[0]), abs(x[1]), abs(x[2]), abs(x[3])) for x in q)
print("%s.prmtop: %d atoms, %d dihedral entries, %d parameter types (title: %s)" % (
    SYS, natom, len(q), len(per), flags["TITLE"][0].strip()))
print("periodicity of each type, with its count:", sorted(Counter(per.tolist()).items()))
NEG = [int(i) for i in np.where(per < 0)[0]]
print("negative types (index, n, k kcal/mol, phase rad):", [(i + 1, float(per[i]), float(k[i]), round(float(ph[i]), 6)) for i in NEG])
print("the type after them (index, n, k):", (NEG[-1] + 2, float(per[NEG[-1] + 1]), float(k[NEG[-1] + 1])))
print("entries on a negative type: %d (%s); atom quads with more than one entry among them: %d" % (
    int(neg.sum()), dict(Counter(per[t][neg].tolist())), sum(1 for e in np.where(neg)[0] if quads[(a[e], b[e], c[e], d[e])] > 1)))
print("torsion energy, kcal/mol, at FactorIX.inpcrd:")
print("  chain   (pmemd's duplicate_dihedrals)            %.4f" % chain())
print("  abs     (|n| = 4, 2)                              %.4f" % float(term(t, np.abs(per[t])).sum()))
print("  openmm  (int(0.5 + n), then |n|: 3, 1)            %.4f" % float(term(t, np.abs(np.trunc(0.5 + per[t]))).sum()))
print("  dropped (negative-periodicity entries left out)   %.4f" % float(term(t, per[t])[~neg].sum()))
print("pmemd 26 DIHED on the same bytes: 11202.7843 (gpu-amber results/*/amber-*/sp-terms.txt); OpenMM Reference with B2's repair: 3393.0193 (results/b2-l4m2)")
