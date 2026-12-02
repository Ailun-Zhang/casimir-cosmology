# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/d_run01_check.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""Task D supplement: draw-by-draw 'survival iff X in D' on the archived C153 run01 grid draws (t_x = -tau, A branch,
tau = 0.4 ... 1.1), read-only from the release package.  -> RES/D_archived_run01.csv"""
import os, sys, json, zipfile, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import e2lib as E
from b_eigen import load_D, make_Rfun
from cd_analysis import in_D, wilson

ZIP = os.path.join(os.path.dirname(HERE), "02_realtime_theorem", "expected", "r3", "shape_hardening", "run01",
                   "draws.zip")  # package: archived draws of shape/02
th, R = load_D(True)
Rf = make_Rfun(th, R, "linear")
z = zipfile.ZipFile(ZIP)
names = [x for x in z.namelist() if x.endswith(".json")]
sets = sorted(set(x.split("/")[-2] for x in names))
print([s for s in sets][:80])
rows = []
for s in sets:
    if not re.match(r"^grid.*_A$", s) and not re.match(r"^A1.*A$", s) and "tau" not in s:
        continue
    recs = [json.loads(z.read(x)) for x in names if x.split("/")[-2] == s]
    t0 = recs[0]["t0"]
    if t0 > 0 or recs[0].get("model", "xi030") != "xi030":
        continue
    M = E.C142.lin_M(E.KAPPA_E, t0)
    b0 = np.array([q["beta0"][:2] for q in recs])
    p0 = np.array([q["Pi0"][:2] for q in recs])
    X = M[0, 0] * b0 + M[0, 1] * p0
    surv = np.array([bool(q["survivor"]) for q in recs])
    ins = in_D(Rf, X)
    u = np.hypot(X[:, 0], X[:, 1]) / Rf(np.mod(np.arctan2(X[:, 1], X[:, 0]), 2 * np.pi))
    rows.append((s, t0, len(recs), int(surv.sum()), int(ins.sum()), int((surv & ~ins).sum()), int((~surv & ins).sum()),
                 float(np.min(u[~surv])) if (~surv).any() else np.nan))
    print(rows[-1], flush=True)
with open(E.RES / "D_archived_run01.csv", "w") as f:
    f.write("set,t0,N,survivors,X_in_D,survive_but_X_outside,die_but_X_inside,min_u_of_dead\n")
    for r in rows:
        f.write("%s,%.3f,%d,%d,%d,%d,%d,%.4f\n" % r)
