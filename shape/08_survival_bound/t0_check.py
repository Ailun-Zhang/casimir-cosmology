# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/t0_check.py (copied 2026-12-01 for package version 1.3.0)
"""Normalisation check and cost of one trajectory."""
import sys, json, time
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else __file__.rsplit("/", 1)[0])
import numpy as np
import e2lib as E

out = {"kappa_E": E.KAPPA_E, "kappa_T": E.KAPPA_T, "delta": float(E.DELTA), "m": E.M_A.tolist(),
       "sigma_floor2": E.SIG_FLOOR2, "s_nat": E.S_NAT.tolist(),
       "G": {str(t): E.G_of(t) for t in (0.1, 0.25, 0.5, 1.0)}}
print(json.dumps(out, indent=1))
sf = np.sqrt(E.SIG_FLOOR2)
for th_deg, a in ((90, 0.3), (270, 0.3), (0, 0.3), (90, 0.6), (90, 1.0)):
    t0 = time.perf_counter()
    r = E.fate(a * E.direction(np.radians(th_deg)))
    print(th_deg, a, r["fate"], r["status"], "%.1f s" % (time.perf_counter() - t0), r["nfev"], r.get("t_stop"), flush=True)
