# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/b_lowG.py (copied 2026-12-01 for package version 1.3.0)
"""Task B supplement: full 2D lambda_0 for small G (4 <= G <= 7.4), where b_eigen.py only quoted the inscribed-disk
lower bound (node count above its cap).  Two resolutions (x1.0, x1.25).  -> RES/B_lowG.json"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import b_eigen as b
import e2lib as E

th, R = b.load_D(True)
out = []
t0 = time.time()
for G in (3.668, 4.0, 5.0, 5.548, 6.0, 7.0, 7.368):
    hb = 2 * G * E.SIG_FLOOR2
    l1, n1 = b.lam0_panels(th, R, hb, 1.0)
    l2, n2 = b.lam0_panels(th, R, hb, 1.25)
    out.append(dict(G=G, hbar=hb, lam0=l2, lam0_coarse=l1, N=[n1, n2], B=(1 + np.sqrt(l2)) / 2,
                    lam0_inscribed=b.lam0_disk_hankel(R.min(), hb)))
    print("G=%.3f lam0=%.9f (coarse %.9f) B=%.7f N=%d,%d [%.0fs]" % (G, l2, l1, out[-1]["B"], n1, n2, time.time() - t0),
          flush=True)
(b.RES / "B_lowG.json").write_text(json.dumps(out, indent=1))
