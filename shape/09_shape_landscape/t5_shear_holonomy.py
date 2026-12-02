# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t5_shear_holonomy.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8 task 5 (2026-12-01): on which sheared shapes is the AAA twist (1/2,1/2,1/2) the minimum of Z_2(G, theta)?
Scans the shear G = exp(2 beta X_12) of the cube and the same generator in the frame of sqrt(G0) at the body-centred cubic shape
(a mixture of its stable and unstable eigen-directions; t5b_bcc_eigen_shear.py scans the eigen-directions), and reports
(a) the smallest eigenvalue of the theta-Hessian of Z_2 at the AAA point (finite differences of the Ewald sum),
(b) the global minimum of Z_2 over a theta grid with refinement, compared with the value at the AAA point.
Run: python -I t5_shear_holonomy.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import Ewald, G_of, gram_from_basis, BCC_B, basis5

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wdir('v13/E8_shape_landscape')
EW = Ewald(1.0)
TH = np.array([0.5, 0.5, 0.5])


def hess_theta(G, h=2e-3):
    H = np.zeros((3, 3))
    f0 = EW.z2(G, [TH])[0]
    for i in range(3):
        for j in range(i, 3):
            ei = np.zeros(3); ei[i] = h
            ej = np.zeros(3); ej[j] = h
            pts = [TH + ei + ej, TH + ei - ej, TH - ei + ej, TH - ei - ej]
            v = EW.z2(G, pts)
            H[i, j] = H[j, i] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
    return f0, H


def global_min(G, n=16):
    g = (np.arange(n) + 0.5) / n
    pts = np.array([[a, b, c] for a in g for b in g for c in g])
    v = EW.z2(G, pts)
    best = np.argsort(v)[:6]
    out = (np.inf, None)
    for k in best:
        r = minimize(lambda t: EW.z2(G, [t])[0], pts[k], method='Nelder-Mead',
                     options={'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 600})
        if r.fun < out[0]:
            out = (float(r.fun), [float(x % 1.0) for x in r.x])
    return out


def main():
    X = basis5()
    names = [str(i) for i in range(5)]
    res = {}
    # identify the shear generator X_12 on the cube: the basis element with a nonzero (0,1) entry
    idx12 = [i for i in range(5) if abs(X[i][0, 1]) > 1e-12][0]
    print('shear generator index', idx12)
    print(X[idx12])
    for label, G0 in (('cube', np.eye(3)), ('BCC', gram_from_basis(BCC_B))):
        rows = []
        for beta in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            b = np.zeros(5); b[idx12] = beta
            G = G_of(b, G0)
            f0, H = hess_theta(G)
            ev = np.linalg.eigvalsh(H)
            gm, at = global_min(G)
            rows.append({'beta': beta, 'Z2_AAA': float(f0), 'hess_min': float(ev[0]), 'hess_max': float(ev[-1]),
                         'Z2_min': gm, 'argmin': at, 'AAA_is_min': bool(gm > f0 - 1e-7)})
            print(label, 'beta=%.2f  Z2(AAA)=%.6f  min eig=%.3f  global min=%.6f at %s  AAA min: %s'
                  % (beta, f0, ev[0], gm, np.round(at, 4), gm > f0 - 1e-7), flush=True)
        res[label] = rows
    (OUT / 't5_shear_holonomy.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
