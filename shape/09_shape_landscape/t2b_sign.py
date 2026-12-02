# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t2b_sign.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8 task 2 (sign of Z_eff): random shapes with eigenvalue ratio of G up to 40 (log-uniform spread, Haar orientation).
For each: Z_eff (AAA twist), eigenvalue ratio, and the fermion periodicity chi(n) = (-1)^(n1+n2+n3) of the shortest
lattice vector n (chi = +1: fermions periodic along the shortest cycle). Also the minimum of Z_eff over the cube's
and BCC's geodesic spheres of radius t (min over directions by local optimisation), giving the distance to Z_eff = 0.
Run: python -I t2b_sign.py   (single process, ~2 min)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import Ewald, G_of, unimod, int_grid, gram_from_basis, BCC_B

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wdir('v13/E8_shape_landscape')
EW = Ewald(1.0)
PTS = int_grid(6)
PTS = PTS[np.any(PTS != 0, axis=1)]


def sample(rng, rmax):
    lr = rng.uniform(0, np.log(rmax))
    u = rng.uniform(0, 1)
    d = np.array([0.0, u * lr, lr]); d -= d.mean()
    Qm, Rm = np.linalg.qr(rng.normal(size=(3, 3)))
    return unimod(Qm @ np.diag(np.exp(d)) @ Qm.T)


def main():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(6000):
        G = sample(rng, 40.0)
        ev = np.linalg.eigvalsh(G)
        z = EW.zeff(G)
        q = np.einsum('ni,ij,nj->n', PTS, G, PTS)
        nmin = PTS[np.argmin(q)]
        chi = int((-1) ** int(abs(nmin.sum())))
        rows.append((ev[-1] / ev[0], z, chi, float(np.sqrt(q.min()))))
    a = np.array(rows)
    res = {'n': len(a)}
    neg = a[a[:, 1] < 0]
    res['min_ratio_with_negative_Z'] = float(neg[:, 0].min()) if len(neg) else None
    res['frac_negative_with_chi_plus'] = float(np.mean(neg[:, 2] > 0)) if len(neg) else None
    res['frac_chi_plus_overall'] = float(np.mean(a[:, 2] > 0))
    bins = [1, 3, 6, 10, 15, 20, 30, 40]
    res['frac_negative_by_ratio'] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = a[(a[:, 0] >= lo) & (a[:, 0] < hi)]
        res['frac_negative_by_ratio'].append(dict(lo=lo, hi=hi, n=int(len(s)), frac_neg=float(np.mean(s[:, 1] < 0)),
                                                  frac_neg_given_chi_plus=float(np.mean(s[s[:, 2] > 0][:, 1] < 0)) if np.any(s[:, 2] > 0) else None,
                                                  frac_neg_given_chi_minus=float(np.mean(s[s[:, 2] < 0][:, 1] < 0)) if np.any(s[:, 2] < 0) else None))
    # distance to the zero level: min over directions of Z_eff on geodesic spheres
    for name, G0 in (('cube', np.eye(3)), ('BCC', gram_from_basis(BCC_B))):
        def zmin_at(t):
            best = np.inf
            r2 = np.random.default_rng(11)
            for s in range(30):
                d0 = r2.normal(size=5)
                f = lambda d: EW.zeff(G_of(t * d / np.linalg.norm(d), G0))
                r = minimize(f, d0, method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-8, fatol=1e-9))
                best = min(best, r.fun)
            return best
        ts = np.arange(0.5, 1.21, 0.1)
        vals = [zmin_at(t) for t in ts]
        res[f'min_Z_on_sphere_{name}'] = dict(t=ts.tolist(), minZ=vals)
        cross = None
        for i in range(len(ts) - 1):
            if vals[i] > 0 and vals[i + 1] < 0:
                cross = brentq(zmin_at, ts[i], ts[i + 1], xtol=1e-4)
        res[f'zero_radius_{name}'] = cross
        print(name, list(zip(np.round(ts, 2), np.round(vals, 3))), 'radius', cross, flush=True)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('min_Z')}, indent=1))
    (OUT / 't2b_sign.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
