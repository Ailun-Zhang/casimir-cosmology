# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t4_holonomy.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8/E6 task 4: is trivial gauge holonomy the one-loop vacuum (maximum of Z_eff over flat connections) at the cube
and at BCC, for the AAA spin structure?

Content as in C68 (left-handed Weyl basis, 3 generations): Q (3,2)_{1/6}, u^c (3b,1)_{-2/3}, d^c (3b,1)_{1/3},
L (1,2)_{-1/2}, e^c (1,1)_1; Higgs (1,2)_{1/2} (two complex components, Maxwell weight 1 each); 8 gluons, 3 W, B
(weight 1 per real vector), static graviton +1. Twist of a component on cycle i: theta_i = w.(a_i, b_i) + t3 c_i
+ Y g_i with SU(3) Cartan angles (a_i, b_i) (triplet phases a, b, -a-b), SU(2) angle c_i (doublet +-c, W +-2c),
hypercharge angle g_i; fermions add 1/2 on every cycle (AAA). 12 angles; C68's centre and hypercharge holonomies
are special cases (k/3 = a = b; theta = Y g).

  Z_eff(phi) = sum_bosons w Z_2(G, theta_b(phi)) - sum_fermions Z_2(G, theta_f(phi) + 1/2).

(1) Bound: Z_2(G,theta) <= Z_2(G,0) termwise (absolute convergence), and Z_2(G,theta) >= min_theta Z_2(G,theta).
    If the minimum over theta sits at the AAA point (1/2,1/2,1/2), then Z_eff(phi) <= Z_eff(0) for every phi.
    The minimum is located by a 32^3 grid on the torus plus Nelder-Mead refinement of the 12 best grid points.
(2) Local structure at phi = 0: charged massless bosons give a conical maximum,
    Z_2(theta) = Z_2(0) - 2 pi^3 D^-1/2 |theta|_{G^-1} + O(theta^2). We report the minimum over unit directions of the
    cone coefficient and the Hessian of the regular part (fermions exactly; bosons with the cone subtracted).
(3) Exhaustive evaluation at all 'centre-type' holonomies (k in Z3, SU(2) sign, g in {0..5}) on the three cycles,
    and local maximization from random starts on the 12-torus.
Run: python -I t4_holonomy.py   (2 worker processes + main)
"""
import json
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import Ewald, gram_from_basis, BCC_B, Z2_CUBE

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wdir('v13/E8_shape_landscape')
EW = Ewald(1.0)
SHAPES = {'cube': np.eye(3), 'BCC': gram_from_basis(BCC_B)}

W3 = [(1, 0), (0, 1), (-1, -1)]                 # SU(3) triplet weights on (a, b)


def content():
    bos, fer = [], []                           # entries: (weight, charge vector on (a, b, c, g))
    bos.append((5.0, (0, 0, 0, 0)))             # 2 Cartan gluons, W3, B, graviton
    for i in range(3):
        for j in range(3):
            if i != j:
                bos.append((1.0, (W3[i][0] - W3[j][0], W3[i][1] - W3[j][1], 0, 0)))
    bos += [(1.0, (0, 0, 2, 0)), (1.0, (0, 0, -2, 0))]
    bos += [(1.0, (0, 0, 1, 0.5)), (1.0, (0, 0, -1, 0.5))]
    for w in W3:
        for t in (1, -1):
            fer.append((3.0, (w[0], w[1], t, 1 / 6)))
        fer.append((3.0, (-w[0], -w[1], 0, -2 / 3)))
        fer.append((3.0, (-w[0], -w[1], 0, 1 / 3)))
    for t in (1, -1):
        fer.append((3.0, (0, 0, t, -0.5)))
    fer.append((3.0, (0, 0, 0, 1.0)))
    return bos, fer


BOS, FER = content()
assert abs(sum(w for w, _ in BOS) - 15) < 1e-12 and abs(sum(w for w, _ in FER) - 45) < 1e-12
WB = np.array([w for w, _ in BOS]); CB = np.array([c for _, c in BOS], float)
WF = np.array([w for w, _ in FER]); CF = np.array([c for _, c in FER], float)


def twists(phi):
    """phi: (3 cycles, 4 angles) -> boson twists (nb,3), fermion twists (nf,3) incl. the AAA shift."""
    phi = np.asarray(phi, float).reshape(3, 4)
    tb = CB @ phi.T
    tf = CF @ phi.T + 0.5
    return tb, tf


def zeff_phi(phi, G):
    tb, tf = twists(phi)
    v = EW.z2(G, np.vstack([tb, tf]))
    return float(WB @ v[:len(WB)] - WF @ v[len(WB):])


# ------------------------------------------------------------------ (1) global minimum of Z_2(G, theta) over theta
def z2_min(G, n=32):
    g = (np.arange(n) + 0.5) / n
    th = np.array(list(product(g, g, g)))
    vals = np.concatenate([EW.z2(G, th[i:i + 2048]) for i in range(0, len(th), 2048)])
    best = np.argsort(vals)[:12]
    refined = []
    for b in best:
        r = minimize(lambda t: float(EW.z2(G, [t])[0]), th[b], method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
        refined.append((float(r.fun), np.mod(r.x, 1.0).tolist()))
    refined.sort()
    zA = float(EW.z2(G, [[0.5, 0.5, 0.5]])[0])
    zmax_grid = float(vals.max())
    return dict(min_value=refined[0][0], argmin=refined[0][1], Z2_at_AAA=zA,
                AAA_minus_min=zA - refined[0][0], grid_min=float(vals.min()), grid_max=zmax_grid,
                Z2_at_0=float(EW.z2(G, [[0, 0, 0]])[0]),
                other_local_minima=[r for r in refined[1:] if abs(r[0] - refined[0][0]) > 1e-8][:4])


# ------------------------------------------------------------------ (2) local structure at phi = 0
def cone_coefficient(G, nstart=200, seed=0):
    """min over unit phi (Euclidean in the 12 angles) of sum_b w_b |theta_b(phi)|_{G^-1} times 2 pi^3 D^-1/2."""
    Gi = np.linalg.inv(G); D = np.linalg.det(G)

    def c(phi):
        phi = phi / np.linalg.norm(phi)
        tb, _ = twists(phi)
        return float(WB @ np.sqrt(np.maximum(np.einsum('ni,ij,nj->n', tb, Gi, tb), 0)))

    rng = np.random.default_rng(seed)
    best = np.inf
    for _ in range(nstart):
        r = minimize(c, rng.normal(size=12), method='Nelder-Mead', options=dict(maxiter=6000, xatol=1e-9, fatol=1e-12))
        best = min(best, r.fun)
    return float(2 * np.pi ** 3 / np.sqrt(D) * best)


def hessian_regular(G, hs=(4e-3, 2e-3, 1e-3)):
    """Hessian at phi = 0 of Z_eff(phi) + 2 pi^3 D^-1/2 sum_b w_b |theta_b|_{G^-1} (cone removed); fermion part separately.
    Central differences; the remainder of the boson part is O(|theta|^3), so the error is O(h): Richardson in h."""
    Gi = np.linalg.inv(G); D = np.linalg.det(G)

    def freg(phi):
        tb, tf = twists(phi)
        cone = 2 * np.pi ** 3 / np.sqrt(D) * WB @ np.sqrt(np.einsum('ni,ij,nj->n', tb, Gi, tb))
        return zeff_phi(phi, G) + cone

    def ffer(phi):
        _, tf = twists(phi)
        return float(-WF @ EW.z2(G, tf))

    out = {}
    for name, f in (('regular_total', freg), ('fermions_only', ffer)):
        Hs = []
        for h in hs:
            f0 = f(np.zeros(12))
            H = np.zeros((12, 12))
            I = np.eye(12)
            for a in range(12):
                for b in range(a, 12):
                    if a == b:
                        H[a, a] = (f(h * I[a]) - 2 * f0 + f(-h * I[a])) / h ** 2
                    else:
                        H[a, b] = H[b, a] = (f(h * (I[a] + I[b])) - f(h * (I[a] - I[b])) - f(h * (I[b] - I[a]))
                                             + f(-h * (I[a] + I[b]))) / (4 * h * h)
            Hs.append(H)
        Hr = 2 * Hs[-1] - Hs[-2]                     # Richardson for O(h) error
        ev = np.linalg.eigvalsh(Hr)
        out[name] = dict(eigs=ev.tolist(), eigs_h_smallest=np.linalg.eigvalsh(Hs[-1]).tolist(),
                         richardson_change_max=float(np.abs(Hr - Hs[-1]).max()))
    return out


# ------------------------------------------------------------------ (3) centre elements and random local maxima
def centre_scan(name):
    G = SHAPES[name]
    per_cycle = []
    for k in range(3):
        for s in range(2):
            for g in range(6):
                per_cycle.append((k / 3, k / 3, 0.5 * s, float(g)))
    best = []
    vals = []
    for combo in product(range(len(per_cycle)), repeat=3):
        phi = np.array([per_cycle[i] for i in combo])
        vals.append(zeff_phi(phi, G))
    vals = np.array(vals)
    z0 = zeff_phi(np.zeros(12), G)
    order = np.argsort(-vals)
    n_equal = int(np.sum(np.abs(vals - z0) < 1e-8 * abs(z0)))
    second = vals[order][vals[order] < z0 - 1e-8 * abs(z0)]
    return dict(shape=name, n_combos=len(vals), Zeff_trivial=z0, max=float(vals.max()),
                n_equal_to_trivial=n_equal, largest_below_trivial=float(second[0]) if len(second) else None,
                N_C_largest_below=float(second[0] / Z2_CUBE) if len(second) else None)


def local_max(args):
    name, seed = args
    G = SHAPES[name]
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([np.r_[rng.uniform(0, 1, 3), rng.uniform(0, 6)] for _ in range(3)])
    r = minimize(lambda x: -zeff_phi(x, G), x0, method='Powell', options=dict(xtol=1e-5, ftol=1e-9, maxfev=6000))
    x = r.x
    # distance from the 'trivial class': all twists of bosons integral and fermions at the AAA class
    tb, tf = twists(x)
    db = np.abs(tb - np.round(tb)).max()
    df = np.abs(tf - 0.5 - np.round(tf - 0.5)).max()
    print('local_max', name, seed, round(-r.fun, 6), r.nfev, flush=True)
    return dict(seed=seed, Zeff=float(-r.fun), nfev=int(r.nfev), boson_twist_dev=float(db), fermion_twist_dev=float(df))


def main():
    t0 = time.time()
    res = {}
    with Pool(2) as pool:
        lm_jobs = [(nm, 100 + i) for nm in SHAPES for i in range(24)]
        lm_async = pool.map_async(local_max, lm_jobs, chunksize=2)
        cs_async = pool.map_async(centre_scan, list(SHAPES))
        for nm, G in SHAPES.items():
            r = {}
            r['Zeff_trivial'] = zeff_phi(np.zeros(12), G)
            r['Z2_min_over_theta'] = z2_min(G)
            r['bound_holds'] = r['Z2_min_over_theta']['AAA_minus_min'] < 1e-9
            r['cone_coefficient_min'] = cone_coefficient(G, nstart=60)
            r['hessian_regular_part'] = hessian_regular(G)
            res[nm] = r
            print(nm, json.dumps(r)[:1500], f'{time.time() - t0:.0f}s', flush=True)
        cs = cs_async.get()
        lm = lm_async.get()
    for c in cs:
        res[c['shape']]['centre_scan'] = c
        print(c, flush=True)
    for nm in SHAPES:
        rows = [x for x in lm if x[0] == nm] if False else [r for (j, r) in zip(lm_jobs, lm) if j[0] == nm]
        z0 = res[nm]['Zeff_trivial']
        zs = np.array([r['Zeff'] for r in rows])
        away = [r for r in rows if r['boson_twist_dev'] > 2e-2 or r['fermion_twist_dev'] > 2e-2]
        res[nm]['random_local_maxima'] = dict(n_starts=len(rows), max_found=float(zs.max()),
                                              max_minus_trivial=float(zs.max() - z0),
                                              n_reaching_trivial_class=len(rows) - len(away),
                                              largest_away_from_trivial=float(max(r['Zeff'] for r in away)) if away else None,
                                              N_C_largest_away=float(max(r['Zeff'] for r in away) / Z2_CUBE) if away else None,
                                              rows=rows)
        print(nm, {k: v for k, v in res[nm]['random_local_maxima'].items() if k != 'rows'}, flush=True)
    (OUT / 't4_holonomy.json').write_text(json.dumps(res, indent=1))
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
