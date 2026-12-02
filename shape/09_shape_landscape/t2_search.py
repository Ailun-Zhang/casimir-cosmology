# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t2_search.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8 task 2: all stationary points of Z_eff(G) = 15 Z_2(G,0) - 45 Z_2(G,theta) for the AAA twist.

(a) Multi-start Newton on the analytic shape gradient (e8_core), N_START random starts with eigenvalue ratio of G
    <= 6 (Haar-random orientation, log-eigenvalues uniform in the allowed triangle) plus N_WIDE starts with ratio
    <= 12; iterates may leave the region (recorded). Converged: max|grad| < 1e-9 (Z_eff ~ 4e2).
    Distinct points: invariants (Z_eff, sorted Hessian eigenvalues); each class is re-polished, reduced to a short
    basis, and its twist-preserving automorphism group is counted.
(b) Symmetric families (tetragonal, orthorhombic, rhombohedral, hexagonal, body-centred tetragonal incl. the Bain
    path BCC -> FCC, body-centred / base-centred orthorhombic, monoclinic) with each of the 7 nonzero twists in the
    family's own basis: zeros of the restricted gradient, then a full 5-dim Newton polish.
(c) Sign of Z_eff: zero crossing along 400 random geodesic directions from the cube and from BCC, and along the
    one-parameter families.
Run: python -I t2_search.py   (uses 3 worker processes)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import (Ewald, G_of, TH_A, Z2_CUBE, unimod, gram_from_basis, BCC_B, kappa_spectrum, automorphisms,
                     lll_reduce, sym_fun)

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wdir('v13/E8_shape_landscape')
EW = Ewald(1.0)
N_START, N_WIDE = 800, 400
GTOL = 1e-9


def ratio(G):
    ev = np.linalg.eigvalsh(G)
    return ev[-1] / ev[0]


def newton(G, theta=TH_A, maxit=80, maxratio=60.0):
    hist = []
    for it in range(maxit):
        z, g, H = EW.zeff(G, theta=theta, derivs=2)
        gn = np.abs(g).max()
        hist.append(gn)
        if gn < GTOL:
            return G, z, g, H, True, it
        w, V = np.linalg.eigh(H)
        w = np.where(np.abs(w) < 1e-8 * np.abs(w).max(), 1e-8 * np.abs(w).max(), w)
        step = -V @ ((V.T @ g) / w)
        nrm = np.linalg.norm(step)
        if nrm > 0.15:
            step *= 0.15 / nrm
        Gn = unimod(G_of(step, G))
        if ratio(Gn) > maxratio:
            return Gn, z, g, H, False, it
        G = Gn
    return G, z, g, H, False, maxit


def random_start(rng, rmax):
    while True:
        d = rng.uniform(-0.5, 0.5, 3) * np.log(rmax)
        d -= d.mean()
        if np.exp(d.max() - d.min()) <= rmax:
            break
    Qm, Rm = np.linalg.qr(rng.normal(size=(3, 3)))
    Qm = Qm * np.sign(np.diag(Rm))
    return unimod(Qm @ np.diag(np.exp(d)) @ Qm.T)


def run_start(args):
    seed, rmax = args
    rng = np.random.default_rng(seed)
    G0 = random_start(rng, rmax)
    G, z, g, H, ok, it = newton(G0)
    lam = np.linalg.eigvalsh(H)
    return dict(seed=seed, rmax=rmax, ok=bool(ok), iters=it, Zeff=float(z), grad=float(np.abs(g).max()),
                hess=lam.tolist(), G=G.tolist(), ratio=float(ratio(G)), start_ratio=float(ratio(G0)))


def classify(points, ztol=1e-6, htol=1e-5):
    classes = []
    for p in points:
        key = np.array([p['Zeff']] + p['hess'])
        for c in classes:
            if np.abs(key - c['key']).max() < htol * max(1.0, np.abs(key).max()):
                c['count'] += 1
                c['members'].append(p['seed'])
                c['ratios'].append(p['ratio'])
                break
        else:
            classes.append(dict(key=key, count=1, rep=p, members=[p['seed']], ratios=[p['ratio']]))
    return classes


def describe(G, theta=TH_A):
    z, g, H = EW.zeff(G, theta=theta, derivs=2)
    k, lam, v = kappa_spectrum(z, H)
    Gr, thr, U = lll_reduce(G, theta)
    allM, twM = automorphisms(Gr, thr)
    # basis lengths and angles of the reduced basis
    L = np.sqrt(np.diag(Gr))
    ang = [float(np.degrees(np.arccos(Gr[i, j] / (L[i] * L[j])))) for (i, j) in [(0, 1), (0, 2), (1, 2)]]
    return dict(Zeff=float(z), N_C=float(z / Z2_CUBE), grad_max=float(np.abs(g).max()), kappa=k.tolist(),
                hess_eigs=lam.tolist(), n_unstable=int(np.sum(k > 0)) if z > 0 else None,
                sum_kappa=float(k.sum()), G=G.tolist(), G_reduced=Gr.tolist(), twist_reduced=thr.tolist(),
                reduced_lengths=L.tolist(), reduced_angles_deg=ang,
                n_lattice_automorphisms=len(allM), n_twist_preserving=len(twM), eig_ratio=float(ratio(G)))


# ---------------------------------------------------------------- families
SQ3 = np.sqrt(3.0)


def fam_tetragonal(p):
    return gram_from_basis(np.diag([1.0, 1.0, np.exp(p[0])]))


def fam_orthorhombic(p):
    return gram_from_basis(np.diag([1.0, np.exp(p[0]), np.exp(p[1])]))


def fam_rhombo(p):
    c = np.cos(np.radians(p[0]))
    G = np.full((3, 3), c); np.fill_diagonal(G, 1.0)
    return unimod(G)


def fam_hex(p):
    B = np.array([[1, 0, 0], [-0.5, SQ3 / 2, 0], [0, 0, np.exp(p[0])]]).T
    return gram_from_basis(B)


def fam_bct(p):
    c = np.exp(p[0])
    B = np.array([[-1, 1, c], [1, -1, c], [1, 1, -c]]).T / 2
    return gram_from_basis(B)


def fam_bco(p):
    b, c = np.exp(p[0]), np.exp(p[1])
    B = np.array([[-1, b, c], [1, -b, c], [1, b, -c]]).T / 2
    return gram_from_basis(B)


def fam_cco(p):     # base-centred orthorhombic
    b, c = np.exp(p[0]), np.exp(p[1])
    B = np.array([[0.5, b / 2, 0], [-0.5, b / 2, 0], [0, 0, c]]).T
    return gram_from_basis(B)


def fam_fco(p):     # face-centred orthorhombic
    b, c = np.exp(p[0]), np.exp(p[1])
    B = np.array([[0, b, c], [1, 0, c], [1, b, 0]]).T / 2
    return gram_from_basis(B)


def fam_mono(p):    # simple monoclinic: a=1, b, c, beta
    b, c, beta = np.exp(p[0]), np.exp(p[1]), np.radians(p[2])
    B = np.array([[1, 0, 0], [0, b, 0], [c * np.cos(beta), 0, c * np.sin(beta)]]).T
    return gram_from_basis(B)


TWISTS = [np.array(t, float) / 2 for t in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]]

FAM1 = {'tetragonal ln(c/a)': (fam_tetragonal, (-1.25, 1.25)),
        'rhombohedral alpha_deg': (fam_rhombo, (40.0, 116.0)),
        'hexagonal ln(c/a)': (fam_hex, (-1.0, 1.0)),
        'body-centred tetragonal ln(c/a) (Bain: 0 = BCC, 0.3466 = FCC)': (fam_bct, (-1.2, 1.2))}
FAM2 = {'orthorhombic (ln b, ln c)': (fam_orthorhombic, [(-1.25, 1.25), (-1.25, 1.25)]),
        'body-centred orthorhombic (ln b, ln c)': (fam_bco, [(-1.0, 1.0), (-1.0, 1.0)]),
        'base-centred orthorhombic (ln b, ln c)': (fam_cco, [(-0.2, 2.2), (-1.2, 1.2)]),
        'face-centred orthorhombic (ln b, ln c)': (fam_fco, [(-1.0, 1.0), (-1.0, 1.0)])}


def fam1_task(args):
    name, theta_idx = args
    fam, (lo, hi) = FAM1[name]
    th = TWISTS[theta_idx]
    grid = np.linspace(lo, hi, 501)
    zs = np.array([EW.zeff(fam([x]), theta=th) for x in grid])
    hstep = 1e-5 * (hi - lo)
    dz = lambda x: (EW.zeff(fam([x + hstep]), theta=th) - EW.zeff(fam([x - hstep]), theta=th)) / (2 * hstep)
    ds = np.array([dz(x) for x in grid])
    roots = []
    for i in range(len(grid) - 1):
        if ds[i] * ds[i + 1] < 0:
            roots.append(brentq(dz, grid[i], grid[i + 1], xtol=1e-12))
    zero_cross = [float(brentq(lambda x: EW.zeff(fam([x]), theta=th), grid[i], grid[i + 1], xtol=1e-12))
                  for i in range(len(grid) - 1) if zs[i] * zs[i + 1] < 0]
    pts = []
    for r in roots:
        G = fam([r])
        z, g, H = EW.zeff(G, theta=th, derivs=2)
        Gp, zp, gp, Hp, ok, it = newton(G, theta=th, maxit=30)
        pts.append(dict(param=float(r), family_grad_ok=True, full_grad_at_root=float(np.abs(g).max()),
                        Zeff=float(z), polished_ok=bool(ok), polished_Zeff=float(zp),
                        polished_hess=np.linalg.eigvalsh(Hp).tolist(), moved=float(np.abs(Gp - G).max())))
    return dict(family=name, twist=th.tolist(), stationary=pts, zeff_zero_crossings=zero_cross,
                zeff_range=[float(zs.min()), float(zs.max())])


def fam2_task(args):
    name, theta_idx = args
    fam, ((l0, h0), (l1, h1)) = FAM2[name]
    th = TWISTS[theta_idx]
    n = 41
    xs, ys = np.linspace(l0, h0, n), np.linspace(l1, h1, n)
    hs = 1e-5

    def fgrad(p):
        g = np.zeros(2)
        for i in range(2):
            e = np.zeros(2); e[i] = hs
            g[i] = (EW.zeff(fam(p + e), theta=th) - EW.zeff(fam(p - e), theta=th)) / (2 * hs)
        return g

    def fhess(p):
        Hm = np.zeros((2, 2))
        for i in range(2):
            e = np.zeros(2); e[i] = 1e-4
            Hm[:, i] = (fgrad(p + e) - fgrad(p - e)) / 2e-4
        return 0.5 * (Hm + Hm.T)

    gn = np.zeros((n, n))
    Z = np.zeros((n, n))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            Z[i, j] = EW.zeff(fam(np.array([x, y])), theta=th)
    gx, gy = np.gradient(Z, xs, ys)
    gn = np.hypot(gx, gy)
    seeds = []
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            if gn[i, j] <= gn[i - 1:i + 2, j - 1:j + 2].min():
                seeds.append(np.array([xs[i], ys[j]]))
    found = []
    for p in seeds:
        ok = False
        for it in range(40):
            g = fgrad(p)
            if np.abs(g).max() < 1e-7:
                ok = True
                break
            try:
                st = -np.linalg.solve(fhess(p), g)
            except np.linalg.LinAlgError:
                break
            if np.linalg.norm(st) > 0.1:
                st *= 0.1 / np.linalg.norm(st)
            p = p + st
        if ok and l0 - 0.3 <= p[0] <= h0 + 0.3 and l1 - 0.3 <= p[1] <= h1 + 0.3:
            if not any(np.abs(p - q['param']).max() < 1e-5 for q in found):
                G = fam(p)
                z, g5, H = EW.zeff(G, theta=th, derivs=2)
                found.append(dict(param=p, Zeff=float(z), full_grad=float(np.abs(g5).max()),
                                  hess=np.linalg.eigvalsh(H).tolist()))
    for f in found:
        f['param'] = f['param'].tolist()
    return dict(family=name, twist=th.tolist(), n_seeds=len(seeds), stationary=found,
                zeff_min=float(Z.min()), zeff_max=float(Z.max()), frac_negative=float(np.mean(Z < 0)))


def mono_task(args):
    """Simple monoclinic (3 params) with twist index: restricted Newton from a coarse grid of starts."""
    theta_idx, seed = args
    th = TWISTS[theta_idx]
    rng = np.random.default_rng(seed)
    hs = 1e-5
    found = []

    def fgrad(p):
        g = np.zeros(3)
        for i in range(3):
            e = np.zeros(3); e[i] = hs * (100 if i == 2 else 1)
            g[i] = (EW.zeff(fam_mono(p + e), theta=th) - EW.zeff(fam_mono(p - e), theta=th)) / (2 * e[i])
        return g

    for s in range(40):
        p = np.array([rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(60, 120)])
        ok = False
        for it in range(60):
            g = fgrad(p)
            if np.abs(g).max() < 1e-7:
                ok = True
                break
            Hm = np.zeros((3, 3))
            for i in range(3):
                e = np.zeros(3); e[i] = 1e-4 * (100 if i == 2 else 1)
                Hm[:, i] = (fgrad(p + e) - fgrad(p - e)) / (2 * e[i])
            Hm = 0.5 * (Hm + Hm.T)
            try:
                st = -np.linalg.solve(Hm, g)
            except np.linalg.LinAlgError:
                break
            scale = np.array([0.1, 0.1, 5.0])
            r = np.abs(st / scale).max()
            if r > 1:
                st /= r
            p = p + st
            if not (-2 < p[0] < 2 and -2 < p[1] < 2 and 20 < p[2] < 160):
                break
        if ok:
            G = fam_mono(p)
            z, g5, H = EW.zeff(G, theta=th, derivs=2)
            key = [float(z)] + np.linalg.eigvalsh(H).tolist()
            if not any(np.abs(np.array(key) - np.array(f['key'])).max() < 1e-4 * abs(z) for f in found):
                found.append(dict(key=key, param=p.tolist(), full_grad=float(np.abs(g5).max())))
    return dict(family='monoclinic (ln b, ln c, beta_deg)', twist=th.tolist(), stationary=found)


def zero_dist(args):
    """Geodesic distance from G0 along a random direction at which Z_eff first changes sign (t up to 1.6)."""
    seed, which = args
    rng = np.random.default_rng(seed)
    G0 = np.eye(3) if which == 'cube' else gram_from_basis(BCC_B)
    d = rng.normal(size=5); d /= np.linalg.norm(d)
    ts = np.linspace(0, 1.6, 161)
    zs = [EW.zeff(G_of(t * d, G0)) for t in ts]
    for i in range(len(ts) - 1):
        if zs[i] * zs[i + 1] < 0:
            t = brentq(lambda t: EW.zeff(G_of(t * d, G0)), ts[i], ts[i + 1], xtol=1e-10)
            Gt = G_of(t * d, G0)
            return dict(t=float(t), ratio=float(ratio(Gt)), dir=d.tolist())
    return dict(t=None, ratio=None, dir=d.tolist())


def main():
    t0 = time.time()
    res = {}
    with Pool(3) as pool:
        jobs = [(1000 + i, 6.0) for i in range(N_START)] + [(5000 + i, 12.0) for i in range(N_WIDE)]
        starts = pool.map(run_start, jobs, chunksize=10)
        print(f'multistart done {time.time() - t0:.0f}s', flush=True)
        conv = [s for s in starts if s['ok']]
        res['multistart'] = dict(n_starts=len(starts), n_converged=len(conv),
                                 n_escaped=sum(1 for s in starts if not s['ok']),
                                 escaped_final_ratio=[s['ratio'] for s in starts if not s['ok']])
        classes = classify(conv)
        cl_out = []
        for c in sorted(classes, key=lambda c: -c['key'][0]):
            d = describe(np.array(c['rep']['G']))
            d['count'] = c['count']
            d['eig_ratio_range_of_members'] = [float(min(c['ratios'])), float(max(c['ratios']))]
            cl_out.append(d)
            print(f"class Zeff={d['Zeff']:.6f} N_C={d['N_C']:.5f} count={c['count']} kappa={np.round(d['kappa'], 5)}"
                  f" aut={d['n_lattice_automorphisms']}/{d['n_twist_preserving']} angles={np.round(d['reduced_angles_deg'], 3)}"
                  f" lengths={np.round(d['reduced_lengths'], 4)} tw={d['twist_reduced']}", flush=True)
        res['classes'] = cl_out
        f1 = pool.map(fam1_task, [(n, t) for n in FAM1 for t in range(7)])
        print(f'fam1 done {time.time() - t0:.0f}s', flush=True)
        f2 = pool.map(fam2_task, [(n, t) for n in FAM2 for t in range(7)])
        print(f'fam2 done {time.time() - t0:.0f}s', flush=True)
        fm = pool.map(mono_task, [(t, 77 + t) for t in range(7)])
        print(f'mono done {time.time() - t0:.0f}s', flush=True)
        zc = pool.map(zero_dist, [(i, 'cube') for i in range(400)])
        zb = pool.map(zero_dist, [(10000 + i, 'BCC') for i in range(400)])
    res['families_1d'] = f1
    res['families_2d'] = f2
    res['monoclinic'] = fm
    for nm, zz in (('cube', zc), ('BCC', zb)):
        ts = np.array([z['t'] for z in zz if z['t'] is not None])
        rs = np.array([z['ratio'] for z in zz if z['t'] is not None])
        res[f'zero_level_from_{nm}'] = dict(n_dirs=len(zz), n_with_crossing_t_le_1p6=int(len(ts)),
                                          t_min=float(ts.min()) if len(ts) else None,
                                          t_median=float(np.median(ts)) if len(ts) else None,
                                          ratio_at_crossing_min=float(rs.min()) if len(rs) else None,
                                          ratio_at_crossing_median=float(np.median(rs)) if len(rs) else None,
                                          dir_min=zz[int(np.argmin([z['t'] if z['t'] is not None else 9 for z in zz]))]['dir'])
        print(nm, res[f'zero_level_from_{nm}'], flush=True)
    (OUT / 't2_search.json').write_text(json.dumps(res, indent=1))
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
