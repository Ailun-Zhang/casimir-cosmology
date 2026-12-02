# PROVENANCE: 00_HANDOFF/20261201_Claude_Restructure/research/E8_shape_landscape/explore_landscape.py (copied 2026-12-01 for package version 1.3.0)
"""Exploratory map of the AAA Standard-Model Casimir energy over the shape space of the three-torus.

Question: is the cube the only stationary shape of Z_eff(G) = 15 Z_2(G,0) - 45 Z_2(G,(1/2,1/2,1/2)), and is
there a stationary shape whose shape instability is weaker than the cube's (kappa_E = 13.53 for free fields)?

Z_2(G,theta) is the twisted Epstein sum; the Ewald form is copied from
08_release/casimir-cosmology/casimir/01_sm_casimir_weight/C57_spin_structure_Casimir.py (function Z2).
E_C = -Z_eff/(pi^2 L); kappa_A = 3 lambda_A / Z_eff with lambda_A the eigenvalues of the Hessian of Z_eff in the
orthonormal frame of the shape metric ds^2 = (1/4) Tr (G^-1 dG)^2, G(beta) = S exp(2 sum beta_A X_A) S, S = G0^(1/2).
Exploratory: not a production result. Run: python -I explore_landscape.py
"""
import itertools
import json
import sys

import numpy as np
from scipy.linalg import expm, sqrtm
from scipy.optimize import brentq, minimize_scalar, root
from scipy.special import erfc

R_EW = 9
_grid = np.array(list(itertools.product(range(-R_EW, R_EW + 1), repeat=3)), dtype=float)
_nz = _grid[np.any(_grid != 0, axis=1)]
TH_A = np.array([0.5, 0.5, 0.5])
Z2_CUBE = 16.5323159598


def gamma_m12(x):
    return 2.0 * (np.exp(-x) / np.sqrt(x) - np.sqrt(np.pi) * erfc(np.sqrt(x)))


def Z2(G, theta):
    theta = np.asarray(theta, float)
    Q = np.einsum('ni,ij,nj->n', _nz, G, _nz)
    c = np.cos(2 * np.pi * _nz @ theta)
    direct = np.sum(c * (1 + np.pi * Q) * np.exp(-np.pi * Q) / Q ** 2)
    Gi = np.linalg.inv(G)
    mm = _grid - theta
    P = np.einsum('ni,ij,nj->n', mm, Gi, mm)
    mask = P > 1e-14
    recip = np.sum(np.sqrt(np.pi * P[mask]) * gamma_m12(np.pi * P[mask]))
    periodic = 2.0 if np.all(np.abs(theta - np.round(theta)) < 1e-12) else 0.0
    return direct + np.pi ** 2 / np.sqrt(np.linalg.det(G)) * (recip + periodic) - np.pi ** 2 / 2.0


def zeff(G, nb=15.0, nf=45.0):
    return nb * Z2(G, (0, 0, 0)) - nf * Z2(G, TH_A)


def basis5():
    Xs = [np.diag([1, -1, 0]) / np.sqrt(2), np.diag([1, 1, -2]) / np.sqrt(6)]
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        X = np.zeros((3, 3))
        X[i, j] = X[j, i] = 1 / np.sqrt(2)
        Xs.append(X)
    return Xs


XS = basis5()


def G_of(beta, S):
    M = sum(b * X for b, X in zip(beta, XS))
    return S @ expm(2 * M) @ S


def grad_hess(G0, f=zeff, h=2e-3):
    S = np.real(sqrtm(G0))
    f0 = f(G0)
    g = np.zeros(5)
    H = np.zeros((5, 5))
    e = np.eye(5)
    for a in range(5):
        fp, fm = f(G_of(h * e[a], S)), f(G_of(-h * e[a], S))
        fpp, fmm = f(G_of(2 * h * e[a], S)), f(G_of(-2 * h * e[a], S))
        g[a] = (8 * (fp - fm) - (fpp - fmm)) / (12 * h)
        H[a, a] = (-fpp + 16 * fp - 30 * f0 + 16 * fm - fmm) / (12 * h * h)
    for a in range(5):
        for b in range(a + 1, 5):
            H[a, b] = H[b, a] = (f(G_of(h * (e[a] + e[b]), S)) - f(G_of(h * (e[a] - e[b]), S))
                                 - f(G_of(h * (e[b] - e[a]), S)) + f(G_of(-h * (e[a] + e[b]), S))) / (4 * h * h)
    return f0, g, H


def rhombo(alpha_deg):
    c = np.cos(np.radians(alpha_deg))
    G = np.full((3, 3), c)
    np.fill_diagonal(G, 1.0)
    return G / np.linalg.det(G) ** (1 / 3)


def tetra(x):
    """Tetragonal family: L3/L1 = exp(x); G = diag(e^{-2x/3}, e^{-2x/3}, e^{4x/3})."""
    return np.diag([np.exp(-2 * x / 3), np.exp(-2 * x / 3), np.exp(4 * x / 3)])


def report(name, G0, out):
    z, g, H = grad_hess(G0)
    lam = np.linalg.eigvalsh(H)
    kap = 3 * lam / z
    rec = {'name': name, 'Zeff': float(z), 'N_C': float(z / Z2_CUBE), 'grad_norm': float(np.linalg.norm(g)),
           'kappa_free': [float(k) for k in kap], 'trace_check': float(kap.sum()),
           'G': [[float(v) for v in row] for row in G0]}
    out.append(rec)
    print(f"{name:34s} Zeff={z:9.3f} N_C={z / Z2_CUBE:7.3f} |grad|={np.linalg.norm(g):.2e} kappa="
          + ' '.join(f'{k:7.3f}' for k in kap) + f"  sum={kap.sum():.3f}")
    return rec


def main():
    out = []
    print('== checks at the cube (expect N_C 25.515, kappa_E 13.53 x2, kappa_T2 -6.35 x3, sum 8)')
    report('cube', np.eye(3), out)

    print('\n== rhombohedral family (AAA is symmetric under permutations of the edges)')
    al = np.arange(52.0, 116.1, 2.0)
    zs = np.array([zeff(rhombo(a)) for a in al])
    for a, z in zip(al, zs):
        print(f'  alpha={a:6.1f}  Zeff={z:10.3f}  N_C={z / Z2_CUBE:8.3f}')

    def dz(a, h=1e-3):
        return (zeff(rhombo(a + h)) - zeff(rhombo(a - h))) / (2 * h)

    stat = []
    grid = np.arange(50.0, 118.01, 1.0)
    d = np.array([dz(a) for a in grid])
    for i in range(len(grid) - 1):
        if d[i] == 0 or d[i] * d[i + 1] < 0:
            stat.append(brentq(dz, grid[i], grid[i + 1], xtol=1e-9))
    print('  stationary angles along the family:', [round(s, 5) for s in stat])
    for s in stat:
        report(f'rhombohedral alpha={s:.4f}', rhombo(s), out)

    print('\n== tetragonal family (one edge different)')
    xs = np.arange(-0.9, 0.91, 0.1)
    for x in xs:
        print(f'  ln(L3/L1)={x:5.2f}  Zeff={zeff(tetra(x)):10.3f}')

    def dzt(x, h=1e-4):
        return (zeff(tetra(x + h)) - zeff(tetra(x - h))) / (2 * h)

    gridt = np.arange(-1.2, 1.2001, 0.05)
    dt = np.array([dzt(x) for x in gridt])
    statt = [brentq(dzt, gridt[i], gridt[i + 1], xtol=1e-10) for i in range(len(gridt) - 1) if dt[i] * dt[i + 1] < 0]
    print('  stationary points along the family:', [round(s, 6) for s in statt])
    for s in statt:
        report(f'tetragonal x={s:.5f}', tetra(s), out)

    print('\n== free search for stationary points (Newton on the gradient from random starts)')
    rng = np.random.default_rng(20261201)
    found = []
    for trial in range(60):
        b0 = rng.normal(scale=0.35, size=5)
        G0 = G_of(b0, np.eye(3))
        ok = False
        for it in range(40):
            z, g, H = grad_hess(G0, h=3e-3)
            if np.linalg.norm(g) < 1e-7 * abs(z):
                ok = True
                break
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            nrm = np.linalg.norm(step)
            if nrm > 0.25:
                step *= 0.25 / nrm
            G0 = G_of(step, np.real(sqrtm(G0)))
            ev = np.linalg.eigvalsh(G0)
            if ev.min() < 0.12 or ev.max() > 8:
                break
        if ok:
            z, g, H = grad_hess(G0)
            kap = np.sort(3 * np.linalg.eigvalsh(H) / z)
            key = (round(z, 2),) + tuple(np.round(kap, 2))
            if key not in [f[0] for f in found]:
                found.append((key, G0))
    for key, G0 in found:
        report('free search', G0, out)

    with open('landscape_explore.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    sys.exit(main())
