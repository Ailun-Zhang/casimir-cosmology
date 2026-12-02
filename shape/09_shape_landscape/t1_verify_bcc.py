# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t1_verify_bcc.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8 task 1: verify the BCC stationary point of Z_eff = 15 Z_2(G,0) - 45 Z_2(G,(1/2,1/2,1/2)) (and the cube).

Method A: e8_core (numpy Ewald, free split lam, analytic gradient/Hessian), lam in {0.6, 1, 1.7}, cutoff exponent 40 / 55.
Method B: own mpmath Ewald (dps 30) at lam = 0.45 and 2.2 (value only), gradient and Hessian by 4th-order central
          differences along the shape geodesics at two steps (Richardson-type comparison).
Method C: brute-force direct summation sum' w_n Q_n^-2 over the ellipsoid Q < R^2 plus the mean-weight tail
          15 * 4 pi / R (weights w = 15 - 45 (-1)^(n1+n2+n3)), for R = 40 ... 120.
Symmetry: automorphism group of (lattice, twist); dimension of its invariant subspace in the 5-dim shape space;
          identification of the E doublet / T2 triplet with deformations of the conventional cubic cell.
Run: python -I t1_verify_bcc.py   (single process, ~3 min)
"""
import json
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import (Ewald, XS, TH_A, TH_0, Z2_CUBE, gram_from_basis, BCC_B, kappa_spectrum, automorphisms,
                     sym_fun)

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wdir('v13/E8_shape_landscape')
OUT.mkdir(parents=True, exist_ok=True)
mp.mp.dps = 30


# ---------------------------------------------------------------- method B: mpmath Ewald
def mp_gamma_m12(x):
    return 2 * (mp.exp(-x) / mp.sqrt(x) - mp.sqrt(mp.pi) * mp.erfc(mp.sqrt(x)))


def mp_Z2(G, theta, lam):
    """G: mp.matrix 3x3; theta: tuple of mpf. Ewald split at lam (general)."""
    lam = mp.mpf(lam)
    Gi = mp.inverse(G)
    D = mp.det(G)
    ev = sorted(mp.eigsy(G)[0])
    Qcut = mp.mpf(70) / (mp.pi * lam)
    Pcut = mp.mpf(70) * lam / mp.pi
    Rd = int(mp.ceil(mp.sqrt(Qcut / ev[0])))
    Rr = int(mp.ceil(mp.sqrt(Pcut * ev[-1]))) + 1
    tot = mp.mpf(0)
    for n1 in range(-Rd, Rd + 1):
        for n2 in range(-Rd, Rd + 1):
            for n3 in range(-Rd, Rd + 1):
                if n1 == n2 == n3 == 0:
                    continue
                n = (n1, n2, n3)
                Q = sum(G[i, j] * n[i] * n[j] for i in range(3) for j in range(3))
                if Q > Qcut:
                    continue
                c = mp.cos(2 * mp.pi * sum(theta[i] * n[i] for i in range(3)))
                tot += c * (mp.pi * Q) ** -2 * (1 + mp.pi * lam * Q) * mp.exp(-mp.pi * lam * Q)
    rec = mp.mpf(0)
    integral = all(abs(t - mp.nint(t)) < mp.mpf(10) ** -20 for t in theta)
    thr = [t - mp.nint(t) for t in theta]
    for m1 in range(-Rr, Rr + 1):
        for m2 in range(-Rr, Rr + 1):
            for m3 in range(-Rr, Rr + 1):
                k = (m1 - thr[0], m2 - thr[1], m3 - thr[2])
                P = sum(Gi[i, j] * k[i] * k[j] for i in range(3) for j in range(3))
                if P < mp.mpf(10) ** -25 or P > Pcut:
                    continue
                rec += mp.sqrt(mp.pi * P) * mp_gamma_m12(mp.pi * P / lam)
    if integral:
        rec += 2 * mp.sqrt(lam)
    return mp.pi ** 2 * (tot + rec / mp.sqrt(D) - lam ** 2 / 2)


def mp_zeff(G, lam):
    h = mp.mpf(1) / 2
    return 15 * mp_Z2(G, (0, 0, 0), lam) - 45 * mp_Z2(G, (h, h, h), lam)


def mp_sym(A, f):
    E, Q = mp.eigsy(A)
    Dm = mp.zeros(3, 3)
    for i in range(3):
        Dm[i, i] = f(E[i])
    M = Q * Dm * Q.T
    return (M + M.T) / 2


def mp_hessian(G0np, lam, h):
    G0 = mp.matrix(G0np.tolist())
    S = mp_sym(G0, mp.sqrt)
    Xm = [mp.matrix(X.tolist()) for X in XS]

    def f(beta):
        M = mp.zeros(3, 3)
        for b, X in zip(beta, Xm):
            M += b * X
        G = S * mp_sym(M, lambda x: mp.exp(2 * x)) * S
        return mp_zeff((G + G.T) / 2, lam)

    h = mp.mpf(h)
    f0 = f([0] * 5)
    I = [[mp.mpf(1) if i == j else mp.mpf(0) for i in range(5)] for j in range(5)]
    g = [mp.mpf(0)] * 5
    H = mp.zeros(5, 5)
    cache = {}

    def fv(c):
        key = tuple(c)
        if key not in cache:
            cache[key] = f([c[i] * h for i in range(5)])
        return cache[key]

    for a in range(5):
        e = [0] * 5
        def pt(s):
            c = [0] * 5; c[a] = s; return c
        fp, fm, fpp, fmm = fv(pt(1)), fv(pt(-1)), fv(pt(2)), fv(pt(-2))
        g[a] = (8 * (fp - fm) - (fpp - fmm)) / (12 * h)
        H[a, a] = (-fpp + 16 * fp - 30 * f0 + 16 * fm - fmm) / (12 * h * h)
    for a in range(5):
        for b in range(a + 1, 5):
            def pt2(s, t):
                c = [0] * 5; c[a] = s; c[b] = t; return c
            # 4th-order mixed derivative
            v1 = fv(pt2(1, 1)) - fv(pt2(1, -1)) - fv(pt2(-1, 1)) + fv(pt2(-1, -1))
            v2 = fv(pt2(2, 2)) - fv(pt2(2, -2)) - fv(pt2(-2, 2)) + fv(pt2(-2, -2))
            H[a, b] = H[b, a] = (16 * v1 - v2) / (48 * h * h)
    return f0, g, H


# ---------------------------------------------------------------- method C: direct summation
def direct_zeff(G, R, chunk=40):
    ev = np.linalg.eigvalsh(G)
    B = int(np.ceil(R / np.sqrt(ev[0]))) + 1
    r = np.arange(-B, B + 1, dtype=float)
    tot = 0.0
    n2, n3 = np.meshgrid(r, r, indexing='ij')
    n2, n3 = n2.ravel(), n3.ravel()
    for n1 in r:
        Q = (G[0, 0] * n1 * n1 + G[1, 1] * n2 * n2 + G[2, 2] * n3 * n3
             + 2 * (G[0, 1] * n1 * n2 + G[0, 2] * n1 * n3 + G[1, 2] * n2 * n3))
        par = (n1 + n2 + n3) % 2
        w = np.where(par == 0, 15.0 - 45.0, 15.0 + 45.0)
        sel = (Q > 0) & (Q < R * R)
        tot += np.sum(w[sel] / Q[sel] ** 2)
    return tot + 15.0 * 4 * np.pi / R     # det G = 1


# ---------------------------------------------------------------- symmetry
def shape_rep(G0, M):
    """5x5 matrix of the automorphism M acting on the shape tangent space at G0 (orthonormal X basis)."""
    S = sym_fun(G0, np.sqrt)
    Si = np.linalg.inv(S)
    O = S @ M @ Si            # orthogonal since M^T G0 M = G0
    return np.array([[np.trace(XS[a] @ O.T @ XS[b] @ O) for b in range(5)] for a in range(5)])


def conventional_modes(G0, B):
    """Shape vectors (in X basis at G0) of the conventional-cell deformations h -> exp(2 t Y), Y in the
    orthonormal trace-free basis of the conventional (Cartesian) frame. Returns 5x5 (rows = Y_1..Y_5)."""
    c = 1 / np.linalg.det(B.T @ B) ** (1 / 3)
    S = sym_fun(G0, np.sqrt)
    Si = np.linalg.inv(S)
    rows = []
    for Y in XS:
        Xp = c * Si @ B.T @ Y @ B @ Si
        rows.append([np.trace(Xa @ Xp) for Xa in XS])
    return np.array(rows)


def main():
    t0 = time.time()
    res = {}
    shapes = {'cube': np.eye(3), 'BCC': gram_from_basis(BCC_B)}
    for name, G in shapes.items():
        r = {'G': G.tolist()}
        A = []
        for lam in (0.6, 1.0, 1.7):
            for cut in (40.0, 55.0):
                e = Ewald(lam, expcut=cut)
                z, g, H = e.zeff(G, derivs=2)
                k, l, v = kappa_spectrum(z, H)
                A.append(dict(lam=lam, expcut=cut, Zeff=z, grad_max=float(np.abs(g).max()), kappa=k.tolist(),
                              hess_eigs=l.tolist(), trace_over_8Z3=float(np.trace(H) / (8 * z / 3))))
        Zs = np.array([a['Zeff'] for a in A]); Ks = np.array([a['kappa'] for a in A])
        r['methodA'] = A
        r['Zeff'] = float(np.median(Zs)); r['N_C'] = r['Zeff'] / Z2_CUBE
        r['Zeff_spread_A'] = float(Zs.max() - Zs.min()); r['kappa'] = np.median(Ks, 0).tolist()
        r['kappa_spread_A'] = float((Ks.max(0) - Ks.min(0)).max())
        # method B
        B = {}
        for lam in (0.45, 2.2):
            B[f'Zeff_lam{lam}'] = float(mp_zeff(mp.matrix(G.tolist()), lam))
        hs = {}
        for h in (2e-3, 1e-3):
            f0, g, H = mp_hessian(G, 2.2, h)
            Hn = np.array(H.tolist(), dtype=float)
            kk = 3 * np.linalg.eigvalsh(Hn) / float(f0)
            hs[str(h)] = dict(grad_max=float(max(abs(x) for x in g)), kappa=kk.tolist(),
                              trace_over_8Z3=float(np.trace(Hn) / (8 * float(f0) / 3)))
        B['fd_hessian_lam2.2'] = hs
        r['methodB_mpmath'] = B
        # method C
        C = {}
        for Rc in (40, 60, 80, 100, 120):
            C[str(Rc)] = direct_zeff(G, Rc)
        r['methodC_direct_sum_plus_tail'] = C
        # symmetry
        allM, twM = automorphisms(G)
        reps = [shape_rep(G, M) for M in twM]
        P = np.mean(reps, axis=0)
        z, g, H = Ewald(1.0).zeff(G, derivs=2)
        comm = max(np.abs(Rm @ H - H @ Rm).max() for Rm in reps)
        r['symmetry'] = dict(n_lattice_automorphisms=len(allM), n_twist_preserving=len(twM),
                             dim_invariant_subspace=float(np.trace(P)), max_commutator_with_Hessian=float(comm))
        print(name, 'automorphisms', len(allM), 'twist-preserving', len(twM), 'dim inv', np.trace(P), 'comm', comm,
              flush=True)
        if name == 'BCC':
            Cm = conventional_modes(G, BCC_B)            # rows: conventional X_1..X_5 as shape vectors
            k, l, v = kappa_spectrum(z, H)
            # projector onto eigenspaces
            doub = v[:, np.argsort(k)[:2]]; trip = v[:, np.argsort(k)[2:]]
            Pd = doub @ doub.T; Pt = trip @ trip.T
            proj = [dict(conv_mode=i + 1, kind='diag (aspect of conventional cell)' if i < 2 else 'off-diag (shear)',
                         norm=float(np.linalg.norm(Cm[i])), in_doublet=float(Cm[i] @ Pd @ Cm[i]),
                         in_triplet=float(Cm[i] @ Pt @ Cm[i])) for i in range(5)]
            r['mode_identification'] = proj
            for p in proj:
                print(p)
            # rhombohedral (trigonal) direction: alpha derivative of the primitive angle is a T2 combination
        res[name] = r
        print(name, 'Zeff', r['Zeff'], 'N_C', r['N_C'], 'kappa', np.round(r['kappa'], 7), 'B', B, 'C', C,
              f'{time.time() - t0:.0f}s', flush=True)
    res['Z2_cube_periodic_check'] = float(Ewald(1.0).z2(np.eye(3), [TH_0])[0])
    (OUT / 't1_verify_bcc.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
