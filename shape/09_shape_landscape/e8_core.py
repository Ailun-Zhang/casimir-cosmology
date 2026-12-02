# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/e8_core.py (copied 2026-12-01 for package version 1.3.0)
"""E8 core: twisted Epstein sums Z_2(G, theta) on the three-torus with ANALYTIC shape derivatives.

Independent of explore_landscape.py / C57 (which use a fixed Ewald split lam = 1 and finite-difference Hessians):
here the Ewald split parameter lam is free (lam-independence is a check), the lattice cutoff is chosen adaptively
from the eigenvalues of G, and the gradient and Hessian along the five shape directions are exact derivatives of
the Ewald terms (no finite differences).

    Z_2(G,theta) = sum'_n cos(2 pi theta.n) (n^T G n)^-2
                 = sum'_n c_n F(Q_n) + pi^2 D^-1/2 [ sum_{m: P_m>0} H(P_m) + 2 lam^1/2 [theta in Z^3] ] - pi^2 lam^2 / 2
    F(Q) = (1 + a Q) e^{-a Q} / Q^2,  a = pi lam
    H(P) = 2 lam^1/2 e^{-u/lam} - 2 sqrt(pi) u^1/2 erfc(sqrt(u/lam)),  u = pi P,  P_m = (m-theta)^T G^-1 (m-theta).
Shape coordinates at G0 = S^2: G(beta) = S exp(2 sum_A beta_A X_A) S, so with v = S n, w = S^-1 k:
    dQ_A = 2 v.X_A v,  d2Q_AB = 2 v.{X_A,X_B} v;   dP_A = -2 w.X_A w,  d2P_AB = 2 w.{X_A,X_B} w.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools
import numpy as np
from scipy.special import erfc

PI = np.pi
Z2_CUBE = 16.5323159598          # periodic cube value quoted in the brief (checked in t1)
NB, NF = 15.0, 45.0              # SM bosons (12 vectors + 4 real Higgs x 1/2 + graviton), Weyl fermions
TH_A = np.array([0.5, 0.5, 0.5])
TH_0 = np.zeros(3)
EXPCUT = 40.0                    # keep terms with exponent pi*lam*Q (or pi*P/lam) below this (e^-40 ~ 4e-18)


def basis5():
    s2, s6 = np.sqrt(2.0), np.sqrt(6.0)
    X = [np.diag([1.0, -1.0, 0.0]) / s2, np.diag([1.0, 1.0, -2.0]) / s6]
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        M = np.zeros((3, 3)); M[i, j] = M[j, i] = 1 / s2; X.append(M)
    return X


XS = basis5()
XS_arr = np.array(XS)
ANTI = np.array([[XS[a] @ XS[b] + XS[b] @ XS[a] for b in range(5)] for a in range(5)])   # {X_A, X_B}

_grid_cache = {}


def int_grid(R):
    if R not in _grid_cache:
        r = np.arange(-R, R + 1)
        _grid_cache[R] = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T.astype(float)
    return _grid_cache[R]


def sym_fun(A, f):
    w, V = np.linalg.eigh(A)
    M = (V * f(w)) @ V.T
    return 0.5 * (M + M.T)


def G_of(beta, G0=None):
    M = np.tensordot(np.asarray(beta, float), XS_arr, axes=1)
    E = sym_fun(M, lambda x: np.exp(2 * x))
    if G0 is None:
        return E
    S = sym_fun(G0, np.sqrt)
    out = S @ E @ S
    return 0.5 * (out + out.T)


def F_derivs(Q, a):
    E = np.exp(-a * Q)
    iq = 1.0 / Q
    F = (iq ** 2 + a * iq) * E
    F1 = E * (-2 * iq ** 3 - 2 * a * iq ** 2 - a * a * iq)
    F2 = E * (6 * iq ** 4 + 6 * a * iq ** 3 + 3 * a * a * iq ** 2 + a ** 3 * iq)
    return F, F1, F2


def H_derivs(P, lam):
    """H(P) and its first two P-derivatives."""
    u = PI * P
    su = np.sqrt(u)
    ef = erfc(np.sqrt(u / lam))
    ex = np.exp(-u / lam)
    H = 2 * np.sqrt(lam) * ex - 2 * np.sqrt(PI) * su * ef
    Hu = -np.sqrt(PI) * ef / su
    Huu = 0.5 * np.sqrt(PI) * ef / (u * su) + ex / (u * np.sqrt(lam))
    return H, PI * Hu, PI * PI * Huu


class Ewald:
    def __init__(self, lam=1.0, expcut=EXPCUT, extra=0):
        self.lam, self.expcut, self.extra = float(lam), float(expcut), int(extra)

    def _points(self, G):
        lam = self.lam
        eg = np.linalg.eigvalsh(G)
        Qcut = self.expcut / (PI * lam)
        Pcut = self.expcut * lam / PI
        Rd = int(np.ceil(np.sqrt(Qcut / eg[0]))) + self.extra
        Rr = int(np.ceil(np.sqrt(Pcut * eg[-1]))) + 1 + self.extra     # eigvals of G^-1 = 1/eg
        return Qcut, Pcut, Rd, Rr

    def z2(self, G, thetas, derivs=0):
        """Z_2(G, theta) for an array of twists thetas (k,3). derivs=0: values; 2: also grad (k,5), hess (k,5,5)
        along the shape directions at G."""
        thetas = np.atleast_2d(np.asarray(thetas, float))
        lam, a = self.lam, PI * self.lam
        G = 0.5 * (G + G.T)
        Gi = np.linalg.inv(G)
        D = np.linalg.det(G)
        Qcut, Pcut, Rd, Rr = self._points(G)
        # direct part
        n = int_grid(Rd)
        Q = np.einsum('ni,ij,nj->n', n, G, n)
        keep = (Q > 0) & (Q < Qcut)
        n, Q = n[keep], Q[keep]
        C = np.cos(2 * PI * n @ thetas.T)                 # (N, k)
        F, F1, F2 = F_derivs(Q, a)
        val = F @ C
        if derivs:
            S = sym_fun(G, np.sqrt)
            Si = sym_fun(G, lambda x: 1 / np.sqrt(x))
            v = n @ S
            dQ = 2 * np.einsum('ni,aij,nj->na', v, XS_arr, v)
            d2Q = 2 * np.einsum('ni,abij,nj->nab', v, ANTI, v)
            grad = np.einsum('n,na,nk->ka', F1, dQ, C)
            hess = (np.einsum('n,na,nb,nk->kab', F2, dQ, dQ, C) + np.einsum('n,nab,nk->kab', F1, d2Q, C))
        # reciprocal part, per twist
        m = int_grid(Rr)
        pref = PI ** 2 / np.sqrt(D)
        for j, th in enumerate(thetas):
            thr = th - np.round(th)
            k = m - thr
            P = np.einsum('ni,ij,nj->n', k, Gi, k)
            sel = (P > 1e-13) & (P < Pcut)
            kk, P = k[sel], P[sel]
            H, H1, H2 = H_derivs(P, lam)
            periodic = 2 * np.sqrt(lam) if np.all(np.abs(thr) < 1e-13) else 0.0
            val[j] += pref * (H.sum() + periodic)
            if derivs:
                w = kk @ Si
                dP = -2 * np.einsum('ni,aij,nj->na', w, XS_arr, w)
                d2P = 2 * np.einsum('ni,abij,nj->nab', w, ANTI, w)
                grad[j] += pref * (H1 @ dP)
                hess[j] += pref * (np.einsum('n,na,nb->ab', H2, dP, dP) + np.einsum('n,nab->ab', H1, d2P))
        val -= PI ** 2 * lam ** 2 / 2
        if derivs:
            return val, grad, hess
        return val

    def zeff(self, G, theta=TH_A, nb=NB, nf=NF, derivs=0):
        th = np.array([TH_0, theta])
        w = np.array([nb, -nf])
        if derivs:
            v, g, h = self.z2(G, th, derivs=2)
            return w @ v, np.tensordot(w, g, 1), np.tensordot(w, h, 1)
        return float(w @ self.z2(G, th))


def kappa_spectrum(Z, H):
    lam, vec = np.linalg.eigh(0.5 * (H + H.T))
    return 3 * lam / Z, lam, vec


# ------------------------------------------------------------------ lattices and quantum-shape formulas
def unimod(G):
    G = 0.5 * (G + G.T)
    return G / np.linalg.det(G) ** (1 / 3)


def gram_from_basis(B):
    """B: columns = basis vectors."""
    return unimod(B.T @ B)


def rhombo(alpha_deg):
    c = np.cos(np.radians(alpha_deg))
    G = np.full((3, 3), c); np.fill_diagonal(G, 1.0)
    return unimod(G)


BCC_B = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float).T / 2   # columns: primitive vectors, conventional a = 1
FCC_B = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float).T / 2


def gain(kappa):
    d = 4 * kappa - 1
    if d > 0:
        return float(np.sqrt(2) * np.cosh(PI / 4 * np.sqrt(d)))
    return float(np.sqrt(2) * np.cos(PI / 4 * np.sqrt(-d)))


def T12(kappa):
    import mpmath as mp
    mu = mp.sqrt(mp.mpf(4 * kappa - 1)) / 4 if 4 * kappa - 1 >= 0 else 1j * mp.sqrt(mp.mpf(1 - 4 * kappa)) / 4
    g = mp.gamma(mp.mpf(5) / 4 + 1j * mu)
    return float(mp.gamma(mp.mpf(7) / 4) * mp.gamma(mp.mpf(3) / 4) / abs(g) ** 2)


# ------------------------------------------------------------------ lattice symmetry (automorphisms preserving the twist)
def automorphisms(G, theta=TH_A, tol=1e-7, R=3):
    """Integer matrices M (det +-1) with M^T G M = G and theta.(M n) = theta.n mod 1 for all n (M^T theta = theta mod 1).
    Candidates: columns are lattice vectors with the same norm as the basis vectors. Assumes G reasonably reduced."""
    pts = int_grid(R)
    q = np.einsum('ni,ij,nj->n', pts, G, pts)
    cols = []
    for i in range(3):
        cols.append(pts[np.abs(q - G[i, i]) < tol * max(1.0, G[i, i])])
    out_all, out_tw = [], []
    for c0 in cols[0]:
        for c1 in cols[1]:
            if abs(c0 @ G @ c1 - G[0, 1]) > tol:
                continue
            for c2 in cols[2]:
                if abs(c0 @ G @ c2 - G[0, 2]) > tol or abs(c1 @ G @ c2 - G[1, 2]) > tol:
                    continue
                M = np.array([c0, c1, c2]).T
                if abs(abs(np.linalg.det(M)) - 1) > 1e-9:
                    continue
                out_all.append(M)
                d = M.T @ theta - theta
                if np.all(np.abs(d - np.round(d)) < 1e-9):
                    out_tw.append(M)
    return out_all, out_tw


def lll_reduce(G, theta=TH_A):
    """Lagrange/LLL-type greedy reduction of the Gram matrix; returns (G', theta', U) with G' = U^T G U and
    theta' = U^T theta mod 1, i.e. the same (lattice, twist) in a reduced basis."""
    U = np.eye(3)
    Gc = G.copy()
    for _ in range(200):
        changed = False
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                r = np.round(Gc[i, j] / Gc[j, j])
                if r != 0:
                    E = np.eye(3); E[j, i] = -r
                    U = U @ E; Gc = E.T @ Gc @ E; changed = True
        order = np.argsort(np.diag(Gc))
        if np.any(order != np.arange(3)):
            Pm = np.eye(3)[:, order]
            U = U @ Pm; Gc = Pm.T @ Gc @ Pm; changed = True
        if not changed:
            break
    th = np.mod(U.T @ theta, 1.0)
    return Gc, th, U
