# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/e9lib.py (copied 2026-12-01 for package version 1.3.0)
"""E9 common library (independent of the production shapelib).

Casimir image sum of free massless fields on a flat three-torus with metric h_ij (coordinates of unit period):

    F(h) = sum_f w_f sum'_n cos(2 pi theta_f.n) (n^T h n)^-2 ,      rho_C = -F(h)/pi^2  (hbar = c = 1)

evaluated with an Ewald split at t = lam (free parameter, result independent of it), for arbitrary positive h
(no unimodularity assumed), with the analytic gradient dF/dh_ij.

    F_f = pi^2 { lam^2 sum'_n c_n f(x_n) + lam^(1/2) D^(-1/2) [ sum_{k != 0} j(y_k) + 2 [theta in Z^3] ] - lam^2/2 },
    x_n = pi lam n^T h n,  y_k = (pi/lam) k^T h^-1 k,  k = m - theta,  D = det h,
    f(x) = (1+x) e^-x / x^2,   j(y) = 2 e^-y - 2 sqrt(pi y) erfc(sqrt y).

Dynamics (Bianchi I on T^3, semiclassical Einstein gravity, constant potential V = 3 M^2 h^2), in units
h = 1 (time), L_b = 1 (edge of the cubic turning point *with* the zero-mode fraction f0), M = 1 absorbed:

    rho_C/M^2  = -3 F(h)/N,   N = (1 - f0) Z0,  Z0 = F(identity) = 421.827...
    rho_zm/M^2 = +3 f0 Z0 D^(-2/3)/N                      (shape-independent zero-mode energy Q/L, radiation-like)
    p^i_j/M^2  = (3F/N) delta + (6/N) (F_h h)^i_j + (f0 Z0 D^(-2/3)/N) delta
    K^i_j = (1/2) h^ik hdot_kj :  Kdot + (tr K) K = 3 delta + p/M^2 ,   (tr K)^2 - tr K^2 = 2 (3 + rho/M^2).

Diagonal sector: a_i = exp(x_i), H_i = xdot_i:  Hdot_i = -(sum H) H_i + 3 + p_i/M^2,
    p_i/M^2 = 3F/N + (3/N) dF/dln a_i + f0 Z0 D^(-2/3)/N.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import erfc
from scipy.integrate import solve_ivp

PI = np.pi
SQPI = np.sqrt(np.pi)
CATALAN = 0.915965594177219015
CUT = 34.0



class TooBig(RuntimeError):
    pass


TH0 = (0.0, 0.0, 0.0)
THAAA = (0.5, 0.5, 0.5)
CONTENT_SM = ((15.0, TH0), (-45.0, THAAA))      # 12 gauge + Higgs doublet (4 x 1/2) + static graviton; 45 Weyl


def fdir(x):
    ex = np.exp(-x)
    return ex * (1 + x) / x ** 2, -ex * (1 / x + 2 / x ** 2 + 2 / x ** 3)


def jrec(y):
    sy = np.sqrt(y)
    er = erfc(sy)
    return 2 * np.exp(-y) - 2 * SQPI * sy * er, -SQPI / sy * er


# ----------------------------------------------------------------------------------------------------------------
# general (non-diagonal) Ewald sum
# ----------------------------------------------------------------------------------------------------------------
class Cas:
    def __init__(self, content=CONTENT_SM, cut=CUT):
        self.content = [(float(w), np.asarray(th, float)) for w, th in content]
        self.cut = float(cut)
        self._box = {}
        self._lam = None
        self._lam_key = None
        self.calls = 0
        self.max_box = 3e4

    _tag = None

    def _dbox(self, rd):
        key = ("d", rd, self._tag)
        b = self._box.get(key)
        if b is None:
            grids = [np.arange(-r, r + 1, dtype=float) for r in rd]
            nn = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
            nn = nn[np.any(nn != 0, axis=1)]
            W = np.zeros(len(nn))
            for w, th in self.content:
                W += w * np.cos(2 * PI * (nn @ th))
            if len(self._box) > 200:
                self._box.clear()
            b = (nn, W)
            self._box[key] = b
        return b

    def _rbox(self, rq, th):
        key = ("r", rq, tuple(th))
        b = self._box.get(key)
        if b is None:
            axes = []
            for r, t in zip(rq, th):
                k = np.arange(int(np.ceil(t - r)), int(np.floor(t + r)) + 1, dtype=float)
                axes.append(k - t)
            vv = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            vv = vv[np.any(np.abs(vv) > 1e-9, axis=1)]
            b = vv
            self._box[key] = b
        return b

    def choose_lam(self, h, hi):
        """lam minimising the estimated number of lattice points (re-used while the shape changes little)."""
        key = np.round(2.0 * np.log(np.concatenate((np.diag(h), np.diag(hi)))))
        if self._lam is not None and np.array_equal(key, self._lam_key):
            return self._lam
        dh, dhi = np.sqrt(np.diag(h)), np.sqrt(np.diag(hi))
        D3 = np.linalg.det(h) ** (-1.0 / 3.0)
        best = None
        for lam in D3 * np.exp(np.linspace(-9, 9, 73)):
            Rd = np.sqrt(self.cut / (PI * lam))
            Rr = np.sqrt(self.cut * lam / PI)
            nd = np.prod(2 * np.floor(Rd * dhi) + 1)
            nr = np.prod(2 * np.floor(Rr * dh + 0.5) + 2)
            tot = nd + 1.5 * nr
            if best is None or tot < best[0]:
                best = (tot, lam)
        if best[0] > self.max_box:
            raise TooBig("Ewald box of %.1e points" % best[0])
        self._lam, self._lam_key = best[1], key
        return self._lam

    _CAND = None

    @staticmethod
    def reduce_basis(h, itmax=30):
        """Greedy reduction of the lattice basis (successive shortest vectors among n in {-1,0,1}^3 that complete a
        unimodular basis, iterated): returns integer M (|det| = 1) with h' = M^T h M."""
        if Cas._CAND is None:
            ax = np.array([-1.0, 0.0, 1.0])
            c = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
            Cas._CAND = c[np.any(c != 0, axis=1)]
        C = Cas._CAND
        M = np.eye(3)
        hr = h.copy()
        for _ in range(itmax):
            q = np.einsum("ni,ij,nj->n", C, hr, C)
            order = np.argsort(q, kind="stable")
            v1 = C[order[0]]
            v2 = None
            for k in order[1:]:
                if np.linalg.norm(np.cross(v1, C[k])) > 0.5:
                    # primitive pair: gcd of the 2x2 minors must be 1
                    cr = np.abs(np.cross(v1, C[k]))
                    g = np.gcd.reduce(cr.astype(int))
                    if g == 1:
                        v2 = C[k]
                        break
            v3 = None
            for k in order[1:]:
                if abs(abs(np.linalg.det(np.array([v1, v2, C[k]]))) - 1.0) < 1e-9:
                    v3 = C[k]
                    break
            T = np.array([v1, v2, v3]).T
            if np.array_equal(np.abs(T), np.eye(3)) or (np.sort(np.diag(T.T @ hr @ T)) >= np.sort(np.diag(hr)) - 1e-12).all():
                break
            M = M @ T
            hr = M.T @ h @ M
        return M, hr

    def __call__(self, h, lam=None, grad=True):
        """F(h), dF/dh. The sum is evaluated in a reduced lattice basis n = M n' (twists theta' = M^T theta), which
        keeps the Ewald boxes small for sheared or nearly degenerate lattices; dF/dh = M dF'/dh' M^T."""
        h = np.asarray(h, float)
        M, hr = self.reduce_basis(h)
        if np.array_equal(M, np.eye(3)):
            return self._eval(h, lam, grad)
        saved = self.content
        self.content = [(w, (M.T @ th) % 1.0) for w, th in saved]
        self._tag = tuple(M.astype(int).ravel())
        try:
            F, dF = self._eval(hr, lam, grad)
        finally:
            self.content = saved
            self._tag = None
        return F, M @ dF @ M.T

    def _eval(self, h, lam=None, grad=True):
        """F(h) and dF/dh_ij (symmetric matrix; off-diagonal entries are d/dh_ij with h_ij = h_ji varied together / 2)."""
        self.calls += 1
        h = np.asarray(h, float)
        hi = np.linalg.inv(h)
        D = np.linalg.det(h)
        if not (D > 0):
            raise FloatingPointError("det h <= 0")
        if lam is None:
            lam = self.choose_lam(h, hi)
        Rd = np.sqrt(self.cut / (PI * lam))
        Rr = np.sqrt(self.cut * lam / PI)
        rd = tuple(int(v) for v in np.floor(Rd * np.sqrt(np.diag(hi))))
        n, W = self._dbox(rd)
        F = 0.0
        dF = np.zeros((3, 3))
        if len(n):
            x = PI * lam * np.einsum("ni,ij,nj->n", n, h, n)
            m = x < self.cut
            n, W, x = n[m], W[m], x[m]
            f, fp = fdir(x)
            F += lam ** 2 * float(np.sum(W * f))
            if grad:
                dF += PI * lam ** 3 * np.einsum("n,ni,nj->ij", W * fp, n, n)
        pref = np.sqrt(lam / D)
        # merge equal twists
        groups = {}
        for w, th in self.content:
            key = tuple(np.round(th - np.floor(th), 12))
            groups[key] = groups.get(key, 0.0) + w
        for key, w in groups.items():
            th = np.array(key)
            rq = tuple(float(v) for v in Rr * np.sqrt(np.diag(h)))
            k = self._rbox(rq, th)
            sj = 0.0
            if len(k):
                hk = k @ hi
                y = (PI / lam) * np.einsum("ni,ni->n", hk, k)
                m = y < self.cut
                hk, y = hk[m], y[m]
                j, jp = jrec(y)
                sj = float(np.sum(j))
                if grad:
                    dF += w * pref * (-(PI / lam)) * np.einsum("n,ni,nj->ij", jp, hk, hk)
            delta = 2.0 if np.all(np.abs(th) < 1e-12) else 0.0
            F += w * (pref * (sj + delta) - 0.5 * lam ** 2)
            if grad:
                dF += w * (-0.5) * pref * (sj + delta) * hi
        return PI ** 2 * F, PI ** 2 * dF


# ----------------------------------------------------------------------------------------------------------------
# diagonal fast path for the SM AAA content (bosons periodic, fermions antiperiodic on all three cycles)
# ----------------------------------------------------------------------------------------------------------------
class CasDiag:
    """F and dF/dln a_i for h = diag(a_i^2); weights wB (twist 0) and wF (twist (1/2,1/2,1/2); wF < 0 for fermions).
    tw = per-axis antiperiodicity of the fermions (default all three)."""

    R_ROD = 9.0

    def __init__(self, wB=15.0, wF=-45.0, tw=(1, 1, 1), cut=CUT, max_terms=4e5):
        self.wB, self.wF, self.tw, self.cut = float(wB), float(wF), tuple(tw), float(cut)
        self.max_terms = max_terms
        self.calls = 0

    def lam_opt(self, a):
        a = np.asarray(a, float)
        D3 = np.prod(a) ** (-2.0 / 3.0)
        best = None
        for lam in D3 * np.exp(np.linspace(-18, 18, 145)):
            Rd = np.sqrt(self.cut / (PI * lam))
            Rr = np.sqrt(self.cut * lam / PI)
            nd = np.prod(np.floor(Rd / a) + 1)
            nr = np.prod(np.floor(Rr * a) + 1) + np.prod(np.floor(Rr * a + 0.5) + 1)
            tot = nd + 1.5 * nr
            if best is None or tot < best[0]:
                best = (tot, lam)
        if best[0] > self.max_terms:
            raise TooBig("Ewald box of %.1e points" % best[0])
        return best[1]

    # ---- rod limit: one edge much longer than the other two (index il), exponentially accurate for ratio > R_ROD
    def rod(self, a, il):
        """F = F_2D(b1, b2) + wB pi^3/(3 b1 b2 A^2): the n_l = 0 images give the R x T^2 sum (2D Ewald, s = 2); the
        n_l != 0 images, Poisson-resummed over the short lattice, leave only the k = 0 term of the periodic bosons,
        up to exp(-2 pi k_min A/b) (k_min = 1/sqrt2 for the AA fermions, 1 for the bosons)."""
        from scipy.special import expn
        ish = [i for i in range(3) if i != il]
        b = np.array([a[ish[0]], a[ish[1]]])
        tw2 = (self.tw[ish[0]], self.tw[ish[1]])
        if not any(tw2):
            raise NotImplementedError("rod limit with periodic fermions on both short cycles")
        b2 = b * b
        D = float(np.prod(b2))
        lam = 1.0 / np.sqrt(D)
        Rd = np.sqrt(self.cut / (PI * lam))
        Rr = np.sqrt(self.cut * lam / PI)
        ax = [np.arange(0, int(np.floor(Rd / b[i])) + 1, dtype=float) for i in range(2)]
        mult = [np.where(v == 0, 1.0, 2.0) for v in ax]
        sgn = [np.where((v % 2) == 1, -1.0, 1.0) if tw2[i] else np.ones_like(v) for i, v in enumerate(ax)]
        q = [b2[i] * ax[i] ** 2 for i in range(2)]
        x = PI * lam * (q[0][:, None] + q[1][None, :])
        x[0, 0] = 1.0
        Wt = mult[0][:, None] * mult[1][None, :] * (self.wB + self.wF * sgn[0][:, None] * sgn[1][None, :])
        Wt[0, 0] = 0.0
        Wt = Wt * (x < self.cut)
        f, fp = fdir(x)
        F = lam ** 2 * float(np.sum(Wt * f))
        g = Wt * fp
        dF = np.array([float(np.sum(g * q[0][:, None])), float(np.sum(g * q[1][None, :]))]) * (2 * PI * lam ** 3)
        pref = lam / np.sqrt(D)
        for w, twists in ((self.wB, (0, 0)), (self.wF, tw2)):
            if w == 0.0:
                continue
            kx, mu = [], []
            for i in range(2):
                if twists[i]:
                    v = np.arange(0, int(np.floor(Rr * b[i] + 0.5)) + 1, dtype=float) + 0.5
                    kx.append(v)
                    mu.append(2.0 * np.ones_like(v))
                else:
                    v = np.arange(0, int(np.floor(Rr * b[i])) + 1, dtype=float)
                    kx.append(v)
                    mu.append(np.where(v == 0, 1.0, 2.0))
            r = [kx[i] ** 2 / b2[i] for i in range(2)]
            Y = (PI / lam) * (r[0][:, None] + r[1][None, :])
            Mu = mu[0][:, None] * mu[1][None, :]
            zero = not any(twists)
            if zero:
                Y[0, 0] = 1.0
                Mu[0, 0] = 0.0
            Mu = Mu * (Y < self.cut)
            sj = float(np.sum(Mu * expn(2, Y)))
            delta = 1.0 if zero else 0.0
            F += w * (pref * (sj + delta) - 0.5 * lam ** 2)
            gj = -Mu * expn(1, Y)
            dy = np.array([float(np.sum(gj * r[0][:, None])), float(np.sum(gj * r[1][None, :]))]) * (-2 * PI / lam)
            dF += w * pref * (dy - (sj + delta))
        F *= PI ** 2
        dF *= PI ** 2
        A = a[il]
        corr = self.wB * PI ** 3 / (3.0 * b[0] * b[1] * A * A)
        out = np.zeros(3)
        out[ish[0]] = dF[0] - corr
        out[ish[1]] = dF[1] - corr
        out[il] = -2 * corr
        return F + corr, out

    def __call__(self, a, lam=None):
        self.calls += 1
        a = np.asarray(a, float)
        order = np.argsort(a)
        if a[order[2]] > self.R_ROD * a[order[1]] and all(self.tw):
            return self.rod(a, int(order[2]))
        a2 = a * a
        D = float(np.prod(a2))
        if lam is None:
            lam = self.lam_opt(a)
        Rd = np.sqrt(self.cut / (PI * lam))
        Rr = np.sqrt(self.cut * lam / PI)
        # ---- direct sum over the non-negative octant with multiplicities
        ax = [np.arange(0, int(np.floor(Rd / a[i])) + 1, dtype=float) for i in range(3)]
        mult = [np.where(v == 0, 1.0, 2.0) for v in ax]
        sgn = [np.where((v % 2) == 1, -1.0, 1.0) if self.tw[i] else np.ones_like(v) for i, v in enumerate(ax)]
        q = [a2[i] * ax[i] ** 2 for i in range(3)]
        Q = q[0][:, None, None] + q[1][None, :, None] + q[2][None, None, :]
        Mu = mult[0][:, None, None] * mult[1][None, :, None] * mult[2][None, None, :]
        Sg = sgn[0][:, None, None] * sgn[1][None, :, None] * sgn[2][None, None, :]
        x = PI * lam * Q
        x[0, 0, 0] = 1.0
        Wt = Mu * (self.wB + self.wF * Sg)
        Wt[0, 0, 0] = 0.0
        msk = x < self.cut
        Wt = Wt * msk
        f, fp = fdir(x)
        F = lam ** 2 * float(np.sum(Wt * f))
        g = Wt * fp
        dF = np.array([float(np.sum(g * q[0][:, None, None])), float(np.sum(g * q[1][None, :, None])),
                       float(np.sum(g * q[2][None, None, :]))]) * (2 * PI * lam ** 3)      # dF/dln a_i (direct part)
        pref = np.sqrt(lam / D)
        # ---- reciprocal sums: bosons k integer, fermions k half-integer on twisted axes
        for w, twists in ((self.wB, (0, 0, 0)), (self.wF, self.tw)):
            if w == 0.0:
                continue
            kx = []
            mu = []
            for i in range(3):
                if twists[i]:
                    v = np.arange(0, int(np.floor(Rr * a[i] + 0.5)) + 1, dtype=float) + 0.5
                    kx.append(v)
                    mu.append(2.0 * np.ones_like(v))
                else:
                    v = np.arange(0, int(np.floor(Rr * a[i])) + 1, dtype=float)
                    kx.append(v)
                    mu.append(np.where(v == 0, 1.0, 2.0))
            r = [kx[i] ** 2 / a2[i] for i in range(3)]
            Y = (PI / lam) * (r[0][:, None, None] + r[1][None, :, None] + r[2][None, None, :])
            Mu = mu[0][:, None, None] * mu[1][None, :, None] * mu[2][None, None, :]
            zero = not any(twists)
            if zero:
                Y[0, 0, 0] = 1.0
                Mu[0, 0, 0] = 0.0
            Mu = Mu * (Y < self.cut)
            j, jp = jrec(Y)
            sj = float(np.sum(Mu * j))
            delta = 2.0 if zero else 0.0
            F += w * (pref * (sj + delta) - 0.5 * lam ** 2)
            gj = Mu * jp
            # d y/dln a_i = -2 (pi/lam) k_i^2/a_i^2 ; d pref/dln a_i = -pref
            dy = np.array([float(np.sum(gj * r[0][:, None, None])), float(np.sum(gj * r[1][None, :, None])),
                           float(np.sum(gj * r[2][None, None, :]))]) * (-2 * PI / lam)
            dF += w * pref * (dy - (sj + delta))
        return PI ** 2 * F, PI ** 2 * dF


# ----------------------------------------------------------------------------------------------------------------
# lower-dimensional sums (decompactification limits)
# ----------------------------------------------------------------------------------------------------------------
def Z2_2d(q=1.0, shear=0.0, twist=(0.0, 0.0), cutR=None):
    """2D Epstein sum sum'_{m,n} cos(2 pi theta.n) Q(m,n)^-2 for the unit-area lattice with metric
    g = [[q, s],[s, (1+s^2)/q]] (det 1), by 2D Ewald (s = 2, d = 2)."""
    g = np.array([[q, shear], [shear, (1 + shear ** 2) / q]])
    gi = np.linalg.inv(g)
    th = np.asarray(twist, float)
    R = 9
    ax = np.arange(-R, R + 1, dtype=float)
    nn = np.stack(np.meshgrid(ax, ax, indexing="ij"), -1).reshape(-1, 2)
    n = nn[np.any(nn != 0, axis=1)]
    x = PI * np.einsum("ni,ij,nj->n", n, g, n)
    c = np.cos(2 * PI * (n @ th))
    # pi^-2 Gamma(2) Z = sum' c Gamma(2,x)/x^2 + sum_k Gamma(-1, y) y^{1}... (d/2 - s = -1):  E_2(y) form
    from scipy.special import expn
    S = np.sum(c * (1 + x) * np.exp(-x) / x ** 2)
    k = nn - th
    zero = np.all(np.abs(th) < 1e-12)
    if zero:
        k = k[np.any(nn != 0, axis=1)]
    y = PI * np.einsum("ni,ij,nj->n", k, gi, k)
    # int_1^inf u^{-s+d/2-1} e^{-y u} du = int_1^inf u^{-2} e^{-yu} du = E_2(y)
    S += np.sum(expn(2, y))
    S += -0.5 + (1.0 if zero else 0.0)       # -lam^s/s + delta lam^{s-d/2}/(s-d/2), lam = 1, s = 2, d = 2
    return PI ** 2 * S


def c2_SM(q=1.0, shear=0.0, wB=15.0, wF=45.0, tw=(0.5, 0.5)):
    """rho = -c2/B^4 on R x T^2 (T^2 of area B^2, shape (q, shear)), bosons periodic, Weyl fermions with twist tw."""
    return (wB * Z2_2d(q, shear) - wF * Z2_2d(q, shear, tw)) / PI ** 2


def c1_SM(wB=15.0, wF=45.0, antiperiodic=True):
    """rho = -c1/a^4 on R^2 x S^1."""
    return (PI ** 2 / 45.0) * (wB + (7.0 / 8.0 if antiperiodic else -1.0) * wF)


# ----------------------------------------------------------------------------------------------------------------
# dynamics
# ----------------------------------------------------------------------------------------------------------------
_Z0 = {}


def Z0_SM():
    if "z" not in _Z0:
        _Z0["z"] = CasDiag()(np.ones(3))[0]
    return _Z0["z"]


class DiagModel:
    """Orthorhombic sector. State y = (x1, x2, x3, H1, H2, H3), a_i = exp(x_i) in units of L_b(f0)."""

    def __init__(self, f0=0.0, rtol=1e-9, atol=1e-11, cas=None):
        self.f0 = float(f0)
        self.cas = cas if cas is not None else CasDiag()
        self.Z0 = Z0_SM()
        self.N = (1 - self.f0) * self.Z0
        self.rtol, self.atol = rtol, atol
        self._lam = None
        self._lam_x = None

    def FdF(self, a):
        x = np.log(a)
        srt = np.sort(a)
        if srt[2] > self.cas.R_ROD * srt[1]:
            return self.cas(a)
        if self._lam is None or np.max(np.abs(x - self._lam_x)) > 0.25:
            self._lam = self.cas.lam_opt(a)
            self._lam_x = x.copy()
        return self.cas(a, self._lam)

    def stress(self, a):
        """rho/M^2 (Casimir + zero modes) and p_i/M^2."""
        F, dF = self.FdF(a)
        zm = self.f0 * self.Z0 * np.prod(a) ** (-4.0 / 3.0) / self.N
        rho = -3 * F / self.N + 3 * zm
        p = 3 * F / self.N + 3 * dF / self.N + zm
        return rho, p

    def rhs(self, t, y):
        a = np.exp(y[:3])
        H = y[3:]
        rho, p = self.stress(a)
        return np.concatenate((H, -np.sum(H) * H + 3.0 + p))

    def constraint(self, y):
        a = np.exp(y[:3])
        H = y[3:]
        rho, p = self.stress(a)
        return float(np.sum(H) ** 2 - np.sum(H * H) - 2 * (3.0 + rho))

    def turn_data(self, g):
        """Time-symmetric data (K = 0) at the unimodular shape G = diag(exp(2 g_i)), sum g = 0. Returns y0 or None
        if the total Casimir + zero-mode energy is not negative there."""
        g = np.asarray(g, float)
        g = g - np.mean(g)
        F, _ = self.cas(np.exp(g))
        Zeff = F - self.f0 * self.Z0
        if Zeff <= 0:
            return None
        L = (Zeff / self.N) ** 0.25
        return np.concatenate((g + np.log(L), np.zeros(3)))

    def evolve(self, y0, tmax=40.0, a_coll=0.25, a_big=6.0, H_ok=0.85, settle=True):
        """Integrate from y0; classify.  fate: 'inflate3d' | 'collapse' | 'linger'."""
        def ev_coll(t, y):
            return np.min(y[:3]) - np.log(a_coll)
        ev_coll.terminal = True
        ev_coll.direction = -1

        def ev_big(t, y):
            return min(np.min(y[:3]) - np.log(a_big), np.min(y[3:]) - H_ok)
        ev_big.terminal = True
        ev_big.direction = 1
        self._lam = None
        try:
            sol = solve_ivp(self.rhs, (0.0, tmax), y0, method="DOP853", rtol=self.rtol, atol=self.atol,
                            events=(ev_coll, ev_big), max_step=0.5)
        except FloatingPointError:
            return dict(fate="collapse", t=np.nan, y=None)
        except TooBig:
            return dict(fate="linger", t=np.nan, y=None, note="shape too anisotropic for the 3D Ewald sum")
        y = sol.y[:, -1]
        out = dict(t=float(sol.t[-1]), y=y, nfev=int(sol.nfev))
        out["min_a_path"] = float(np.exp(np.min(sol.y[:3])))
        if len(sol.t_events[0]):
            out["fate"] = "collapse"
            out["which"] = int(np.argmin(y[:3]))
        elif len(sol.t_events[1]):
            out["fate"] = "inflate3d"
            if settle:
                # Casimir stress is now < 1e-3 of V and decays as a^-4: finish with the remaining shear decay
                sol2 = solve_ivp(self.rhs, (sol.t[-1], sol.t[-1] + 7.0), y, method="DOP853", rtol=self.rtol,
                                 atol=self.atol, max_step=0.5)
                y2 = sol2.y[:, -1]
                Hm = np.mean(y2[3:])
                xf = y2[:3] + (y2[3:] - Hm) / (3 * Hm)      # residual shear decays as exp(-3 H t)
                out["x_final"] = xf - np.mean(xf)
                out["t2"] = float(sol2.t[-1])
        else:
            out["fate"] = "linger"
        return out


class FullModel:
    """General Bianchi I torus. State y = (h_ij upper triangle (6), P_ij upper triangle (6)), P = hdot/2."""
    IU = np.triu_indices(3)

    def __init__(self, f0=0.0, rtol=1e-9, atol=1e-11, content=CONTENT_SM):
        self.f0 = float(f0)
        self.cas = Cas(content)
        self.Z0 = self.cas(np.eye(3))[0]
        self.N = (1 - self.f0) * self.Z0
        self.rtol, self.atol = rtol, atol

    def pack(self, h, P):
        return np.concatenate((h[self.IU], P[self.IU]))

    def unpack(self, y):
        h = np.zeros((3, 3))
        P = np.zeros((3, 3))
        h[self.IU] = y[:6]
        P[self.IU] = y[6:]
        return h + np.triu(h, 1).T, P + np.triu(P, 1).T

    def rhs(self, t, y):
        h, P = self.unpack(y)
        F, dF = self.cas(h)
        D = np.linalg.det(h)
        hi = np.linalg.inv(h)
        zm = self.f0 * self.Z0 * D ** (-2.0 / 3.0) / self.N
        # h p = (3F/N + zm) h + (6/N) h dF h
        hp = (3 * F / self.N + zm) * h + (6.0 / self.N) * (h @ dF @ h)
        Pd = 2 * P @ hi @ P - np.trace(hi @ P) * P + 3.0 * h + hp
        Pd = 0.5 * (Pd + Pd.T)
        return np.concatenate(((2 * P)[self.IU], Pd[self.IU]))

    def constraint(self, y):
        h, P = self.unpack(y)
        F, _ = self.cas(h, grad=False)
        D = np.linalg.det(h)
        K = np.linalg.inv(h) @ P
        rho = -3 * F / self.N + 3 * self.f0 * self.Z0 * D ** (-2.0 / 3.0) / self.N
        return float(np.trace(K) ** 2 - np.trace(K @ K) - 2 * (3.0 + rho))

    def turn_data(self, G):
        G = np.asarray(G, float)
        G = G / np.linalg.det(G) ** (1.0 / 3.0)
        F, _ = self.cas(G, grad=False)
        Zeff = F - self.f0 * self.Z0
        if Zeff <= 0:
            return None
        L2 = np.sqrt(Zeff / self.N)
        return self.pack(L2 * G, np.zeros((3, 3)))

    @staticmethod
    def shortest(h, R=3):
        """Length of the shortest lattice vector (brute force over |n_i| <= R after a cheap reduction is not needed
        for the mild shapes used here)."""
        ax = np.arange(-R, R + 1)
        n = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        n = n[np.any(n != 0, axis=1)]
        q = np.einsum("ni,ij,nj->n", n, h, n)
        i = int(np.argmin(q))
        return float(np.sqrt(q[i])), n[i]

    def evolve(self, y0, tmax=40.0, l_coll=0.35, l_big=6.0, H_ok=0.85):
        def ev_coll(t, y):
            h, P = self.unpack(y)
            return self.shortest(h)[0] - l_coll
        ev_coll.terminal = True
        ev_coll.direction = -1

        def ev_big(t, y):
            h, P = self.unpack(y)
            K = np.linalg.inv(h) @ P
            ev = np.linalg.eigvals(K).real
            return min(self.shortest(h)[0] - l_big, np.min(ev) - H_ok)
        ev_big.terminal = True
        ev_big.direction = 1
        try:
            sol = solve_ivp(self.rhs, (0.0, tmax), y0, method="DOP853", rtol=self.rtol, atol=self.atol,
                            events=(ev_coll, ev_big), max_step=0.5)
        except (FloatingPointError, np.linalg.LinAlgError):
            return dict(fate="collapse", t=np.nan, y=None)
        except TooBig:
            return dict(fate="linger", t=np.nan, y=None, note="shape too anisotropic for the 3D Ewald sum")
        y = sol.y[:, -1]
        out = dict(t=float(sol.t[-1]), y=y, nfev=int(sol.nfev))
        if len(sol.t_events[0]):
            out["fate"] = "collapse"
            h, P = self.unpack(y)
            out["short_vec"] = self.shortest(h)[1].tolist()
        elif len(sol.t_events[1]):
            out["fate"] = "inflate3d"
            try:
                sol2 = solve_ivp(self.rhs, (sol.t[-1], sol.t[-1] + 3.0), y, method="DOP853", rtol=self.rtol,
                                 atol=self.atol, max_step=0.5)
                h, P = self.unpack(sol2.y[:, -1])
            except TooBig:
                h, P = self.unpack(y)        # Casimir stress already < 1e-3 V: freeze-out estimate from here
            # freeze-out: remaining change of h is int 2 h sigma dt with sigma ~ exp(-3Ht): h_final = h exp(2 sigma/(3H))
            K = np.linalg.inv(h) @ P
            Hm = np.trace(K) / 3
            sig = K - Hm * np.eye(3)
            from scipy.linalg import expm
            hf = h @ expm(2 * sig / (3 * Hm))
            hf = 0.5 * (hf + hf.T)
            out["G_final"] = hf / np.linalg.det(hf) ** (1.0 / 3.0)
        else:
            out["fate"] = "linger"
        return out


# symmetric trace-free basis used by the paper (E: aspect, T2: angle)
XD = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
XD2 = np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0)
XA = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float) / np.sqrt(2.0)
XA2 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], float) / np.sqrt(2.0)
XA3 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float) / np.sqrt(2.0)
BASIS = np.array([XD, XD2, XA, XA2, XA3])


def g_from_aspect(bd, bd2):
    """ln a_i - mean for G = exp(2 bd X_d + 2 bd2 X_d2)."""
    return bd * np.diag(XD) + bd2 * np.diag(XD2)


def aspect_from_g(g):
    g = np.asarray(g, float) - np.mean(g)
    return float(g @ np.diag(XD)), float(g @ np.diag(XD2))
