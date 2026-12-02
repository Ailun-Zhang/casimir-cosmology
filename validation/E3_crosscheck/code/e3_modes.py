# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_modes.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 linear non-zero Higgs modes on the expanding torus, linearized around a zero-mode history y0(u).

Units: field y = phi/h, time u = h t, hL(u) = hL_b sqrt(cosh 2u), H/h = tanh 2u, R = 12 h^2 (exact for this
background: R = 6(Hdot + 2H^2) = 12 h^2).  Mode with comoving index n (|n| = s), physical momentum k = 2 pi s/hL:
    g'' + 3 tanh(2u) g' + [k^2 + m^2(u)] g = 0,   g g'* - g* g' = i/M,  M = (hL)^3
(the y-frame zero mode has the same normalisation, M = (hL)^3, D111 Sec. 1.1).  With chi = M^{1/2} g:
    chi'' + Omega^2 chi = 0,  Omega^2 = k^2 + m^2 - (9/4) tanh^2 2u - 3 sech^2 2u,  chi chi'* - c.c. = i.
Masses (h units): radial  m_r^2 = 12 xi + d/dy [lam_eff(y) y^3]  (= 12 xi + 3 lam y0^2 at fixed lam)
                  Goldstone-like m_G^2 = 12 xi + lam_eff(y0) y0^2
lam_eff: 'L' = lambda(1/L) of the production table (frozen for u > 7, as production);
         'phi' = production RG variant lambda(sqrt(phi^2 + h^2 + L^-2)) incl. its beta-function term.
The gauge-induced confinement of the n != 0 modes (a positive mass, <= 2.4 % of the xi R force for u >= 6 in the
zero-mode channel, D111 Sec. 3) is dropped: this enlarges the variance (conservative).
Initial state: adiabatic vacuum chi = (2 Omega)^{-1/2} at k = K_START (deep inside the Hubble radius); the earlier
evolution from the turn is adiabatic to O((H/k)^2) = O(K_START^-2).
Patch variance: superhorizon modes, k < EPS (EPS = 1: horizon crossing, the standard coarse graining; EPS = 2 adds the barely sub-Hubble modes
that are tachyonic at the barrier top, k^2 < 24 xi, used for the bound), summed over
the lattice n in Z^3 minus {0}: exact degeneracies r_3(n^2) for n^2 <= N2_DISC, continuum 4 pi s^2 ds beyond.
"""
import math
import numpy as np
import e3_common as E  # noqa: F401
from hr_potential import HLB, H_GEV, MU_B

K_START = 30.0
N2_DISC = 100


def hL(u):
    return HLB * np.sqrt(np.cosh(2.0 * np.asarray(u, float)))


def r3_table(n2max):
    m = int(math.isqrt(n2max)) + 1
    r = np.arange(-m, m + 1)
    X, Y, Z = np.meshgrid(r, r, r, indexing="ij")
    q = (X * X + Y * Y + Z * Z).ravel()
    q = q[(q > 0) & (q <= n2max)]
    vals, cnt = np.unique(q, return_counts=True)
    return vals, cnt


def mode_set(s_max, per_efold=10):
    """|n| values and weights (degeneracy or continuum measure)."""
    v, c = r3_table(N2_DISC)
    s_disc = np.sqrt(v.astype(float))
    w_disc = c.astype(float)
    ntot = c.sum() + 1                              # lattice points incl. origin inside n^2 <= N2_DISC
    R = (3 * ntot / (4 * math.pi)) ** (1 / 3)       # continuum starts where the lattice count matches the sphere
    if s_max <= R:
        return s_disc, w_disc
    nlog = max(2, int(math.ceil(per_efold * math.log(s_max / R))))
    edges = R * np.exp(np.linspace(0, math.log(s_max / R), nlog + 1))
    sc = np.sqrt(edges[1:] * edges[:-1])
    wc = 4 * math.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    return np.concatenate([s_disc, sc]), np.concatenate([w_disc, wc])


class Lam:
    """lambda_eff(y, u) for the two production prescriptions."""

    def __init__(self, tab, presc):
        self.tab, self.presc = tab, presc

    def f(self, y, u):
        """quartic force f(y) = d V_4/dy, V_4 the quartic part with running coupling (production classical stage)."""
        lamu = self.tab.lam(u)
        f = lamu * y ** 3
        if self.presc == "phi":
            ph = y * H_GEV
            mu = np.sqrt(ph * ph + H_GEV ** 2 + (MU_B / math.sqrt(math.cosh(2 * min(u, 8.0)))) ** 2)
            lr, br = self.tab.lam_of_mu(mu)
            f = f + (lr - lamu) * y ** 3 + br * (ph * ph / (mu * mu)) * y ** 3 / 4
        return f

    def masses(self, y, u, xi):
        y = np.abs(np.asarray(y, float))
        ys = np.maximum(y, 1e-6)
        d = 1e-4 * np.maximum(ys, 1.0)
        mr = 12 * xi + (self.f(ys + d, u) - self.f(np.maximum(ys - d, 0.0), u)) / (ys + d - np.maximum(ys - d, 0.0))
        mg = 12 * xi + self.f(ys, u) / ys
        return mr, mg


def evolve(xi, lam, yhist, u_out, u_end=None, eps=(1.0, 2.0), per_efold=10, cfl=0.15, s_cap=None):
    """Vectorised over histories (rows of yhist(u) -> array[nh]) and modes.
    Returns dict of covariance arrays [len(u_out), nh] for radial (r) and Goldstone-like (G) modes."""
    u_out = np.asarray(u_out, float)
    u_end = float(u_out[-1]) if u_end is None else u_end
    s_max = hL(u_end) / (2 * math.pi) * 1.05
    if s_cap is not None:
        s_max = min(s_max, s_cap)
    s, wts = mode_set(s_max, per_efold)
    u_start = np.array([0.5 * math.acosh(max(1.0, (2 * math.pi * si / (K_START * HLB)) ** 2)) for si in s])
    nh = len(np.atleast_1d(yhist(u_out[0])))
    K = len(s)
    out = {key: np.zeros((len(u_out), nh)) for key in
           ["Syy_r", "Syv_r", "Svv_r", "Syy_G", "Syy_r_e2", "Syy_G_e2", "Syy_r_vsub", "nmodes_sh"]}
    chi = {c: np.zeros((nh, K), complex) for c in ("r", "G")}
    dchi = {c: np.zeros((nh, K), complex) for c in ("r", "G")}
    active = np.zeros(K, bool)
    u = min(u_start.min(), u_out[0])
    io = 0

    def omega2(uu, which):
        hl = float(hL(uu))
        k2 = (2 * math.pi * s / hl) ** 2
        th = math.tanh(2 * uu)
        mr, mg = lam.masses(yhist(uu), uu, xi)
        m2 = mr if which == "r" else mg
        return k2[None, :] + np.atleast_1d(m2)[:, None] - 2.25 * th * th - 3.0 * (1 - th * th)

    while io < len(u_out):
        newly = (~active) & (u_start <= u + 1e-12)
        if newly.any():
            for c in ("r", "G"):
                O2 = omega2(u, c)[:, newly]
                Om = np.sqrt(np.maximum(O2, 1e-12))
                chi[c][:, newly] = 1 / np.sqrt(2 * Om)
                dchi[c][:, newly] = -1j * Om / np.sqrt(2 * Om)
            active |= newly
        nxt = u_start[~active].min() if (~active).any() else np.inf
        tgt = min(u_out[io], nxt)
        hl = float(hL(u))
        kmax = 2 * math.pi * s[active].max() / hl if active.any() else 1.0
        du = min(cfl / max(kmax, 1.0), 0.01, tgt - u)
        if du > 1e-14:
            for c in ("r", "G"):
                x, v = chi[c][:, active], dchi[c][:, active]
                a = lambda uu, xx: -omega2(uu, c)[:, active] * xx  # noqa: E731
                k1x, k1v = v, a(u, x)
                k2x, k2v = v + 0.5 * du * k1v, a(u + 0.5 * du, x + 0.5 * du * k1x)
                k3x, k3v = v + 0.5 * du * k2v, a(u + 0.5 * du, x + 0.5 * du * k2x)
                k4x, k4v = v + du * k3v, a(u + du, x + du * k3x)
                chi[c][:, active] = x + du / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
                dchi[c][:, active] = v + du / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            u += du
        if abs(u - u_out[io]) < 1e-12:
            hl = float(hL(u))
            M = hl ** 3
            th = math.tanh(2 * u)
            k = 2 * math.pi * s / hl
            for c in ("r", "G"):
                g = chi[c] / math.sqrt(M)                                # g = chi M^{-1/2}
                gp = dchi[c] / math.sqrt(M) - 1.5 * th * g               # g' (M'/M = 3 tanh 2u)
                for e in eps:
                    m = active & (k < e)
                    syy = (np.abs(g[:, m]) ** 2 * wts[m]).sum(1)
                    key = "Syy_%s" % c + ("" if e == 1.0 else "_e2")
                    if key in out:
                        out[key][io] = syy
                    if e == 1.0 and c == "r":
                        out["Syv_r"][io] = (np.real(g[:, m] * np.conj(gp[:, m])) * wts[m]).sum(1)
                        out["Svv_r"][io] = (np.abs(gp[:, m]) ** 2 * wts[m]).sum(1)
                        out["nmodes_sh"][io] = wts[m].sum()
                if c == "r":   # vacuum-subtracted total over all active modes (adiabatic vacuum 1/(2 Omega M))
                    O2 = omega2(u, "r")[:, active]
                    vac = np.where(O2 > 0, 1 / (2 * np.sqrt(np.abs(O2)) * M), 0.0)
                    out["Syy_r_vsub"][io] = ((np.abs(g[:, active]) ** 2 - vac) * wts[active]).sum(1)
            io += 1
    out["s_max"] = float(s.max())
    out["n_modes"] = int(K)
    return out


if __name__ == "__main__":
    # self-test: de Sitter-like late time, y0 = 0, constant lambda -> sigma^2 -> 3/(8 pi^2 m^2) = 1/(32 pi^2 xi)
    import json
    from hr_potential import PotentialTable
    tab = PotentialTable(E.TABLE)
    lam = Lam(tab, "L")
    uo = np.array([7.6, 10.0, 14.0, 18.0, 22.0])
    for xi in (0.074, 1 / 6):
        r = evolve(xi, lam, lambda uu: np.array([0.0]), uo, per_efold=6)
        print(json.dumps(dict(xi=xi, Syy=r["Syy_r"][:, 0].tolist(), eq=1 / (32 * math.pi ** 2 * xi),
                              nmodes=r["n_modes"])), flush=True)
