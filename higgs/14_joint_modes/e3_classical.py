# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_classical.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 3 (library): classical stage of the zero mode, saddle of the curvature barrier, margins to the separatrix.

Equation of the production code (zmlib/hr_core.classical_fates), y = phi/h, ' = d/dtau:
    y'' + 3 tanh(2 tau) y' + 12 xi y + U_nc'(hL y; tau)/(hL)^3 [+ RG terms] = 0.
Prescription '1L': lambda at 1/L(tau), frozen for tau > 7 (table clamp).  Prescription 'rg': lambda at
mu = sqrt(phi^2 + h^2 + mu_L(min(tau, 8))^2), with the beta-function term.
"""
import math
import numpy as np

import e3_common as E
import hr_core as C                        # noqa: E402
from hr_potential import PotentialTable, H_GEV, MU_B   # noqa: E402,F401


def acc(yy, vv, uu, xi, tab, rg):
    """Acceleration, identical to hr_core.classical_fates.acc."""
    hl = float(C.hL(uu))
    a = -3 * math.tanh(2 * uu) * vv - 12 * xi * yy - tab.dU_on(hl * np.maximum(yy, 1e-9), uu) / hl ** 3
    if rg:
        ph = yy * H_GEV
        mu = np.sqrt(ph * ph + H_GEV ** 2 + (MU_B / math.sqrt(math.cosh(2 * min(uu, 8.0)))) ** 2)
        lr, br = tab.lam_of_mu(mu)
        a = a - (lr - tab.lam(uu)) * yy ** 3 - br * (ph * ph / (mu * mu)) * yy ** 3 / 4
    return a


def force(y, u, xi, tab, rg):
    """-V'(y) at time u (acceleration without friction)."""
    y = np.atleast_1d(np.asarray(y, float))
    return acc(y, np.zeros_like(y), u, xi, tab, rg)


def saddle(xi, tab, rg, u=9.0):
    """Top of the curvature barrier at time u: y_b, kappa = -V''(y_b), s_pm = -3/2 +- sqrt(9/4 + kappa)."""
    lam = tab.lam(u)
    y0 = math.sqrt(12 * xi / abs(lam))
    lo, hi = 0.3 * y0, 1.2 * y0
    ys = np.linspace(lo, hi, 4001)
    f = force(ys, u, xi, tab, rg)
    j = np.nonzero((f[:-1] < 0) & (f[1:] >= 0))[0]           # force changes from inward to outward
    j = j[-1]
    a, b = ys[j], ys[j + 1]
    for _ in range(60):
        m = 0.5 * (a + b)
        if force(m, u, xi, tab, rg)[0] < 0:
            a = m
        else:
            b = m
    yb = 0.5 * (a + b)
    e = 1e-3 * yb
    kap = float((force(yb + e, u, xi, tab, rg)[0] - force(yb - e, u, xi, tab, rg)[0]) / (2 * e))   # = -V''
    nu = math.sqrt(2.25 + kap)
    return dict(yb=yb, kappa=kap, nu=nu, sp=nu - 1.5, sm=-nu - 1.5)


def evolve(y, v, u0, u1, xi, tab, rg, du=0.01, ycut=200.0):
    """RK4 from u0 to u1 for all trajectories (frozen once y > ycut)."""
    y = np.array(y, float)
    v = np.array(v, float)
    u = float(u0)
    n = int(round((u1 - u0) / du))
    h = (u1 - u0) / max(n, 1)
    for _ in range(n):
        act = np.nonzero(np.isfinite(y) & (y < ycut))[0]
        ya, va = y[act], v[act]
        k1y, k1v = va, acc(ya, va, u, xi, tab, rg)
        k2y, k2v = va + 0.5 * h * k1v, acc(ya + 0.5 * h * k1y, va + 0.5 * h * k1v, u + 0.5 * h, xi, tab, rg)
        k3y, k3v = va + 0.5 * h * k2v, acc(ya + 0.5 * h * k2y, va + 0.5 * h * k2v, u + 0.5 * h, xi, tab, rg)
        k4y, k4v = va + h * k3v, acc(ya + h * k3y, va + h * k3v, u + h, xi, tab, rg)
        y[act] = ya + h / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v[act] = va + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        u += h
    return y, v


def fates(y, v, u0, xi, tab, rg, u_end=60.0):
    """Production classification: 1 bounded, 2 runaway, 0 undecided at u_end."""
    f, _, _ = C.classical_fates(y, v, u0, xi, tab, u_end=u_end, rg=rg)
    return f


def lin_coords(y, v, sd):
    """Unstable (c) and stable (d) coordinates of the linearised flow at the saddle."""
    dy = y - sd["yb"]
    c = (v - sd["sm"] * dy) / (sd["sp"] - sd["sm"])
    d = (sd["sp"] * dy - v) / (sd["sp"] - sd["sm"])
    return c, d


def margins(y, v, um, xi, tab, rg, sd, cmax=4.0, nbis=16):
    """Critical shift c* along the unstable direction (1, s_+) at time um: the trajectory (y + c, v + s_+ c) is
    bounded for c < c* and runs away for c > c*.  Returns c* in (-cmax, cmax); +-inf outside."""
    n = len(y)
    f0 = fates(y, v, um, xi, tab, rg)
    b0 = f0 != 2                                         # production convention: undecided counts as surviving
    lo = np.where(b0, 0.0, -cmax)
    hi = np.where(b0, cmax, 0.0)
    # end points
    end = np.where(b0, cmax, -cmax)
    fe = fates(y + end, v + sd["sp"] * end, um, xi, tab, rg)
    flips = (fe != 2) != b0
    cs = np.where(b0, np.inf, -np.inf)
    idx = np.nonzero(flips)[0]
    lo_, hi_ = lo[idx], hi[idx]
    for _ in range(nbis):
        mid = 0.5 * (lo_ + hi_)
        fm = fates(y[idx] + mid, v[idx] + sd["sp"] * mid, um, xi, tab, rg)
        bm = fm != 2
        lo_ = np.where(bm, mid, lo_)
        hi_ = np.where(bm, hi_, mid)
    cs[idx] = 0.5 * (lo_ + hi_)
    return cs, f0


def fates2(y, v, u0, xi, tab, rg, sd, u_end=30.0, eps=0.05, vmax=5.0):
    """Side-and-direction classification for trajectories near the saddle (used for the margins).
    For tau >= 8 the flow is autonomous in both prescriptions; then
      runaway  <=> y > y_b + eps and y' > 0   (beyond the top, moving out: y' cannot change sign),
      bounded  <=> y < y_b - eps and y' < 0   (inside the top, moving in, |y'| < vmax).
    Also runaway if y > max(3 y_b, 30), bounded if y < 0.3 (production rules).  0 = undecided at u_end."""
    y = np.array(y, float)
    v = np.array(v, float)
    fate = np.zeros(len(y), int)
    act = np.arange(len(y))
    yb = sd["yb"]
    y_run = max(3 * yb, 30.0)
    u = float(u0)

    def classify(ya, va, uu):
        run = (ya > y_run) | ~np.isfinite(ya)
        bnd = ya < 0.3
        if uu >= 8.0 - 1e-9:
            run |= (ya > yb + eps) & (va > 0)
            bnd |= (ya < yb - eps) & (va < 0) & (va > -vmax)
        return run, bnd & ~run
    run, bnd = classify(y, v, u)
    fate[run], fate[bnd] = 2, 1
    act = act[fate == 0]
    while act.size and u < u_end - 1e-12:
        du = min(0.01 if u < 8 - 1e-9 else 0.02, u_end - u)
        ya, va = y[act], v[act]
        k1y, k1v = va, acc(ya, va, u, xi, tab, rg)
        k2y, k2v = va + 0.5 * du * k1v, acc(ya + 0.5 * du * k1y, va + 0.5 * du * k1v, u + 0.5 * du, xi, tab, rg)
        k3y, k3v = va + 0.5 * du * k2v, acc(ya + 0.5 * du * k2y, va + 0.5 * du * k2v, u + 0.5 * du, xi, tab, rg)
        k4y, k4v = va + du * k3v, acc(ya + du * k3y, va + du * k3v, u + du, xi, tab, rg)
        ya = ya + du / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        va = va + du / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        u += du
        y[act], v[act] = ya, va
        run, bnd = classify(ya, va, u)
        fate[act[run]], fate[act[bnd]] = 2, 1
        act = act[fate[act] == 0]
    return fate


def margins2(y, v, um, xi, tab, rg, sd, half=0.6, cmax=6.0, nbis=13):
    """Critical shift c* along (1, s_+) at time um with the fates2 rule: (y + c, v + s_+ c) is bounded for c < c*.
    Bisection in [-c_lin - half, -c_lin + half] (c_lin = linear unstable coordinate), widened to [-cmax, cmax]
    where the bracket fails.  Returns c* (nan where no sign change within cmax)."""
    c_lin, _ = lin_coords(y, v, sd)
    sp = sd["sp"]

    def bounded(c, idx):
        f = fates2(y[idx] + c, v[idx] + sp * c, um, xi, tab, rg, sd)
        return f != 2
    n = len(y)
    idx = np.arange(n)
    lo = -c_lin - half
    hi = -c_lin + half
    blo, bhi = bounded(lo, idx), bounded(hi, idx)
    bad = ~(blo & ~bhi)
    if bad.any():
        lo[bad], hi[bad] = -cmax, cmax
        ib = idx[bad]
        blo[bad], bhi[bad] = bounded(lo[bad], ib), bounded(hi[bad], ib)
    ok = blo & ~bhi
    io = idx[ok]
    lo_, hi_ = lo[ok], hi[ok]
    for _ in range(nbis):
        mid = 0.5 * (lo_ + hi_)
        bm = bounded(mid, io)
        lo_ = np.where(bm, mid, lo_)
        hi_ = np.where(bm, hi_, mid)
    cs = np.full(n, np.nan)
    cs[io] = 0.5 * (lo_ + hi_)
    cs[~ok & blo & bhi] = np.inf          # bounded for every shift up to cmax
    cs[~ok & ~blo & ~bhi] = -np.inf       # runaway for every shift down to -cmax
    return cs, c_lin


def m2_of(y, u, xi, tab, rg):
    """Mass squared of the radial non-zero modes in units of h^2: V''(y) at time u (numerical derivative)."""
    e = 1e-3 * max(abs(float(y)), 1.0)
    return -float((force(y + e, u, xi, tab, rg)[0] - force(y - e, u, xi, tab, rg)[0]) / (2 * e))


def evolve_path(y, v, u0, u1, xi, tab, rg, du=0.01):
    """RK4 with the whole path stored: returns taus [n+1], Y [n+1, ntraj], V [n+1, ntraj]."""
    y = np.array(y, float)
    v = np.array(v, float)
    n = int(round((u1 - u0) / du))
    h = (u1 - u0) / n
    Y = np.zeros((n + 1, len(y)))
    V = np.zeros((n + 1, len(y)))
    Y[0], V[0] = y, v
    u = float(u0)
    for i in range(n):
        k1y, k1v = v, acc(y, v, u, xi, tab, rg)
        k2y, k2v = v + 0.5 * h * k1v, acc(y + 0.5 * h * k1y, v + 0.5 * h * k1v, u + 0.5 * h, xi, tab, rg)
        k3y, k3v = v + 0.5 * h * k2v, acc(y + 0.5 * h * k2y, v + 0.5 * h * k2v, u + 0.5 * h, xi, tab, rg)
        k4y, k4v = v + h * k3v, acc(y + h * k3y, v + h * k3v, u + h, xi, tab, rg)
        y = y + h / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        u += h
        Y[i + 1], V[i + 1] = y, v
    return u0 + h * np.arange(n + 1), Y, V
