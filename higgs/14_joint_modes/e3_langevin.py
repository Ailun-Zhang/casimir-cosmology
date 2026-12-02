# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_langevin.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 6: stochastic separate-universe lattice -- nonlinear check of the linear escape criterion.

Coarse-grained field on a grid of the torus.  Every grid point carries (y, v) and follows the homogeneous equation
    y'' + 3 y' + 12 xi y + lam y^3 = 0                (tau >= tau_1: de Sitter, late-time potential, lam = lam(1/L) frozen)
and receives the non-zero modes shell by shell: mode n joins the coarse-grained field when its momentum has fallen
to q = eps (in units of h), with the amplitude of the Bunch-Davies mode function for the LOCAL mass
m2 = 12 xi + 3 lam y(x)^2 at that time,
    dy(x) = a(m2) Y(x),  dv(x) = gamma(m2) dy(x),   Y(x) = sum_n beta_n e^{2 pi i n.x} / (2 pi |n|)^{3/2},
    a = (sqrt(pi)/2) eps^{3/2} |H_nu(eps)|,  gamma = d ln|u| / d tau at q = eps,  nu^2 = 9/4 - m2.
Before the first shell arrives the field is the zero mode alone (zero-mode calculation); when the shells become dense
the kicks become the white noise of stochastic inflation, with variance a^2 /(2 pi^2) per e-fold (-> (H/2pi)^2).

Test: zero mode on the unstable manifold of the saddle with deviation D1 < 0 at tau_1.  For each noise realisation the
threshold |D1*| below which some grid point ends beyond the separatrix is compared with the linear prediction
max_x C(x) for the same random numbers and the same shells |n| <= K.

Usage: python -B e3_langevin.py <xi> <K> <nreal> [eps]
"""
import json
import math
import os
import sys
import time
import numpy as np
import scipy.fft as sfft
from scipy.special import hankel1

import e3_common as E
import e3_modes as Md
from hr_potential import PotentialTable   # noqa: E402

TAU1 = Md.TAU1


def tables(eps):
    m2 = np.linspace(-6.0, 2.0, 1601)
    nu = np.sqrt(2.25 - m2)

    def lnu(q):
        return np.log(0.5 * math.sqrt(math.pi) * q ** 1.5 * np.abs(hankel1(nu, q)))
    a = np.exp(lnu(eps))
    h = 1e-4
    gam = -(lnu(eps * (1 + h)) - lnu(eps * (1 - h))) / (2 * h)       # d ln|u| / d tau = - d ln|u| / d ln q
    return m2, a, gam


def run(xi, K, nreal, eps=0.3, seed=7, dt=0.02, mt=172.60, mode="full"):
    tab = PotentialTable(E.tpath(mt))
    lam = tab.lam(7.0)
    yb = math.sqrt(12 * xi / abs(lam))
    kap = 24 * xi
    nu = math.sqrt(2.25 + kap)
    sp, sm = nu - 1.5, -nu - 1.5
    F = Md.F_nu(nu)
    b = 3 * abs(lam) * yb
    a2 = b / (3 * (sp + 1))
    m2t, at, gt = tables(eps)
    N = 4 * K
    k = np.fft.fftfreq(N, 1.0 / N)
    kz = np.fft.rfftfreq(N, 1.0 / N)
    n2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    mask = (n2 > 0) & (n2 <= K * K)
    n2s = np.where(mask, n2, 1.0)
    t_inj = TAU1 + 0.5 * np.log(n2s) + math.log(1.0 / eps)
    t_end = TAU1 + math.log(K) + math.log(1.0 / eps) + dt
    nstep = int(math.ceil((t_end - TAU1) / dt))
    jbin = np.where(mask, np.rint((t_inj - TAU1) / dt).astype(int), -1)
    jbin = np.minimum(jbin, nstep)
    lin_w = np.where(mask, F * n2s ** (-0.5 * (1.5 + sp)) / (4 * math.pi ** 1.5), 0.0)     # growing amplitude at tau_1
    inj_w = np.where(mask, (2 * math.pi) ** -1.5 * n2s ** -0.75, 0.0)
    D1 = -np.arange(0.30, 2.0001, 0.05)                                 # zero-mode deviations at tau_1
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()

    def acc(y, v):
        if mode == "lin":                                  # control: dynamics linearised at the saddle
            return -3.0 * v + kap * (y - yb)
        return -3.0 * v - 12.0 * xi * y - lam * y ** 3

    for r in range(nreal):
        w = rng.standard_normal((N, N, N))
        beta = sfft.rfftn(w, workers=1) / N ** 1.5
        C = sfft.irfftn(beta * lin_w, s=(N, N, N), workers=1) * N ** 3
        cmax = float(C.max())
        sigK = float(C.std())
        cand = np.nonzero(C.ravel() > cmax - 1.5 * math.sqrt(np.sum(lin_w ** 2 * np.where(kz[None, None, :] > 0, 2, 1))))[0]
        if len(cand) > 20000:
            cand = cand[np.argsort(-C.ravel()[cand])[:20000]]
        y = np.repeat((yb + D1)[:, None], len(cand), axis=1)
        v = np.repeat((sp * D1 + (0.0 if mode == "lin" else a2) * D1 ** 2)[:, None], len(cand), axis=1)
        for j in range(1, nstep + 1):
            k1y, k1v = v, acc(y, v)
            k2y, k2v = v + 0.5 * dt * k1v, acc(y + 0.5 * dt * k1y, v + 0.5 * dt * k1v)
            k3y, k3v = v + 0.5 * dt * k2v, acc(y + 0.5 * dt * k2y, v + 0.5 * dt * k2v)
            k4y, k4v = v + dt * k3v, acc(y + dt * k3y, v + dt * k3v)
            y = y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
            v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            sel = jbin == j
            if sel.any():
                Y = (sfft.irfftn(np.where(sel, beta * inj_w, 0.0), s=(N, N, N), workers=1) * N ** 3).ravel()[cand]
                m2 = 12 * xi + 3 * lam * y * y if mode == "full" else np.full_like(y, -kap)
                dy = np.interp(m2, m2t, at) * Y[None, :]
                y = y + dy
                v = v + np.interp(m2, m2t, gt) * dy
        cfin = ((v - sm * (y - yb)) / (sp - sm)).max(axis=1)             # largest unstable coordinate per D1
        # threshold: cfin(D1) crosses zero (cfin decreases with |D1|)
        s_ = np.sign(cfin)
        i = np.nonzero((s_[:-1] > 0) & (s_[1:] <= 0))[0]
        if len(i):
            i = i[0]
            thr = -(D1[i] + (0.0 - cfin[i]) * (D1[i + 1] - D1[i]) / (cfin[i + 1] - cfin[i]))
        else:
            thr = float("nan")
        c1 = D1 * (1.0 + a2 * D1 / (sp - sm))                           # linear unstable coordinate of the zero mode
        rows.append(dict(cmax_lin=cmax, thr_D1=float(thr),
                         thr_c=float(thr * (1.0 - (0.0 if mode == "lin" else a2) * thr / (sp - sm))),
                         sigK=sigK, ncand=int(len(cand))))
        del c1
    thr = np.array([q["thr_c"] for q in rows])
    cm = np.array([q["cmax_lin"] for q in rows])
    ok = np.isfinite(thr)
    out = dict(xi=xi, K=K, N=N, eps=eps, nreal=nreal, mode=mode, lam=lam, yb=yb, kappa=kap, s_plus=sp, F=F, a2=a2, dt=dt,
               mean_cmax_lin=float(cm[ok].mean()), mean_thr=float(thr[ok].mean()),
               ratio_of_means=float(thr[ok].mean() / cm[ok].mean()),
               mean_ratio=float(np.mean(thr[ok] / cm[ok])), sem_ratio=float(np.std(thr[ok] / cm[ok]) / math.sqrt(ok.sum())),
               corr=float(np.corrcoef(thr[ok], cm[ok])[0, 1]) if ok.sum() > 2 else None, n_ok=int(ok.sum()), rows=rows,
               time_s=time.time() - t0)
    return out


if __name__ == "__main__":
    xi, K, nreal = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    eps = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
    mode = sys.argv[5] if len(sys.argv) > 5 else "full"
    o = run(xi, K, nreal, eps=eps, mode=mode)
    fn = os.path.join(E.RES, "langevin_xi%.4f_K%d_eps%.2f_%s.json" % (xi, K, eps, mode))
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1)
    print(mode, "xi=%.3f K=%d eps=%.2f n=%d: <max C>_lin = %.4f, nonlinear threshold <|c0*|> = %.4f, ratio = %.4f +- %.4f "
          "(corr %.3f), time %.1f s" % (xi, K, eps, o["n_ok"], o["mean_cmax_lin"], o["mean_thr"], o["mean_ratio"],
                                        o["sem_ratio"], o["corr"] or float("nan"), o["time_s"]))
