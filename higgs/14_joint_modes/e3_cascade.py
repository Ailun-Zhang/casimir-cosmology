# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_cascade.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 7: nonlinear treatment of the escape criterion (separate universes on the unstable manifold of the saddle).

Late-time homogeneous dynamics (tau >= 7.6, de Sitter):  y'' + 3 y' + 12 xi y + lam y^3 = 0,  saddle y_b,
D = y - y_b.  After the fast contraction (rate |s_-|) every near-critical patch moves on the unstable manifold, a
single trajectory D_u(t) up to a time shift.  Linearising coordinate Psi: Psi(D_u(t)) = -/+ exp(s_+ t), so that
Psi_ref = Psi exp(-s_+ (tau - tau_1)) is conserved by the nonlinear flow; Psi = D + O(D^2).
A non-zero mode that leaves the Hubble radius when the local background is at D_exit shifts the local Psi_ref by
E(D_exit) x (linear value), with
    E = s_+ |Psi(D_exit)| |u_n / (dD_bg/dtau)|_{late} 4 pi^{3/2} |n|^{3/2} / F_nu,
u_n the vacuum mode function integrated through horizon exit on the moving background (E(0) = 1).
Cascade: shells in order of |n|;  Psi_ref(x) += E(D_exit(x)) C_shell(x),  D_exit from Psi_ref(x) |n|^{s_+}.
A region runs away iff max_x Psi_ref > 0 at the end.  The threshold |Psi_0*| of the zero mode is compared with the
linear prediction max_x C(x) for the same random numbers.

Usage: python -B e3_cascade.py table <xi> [lam]      (Psi(D), E(D) tables -> RES/cascade_table_*.json)
       python -B e3_cascade.py mc <xi> <K> <nreal> [lam]
"""
import json
import math
import os
import sys
import time
import numpy as np
import scipy.fft as sfft
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import e3_common as E
import e3_modes as Md
from hr_potential import PotentialTable   # noqa: E402

TAU1 = Md.TAU1


def params(xi, lam=None, mt=172.60):
    if lam is None:
        lam = PotentialTable(E.tpath(mt)).lam(7.0)
    yb = math.sqrt(12 * xi / abs(lam))
    kap = 24 * xi
    nu = math.sqrt(2.25 + kap)
    return dict(xi=xi, lam=lam, yb=yb, kappa=kap, nu=nu, sp=nu - 1.5, sm=-nu - 1.5, F=Md.F_nu(nu),
                a2=3 * abs(lam) * yb / (3 * (nu - 0.5)))


def universal(P, sign, t_a=-24.0, t_b=14.0, n=7601):
    """Unstable-manifold trajectory D_u(t) with D_u -> sign * exp(s_+ t) for t -> -infinity."""
    xi, lam, yb, sp = P["xi"], P["lam"], P["yb"], P["sp"]
    D0 = sign * math.exp(sp * t_a)

    def rhs(t, z):
        y = yb + z[0]
        return [z[1], -3 * z[1] - 12 * xi * y - lam * y ** 3]

    def stop(t, z):
        return z[0] - 2.5 * yb
    stop.terminal = True
    ts = np.linspace(t_a, t_b, n)
    sol = solve_ivp(rhs, (t_a, t_b), [D0, sp * D0 + P["a2"] * D0 * D0], method="DOP853", t_eval=ts, rtol=1e-11,
                    atol=1e-14, events=stop if sign > 0 else None)
    return sol.t, sol.y[0], sol.y[1]


class Manifold:
    def __init__(self, P):
        self.P = P
        self.tm, self.Dm, self.Vm = universal(P, -1)
        self.tp, self.Dp, self.Vp = universal(P, +1)
        self._Dm = CubicSpline(self.tm, self.Dm)
        self._Vm = CubicSpline(self.tm, self.Vm)
        self._Dp = CubicSpline(self.tp, self.Dp)
        self._Vp = CubicSpline(self.tp, self.Vp)

    def bg(self, t, sign):
        """(D, dD/dt) on the universal trajectory at universal time t."""
        if sign < 0:
            t = np.clip(t, self.tm[0], self.tm[-1])
            return self._Dm(t), self._Vm(t)
        t = np.clip(t, self.tp[0], self.tp[-1])
        return self._Dp(t), self._Vp(t)

    def psi_of_D(self, D):
        """Psi(D): interpolation of -/+ exp(s t) against D_u(t) (monotonic part of the trajectory)."""
        D = np.asarray(D, float)
        sp = self.P["sp"]
        im = int(np.argmin(self.Dm))                       # bounded branch decreases to the turning region
        out = np.where(D < 0, -np.exp(sp * np.interp(-D, -self.Dm[:im + 1], self.tm[:im + 1])),
                       np.exp(sp * np.interp(D, self.Dp, self.tp)))
        return np.where(np.abs(D) < 1e-6, D, out)

    def D_of_psi(self, psi):
        psi = np.asarray(psi, float)
        sp = self.P["sp"]
        t = np.log(np.maximum(np.abs(psi), 1e-300)) / sp
        Dm = self._Dm(np.clip(t, self.tm[0], self.tm[-1]))
        Dp = self._Dp(np.clip(t, self.tp[0], self.tp[-1]))
        return np.where(psi < 0, Dm, Dp)


def enhancement(P, man, t_exit, sign, nabs=1.0):
    """E for a mode that leaves the Hubble radius (q = 1) when the local background is at universal time t_exit."""
    xi, lam, yb, sp = P["xi"], P["lam"], P["yb"], P["sp"]
    tn = TAU1 + math.log(nabs)

    def m2(tau):
        D, _ = man.bg(tau - tn + t_exit, sign)
        return 12 * xi + 3 * lam * (yb + float(D)) ** 2
    tf = tn + 5.0
    if sign > 0:                                           # stop before the background has run away
        t_run = man.tp[-1] - 0.3
        tf = min(tf, tn - t_exit + t_run)
    ts, u, du = Md.integrate_mode(nabs, m2, tn - 3.2, tf, n_out=60, rtol=1e-9)
    D, V = man.bg(ts[-1] - tn + t_exit, sign)
    return sp * math.exp(sp * t_exit) * abs(u[-1] / float(V)) * 4 * math.pi ** 1.5 * nabs ** 1.5 / P["F"]


def table(xi, lam=None):
    P = params(xi, lam)
    man = Manifold(P)
    sp = P["sp"]
    out = dict(P=P, minus=[], plus=[], psi_of_D=[])
    for D in (-0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -2.0, -2.5, -3.0, -4.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        out["psi_of_D"].append([D, float(man.psi_of_D(D))])
    for psi in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0):
        te = math.log(psi) / sp
        Dm, _ = man.bg(te, -1)
        out["minus"].append([-psi, float(Dm), enhancement(P, man, te, -1)])
    for psi in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0):
        te = math.log(psi) / sp
        Dp, _ = man.bg(te, +1)
        out["plus"].append([psi, float(Dp), enhancement(P, man, te, +1)])
    fn = os.path.join(E.RES, "cascade_table_xi%.4f_lam%.5f.json" % (xi, abs(P["lam"])))
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("xi=%.3f lam=%.5f yb=%.3f s+=%.4f a2=%.4f" % (xi, P["lam"], P["yb"], sp, P["a2"]))
    print(" Psi(D):", " ".join("%.2f->%.3f" % (a, b) for a, b in out["psi_of_D"]))
    print(" bounded side  [Psi_exit, D_exit, E]:", " ".join("(%.2f,%.2f,%.3f)" % tuple(r) for r in out["minus"]))
    print(" runaway side  [Psi_exit, D_exit, E]:", " ".join("(%.2f,%.2f,%.3f)" % tuple(r) for r in out["plus"]))
    return out, fn


def load_table(xi, lam=None):
    P = params(xi, lam)
    fn = os.path.join(E.RES, "cascade_table_xi%.4f_lam%.5f.json" % (xi, abs(P["lam"])))
    if not os.path.exists(fn):
        table(xi, lam)
    with open(fn, encoding="utf-8") as f:
        t = json.load(f)
    rows = sorted(t["minus"] + [[0.0, 0.0, 1.0]] + t["plus"])
    ps = np.array([r[0] for r in rows])
    Es = np.array([r[2] for r in rows])
    return P, (lambda psi: np.interp(psi, ps, Es)), t


def mc(xi, K, nreal, lam=None, seed=11, dlnn=0.1):
    P, Efun, _ = load_table(xi, lam)
    sp, F = P["sp"], P["F"]
    N = 4 * K
    k = np.fft.fftfreq(N, 1.0 / N)
    kz = np.fft.rfftfreq(N, 1.0 / N)
    n2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    mask = (n2 > 0) & (n2 <= K * K)
    n2s = np.where(mask, n2, 1.0)
    lin_w = np.where(mask, F * n2s ** (-0.5 * (1.5 + sp)) / (4 * math.pi ** 1.5), 0.0)
    ln_n = 0.5 * np.log(n2s)
    jb = np.where(mask, np.floor(ln_n / dlnn + 1e-9).astype(int), -1)
    bins = [j for j in np.unique(jb) if j >= 0]
    psi0 = -np.arange(0.20, 2.6001, 0.05)
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    sig_all = math.sqrt(float(np.sum(lin_w ** 2 * np.where((kz[None, None, :] > 0) & (kz[None, None, :] < N // 2), 2, 1))))
    for r in range(nreal):
        w = rng.standard_normal((N, N, N))
        beta = sfft.rfftn(w, workers=1) / N ** 1.5
        C = sfft.irfftn(beta * lin_w, s=(N, N, N), workers=1) * N ** 3
        cmax = float(C.max())
        cand = np.nonzero(C.ravel() > cmax - 1.6 * sig_all)[0]
        if len(cand) > 30000:
            cand = cand[np.argsort(-C.ravel()[cand])[:30000]]
        psi = np.repeat(psi0[:, None], len(cand), axis=1)
        esc = np.zeros(psi.shape, bool)
        for j in bins:
            sel = jb == j
            nb = math.exp(float(ln_n[sel].mean()))
            Cb = (sfft.irfftn(np.where(sel, beta * lin_w, 0.0), s=(N, N, N), workers=1) * N ** 3).ravel()[cand]
            loc = psi * nb ** sp                              # local Psi at the exit time of this shell
            esc |= loc > 3.0                                  # already far beyond the separatrix
            psi = psi + Efun(loc) * Cb[None, :]
        fin = np.where(esc.any(axis=1), 1.0, psi.max(axis=1))
        s_ = np.sign(fin)
        i = np.nonzero((s_[:-1] > 0) & (s_[1:] <= 0))[0]
        thr = float("nan")
        if len(i):
            i = i[0]
            thr = -(psi0[i] + (0.0 - fin[i]) * (psi0[i + 1] - psi0[i]) / (fin[i + 1] - fin[i]))
        rows.append(dict(cmax_lin=cmax, thr_psi=thr, ncand=int(len(cand))))
    thr = np.array([q["thr_psi"] for q in rows])
    cm = np.array([q["cmax_lin"] for q in rows])
    ok = np.isfinite(thr)
    out = dict(xi=xi, K=K, N=N, nreal=nreal, P=P, dlnn=dlnn, n_bins=len(bins), mean_cmax_lin=float(cm[ok].mean()),
               mean_thr_psi=float(thr[ok].mean()), mean_ratio=float(np.mean(thr[ok] / cm[ok])),
               sem_ratio=float(np.std(thr[ok] / cm[ok]) / math.sqrt(ok.sum())),
               corr=float(np.corrcoef(thr[ok], cm[ok])[0, 1]), n_ok=int(ok.sum()), rows=rows, time_s=time.time() - t0)
    fn = os.path.join(E.RES, "cascade_mc_xi%.4f_lam%.5f_K%d.json" % (xi, abs(P["lam"]), K))
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("cascade xi=%.3f lam=%.5f K=%d n=%d: <max C>_lin = %.4f  <|Psi_0*|> = %.4f  ratio = %.4f +- %.4f (corr %.3f)"
          "  %.1f s" % (xi, P["lam"], K, out["n_ok"], out["mean_cmax_lin"], out["mean_thr_psi"], out["mean_ratio"],
                        out["sem_ratio"], out["corr"], out["time_s"]))
    return out


if __name__ == "__main__":
    mode, xi = sys.argv[1], float(sys.argv[2])
    if mode == "table":
        table(xi, float(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif mode == "mc":
        K, nreal = int(sys.argv[3]), int(sys.argv[4])
        mc(xi, K, nreal, float(sys.argv[5]) if len(sys.argv) > 5 else None)
