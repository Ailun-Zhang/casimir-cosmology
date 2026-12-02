# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_modes.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 2: the non-zero modes of the radial Higgs field on the expanding torus (linear theory).

Mode n (comoving momentum 2 pi n / L_b), field y_n = phi_n / h, time tau = h t:
    y_n'' + 3 tanh(2 tau) y_n' + [ q_n(tau)^2 + m2(tau) ] y_n = 0,
    q_n = (physical momentum)/h = 2 pi |n| / (h L),   h L = h L_b sqrt(cosh 2 tau),
    m2  = V''(y_0)/h^2 = 12 xi + 3 lambda y_0^2 (+ running, + gauge terms ~ sigma_0/(M y_0), negligible),
with the vacuum normalisation <|y_n|^2> = |u_n|^2,  M (u u'* - u* u') = i,  M = (h L)^3  (same M as the zero mode).

Constant m2 in de Sitter (tau >~ 3): u_n = (sqrt(pi)/2) q^{3/2} H^(1)_nu(q) / (2 pi |n|)^{3/2},  nu^2 = 9/4 - m2;
superhorizon: |u_n|^2 -> F_nu^2 q^{3-2nu} / (16 pi^3 |n|^3),  F_nu = 2^{nu-3/2} Gamma(nu)/Gamma(3/2).

Writes RES/modes_tables.json (exit times, growth factors, bulk variance, saddle spectrum, Epstein sums).
"""
import json
import math
import os
import numpy as np
from scipy.special import hankel1, gamma
from scipy.integrate import solve_ivp

import e3_common as E

HLB = E.HLB


def hL(tau):
    return HLB * np.sqrt(np.cosh(2.0 * np.asarray(tau, float)))


def q_of(tau, nabs):
    return 2.0 * math.pi * nabs / hL(tau)          # physical momentum in units of h


def tau_exit(nabs, hub="h"):
    """q_n = 1 (momentum = asymptotic Hubble rate h); with hub='H' the instantaneous H = h tanh 2 tau is used."""
    c = (2.0 * math.pi * nabs / HLB) ** 2
    t = 0.5 * math.acosh(c)
    if hub == "H":
        for _ in range(50):
            t = 0.5 * math.acosh(c / math.tanh(2 * t) ** 2)
    return t


TAU1 = tau_exit(1.0)                       # exit of the lowest shell |n| = 1
TAU_T = 0.5 * math.acosh(1.0 / HLB ** 2)   # torus edge = Hubble radius (h L = 1)


def F_nu(nu):
    return 2.0 ** (nu - 1.5) * gamma(nu) / gamma(1.5)


def u_hankel(q, nabs, m2):
    """Bunch-Davies mode function for constant m2 (units h = 1), nu real (m2 <= 9/4)."""
    nu = math.sqrt(2.25 - m2)
    return 0.5 * math.sqrt(math.pi) * q ** 1.5 * hankel1(nu, q) / (2.0 * math.pi * nabs) ** 1.5


def shells(nmax2):
    """Shell table (|n|^2, multiplicity) for 0 < |n|^2 <= nmax2 (number of representations as a sum of 3 squares)."""
    N = int(math.isqrt(nmax2))
    a = np.arange(-N, N + 1)
    s2 = (a[:, None] ** 2 + a[None, :] ** 2).ravel()
    c2 = np.bincount(s2[s2 <= nmax2], minlength=nmax2 + 1)
    c3 = np.zeros(nmax2 + 1, dtype=np.int64)
    for c in range(-N, N + 1):
        k = c * c
        c3[k:] += c2[:nmax2 + 1 - k]
    c3[0] = 0
    v = np.nonzero(c3)[0]
    return v, c3[v]


def epstein(p, N=160):
    """Z_3(p) = sum' |n|^-p over Z^3: lattice sum inside the sphere |n| <= N plus the continuum tail."""
    v, c = shells(N * N)
    return float(np.sum(c * v.astype(float) ** (-0.5 * p))) + 4.0 * math.pi * N ** (3.0 - p) / (p - 3.0)


def integrate_mode(nabs, m2_of_tau, tau_i, tau_f, n_out=400, rtol=1e-9):
    """Vacuum mode function through horizon exit for time-dependent m2(tau): WKB start at tau_i (q >> 1)."""
    def Om2(t):
        return (2 * math.pi * nabs) ** 2 / (HLB ** 2 * math.cosh(2 * t)) + m2_of_tau(t)

    def rhs(t, z):
        return [z[1], -3.0 * math.tanh(2 * t) * z[1] - Om2(t) * z[0]]
    g = 3.0 * math.tanh(2 * tau_i)
    gp = 6.0 / math.cosh(2 * tau_i) ** 2
    W2 = Om2(tau_i) - 0.25 * g * g - 0.5 * gp
    W = math.sqrt(W2)
    eps = 1e-4
    Wp = (math.sqrt(Om2(tau_i + eps) - 0.25 * (3 * math.tanh(2 * (tau_i + eps))) ** 2) -
          math.sqrt(Om2(tau_i - eps) - 0.25 * (3 * math.tanh(2 * (tau_i - eps))) ** 2)) / (2 * eps)
    M = float(hL(tau_i)) ** 3
    u0 = 1.0 / math.sqrt(2.0 * W * M)
    du0 = (-1j * W - 0.5 * Wp / W - 0.5 * g) * u0
    ts = np.linspace(tau_i, tau_f, n_out)
    sol = solve_ivp(rhs, (tau_i, tau_f), [complex(u0), complex(du0)], method="DOP853", t_eval=ts, rtol=rtol,
                    atol=1e-14)
    return ts, sol.y[0], sol.y[1]


def main():
    out = dict(hLb=HLB, tau_T=TAU_T, N_T=0.5 * math.log(math.cosh(2 * TAU_T)), tau_1=TAU1,
               N_1=0.5 * math.log(math.cosh(2 * TAU1)), exit={}, xi={})
    v, c = shells(16)
    for n2, mult in zip(v, c):
        t = tau_exit(math.sqrt(n2))
        out["exit"][str(int(n2))] = dict(mult=int(mult), tau_exit=t, N_exit=0.5 * math.log(math.cosh(2 * t)))
    print("torus edge = Hubble radius: tau_T = %.4f (N = %.3f);  first shell exit tau_1 = %.4f (N = %.3f)" % (
        TAU_T, out["N_T"], TAU1, out["N_1"]))
    print("exit times tau_n (q_n = 1):", " ".join("%d:%.3f(x%d)" % (n2, tau_exit(math.sqrt(n2)), m)
                                                  for n2, m in zip(v, c)))
    # check of the numerical integrator against the Hankel solution (constant m2)
    for m2 in (0.84, -1.68):
        ts, u, du = integrate_mode(1.0, lambda t: m2, 3.8, 11.0)
        ex = np.array([u_hankel(float(2 * math.pi / hL(t)), 1.0, m2) for t in ts])
        print("integrator check m2=%+.2f: max rel dev |u| = %.2e" % (m2, np.max(np.abs(np.abs(u) / np.abs(ex) - 1))))
        out["integrator_check_m2_%+.2f" % m2] = float(np.max(np.abs(np.abs(u) / np.abs(ex) - 1)))
    # tables in xi
    VS, CS = shells(1200 * 1200)
    nabs = np.sqrt(VS.astype(float))
    taus = [7.617, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0]
    print("\n xi     12xi   nu_bulk decay  F_bulk sig_eq | kappa  nu_top  s_+    F_top  Z3(3+2s) sig_ref")
    for xi in (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.074, 0.08, 0.09, 0.10, 0.12, 0.14, 1.0 / 6):
        m2b = 12 * xi
        nub = math.sqrt(2.25 - m2b)
        Fb = F_nu(nub)
        dec = 1.5 - nub                                    # superhorizon decay exponent of the amplitude
        sig_eq = Fb / (2 * math.pi) / math.sqrt(3 - 2 * nub)
        kap = 24 * xi                                      # -V'' at the top of 6 xi y^2 - |lam| y^4/4
        nut = math.sqrt(2.25 + kap)
        sp = nut - 1.5
        Ft = F_nu(nut)
        Z = epstein(3 + 2 * sp)
        sig_ref = Ft / (4 * math.pi ** 1.5) * math.sqrt(Z)   # rms of the growing-mode field at tau_1, all shells
        row = dict(m2_bulk=m2b, nu_bulk=nub, decay_exp=dec, F_bulk=Fb, sigma_eq=sig_eq, kappa=kap, nu_top=nut,
                   s_plus=sp, s_minus=-1.5 - nut, F_top=Ft, Z3=Z, sigma_ref=sig_ref,
                   first_shell_frac=6.0 / Z, sig_bulk={}, sig_bulk_all={})
        for t in taus:
            q = 2 * math.pi * nabs / float(hL(t))
            sup = q < 1.0
            u2 = 0.25 * math.pi * q[sup] ** 3 * np.abs(hankel1(nub, q[sup])) ** 2 / (2 * math.pi * nabs[sup]) ** 3
            row["sig_bulk"]["%.3f" % t] = float(math.sqrt(np.sum(CS[sup] * u2))) if sup.any() else 0.0
        out["xi"]["%.4f" % xi] = row
        print(" %.4f %.3f  %.4f  %.4f %.4f %.4f | %.3f  %.4f  %.4f %.4f %7.3f  %.4f   bulk rms(tau=8,10,12,14): %s" % (
            xi, m2b, nub, dec, Fb, sig_eq, kap, nut, sp, Ft, Z, sig_ref,
            " ".join("%.4f" % row["sig_bulk"]["%.3f" % t] for t in (8.0, 10.0, 12.0, 14.0))))
    with open(os.path.join(E.RES, "modes_tables.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
