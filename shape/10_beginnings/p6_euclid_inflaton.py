# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p6_euclid_inflaton.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p6: (a) Euclidean caps D^2 x T^2 with the R^2 x T^2 Casimir stress: scan of the tip value b0 = B(0)/B_0;
        (b) effect of the rolling plateau inflaton on elongated time-symmetric beginnings (rod limit, free fields);
        (c) uncertainty numbers for the modes of dS_2 x T^2.
Units in (a): rho in units of 1/sqrt(V) (M = 1), B in units of B_0 = (c2/V)^(1/4), f = circumference of the capped circle
in units of 1/sqrt(V).  Equations (Euclidean Einstein equations, T^rho_rho = T^theta_theta = +c2/B^4 = -T^y_y):
    2 B''/B + (B'/B)^2 = -1 + 1/B^4 ,      f''/f + B''/B + f'B'/(fB) = -1 - 1/B^4 ,
    constraint (B'/B)^2 + 2 f'B'/(fB) = -1 + 1/B^4 .
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.integrate import solve_ivp
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
out = {}
PI = np.pi

# ------------------------------------------------------------------ (a) Euclidean caps
def cap(b0):
    eps = 1e-6
    b2 = 0.5 * b0 * (-1.0 + 1.0 / b0 ** 4)
    f3 = -0.5 - 1.5 / b0 ** 4

    def rhs(r, y):
        b, bp, F, Fp = y
        bpp = 0.5 * b * (-1.0 + 1.0 / b ** 4 - (bp / b) ** 2)
        Fpp = F * (-1.0 - 1.0 / b ** 4 - bpp / b) - Fp * bp / b
        return [bp, bpp, Fp, Fpp]

    def ev_fp(r, y):
        return y[3]
    ev_fp.direction = -1

    def ev_f0(r, y):
        return y[2] - 1e-7
    ev_f0.terminal = True
    ev_f0.direction = -1
    y0 = [b0 + 0.5 * b2 * eps ** 2, b2 * eps, 2 * PI * eps * (1 + f3 * eps ** 2 / 6), 2 * PI * (1 + 0.5 * f3 * eps ** 2)]
    sol = solve_ivp(rhs, (eps, 40.0), y0, method="DOP853", rtol=1e-11, atol=1e-13, events=(ev_fp, ev_f0), max_step=0.01)
    rec = dict(b0=b0)
    if len(sol.t_events[0]):
        ye = sol.y_events[0][0]
        rec.update(r_eq=float(sol.t_events[0][0]), B_eq=float(ye[0]), dlnB_eq=float(ye[1] / ye[0]), f_eq=float(ye[2]))
    if len(sol.t_events[1]):
        ye = sol.y_events[1][0]
        rec.update(r_end=float(sol.t_events[1][0]), B_end=float(ye[0]), dlnB_end=float(ye[1] / ye[0]), fp_end=float(ye[3]))
    return rec


print("(a) Euclidean caps from a smooth tip, b0 = B(0)/B_0 (lengths along rho in units 1/sqrt(V)):")
print("   b0     rho(f'=0)  B/B_0   B'/B at f'=0   f_max     | second zero of f: rho_end   B_end/B_0  B'/B     f'(end)/(2pi)")
rows = []
for b0 in (0.3, 0.5, 0.7, 0.9, 0.99, 1.0, 1.01, 1.1, 1.3, 1.6, 2.0, 3.0):
    r = cap(b0)
    rows.append(r)
    print("  %5.2f  %8.5f  %7.4f  %+10.5f   %8.5f  | %9.5f  %9.5f  %+9.2e  %+8.5f" %
          (b0, r.get("r_eq", np.nan), r.get("B_eq", np.nan), r.get("dlnB_eq", np.nan), r.get("f_eq", np.nan),
           r.get("r_end", np.nan), r.get("B_end", np.nan), r.get("dlnB_end", np.nan), r.get("fp_end", np.nan) / (2 * PI)))
out["caps"] = rows
print("   b0 = 1: rho_eq = pi/(2 sqrt2) = %.5f, f_max = 2 pi/sqrt2 = %.5f (hemisphere of radius 1/sqrt(2V))" %
      (PI / (2 * np.sqrt(2)), 2 * PI / np.sqrt(2)))

# ------------------------------------------------------------------ (b) rolling inflaton, rod limit
C2 = E.c2_SM()
K = 5 * PI / C2                     # coefficient of the finite-length boson term relative to c2
S23 = np.sqrt(2.0 / 3.0)


def make(phi_b):
    fb = (1 - np.exp(-S23 * phi_b)) ** 2

    def Vf(phi):
        e = np.exp(-S23 * phi)
        return 3.0 * (1 - e) ** 2 / fb, 3.0 * 2 * (1 - e) * S23 * e / fb
    return Vf


def rod_fate(r0, phi_b, rolling=True, zm=0.0):
    """Time-symmetric data: a = r0 b, K = 0, phidot = 0; b in units of B_0 (code units h = 1 at phi_b)."""
    Vf = make(phi_b)

    def rhs(t, y):
        xa, xb, Ha, Hb, phi, dphi = y
        a, b = np.exp(xa), np.exp(xb)
        V, dV = Vf(phi) if rolling else (3.0, 0.0)
        q = 3.0 / b ** 4
        k = 3.0 * K / (a * a * b * b)
        tr = Ha + 2 * Hb
        return [Ha, Hb, -tr * Ha + V + q - k, -tr * Hb + V - q, dphi, (-tr * dphi - dV) if rolling else 0.0]
    b0 = (1 + K / r0 ** 2) ** 0.25
    y0 = [np.log(r0 * b0), np.log(b0), 0.0, 0.0, phi_b, 0.0]
    sol = solve_ivp(rhs, (0, 80.0), y0, method="DOP853", rtol=1e-11, atol=1e-13,
                    events=(lambda t, y: y[1] - np.log(0.3), lambda t, y: y[1] - np.log(20.0)))
    for e in sol.events if hasattr(sol, "events") else ():
        pass
    return "collapse" if sol.y[1, -1] < 0 else "inflate3d", float(sol.t[-1])


print("\n(b) rod limit with the rolling plateau inflaton (free fields; V(phi) Starobinsky, time-symmetric data):")
rows = []
for phi_b in (5.5794, 6.5, 7.5):
    e = np.exp(-S23 * phi_b)
    epsV = (4.0 / 3.0) * e ** 2 / (1 - e) ** 2
    lo, hi = 2.0, 1e5
    if rod_fate(hi, phi_b)[0] == "inflate3d":
        rc = np.inf
    else:
        while hi / lo > 1.002:
            mid = np.sqrt(lo * hi)
            if rod_fate(mid, phi_b)[0] == "inflate3d":
                lo = mid
            else:
                hi = mid
        rc = lo
    est = np.sqrt((PI / 2) * K / 4 / ((PI / 2 - 1) / 4 * epsV))
    print("   phi_b = %.4f  eps_V = %.3e : T^2 inflates for r0 < r_c = %.1f, collapses beyond (linear estimate %.1f)"
          % (phi_b, epsV, rc, est))
    rows.append(dict(phi_b=phi_b, epsV=epsV, r_c=rc, r_c_linear=est))
print("   check without rolling: r0 = 1e4 ->", rod_fate(1e4, 5.5794, rolling=False)[0])
out["rolling"] = rows

# ------------------------------------------------------------------ (c) quantum numbers of the dS_2 x T^2 modes
h = 0.98949 * 6.1159966e-6
V = 3 * h * h
mu = np.sqrt(2 * V)
B0 = (C2 / V) ** 0.25
w2 = 4.4509
kap = M2B2mu = B0 ** 2 * mu
print("\n(c) M^2 B0^2 mu = %.4f ;  [P, u1] uncertainty: dP du1 >= 1/(4 M^2 B0^2 mu) = %.4f (P in Planck lengths)" %
      (M2B2mu, 1 / (4 * M2B2mu)))
for r0 in (5.0, 20.0, 100.0, 2 * PI / mu / B0):
    P = r0 * B0
    sig_gam = 1.0 / np.sqrt(4 * M2B2mu * P * np.sqrt(w2))        # natural width of gamma, b_x/b_y = exp(2 gamma)
    eps_g = (PI / 2) * (K / 4) / r0 ** 2                          # growing amplitude of the area mode (free, const V)
    half = 0.88 * eps_g ** 1.668                                   # classical half-width of the surviving set in gamma (fit)
    print("   r0 = %7.1f : P = %.3e, sigma_gamma = %.2e, push eps_g = %.2e, classical half-width in gamma = %.1e, ratio %.1e"
          % (r0, P, sig_gam, eps_g, half, half / sig_gam))
out["quantum_rod"] = dict(M2B2mu=M2B2mu)
json.dump(out, open(os.path.join(HERE, "p6_euclid_inflaton.json"), "w"), indent=1, default=float)
