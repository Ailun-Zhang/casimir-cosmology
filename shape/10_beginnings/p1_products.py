# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p1_products.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p1: product solutions dS_2 x T^2 and dS_3 x S^1 of the leading model (constant V, flat-torus Casimir stress).

Units: M = 1 (reduced Planck mass), h = H_eff = 0.98949 * 6.116e-6 for the dimensional numbers; code units h = 1,
L_b = 1 elsewhere.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
out = {}
PI = np.pi
h_infl = 0.98949 * 6.1159966e-6          # H_eff of the A_s-calibrated plateau at phi_b (paper: 0.98949 h)
V = 3 * h_infl ** 2
F0 = 0.299897
Z0 = E.Z0_SM()
C_free = Z0 / PI ** 2
out["C_free"] = C_free
print("C_free = Z0/pi^2 = %.5f ; C_eff = %.5f ; L_b = %.2f (free %.2f)" %
      (C_free, (1 - F0) * C_free, ((1 - F0) * C_free / V) ** 0.25, (C_free / V) ** 0.25))

# ------------------------------------------------------------------ 1. coefficients
c2 = E.c2_SM()
c2_nog = E.c2_SM(wB=14.0)
c1 = E.c1_SM()
print("\n[1] c2 = %.6f (= 25 G; bosons 10 G, AA fermions 15 G); without graviton %.6f (= 73 G/3)" % (c2, c2_nog))
print("    per field: periodic boson (d=1) %.6f ; AA Weyl fermion %.6f ; (per real dof: %.4f, %.4f)" %
      (E.c2_SM(wB=1, wF=0), E.c2_SM(wB=0, wF=1), E.c2_SM(wB=1, wF=0) / 2, E.c2_SM(wB=0, wF=1) / 2))
print("    c1 = %.6f = (pi^2/45)(15 + 45*7/8)" % c1)
# other spin structures on the two short cycles (for comparison)
c2_AP = E.c2_SM(tw=(0.5, 0.0))
c2_PP = E.c2_SM(tw=(0.0, 0.0))
c1_P = E.c1_SM(antiperiodic=False)
print("    square T^2 with (A,P): c2 = %.4f ; (P,P): c2 = %.4f ; S^1 periodic: c1 = %.4f" % (c2_AP, c2_PP, c1_P))
out.update(c2=c2, c2_no_graviton=c2_nog, c1=c1, c2_AP_square=c2_AP, c2_PP=c2_PP, c1_P=c1_P)

# ------------------------------------------------------------------ 2. sizes and rates
mu = np.sqrt(2 * V)           # dS_2 rate: mu^2 = 2V/M^2 = 6 h^2
B0 = (c2 / V) ** 0.25
nu = np.sqrt(2 * V / 3)       # dS_3 rate: nu^2 = 2V/(3M^2) = 2 h^2
a0 = (3 * c1 / V) ** 0.25
print("\n[2] dS_2 x T^2: B0 = (c2/V)^(1/4) = %.2f /M, mu = sqrt(6) h = %.4f h, 1/mu = %.1f, 2 pi/mu = %.1f, "
      "2pi/(mu B0) = %.1f" % (B0, mu / h_infl, 1 / mu, 2 * PI / mu, 2 * PI / mu / B0))
print("    dS_3 x S^1: a0 = (3 c1/V)^(1/4) = %.2f /M, nu = sqrt(2) h = %.4f h ; rho_C = -V/3 there" % (a0, nu / h_infl))
print("    in units of L_b(f0=0.3) = 722.4: B0 = %.4f, a0 = %.4f ; time-symmetric slab size (c1/V)^(1/4) = %.4f" %
      (B0 / ((1 - F0) * C_free / V) ** 0.25, a0 / ((1 - F0) * C_free / V) ** 0.25,
       (c1 / V) ** 0.25 / ((1 - F0) * C_free / V) ** 0.25))
out.update(V=V, h=h_infl, mu=mu, B0=B0, nu=nu, a0=a0, ratio_Euclid=2 * PI / mu / B0)

# ------------------------------------------------------------------ 3. stress-tensor check on the three-torus
print("\n[3] T^3 Casimir stress for h = diag(B^2, B^2, A^2), A/B = r (free fields; units of |rho|):")
cd = E.CasDiag()
rows = []
for r in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 628.0):
    F, dF = cd(np.array([1.0, 1.0, r]))
    rho = -F
    p = F + dF                       # p_i = -rho - ... : p_i * pi^2 = F + dF/dln a_i  (see e9lib docstring)
    rows.append(dict(r=r, R=F / PI ** 2, px_over_rho=p[0] / abs(rho), pz_over_rho=p[2] / abs(rho),
                     nec_z=(rho + p[2]) / abs(rho)))
    print("    r=%7.1f  -rho B^4 = %.6f  p_x/|rho| = %+.6f  p_z/|rho| = %+.6f  (rho+p_z)/|rho| = %+.3e" %
          (r, F / PI ** 2, p[0] / abs(rho), p[2] / abs(rho), (rho + p[2]) / abs(rho)))
out["rod_stress"] = rows
print("    slab h = diag(a^2, b^2, b^2), b/a = r:")
rows = []
for r in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0):
    F, dF = cd(np.array([1.0, r, r]))
    rho = -F
    p = F + dF
    rows.append(dict(r=r, R=F / PI ** 2, pw_over_rho=p[0] / abs(rho), px_over_rho=p[1] / abs(rho)))
    print("    r=%7.1f  -rho a^4 = %.6f  p_short/|rho| = %+.6f  p_long/|rho| = %+.6f" %
          (r, F / PI ** 2, p[0] / abs(rho), p[1] / abs(rho)))
out["slab_stress"] = rows

# ------------------------------------------------------------------ 4. T^2 shape Hessian and stationary shapes
def c2_of(l_rect, s, **kw):
    return E.c2_SM(np.exp(l_rect), s, **kw)     # q = exp(l), geodesic length along the rectangular direction = l


d = 1e-3
H_rect = (c2_of(d, 0) - 2 * c2 + c2_of(-d, 0)) / d ** 2
H_rhom = (E.c2_SM(1.0, d) - 2 * c2 + E.c2_SM(1.0, -d)) / d ** 2
print("\n[4] T^2 shape Hessian at the AA square, per unit geodesic length l (hyperbolic metric): "
      "rect %.4f c2, rhombic %.4f c2, sum %.5f (trace identity: 2)" % (H_rect / c2, H_rhom / c2, (H_rect + H_rhom) / c2))
for nm, kw in (("periodic bosons only", dict(wB=1, wF=0)), ("AA fermions only", dict(wB=0, wF=1)),
               ("SM without graviton", dict(wB=14.0))):
    cc = E.c2_SM(**kw)
    hr = (E.c2_SM(np.exp(d), 0, **kw) - 2 * cc + E.c2_SM(np.exp(-d), 0, **kw)) / d ** 2 / cc
    hs = (E.c2_SM(1.0, d, **kw) - 2 * cc + E.c2_SM(1.0, -d, **kw)) / d ** 2 / cc
    print("    %-22s rect %.4f  rhombic %.4f ; late-time rate of the rectangular mode %.4f mu ; 4x: %.3f %.3f"
          % (nm, hr, hs, 0.5 * (-1 + np.sqrt(1 + 4 * hr)), 4 * hr, 4 * hs))
w2_rect = H_rect / c2          # omega^2/mu^2 for the geodesic coordinate
w2_rhom = H_rhom / c2
s_rect = 0.5 * (-1 + np.sqrt(1 + 4 * w2_rect))
print("    SM: mode eq.  l'' + H_a l' = (c2_ll/c2) mu^2 l ;  rect: omega^2 = %.4f mu^2, late-time rate %.4f mu = %.4f h"
      % (w2_rect, s_rect, s_rect * np.sqrt(6)))
print("        rhombic: omega^2 = %.4f mu^2 -> exponents mu(-1/2 +- i %.4f) (damped)" %
      (w2_rhom, 0.5 * np.sqrt(-(1 + 4 * w2_rhom))))
out.update(T2_hess_rect=w2_rect, T2_hess_rhombic=w2_rhom, rate_rect_over_mu=s_rect)

# stationary points of c2 over T^2 shapes for the AA twist: multi-start minimisation of |grad|^2 in (l, s)
def grad_c2(p):
    l, s = p
    e = 1e-4
    return np.array([(c2_of(l + e, s) - c2_of(l - e, s)) / (2 * e), (c2_of(l, s + e) - c2_of(l, s - e)) / (2 * e)])


rng = np.random.default_rng(3)
found = []
for _ in range(40):
    p0 = np.array([rng.uniform(-1.6, 1.6), rng.uniform(-1.2, 1.2)])
    res = minimize(lambda p: float(np.sum(grad_c2(p) ** 2)), p0, method="Nelder-Mead",
                   options=dict(xatol=1e-7, fatol=1e-12, maxiter=600))
    if res.fun < 1e-8:
        l, s = res.x
        found.append((round(float(c2_of(l, s)), 5), round(float(l), 4), round(float(s), 4)))
vals = sorted(set(f[0] for f in found))
print("    stationary points of c2 (AA twist) reached from 40 random starts: values", vals)
for v in vals:
    ex = [f for f in found if f[0] == v][:4]
    print("      c2 = %.5f at (l, s) e.g." % v, [(f[1], f[2]) for f in ex])
out["c2_stationary_values"] = vals

# ------------------------------------------------------------------ 5. instability of the static cycles
# (a) dS_2 x T^2 breathing mode: exact equation 2 b''/b + (b'/b)^2 = (V - c2/b^4)/M^2 ; linear: u'' = mu^2 u,
#     constraint 2 H_a u' = 2 mu^2 u  =>  u = u1 sinh(mu t) on a = P cosh(mu t).
# (b) dS_3 x S^1: u'' + 2 nu u' - 6 nu^2 u = 0  =>  s = nu(-1 +- sqrt 7)
sp = (-1 + np.sqrt(7)) * np.sqrt(2)
sm = (-1 - np.sqrt(7)) * np.sqrt(2)
print("\n[5] growth rates: dS_2 x T^2 area mode +-mu = +-%.4f h (constraint keeps only sinh(mu t)); "
      "rectangular mode %.4f h;  dS_3 x S^1 radius mode %+.4f h, %+.4f h" % (np.sqrt(6), s_rect * np.sqrt(6), sp, sm))
out.update(rate_T2_area_h=np.sqrt(6), rate_T2_rect_h=s_rect * np.sqrt(6), rate_S1_h=sp, rate_S1_decay_h=sm)

# nonlinear fate of the perturbed product solutions in the exact decompactified limits (code units h = 1: V/M^2 = 3)
# dS_2 x T^2:  variables (xa, xb, Ha, Hb);   kappa2 = c2/B0^4 = V:  rho_C = -3 (B0/b)^4, p_z = +3(B0/b)^4, p_x = -3(B0/b)^4
def rhs_rod(t, y):
    xa, xb, Ha, Hb = y
    q = 3.0 * np.exp(-4 * xb)            # b in units of B0
    tr = Ha + 2 * Hb
    return [Ha, Hb, -tr * Ha + 3.0 + q, -tr * Hb + 3.0 - q]


MU = np.sqrt(6.0)
print("    dS_2 x T^2, exit along u = u1 sinh(mu t) (b = B0(1+u)), a = P cosh(mu t):")
rows = []
for u1 in (1e-2, 1e-3, 1e-4, 1e-5, -1e-3):
    t_i = 0.0
    # data at t = 0: u = 0, u' = u1 mu, a = 1 (units of P), Ha from the constraint 2 Ha Hb + Hb^2 = 3 - 3 e^{-4xb} = 0
    # at t=0 the constraint degenerates (Hb != 0, rho = 0 => Ha = -Hb/2); start instead at mu t = 0.5 on the linear solution
    t1 = 0.5 / MU
    u = u1 * np.sinh(MU * t1)
    ud = u1 * MU * np.cosh(MU * t1)
    xb, Hb = np.log1p(u), ud / (1 + u)
    Ha = ((3.0 - 3.0 * np.exp(-4 * xb)) - Hb ** 2) / (2 * Hb)
    y0 = [np.log(np.cosh(MU * t1)), xb, Ha, Hb]

    def ev_c(t, y):
        return y[1] - np.log(0.2)
    ev_c.terminal = True

    def ev_b(t, y):
        return y[1] - np.log(30.0)
    ev_b.terminal = True
    sol = solve_ivp(rhs_rod, (t1, 60.0), y0, method="DOP853", rtol=1e-11, atol=1e-13, events=(ev_c, ev_b))
    ye = sol.y[:, -1]
    if len(sol.t_events[0]):
        print("      u1 = %+.0e : T^2 collapses at h t = %.3f (long cycle then %.3e P)" % (u1, sol.t[-1], np.exp(ye[0])))
        rows.append(dict(u1=u1, fate="collapse", t=float(sol.t[-1])))
    else:
        # frozen ratio: (a/P)/(b/B0) corrected for the residual shear ~ exp(-3t)
        Hm = (ye[2] + 2 * ye[3]) / 3
        lnr = (ye[0] + (ye[2] - Hm) / (3 * Hm)) - (ye[1] + (ye[3] - Hm) / (3 * Hm))
        print("      u1 = %+.0e : 3+1 inflation; frozen (a/b)/(P/B0) = %.4e ; times u1: %.4f ; exit at h t = %.2f, Ha=%.4f Hb=%.4f"
              % (u1, np.exp(lnr), np.exp(lnr) * u1, sol.t[-1], ye[2], ye[3]))
        rows.append(dict(u1=u1, fate="inflate3d", ratio_boost=float(np.exp(lnr)), t=float(sol.t[-1])))
out["rod_exit"] = rows

# dS_3 x S^1 in the decompactified limit: variables (xa, xb, Ha, Hb), a in units of a0: rho_C = -(1/3) 3 e^{-4xa} ...
# rho_C/M^2 = -e^{-4 xa} (= -V/3 at a = a0), p_short = 3 rho, p_long = -rho
def rhs_slab(t, y):
    xa, xb, Ha, Hb = y
    q = np.exp(-4 * xa)
    tr = Ha + 2 * Hb
    return [Ha, Hb, -tr * Ha + 3.0 - 3 * q, -tr * Hb + 3.0 + q]


print("    dS_3 x S^1 (flat slicing, b = b_i exp(nu t)), perturbation of the short cycle a = a0(1+u):")
rows = []
NU = np.sqrt(2.0)
for u0 in (1e-2, 1e-3, 1e-4, 1e-5, -1e-3):
    # start on the growing eigenvector: u' = s_+ u ; Hb from the constraint 2 Ha Hb + Hb^2 = 3 - e^{-4xa}
    xa, Ha = np.log1p(u0), sp * u0 / (1 + u0)
    rhs_c = 3.0 - np.exp(-4 * xa)
    Hb = -Ha + np.sqrt(Ha ** 2 + rhs_c)
    sol = solve_ivp(rhs_slab, (0, 60.0), [xa, 0.0, Ha, Hb], method="DOP853", rtol=1e-11, atol=1e-13,
                    events=(lambda t, y: y[0] - np.log(0.2), lambda t, y: y[0] - np.log(30.0)))
    ye = sol.y[:, -1]
    if ye[0] < 0:
        print("      u0 = %+.0e : short cycle collapses at h t = %.3f" % (u0, sol.t[-1]))
        rows.append(dict(u0=u0, fate="collapse", t=float(sol.t[-1])))
    else:
        Hm = (ye[2] + 2 * ye[3]) / 3
        lnr = (ye[1] + (ye[3] - Hm) / (3 * Hm)) - (ye[0] + (ye[2] - Hm) / (3 * Hm))
        print("      u0 = %+.0e : 3+1 inflation; frozen (b/a)/(b_i/a0) = %.4e ; times u0^(nu/s+): %.4f"
              % (u0, np.exp(lnr), np.exp(lnr) * abs(u0) ** (NU / sp)))
        rows.append(dict(u0=u0, fate="inflate3d", ratio_boost=float(np.exp(lnr))))
out["slab_exit"] = rows
out["slab_exit_exponent"] = NU / sp

# ------------------------------------------------------------------ 6. Euclidean action of S^2_+ x T^2
I_E = -2 * PI * np.sqrt(c2 / V)
print("\n[6] hemisphere S^2 x T^2: I_E = -2 pi M^2 sqrt(c2/V) = %.4e (c2 = 25 G); %.4e with c2 = 73G/3; "
      "%.4e with 0.70 c2(73/3)" % (I_E, -2 * PI * np.sqrt(c2_nog / V), -2 * PI * np.sqrt(0.7 * c2_nog / V)))
X = ((1 - F0) * C_free / V) ** 0.75 * h_infl
print("    compare: X = M^2 L_b^3 H_eff = %.1f ; 2 pi M^2 L_b^2 = %.3e ; S^4 hemisphere 12 pi^2 M^4/V = %.3e" %
      (X, 2 * PI * np.sqrt((1 - F0) * C_free / V), 12 * PI ** 2 / V))
out.update(I_E_hemisphere=I_E, X=X)
json.dump(out, open(os.path.join(HERE, "p1_products.json"), "w"), indent=1, default=float)
