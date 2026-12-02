# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p7_edge_checks.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p7: (a) the histories on the boundary of the surviving set linger at the product solutions (direct check of the
plateau values against dS_3 x S^1 and dS_2 x T^2); (b) five-dimensional neighbourhood of the cube: random
time-symmetric shapes G = exp(2 sum beta_A X_A) on a shell, fate against the aspect-plane boundary of p3.
Standard Model, f0 = 0.30, units h = 1, L_b = 1.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
F0 = 0.299897
out = {}
m = E.DiagModel(F0, rtol=1e-11, atol=1e-13)
p2 = json.load(open(os.path.join(HERE, "p2_tetragonal.json")))["f0=0.30"]
N = m.N
c1, c2 = E.c1_SM(), E.c2_SM()
a0_pred = (3 * np.pi ** 2 * c1 / N) ** 0.25
B0_pred = (np.pi ** 2 * c2 / N) ** 0.25
print("(a) predicted static sizes in units of L_b: dS_3 x S^1 a0 = %.5f (H_long = sqrt2 = 1.41421); "
      "dS_2 x T^2 B0 = %.5f (H_long = sqrt6 = 2.44949)" % (a0_pred, B0_pred))
for name, beta, short_idx, long_idx in (("slab boundary", p2["slab_boundary"] - 1e-6, 2, 0),
                                        ("rod boundary", p2["rod_boundary"] + 1e-6, 0, 2)):
    y0 = m.turn_data(E.g_from_aspect(0.0, beta))
    m._lam = None
    sol = solve_ivp(m.rhs, (0, 6.0), y0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.2)
    rows = []
    for t in (2.0, 3.0, 4.0, 5.0, 6.0):
        y = sol.sol(t)
        rows.append((t, float(np.exp(y[short_idx])), float(y[3 + short_idx]), float(y[3 + long_idx]),
                     float(np.exp(y[long_idx] - y[short_idx]))))
    print("  %s (beta_d2 = %+.7f):" % (name, beta))
    for r in rows:
        print("     h t = %.1f : short edge = %.5f L_b, H_short = %+.5f, H_long = %.5f, long/short = %.3e" % r)
    out[name] = rows

# (b) 5D shell around the cube
p3 = json.load(open(os.path.join(HERE, "p3_aspect_map.json")))
rays = sorted([r for r in p3["rays"] if abs(r["f0"] - F0) < 1e-9], key=lambda r: r["th"])
th_tab = np.array([r["th"] for r in rays])
rho_tab = np.array([r["rho_c"] for r in rays])


def rho_c(theta_deg):
    """Boundary radius in the aspect plane from p3, using the D3 symmetry (fundamental wedge 30..90 deg)."""
    t = np.mod(theta_deg - 30.0, 120.0)
    t = t if t <= 60.0 else 120.0 - t
    return float(np.interp(30.0 + t, th_tab, rho_tab))


mf = E.FullModel(F0)
rng = np.random.default_rng(77)
agree = 0
rows = []
n_pts = 36
for i in range(n_pts):
    v = rng.standard_normal(5)
    v *= 0.11 / np.linalg.norm(v)
    G = expm(2 * np.einsum("a,aij->ij", v, E.BASIS))
    r = mf.evolve(mf.turn_data(G), tmax=40.0)
    rho_a = float(np.hypot(v[0], v[1]))
    th = float(np.degrees(np.arctan2(v[1], v[0])))
    pred = rho_a < rho_c(th)
    ok = (r["fate"] == "inflate3d")
    agree += int(pred == ok)
    rows.append(dict(beta=v.tolist(), rho_aspect=rho_a, th=th, margin=rho_a / rho_c(th), fate=r["fate"]))
print("\n(b) %d random time-symmetric shapes with |beta| = 0.11 in five dimensions: fate agrees with "
      "'aspect part inside the p3 boundary' in %d cases" % (n_pts, agree))
bad = [q for q in rows if (q["margin"] < 1) != (q["fate"] == "inflate3d")]
for q in bad:
    print("    mismatch: aspect radius / boundary = %.3f, fate %s, angle part %.3f" %
          (q["margin"], q["fate"], np.linalg.norm(q["beta"][2:])))
print("    survivors: %d ; margins of survivors up to %.3f ; margins of non-survivors from %.3f" %
      (sum(q["fate"] == "inflate3d" for q in rows), max([q["margin"] for q in rows if q["fate"] == "inflate3d"] + [0]),
       min([q["margin"] for q in rows if q["fate"] != "inflate3d"] + [9])))
out["shell"] = rows
json.dump(out, open(os.path.join(HERE, "p7_edge_checks.json"), "w"), indent=1, default=float)
