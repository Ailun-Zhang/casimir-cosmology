# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p2_tetragonal.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p2: time-symmetric beginnings (K_ij = 0) along the tetragonal family G = exp(2 beta X_d2), i.e. edges
(a, a, c) with ln(c/a) = -sqrt(3/2) beta:  beta > 0 one edge shorter (slab side), beta < 0 one edge longer (rod side).
For each beta: size from the constraint, initial accelerations, fate on the (mirror-symmetric) branches, frozen shape.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
F0 = 0.299897
S32 = np.sqrt(1.5)
t00 = time.perf_counter()
out = {}


def run(model, beta, tmax=60.0):
    g = E.g_from_aspect(0.0, beta)
    y0 = model.turn_data(g)
    if y0 is None:
        return dict(beta=beta, fate="no_turn")
    a = np.exp(y0[:3])
    rho, p = model.stress(a)
    acc = 3.0 + p                       # (d^2 a_i/dt^2)/a_i at the turn, units h^2  [= (p_i - rho)/M^2]
    r = model.evolve(y0, tmax=tmax)
    rec = dict(beta=beta, ln_c_over_a0=-S32 * beta, a0=a.tolist(), acc=acc.tolist(), fate=r["fate"], t=r["t"])
    if r["fate"] == "inflate3d":
        xf = r["x_final"]
        rec["beta_final"] = E.aspect_from_g(xf)[1]
        rec["ln_c_over_a_final"] = float(xf[2] - xf[0])
    return rec


def bisect(model, lo, hi, tol=1e-7):
    """lo survives (inflate3d), hi does not."""
    while abs(hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        if run(model, mid)["fate"] == "inflate3d":
            lo = mid
        else:
            hi = mid
    return lo, hi


for f0, tag in ((F0, "f0=0.30"), (0.0, "free")):
    m = E.DiagModel(f0)
    print("\n================ %s ================" % tag)
    print("  beta    c/a(0)   a(0)    c(0)   acc_a   acc_c   fate        c/a final   beta_final/beta0")
    rows = []
    betas = [-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.2, -1.0, -0.8, -0.6, -0.5, -0.4, -0.3, -0.25, -0.2, -0.15,
             -0.1, -0.05, -0.02, 0.02, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0]
    for b in betas:
        rec = run(m, b)
        rows.append(rec)
        if rec["fate"] == "no_turn":
            print(" %+6.2f  no turning point (energy not negative)" % b)
            continue
        print(" %+6.2f  %8.3f  %.4f  %8.3f  %+.4f  %+.4f  %-10s %10s   %s" %
              (b, np.exp(rec["ln_c_over_a0"]), rec["a0"][0], rec["a0"][2], rec["acc"][0], rec["acc"][2], rec["fate"],
               ("%.4g" % np.exp(rec["ln_c_over_a_final"])) if "beta_final" in rec else "-",
               ("%.3f" % (rec["beta_final"] / b)) if "beta_final" in rec else "-"))
    out[tag] = dict(scan=rows)
    # boundaries of the surviving interval around the cube
    fates = [(r["beta"], r["fate"]) for r in rows]
    # slab side
    surv = [b for b, f in fates if b > 0 and f == "inflate3d"]
    dead = [b for b, f in fates if b > 0 and f != "inflate3d"]
    if surv and dead:
        lo, hi = bisect(m, max(surv), min(dead))
        rl = run(m, lo)
        print("  slab-side boundary: beta_c = %.7f  (c/a = %.5f at the turn); last survivor freezes at c/a = %.3e" %
              (lo, np.exp(-S32 * lo), np.exp(rl["ln_c_over_a_final"])))
        out[tag]["slab_boundary"] = lo
        # approach to the boundary: frozen ratio vs distance
        appr = []
        for dlt in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            rr = run(m, lo - dlt)
            appr.append((dlt, np.exp(rr["ln_c_over_a_final"]), rr["t"]))
        print("    approach (beta_c - beta, frozen c/a, exit time):", ["%.0e: %.3e, %.1f" % q for q in appr])
        k = np.polyfit(np.log([q[0] for q in appr[1:]]), np.log([q[1] for q in appr[1:]]), 1)[0]
        print("    slope dln(c/a)/dln(dist) = %.4f  (dS_3 x S^1 prediction +nu/s_+ = %.4f)" % (k, np.sqrt(2) / ((np.sqrt(7) - 1) * np.sqrt(2))))
        out[tag]["slab_approach"] = appr
        out[tag]["slab_slope"] = k
    # rod side
    surv = [b for b, f in fates if b < 0 and f == "inflate3d"]
    dead = [b for b, f in fates if b < 0 and f == "collapse"]
    if surv and dead and min(surv) > max(dead):
        lo, hi = bisect(m, min(surv), max(dead))
        rl = run(m, lo)
        print("  rod-side boundary: beta_c = %.7f  (c/a = %.5f at the turn); last survivor freezes at c/a = %.3e" %
              (lo, np.exp(-S32 * lo), np.exp(rl["ln_c_over_a_final"])))
        out[tag]["rod_boundary"] = lo
        appr = []
        for dlt in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            rr = run(m, lo + dlt)
            appr.append((dlt, np.exp(rr["ln_c_over_a_final"]), rr["t"]))
        print("    approach (beta - beta_c, frozen c/a, exit time):", ["%.0e: %.3e, %.1f" % q for q in appr])
        k = np.polyfit(np.log([q[0] for q in appr[1:]]), np.log([q[1] for q in appr[1:]]), 1)[0]
        print("    slope dln(c/a)/dln(dist) = %.4f  (dS_2 x T^2 prediction -1)" % k)
        out[tag]["rod_approach"] = appr
        out[tag]["rod_slope"] = k
    else:
        print("  rod side: no collapse found for beta in [%.1f, 0): surviving = %s" %
              (min(betas), [b for b, f in fates if b < 0 and f == "inflate3d"]))
print("\nwall %.1f s" % (time.perf_counter() - t00))
json.dump(out, open(os.path.join(HERE, "p2_tetragonal.json"), "w"), indent=1, default=float)
