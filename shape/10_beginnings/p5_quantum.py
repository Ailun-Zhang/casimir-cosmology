# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p5_quantum.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p5: two-branch survival of time-symmetric Gaussian shape states whose mean shape is displaced from the cube
(Standard Model, f0 = 0.30, aspect plane).

State at the turn: real Gaussian in the two aspect modes, mean beta_c, Var beta = s_* = (m12/m11) delta (optimal
width), Var Pi = delta^2/s_*, [beta, Pi] = 2 i delta, delta = sqrt2/(3X), X = 2282.5.  For this state the outgoing
linear amplitudes X_+- = m11 beta_0 +- m12 Pi_0 on the two branches are independent, each N(m11 beta_c, sigma_floor^2).

 (a) shortcut (no trajectories): P_2 = P(X in D)^2 with the region D of E2 (fate as a function of the outgoing linear
     amplitude; file A_fatemap.csv, read only).  Valid where the fate depends on X only (body of D, slab side).
 (b) direct truncated-Wigner sampling with the nonlinear equations (paired mirror draws Pi -> -Pi), on the rod axis
     where (a) is not reliable, plus one check of (a) on the slab axis.
    python -I p5_quantum.py [procs]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
ROOT = None  # package: the research tree is not shipped
F0 = 0.299897
M11, M12 = 10.5542, 2.46848
DELTA = np.sqrt(2) / (3 * 2282.5)
S_OPT = M12 / M11 * DELTA
SIGF = np.sqrt(2 * M11 * M12 * DELTA)
C32 = 3 / 2 ** 1.5
XDd, XD2d = np.diag(E.XD), np.diag(E.XD2)
_M = {}


def model():
    if "m" not in _M:
        _M["m"] = E.DiagModel(F0)
    return _M["m"]


def y0_from(beta, Pi):
    """Turning-point data (mean H = 0) for aspect amplitudes beta (2) and momenta Pi (2)."""
    m = model()
    g = beta[0] * XDd + beta[1] * XD2d
    F, _ = m.cas(np.exp(g))
    zeta = (F - m.f0 * m.Z0) / m.N
    s0 = C32 ** 2 * float(Pi @ Pi)
    u = np.sqrt(zeta)                       # u = L^2 : u^2 + (s0/6)/u = zeta
    for _ in range(100):
        f = u * u + (s0 / 6) / u - zeta
        du = f / (2 * u - (s0 / 6) / u ** 2)
        u -= du
        if abs(du) < 1e-15 * u:
            break
    L = np.sqrt(u)
    H = C32 * (Pi[0] * XDd + Pi[1] * XD2d) / L ** 3
    return np.concatenate((g + np.log(L), H))


def pair(args):
    beta, Pi = np.array(args[0]), np.array(args[1])
    m = model()
    out = []
    for sgn in (1.0, -1.0):
        r = m.evolve(y0_from(beta, sgn * Pi), tmax=40.0, settle=False)
        out.append(r["fate"] == "inflate3d")
    return out


def load_D():
    d = np.genfromtxt(str(WP.find_archived("v13/E2_survival_bound/A_fatemap.csv")),
                      delimiter=",", names=True)
    th = np.radians(d["theta_deg_from_plus_d"])
    R = d["a_crit"]
    th = np.concatenate((th, [2 * np.pi]))
    R = np.concatenate((R, [R[0]]))
    return th, R


def in_D(X, th, R):
    ang = np.mod(np.arctan2(X[:, 1], X[:, 0]), 2 * np.pi)
    return np.hypot(X[:, 0], X[:, 1]) < np.interp(ang, th, R)


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.perf_counter()
    out = dict(delta=DELTA, s_opt=S_OPT, sigma_floor=SIGF, beta_rms=np.sqrt(S_OPT), Pi_rms=DELTA / np.sqrt(S_OPT))
    print("delta = %.4e, optimal Var beta = %.4e (rms %.5f), sigma_floor = %.5f" % (DELTA, S_OPT, np.sqrt(S_OPT), SIGF))
    # ---------------- (a) shortcut with the E2 region D
    th, R = load_D()
    rng = np.random.default_rng(20261201)
    Z = rng.standard_normal((400000, 2)) * SIGF
    print("\n(a) P_2 = P(X in D)^2 for a time-symmetric Gaussian of optimal width centred at beta_c = rho (cos th, sin th):")
    rows = []
    for name, thc in (("slab axis (+d2, 90 deg)", 90.0), ("between (60 deg)", 60.0), ("45 deg", 45.0), ("rod axis (30 deg) [shortcut not valid]", 30.0)):
        u = np.array([np.cos(np.radians(thc)), np.sin(np.radians(thc))])
        line = []
        for rho in (0.0, 0.02, 0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08, 0.10, 0.15):
            P1 = float(np.mean(in_D(Z + M11 * rho * u, th, R)))
            line.append((rho, P1 * P1))
        rows.append(dict(direction=name, th=thc, P2=line))
        # thresholds
        rr = np.array([q[0] for q in line])
        pp = np.array([q[1] for q in line])
        def thr(level):
            for i in range(len(rr) - 1):
                if pp[i] >= level > pp[i + 1]:
                    return rr[i] + (pp[i] - level) / (pp[i] - pp[i + 1]) * (rr[i + 1] - rr[i])
            return float("nan")
        print("  %-40s " % name + " ".join("%.3f:%.3f" % q for q in line))
        print("  %-40s 99%%: rho <= %.4f ; 90%%: rho <= %.4f ; 50%%: rho <= %.4f" % ("", thr(0.99), thr(0.90), thr(0.50)))
        rows[-1].update(rho99=thr(0.99), rho90=thr(0.90), rho50=thr(0.50))
    out["shortcut"] = rows
    # ---------------- (b) direct sampling
    centres = [("cube", 0.0, 32), ("slab axis", +0.055, 96), ("rod axis", -0.10, 80), ("rod axis", -0.15, 80),
               ("rod axis", -0.20, 80), ("rod axis", -0.25, 80), ("rod axis", -0.30, 80)]
    print("\n(b) direct truncated-Wigner sampling (nonlinear evolution, paired mirror draws):")
    res = []
    with Pool(procs) as pool:
        for name, bd2, N in centres:
            rg = np.random.default_rng(1000 + int(round(abs(bd2) * 1000)) + (7 if bd2 > 0 else 0))
            b = np.array([0.0, bd2]) + np.sqrt(S_OPT) * rg.standard_normal((N, 2))
            P = DELTA / np.sqrt(S_OPT) * rg.standard_normal((N, 2))
            fl = np.array(pool.map(pair, [(b[i].tolist(), P[i].tolist()) for i in range(N)], chunksize=4))
            s_plus, s_minus, s2 = fl[:, 0].mean(), fl[:, 1].mean(), (fl[:, 0] & fl[:, 1]).mean()
            k = int((fl[:, 0] & fl[:, 1]).sum())
            # Wilson 95 % interval
            z = 1.96
            c = (k + z * z / 2) / (N + z * z)
            hw = z * np.sqrt(k * (N - k) / N + z * z / 4) / (N + z * z)
            # shortcut prediction at this centre (for comparison)
            P1 = float(np.mean(in_D(Z + M11 * np.array([0.0, bd2]), th, R)))
            print("  %-10s beta_d2 = %+.3f  (c/a = %.3f at the turn)  N = %3d  S_+ = %.3f  S_- = %.3f  S_2 = %.3f  [%.3f, %.3f]"
                  "   shortcut P(X in D)^2 = %.3f" % (name, bd2, np.exp(-np.sqrt(1.5) * bd2), N, s_plus, s_minus, s2, c - hw, c + hw, P1 * P1))
            res.append(dict(name=name, beta_d2=bd2, N=N, S_plus=s_plus, S_minus=s_minus, S2=s2, lo=c - hw, hi=c + hw,
                            shortcut=P1 * P1))
            out["direct"] = res
            json.dump(out, open(os.path.join(HERE, "p5_quantum.json"), "w"), indent=1, default=float)
    print("wall %.1f s" % (time.perf_counter() - t0))
