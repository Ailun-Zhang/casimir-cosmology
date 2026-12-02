# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/cd_analysis.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""Tasks A (summary), C (thresholds) and D (Gaussian ensemble vs X in D), plus a draw-by-draw test of
"survival iff X in D" on the archived production draws (C153 run02, read-only from the release package).

    python cd_analysis.py      -> RES/results.json, RES/A_fatemap.csv, RES/C_thresholds.csv, RES/D_gaussian.csv,
                                  RES/D_archived_draws.csv
"""
import os, sys, json, zipfile, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import brentq
import e2lib as E
from b_eigen import load_D, make_Rfun

RES = E.RES
SF2 = E.SIG_FLOOR2
SF = math.sqrt(SF2)
ZIP = os.path.join(os.path.dirname(HERE), "02_realtime_theorem", "expected", "r3", "shape_hardening", "run02",
                   "draws.zip")  # package: archived draws of shape/02
S2_ARCH = {0.20: 0.9990, 0.25: 0.9868, 0.30: 0.9604, 0.35: 0.9087, 0.5: 0.609, 1.0: 0.152}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def in_D(Rf, x):
    x = np.atleast_2d(x)
    r = np.hypot(x[:, 0], x[:, 1])
    th = np.mod(np.arctan2(x[:, 1], x[:, 0]), 2 * np.pi)
    return r < Rf(th)


def gauss_P(Rf, v, n=20000):
    th = 2 * np.pi * (np.arange(n) + 0.5) / n
    return float(np.mean(1 - np.exp(-Rf(th) ** 2 / (2 * v))))


def main():
    out = {}
    # ---------------- A summary
    th, R = load_D(refine=True)              # 48 directions + cusp refinement (D3 images)
    Rs, Rl = make_Rfun(th, R, "linear"), make_Rfun(th, R, "spline")   # Rs: main (piecewise linear), Rl: spline
    th48, R48 = load_D(refine=False)
    tt = np.linspace(0, 2 * np.pi, 20001)
    area_s = 0.5 * np.trapezoid(Rs(tt) ** 2, tt)
    area_l = 0.5 * np.trapezoid(Rl(tt) ** 2, tt)
    # area from every second direction (angular convergence)
    Rh = make_Rfun(th48, R48, "linear")       # without the cusp refinement
    area_h = 0.5 * np.trapezoid(Rh(tt) ** 2, tt)
    deg = np.degrees(th48)
    R_all, th_all = R, th
    R = R48
    # D3 symmetry: rotations by 120 deg and reflection about the d2 axis (theta -> 180 - theta)
    n = len(th48)
    k120 = n // 3
    rot = [float(np.max(np.abs(R - np.roll(R, k120 * j)) / R)) for j in (1, 2)]
    refl_idx = [(n // 2 - k) % n for k in range(n)]            # theta -> pi - theta
    refl = float(np.max(np.abs(R - R[refl_idx]) / R))
    inv = float(np.max(np.abs(R - np.roll(R, n // 2)) / R))     # theta -> theta + pi (NOT a symmetry of E)
    brk = []
    for p in sorted((RES / "fatemap" / "bisect").glob("dir_*.json")):
        d = json.loads(p.read_text())["result"]
        brk.append(d["hi"] / d["lo"] - 1)
    ntraj = sum(json.loads(p.read_text())["result"]["n_traj"] for p in (RES / "fatemap" / "bisect").glob("dir_*.json"))
    rt = [r["runtime_s"] for p in (RES / "fatemap" / "bisect").glob("dir_*.json")
          for r in json.loads(p.read_text())["result"]["log"]]
    out["A"] = {"n_directions": n, "theta_deg": deg.tolist(), "a_crit": R.tolist(),
                "a_crit_over_sigma_floor": (R / SF).tolist(),
                "max": float(R.max()), "theta_max_deg": float(deg[R.argmax()]), "min": float(R.min()),
                "theta_min_deg": float(deg[R.argmin()]), "area_main_linear_refined": float(area_s), "area_spline_refined": float(area_l),
                "area_48dir_linear_unrefined": float(area_h), "theta_all_deg": np.degrees(th_all).tolist(),
                "a_crit_all": R_all.tolist(), "area_over_sigma_floor2": float(area_s / SF2),
                "sym_rot120_maxrel": rot, "sym_reflection_d2axis_maxrel": refl, "inversion_maxrel": inv,
                "bisection_final_rel_width_max": float(max(brk)), "n_traj_bisect": ntraj,
                "runtime_per_traj_s": {"mean": float(np.mean(rt)), "median": float(np.median(rt)),
                                       "max": float(np.max(rt))}}
    with open(RES / "A_fatemap.csv", "w") as f:
        f.write("theta_deg_from_plus_d,a_crit,a_crit_over_sigma_floor,lo_survives,hi_dies\n")
        for p in sorted((RES / "fatemap" / "bisect").glob("dir_*.json")):
            d = json.loads(p.read_text())
            r = d["result"]
            f.write("%.2f,%.6f,%.4f,%.6f,%.6f\n" % (math.degrees(d["spec"]["theta"]), r["a_crit"], r["a_crit"] / SF,
                                                     r["lo"], r["hi"]))
    # convergence and dependence stages
    for stage in ("conv", "dep"):
        rows = []
        for p in sorted((RES / "fatemap" / stage).glob("*.json")):
            d = json.loads(p.read_text())
            rr = d["result"]
            rng = rr.get("a_crit_range", [rr.get("lo"), rr.get("hi")])
            rows.append(dict(name=d["spec"]["name"], theta_deg=math.degrees(d["spec"]["theta"]),
                             a_ref=d["spec"]["a_ref"], a_crit=rr["a_crit"], flip=rr.get("flip", True),
                             shift_lo=rng[0] / d["spec"]["a_ref"] - 1, shift_hi=rng[1] / d["spec"]["a_ref"] - 1))
        out["A_" + stage] = rows
        if rows:
            with open(RES / ("A_%s.csv" % stage), "w") as f:
                f.write("name,theta_deg,a_crit_ref_beta_minus_0,fate_changed_within_3pct,a_crit_lo,a_crit_hi,rel_shift_lo,rel_shift_hi\n")
                for r in rows:
                    f.write("%s,%.3f,%.6f,%s,%.6f,%.6f,%+.4f,%+.4f\n" % (r["name"], r["theta_deg"], r["a_ref"], r["flip"],
                            r["a_ref"] * (1 + r["shift_lo"]), r["a_ref"] * (1 + r["shift_hi"]), r["shift_lo"], r["shift_hi"]))
    # ---------------- B table + C thresholds
    B = json.loads((RES / "B_lambda0.json").read_text())
    rows = [r for r in B["rows"] if r["variant"] == "main" and r["method"] == "panels2d"]
    for r in json.loads((RES / "B_lowG.json").read_text()):          # full 2D solve at small G (b_lowG.py)
        rows.append(dict(G=r["G"], B=r["B"], lam0=r["lam0"], method="panels2d_lowG",
                         dlam=abs(r["lam0"] - r["lam0_coarse"])))
    rows.append(dict(G=1.0, B=1.0, lam0=1.0, method="limit: lam0 >= inscribed-disk value 1 - 1e-12", dlam=0.0))
    Gs = np.array([r["G"] for r in rows])
    Bv = np.array([r["B"] for r in rows])
    o = np.argsort(Gs)
    Gs, Bv = Gs[o], Bv[o]
    lin = {r["G"]: r for r in B["rows"] if r["variant"] == "unrefined48"}
    out["B_table"] = [dict(G=float(g), B=float(b), lam0=float(r["lam0"]), method=r["method"], dlam=r["dlam"])
                      for g, b, r in zip(Gs, Bv, [rows[i] for i in o])]
    out["B_interp_check"] = [dict(G=g, B_unrefined48=r["B"], B_main=float(np.interp(np.log(g), np.log(Gs), Bv)))
                             for g, r in sorted(lin.items())]

    def B_of_G(g):
        return float(np.interp(np.log(g), np.log(Gs), Bv))
    taus = np.linspace(0.0, 1.2, 241)
    Gt = np.array([E.G_of(t) if t > 0 else 1.0 for t in taus])
    out["G_check"] = {str(t): E.G_of(t) for t in (0.1, 0.25, 0.5, 1.0)}
    thr = {}
    for lev, sc in ((0.99, 1.0), (0.90, 1.0), (0.50, 1.0), (0.99, 1.05), (0.90, 1.05)):
        # sc = 1.05: D enlarged by 5 % (largest outward shift in the beta_- / angle-mode test) <=> G -> G / 1.05^2
        f = lambda t: B_of_G(max(E.G_of(t), 1.0) / sc ** 2) - lev
        if f(1e-6) < 0:
            thr["%s_D_x%.2f" % (lev, sc)] = "B < level already at t_x = 0"
        elif f(1.2) > 0:
            thr["%s_D_x%.2f" % (lev, sc)] = ("B >= %.2f for all h|t_x| <= 1.2 (B >= 1/2 identically)" % lev)
        else:
            t = brentq(f, 1e-6, 1.2, xtol=1e-5)
            thr["%s_D_x%.2f" % (lev, sc)] = {"tx": t, "G": E.G_of(t)}
    out["C_thresholds"] = thr
    out["C_gaussian_thresholds"] = {"0.99": 0.237, "0.90": 0.355, "0.50": 0.631}
    # ---------------- D: Gaussian P(X in D) and bound comparison
    drows = []
    for t, s2 in sorted(S2_ARCH.items()):
        g = E.G_of(t)
        v = g * SF2
        drows.append(dict(tx=t, G=g, sigma_X=math.sqrt(v), P_XinD_main=gauss_P(Rs, v), P_XinD_spline=gauss_P(Rl, v), P_XinD_unrefined=gauss_P(Rh, v),
                          S2_archived=s2, B=B_of_G(g), B_D105=B_of_G(max(g / 1.05 ** 2, 1.0)), bound_ok=bool(B_of_G(g) >= s2)))
    out["D_gaussian"] = drows
    with open(RES / "C_thresholds_and_D.csv", "w") as f:
        f.write("h_tx,G,sigma_X,P_XinD_gauss_main_linear,P_XinD_gauss_spline,S2_archived,B_bound,B_ge_S2\n")
        for r in drows:
            f.write("%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%s\n" % (r["tx"], r["G"], r["sigma_X"], r["P_XinD_main"],
                                                              r["P_XinD_spline"], r["S2_archived"], r["B"], r["bound_ok"]))
    with open(RES / "C_B_vs_tx.csv", "w") as f:
        f.write("h_tx,G,B\n")
        for t, g in zip(taus, Gt):
            f.write("%.3f,%.5f,%.6f\n" % (t, g, B_of_G(max(g, 1.0))))
    # ---------------- archived draws: draw-by-draw fate vs X in D
    z = zipfile.ZipFile(ZIP)
    names = [x for x in z.namelist() if x.endswith(".json")]
    sets = sorted(set(x.split("/")[1] for x in names if x.split("/")[1].startswith("lo_")))
    arch = []
    for s in sets:
        recs = [json.loads(z.read(x)) for x in names if x.split("/")[1] == s]
        t0 = recs[0]["t0"]
        M = E.C142.lin_M(E.KAPPA_E, t0)
        Mt0 = E.C142.lin_M(E.KAPPA_E, 0.0)
        b0 = np.array([q["beta0"][:2] for q in recs])
        p0 = np.array([q["Pi0"][:2] for q in recs])
        X = M[0, 0] * b0 + M[0, 1] * p0
        # turning-point data from the linear evolution t0 -> 0, then beta_- at the turn
        if t0 < 0:
            from scipy.integrate import solve_ivp
            C32 = 3.0 / 2 ** 1.5
            k = E.KAPPA_E

            def rhs(t, y):
                c = np.cosh(2 * t)
                return [C32 * y[1] / c ** 1.5, k * c ** -0.5 * y[0] / C32]
            cols = [solve_ivp(rhs, (t0, 0.0), y, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
                    for y in ([1.0, 0.0], [0.0, 1.0])]
            T = np.array(cols).T
        else:
            T = np.eye(2)
        bt = T[0, 0] * b0 + T[0, 1] * p0
        pt = T[1, 0] * b0 + T[1, 1] * p0
        bminus = Mt0[0, 0] * bt - Mt0[0, 1] * pt
        surv = np.array([bool(q["survivor"]) for q in recs])
        ins = in_D(Rs, X)
        rX = np.hypot(X[:, 0], X[:, 1])
        thX = np.mod(np.arctan2(X[:, 1], X[:, 0]), 2 * np.pi)
        u = rX / Rs(thX)                       # radius in units of the boundary radius
        mis_sd = np.where(surv & ~ins)[0]      # survived although X outside D
        mis_ds = np.where(~surv & ins)[0]      # died although X inside D
        arch.append(dict(set=s, t0=t0, n=len(recs), surv=int(surv.sum()), inD=int(ins.sum()),
                         survive_outside=int(len(mis_sd)), die_inside=int(len(mis_ds)),
                         u_of_misclassified=sorted(float(x) for x in u[np.r_[mis_sd, mis_ds]]),
                         rms_beta_minus_over_sf=float(np.sqrt(np.mean(np.sum(bminus ** 2, 1) / 2)) / SF),
                         S=float(surv.mean()), S_wilson=wilson(int(surv.sum()), len(recs)), P_inD=float(ins.mean())))
        print(arch[-1]["set"], arch[-1]["n"], arch[-1]["surv"], arch[-1]["inD"], arch[-1]["survive_outside"],
              arch[-1]["die_inside"], ["%.3f" % x for x in arch[-1]["u_of_misclassified"]][:12], flush=True)
    out["D_archived_draws"] = arch
    with open(RES / "D_archived_draws.csv", "w") as f:
        f.write("set,t0,N,survivors,X_in_D,survive_but_X_outside,die_but_X_inside,rms_beta_minus_over_sigma_floor\n")
        for r in arch:
            f.write("%s,%.3f,%d,%d,%d,%d,%d,%.3f\n" % (r["set"], r["t0"], r["n"], r["surv"], r["inD"],
                                                       r["survive_outside"], r["die_inside"], r["rms_beta_minus_over_sf"]))
    out["normalisation"] = {"delta_code": float(E.DELTA), "delta_paper": 2.065e-4, "m11": E.m11, "m12": E.m12,
                            "sigma_floor2_code": SF2, "sigma_floor2_paper": 0.01075,
                            "hbar_eff": "4 M11 M12 delta = 2 G sigma_floor^2 (checked: [Y,X] = 2 M11 M12 [beta,Pi])"}
    old = {}
    if (RES / "results.json").exists():
        old = json.loads((RES / "results.json").read_text())
    old.update(out)
    (RES / "results.json").write_text(json.dumps(old, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("C_thresholds", "D_gaussian")}, indent=1, default=float))
    print(json.dumps({k: v for k, v in out["A"].items() if k not in ("theta_deg", "a_crit", "a_crit_over_sigma_floor")},
                     indent=1))


if __name__ == "__main__":
    main()
