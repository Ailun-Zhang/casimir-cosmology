# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p4_rhombo_bcc.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p4: time-symmetric beginnings (K_ij = 0) off the orthorhombic plane, with the general 3x3 model.

  (a) rhombohedral family: unit edges with mutual angle alpha (cos alpha = c): FCC 60 deg, cube 90 deg,
      BCC 109.4712 deg, degenerate at 120 deg. Z_eff, fate, frozen angle.
  (b) neighbourhood of the cube in the angle (T2) directions: single angle X_12; trigonal direction = family (a).
  (c) neighbourhood of BCC: strains S of the conventional cubic cell, G = A exp(2 s S) A^T (tr S^2 = 1, s = geodesic
      distance): shears (T2, unstable at BCC) along [111]-type (trigonal, both signs), single shear, two shears;
      aspect (E, stable at BCC) directions.
    python -I p4_rhombo_bcc.py [procs]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from multiprocessing import Pool
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
F0 = 0.299897
_M = {}
A_BCC = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float) / 2


def model(f0):
    if f0 not in _M:
        _M[f0] = E.FullModel(f0, rtol=1e-9, atol=1e-11)
    return _M[f0]


def G_rhombo(alpha_deg):
    c = np.cos(np.radians(alpha_deg))
    return (1 - c) * np.eye(3) + c * np.ones((3, 3))


def G_strain(Abasis, S, s):
    G = Abasis @ expm(2 * s * S) @ Abasis.T
    return G / np.linalg.det(G) ** (1 / 3)


def run(f0, G):
    m = model(f0)
    Gn = G / np.linalg.det(G) ** (1 / 3)
    Z = m.cas(Gn, grad=False)[0]
    y0 = m.turn_data(Gn)
    if y0 is None:
        return dict(Z=Z, fate="no_turn")
    r = m.evolve(y0, tmax=60.0)
    rec = dict(Z=Z, fate=r["fate"], t=r["t"])
    if r["fate"] == "inflate3d":
        rec["G_final"] = r["G_final"].tolist()
    if r["fate"] == "collapse":
        rec["short_vec"] = r.get("short_vec")
    return rec


def job(spec):
    kind = spec["kind"]
    f0 = spec["f0"]
    if kind == "rhombo":
        rec = run(f0, G_rhombo(spec["alpha"]))
        if rec["fate"] == "inflate3d":
            Gf = np.array(rec["G_final"])
            rec["alpha_final"] = float(np.degrees(np.arccos(Gf[0, 1] / Gf[0, 0])))
        rec.update(spec)
        return rec
    if kind == "rhombo_bisect":
        lo, hi = spec["lo"], spec["hi"]          # lo survives, hi does not
        while abs(hi - lo) > 2e-2:
            mid = 0.5 * (lo + hi)
            if run(f0, G_rhombo(mid))["fate"] == "inflate3d":
                lo = mid
            else:
                hi = mid
        rec = dict(spec)
        rec["alpha_c"] = lo
        return rec
    if kind == "strain":
        Ab = np.eye(3) if spec["base"] == "cube" else A_BCC
        S = np.array(spec["S"])
        rows = []
        last_ok, first_bad = 0.0, None
        for s in spec["scan"]:
            r = run(f0, G_strain(Ab, S, s))
            rows.append((s, r["fate"], r["Z"]))
            if r["fate"] == "inflate3d" and first_bad is None:
                last_ok = s
            elif r["fate"] != "inflate3d" and first_bad is None:
                first_bad = s
        rec = dict(spec)
        rec["scan_res"] = rows
        if first_bad is not None:
            lo, hi = last_ok, first_bad
            while hi - lo > 2e-3:
                mid = 0.5 * (lo + hi)
                if run(f0, G_strain(Ab, S, mid))["fate"] == "inflate3d":
                    lo = mid
                else:
                    hi = mid
            rec["s_c"] = lo
            rec["fate_beyond"] = run(f0, G_strain(Ab, S, hi + 0.01))
        # linear amplification: frozen strain amplitude / initial, at small amplitude
        s_small = spec.get("s_small", 2e-3)
        r = run(f0, G_strain(Ab, S, s_small))
        if r["fate"] == "inflate3d":
            Gf = np.array(r["G_final"])
            # invert G = A exp(2 S') A^T  ->  exp(2S') = A^-1 G A^-T
            Ai = np.linalg.inv(Ab / abs(np.linalg.det(Ab)) ** (1 / 3))
            from scipy.linalg import logm
            Sf = 0.5 * np.real(logm(Ai @ Gf @ Ai.T))
            rec["amp_ratio"] = float(np.sum(Sf * S) / s_small)
        return rec


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.perf_counter()
    X = E.BASIS
    two = (X[2] + X[3]) / np.sqrt(2)
    jobs = []
    for al in (56, 58, 60, 65, 70, 75, 80, 85, 88, 92, 95, 100, 105, 108, 109.4712, 110, 111, 112, 113):
        jobs.append(dict(kind="rhombo", f0=F0, alpha=float(al)))
    for al in (56, 58, 60, 70, 100, 110, 111, 112, 113):
        jobs.append(dict(kind="rhombo", f0=0.0, alpha=float(al)))
    jobs.append(dict(kind="strain", f0=F0, base="cube", name="cube: single angle X_12", S=X[2].tolist(),
                     scan=[0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]))
    sc = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    for nm, S in (("bcc: single shear X_12, +", X[2]), ("bcc: single shear X_12, -", -X[2]),
                  ("bcc: two shears (X_12+X_13)/sqrt2, +", two), ("bcc: two shears, -", -two)):
        jobs.append(dict(kind="strain", f0=F0, base="bcc", name=nm, S=np.asarray(S).tolist(), scan=sc))
    jobs.append(dict(kind="strain", f0=F0, base="bcc", name="bcc: aspect X_d2 (Bain), +", S=X[1].tolist(), scan=[0.1, 0.2, 0.4, 0.8]))
    jobs.append(dict(kind="strain", f0=F0, base="bcc", name="bcc: aspect X_d2 (Bain), -", S=(-X[1]).tolist(), scan=[0.1, 0.2, 0.4, 0.8]))
    res = []
    with Pool(procs) as pool:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(r)
            json.dump(dict(runs=res), open(os.path.join(HERE, "p4_rhombo_bcc.json"), "w"), indent=1, default=float)
    bis = []
    for f0 in (F0, 0.0):
        rr = sorted([r for r in res if r["kind"] == "rhombo" and r["f0"] == f0], key=lambda r: r["alpha"])
        al = [r["alpha"] for r in rr]
        ok = [r["fate"] == "inflate3d" for r in rr]
        for i in range(len(rr) - 1):
            if ok[i] != ok[i + 1]:
                lo, hi = (al[i], al[i + 1]) if ok[i] else (al[i + 1], al[i])
                bis.append(dict(kind="rhombo_bisect", f0=f0, lo=lo, hi=hi))
    with Pool(procs) as pool:
        bres = pool.map(job, bis, chunksize=1)
    json.dump(dict(runs=res, rhombo_boundaries=bres), open(os.path.join(HERE, "p4_rhombo_bcc.json"), "w"), indent=1, default=float)
    for f0 in (F0, 0.0):
        print("")
        print("=== rhombohedral family, f0 = %.3f ===" % f0)
        print("  alpha    Z_eff(free)  fate        alpha_final   short vector at collapse")
        for r in sorted([r for r in res if r["kind"] == "rhombo" and r["f0"] == f0], key=lambda r: r["alpha"]):
            print("  %8.4f  %9.3f  %-10s  %s   %s" % (r["alpha"], r["Z"], r["fate"],
                  ("%.3f" % r["alpha_final"]) if "alpha_final" in r else "   -   ", r.get("short_vec", "")))
        for b in bres:
            if b["f0"] == f0:
                print("  boundary between %.2f and %.2f: alpha_c = %.3f" % (b["lo"], b["hi"], b["alpha_c"]))
    print("")
    print("=== strain directions (s = geodesic distance from the stationary shape) ===")
    for r in res:
        if r["kind"] != "strain":
            continue
        fl = " ".join("%.2f:%s" % (s_, "S" if f == "inflate3d" else ("x" if f == "collapse" else ("n" if f == "no_turn" else "l"))) for s_, f, _ in r["scan_res"])
        print("  f0=%.1f %-38s scan %s | s_c = %s  amp = %s  beyond: %s" %
              (r["f0"], r["name"], fl, ("%.4f" % r["s_c"]) if "s_c" in r else "none",
               ("%.3f" % r["amp_ratio"]) if "amp_ratio" in r else "-",
               (r["fate_beyond"]["fate"] + " " + str(r["fate_beyond"].get("short_vec", ""))) if "fate_beyond" in r else ""))
    print("wall %.1f s" % (time.perf_counter() - t0))
