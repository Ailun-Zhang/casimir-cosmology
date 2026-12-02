# PROVENANCE: 04_calculations/code/20261201_restructure/E5_scope/E5_portal_nodes.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
r"""E5 (2026-12-01): Higgs zero mode with an additional radial mass term along the turn (portal / mixed non-minimal).

Physics.  A term delta_V = (1/2) m^2 r^2 in the Higgs potential (r = |phi|, Phi^dag Phi = r^2/2) adds, in the conformal
frame with L = 1 at each node, (1/2) M2(u) r^2 with M2(u) = (m L)^2 = m^2 L_b^2 cosh 2u.  Along the turning solution
R = 12 h^2 exactly, so the same term is produced by a shift of the curvature coupling xi_H = 1/6 + delta with
m^2 = 12 delta h^2, i.e. M2(u) = 12 delta (h L_b)^2 cosh 2u.  We parametrise everything by delta (= Delta xi_eff).
  portal (lambda_hphi/2) phi^2 Phi^dag Phi:  m^2 = lambda_hphi phi_b^2 / 2,  delta = lambda_hphi phi_b^2 / (24 h^2)
  mixed non-minimal zeta (phi^2/MPbar^2) R Phi^dag Phi: delta = zeta phi_b^2 / MPbar^2.

Method.  Production run05 model (2D_ex + NNLO couplings + complete one-loop cross terms) exactly as
higgs/04_cross_terms/C149_direct5.py (via the unchanged package modules, imported read only); at each node the
radial potential U1 (incl. cross terms), Omega and the light-fermion channel term are built once per column, then
U1 + M2 r^2/2 is solved for the 2D Siegert root along a continuation path in M2 starting at the run05 root.
Base T14b profiles are read (read only) from the v12 full work tree in 00_HANDOFF (deterministic recomputation of
the package; 220 files).  Work tree (staged archived inputs + shards): env E5_WORK (scratch).

Usage: python -B E5_portal_nodes.py test | run [pos|neg|all] | post
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOTP = None  # package: the research tree is not shipped
PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # package root
HIGGS = os.path.join(PKG, "higgs")
WORK = os.environ.get("E5_WORK") or os.environ.get("DNEC_HIGGS_WORK") or os.path.join(PKG, "output", "higgs", "manual")  # package: work tree of the higgs chain
os.environ["DNEC_HIGGS_WORK"] = WORK
os.makedirs(WORK, exist_ok=True)
PROF_SRC = os.path.join(WORK, "r3", "twod_direct_sm", "run02")  # package: profiles of higgs/03 if present, else
# C149_direct computes them into the step work folder (MYPROF)
RESDIR = os.path.join(WORK, "v13", "E5_scope")  # package: work tree
for p in (PKG, os.path.join(HIGGS, "zmlib"), os.path.join(HIGGS, "04_cross_terms")):
    if p not in sys.path:
        sys.path.insert(0, p)

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import glob  # noqa: E402

COMMON = ["r1/higgs_survival/run02_stage3/S3_prop.json",
          "r2/higgs_beyond_bo/run01/C140_profile_v11.npz", "r2/higgs_beyond_bo/run01/C140_summary.json",
          "r2/higgs_beyond_bo/run01/C140_prep.json", "r2/higgs_matching/run01/C138_summary.json",
          "r2/higgs_final/run01/C144_ueff.json", "r2/higgs_final/run01/C144_hazard.json", "r2/higgs_final/run01/hazard",
          "r3/twod_direct_sm/run02/shards2d", "r3/twod_direct_sm/run02/C150_summary.json",
          "r3/holonomy_cross/run04/C149_run04_summary.json", "r3/holonomy_cross/run04/C149_top_chiral.json",
          "r3/holonomy_cross/run05/shards", "r3/holonomy_cross/run05/C149_run05_summary.json",
          "r3/holonomy_cross/run05/post/C149_run02_summary.json"]


def stage():
    from dnec_common.runner import Step
    st = Step(os.path.join(HIGGS, "04_cross_terms", "run.py"))
    st.work = WORK
    return st.stage(COMMON)


if __name__ == "__main__" or os.environ.get("E5_STAGED") != "1":
    stage()
    os.environ["E5_STAGED"] = "1"

import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.integrate import simpson  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import C149_direct5 as D5  # noqa: E402  (patches C149_direct.cross_increments = cross_increments5)

D, W = D5.D, D5.W
OUT = os.path.join(WORK, "E5", "portal")
SH = os.path.join(OUT, "shards")
for _m, _a in ((W, ("RES", "PROFDIR", "SH1", "SH2")), (D, ("SH", "RES2", "MYPROF"))):
    for _x in _a:
        setattr(_m, _x, OUT)
D.T14RES = PROF_SRC                      # read only: profiles/prof_mt*_as*_u*.npz
RUN05 = os.path.join(WORK, "r3", "holonomy_cross", "run05")
HLB = W.HLB
MTS = [172.6, 172.8, 173.0, 173.2, 173.4, 173.6]
DPOS = [1.0, 2.0, 4.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0, 56.0, 80.0, 112.0, 160.0]
DNEG = [-0.01, -0.0267, -0.0467, -0.0667, -0.0867, -0.1067, -0.1267, -0.1467, -0.1667]
M2_MAX = 0.8        # beyond this the node is deep in the stabilised regime; gamma bounded by the last solved value
_SEEDS = {}


def seeds():
    if not _SEEDS:
        for f in glob.glob(os.path.join(RUN05, "shards", "X_main_*.json")):
            for x in W.jload(f)["cols"]:
                _SEEDS[(round(x["mt"], 2), round(x["u"], 4))] = x
    return _SEEDS


def M2_of(delta, u):
    return 12.0 * delta * HLB ** 2 * math.cosh(2.0 * u)


def build(u, cols):
    CS = W.Couplings(W.KIND)
    dmc = W.DMC()
    cfg = dict(W.FAST)
    h, Rout = float(cfg["h"]), float(cfg["Rout"])
    r2, m2 = W.rgrid(Rout, h)
    sg = W.SGrid(cfg["N"], cfg["Smax"])
    P = len(cols)
    U1, OM = np.empty((P, len(r2))), np.empty((P, len(r2)))
    Wl, meta = [], []
    for j, mt in enumerate(cols):
        als = 0.1180
        mu = W.mu_node(u)
        c = CS(mt, als, mu)
        g3 = D.g3_at(mt, als, mu)
        Pp, pinfo = D.base_parts(mt, als, u)
        U0, OM0 = W.build2d(Pp, dmc, r2, c, "2D_ex")
        inc, info = D5.cross_increments5(c, g3)
        rr2 = r2 * r2
        U1[j] = U0 + inc["dC0"](r2) / rr2 + inc["dBx"](r2) / rr2 + inc["dU3"](r2)
        OM[j] = OM0 + inc["dOm2e"](r2) + inc["omx_nl"](r2)
        Wl.append(D.V_light_c(r2, sg.s, inc["beta"](r2), c["g2"], c["gY"]))
        meta.append(dict(mt=mt, lam=c["lam"], g2=c["g2"], gY=c["gY"], yt=c["yt"], prof=os.path.basename(pinfo["file"])))
    return dict(U1=U1, OM=OM, Wl=Wl, r2=r2, m2=m2, h=h, sg=sg, cfg=cfg, meta=meta)


def solve(B, M2, cen, gim, win):
    U = B["U1"] + 0.5 * M2 * B["r2"][None, :] ** 2
    P = U.shape[0]
    ph0, ph1 = np.empty(P), np.empty(P)
    for j in range(P):
        ph0[j], ph1[j], _, _ = W.phases(U[j], B["r2"])
    fun, cnt = D.make_funW(U, B["OM"], B["Wl"], B["r2"], B["m2"], B["h"], B["sg"], int(B["cfg"]["order"]), ph0, ph1)
    if win == "muller":     # direct Muller from the continuation prediction; accepted only close to the prediction
        cen, gim = np.asarray(cen, float), np.asarray(gim, float)
        g0 = cen - 0.5j * gim
        E, it, act, _ = W.muller2(fun, g0 - 1e-4, g0 + 1e-4, g0 + 0j)
        res = []
        for j in range(P):
            g = float(-2 * E[j].imag)
            ok = bool(np.isfinite(E[j]) and not act[j] and g > 0 and abs(E[j].real - cen[j]) < 2e-3
                      and abs(math.log(g / gim[j])) < 0.15)
            res.append(dict(Q=float(E[j].real), gamma=g, ok=ok, nc=bool(act[j]), noloc=False, muller=True))
        return res, cnt["n"]
    E, wd = W.window_roots(fun, np.asarray(cen, float), np.asarray(gim, float), win)
    res = []
    for j in range(P):
        g = float(-2 * E[j].imag)
        ok = bool(np.isfinite(E[j]) and (not wd["act"][j]) and (not wd["noloc"][j]) and g > 0
                  and abs(wd["Emin"][j] - cen[j]) < win[0] - 1e-9)
        if ok and gim[j] > 0 and abs(math.log(g / gim[j])) > 1.5:
            ok = False
        res.append(dict(Q=float(E[j].real), gamma=g, ok=ok, nc=bool(wd["act"][j]), noloc=bool(wd["noloc"][j])))
    return res, cnt["n"]


def path(targets_M2):
    """continuation path in M2 from 0: first step <= 2e-4 in |M2|, successive ratio <= 1.6, all targets included."""
    tg = sorted(set(targets_M2), key=abs)
    pts, cur = [], 0.0
    sgn = 1.0 if tg[-1] > 0 else -1.0
    for t in tg:
        while abs(t) > max(abs(cur) * 1.6, 2e-4) + 1e-15:
            cur = sgn * max(abs(cur) * 1.6, 2e-4)
            pts.append((cur, None))
        cur = t
        pts.append((t, t))
    return pts


def job(spec):
    fn = os.path.join(SH, spec["tag"] + ".json")
    if os.path.exists(fn):
        return W.jload(fn)
    t0 = time.time()
    u, cols, deltas = float(spec["u"]), spec["cols"], spec["deltas"]
    B = build(u, cols)
    tb = time.time() - t0
    S5 = seeds()
    P = len(cols)
    hist = [(0.0, np.array([S5[(round(mt, 2), round(u, 4))]["Q"] for mt in cols]),
             np.array([S5[(round(mt, 2), round(u, 4))]["gamma"] for mt in cols]))]
    # regression at M2 = 0 (must reproduce the run05 root)
    r0, _ = solve(B, 0.0, hist[0][1], hist[0][2], D.WINDOW)
    reg = [dict(mt=mt, gamma=r0[j]["gamma"], gamma_run05=float(hist[0][2][j]), rel=r0[j]["gamma"] / hist[0][2][j] - 1,
                dQ=r0[j]["Q"] - float(hist[0][1][j])) for j, mt in enumerate(cols)]
    hist = [(0.0, np.array([x["Q"] for x in r0]), np.array([x["gamma"] for x in r0]))]
    tmap = {M2_of(d, u): d for d in deltas}
    alive = np.ones(P, bool)
    results = {("%.6g" % d): dict(delta=d, M2=M2_of(d, u), cols=[None] * P) for d in deltas}
    neval = 0
    for M2, tgt in path(list(tmap.keys())):
        if abs(M2) > M2_MAX or not alive.any():
            break
        if len(hist) >= 2:
            (a0, q0, g0), (a1, q1, g1) = hist[-2], hist[-1]
            f = (M2 - a1) / (a1 - a0)
            cen = q1 + f * (q1 - q0)
            gim = np.exp(np.log(g1) + f * (np.log(g1) - np.log(g0)))
        else:
            cen, gim = hist[-1][1].copy(), hist[-1][2].copy()
        res, n = solve(B, M2, cen, gim, "muller")
        neval += n
        bad = [j for j in range(P) if alive[j] and not res[j]["ok"]]
        if bad:
            res1, n = solve(B, M2, cen, gim, D.WINDOW)
            neval += n
            for j in bad:
                res[j] = res1[j]
            bad = [j for j in range(P) if alive[j] and not res[j]["ok"]]
        if bad:
            res2, n = solve(B, M2, cen, gim, (0.06, 0.002))
            neval += n
            for j in bad:
                if res2[j]["ok"]:
                    res[j] = res2[j]
                    res[j]["wide"] = True
        for j in range(P):
            if not res[j]["ok"]:
                alive[j] = False
        q = np.array([res[j]["Q"] if alive[j] else hist[-1][1][j] for j in range(P)])
        g = np.array([res[j]["gamma"] if alive[j] else hist[-1][2][j] for j in range(P)])
        hist.append((M2, q, g))
        if tgt is not None:
            d = tmap[tgt]
            results["%.6g" % d]["cols"] = [dict(mt=cols[j], Q=float(q[j]), gamma=float(g[j]), ok=bool(alive[j]))
                                           for j in range(P)]
    # targets beyond the path (|M2| > M2_MAX or all dead): bound by last solved gamma (positive M2 only)
    last = hist[-1]
    for k, v in results.items():
        if v["cols"][0] is None:
            v["cols"] = [dict(mt=cols[j], Q=None, gamma=float(last[2][j]), ok=False, bound=True) for j in range(P)]
    out = dict(tag=spec["tag"], u=u, cols=cols, meta=B["meta"], regression=reg, results=results,
               path=[dict(M2=a, Q=list(map(float, q)), gamma=list(map(float, g))) for a, q, g in hist],
               time_build_s=tb, time_s=time.time() - t0, n_eval=neval)
    W.wjson(fn, out)
    print("[%s] build %.0fs total %.0fs; reg max|rel| %.1e; dead %s" % (spec["tag"], tb, time.time() - t0,
          max(abs(x["rel"]) for x in reg), [cols[j] for j in range(P) if not alive[j]]), flush=True)
    return out


def specs(which):
    sp = []
    for u in W.UN11:
        if which in ("pos", "all"):
            sp.append(dict(tag="pos_u%.4f" % u, u=float(u), cols=MTS, deltas=DPOS))
        if which in ("neg", "all"):
            sp.append(dict(tag="neg_u%.4f" % u, u=float(u), cols=MTS, deltas=DNEG))
    return sp


def run(which, nw=2):
    os.makedirs(SH, exist_ok=True)
    sp = specs(which)
    sp.sort(key=lambda s: s["u"])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=nw) as ex:
        list(ex.map(job, sp))
    print("run %s: %d jobs %.0fs" % (which, len(sp), time.time() - t0), flush=True)


def lnI_spline(mts, I):
    x = np.asarray(mts, float)
    y = np.log(np.asarray(I, float))
    sp = CubicSpline(x, y)
    s0, s1 = float(sp(x[0], 1)), float(sp(x[-1], 1))

    def f(z):
        if z < x[0]:
            return float(y[0] + s0 * (z - x[0]))
        if z > x[-1]:
            return float(y[-1] + s1 * (z - x[-1]))
        return float(sp(z))
    return f


def crit_of(mts, I):
    f = lnI_spline(mts, I)
    out = {}
    for k, t in W.TGT.items():
        try:
            z = brentq(lambda z: f(z) - math.log(t), mts[0] - 1.5, mts[-1] + 1.5, xtol=1e-10)
            out[k] = float(z)
            out[k + "_extrap"] = bool(not (mts[0] <= z <= mts[-1]))
        except ValueError:
            out[k] = None
    return out


def post():
    jobs = {}
    for f in glob.glob(os.path.join(SH, "*.json")):
        d = W.jload(f)
        jobs[(d["tag"].split("_")[0], round(d["u"], 4))] = d
    S5 = seeds()
    # baseline: run05 widths (same columns)
    I0 = [W.integ(W.UN11, np.array([S5[(mt, round(float(u), 4))]["gamma"] for u in W.UN11])) for mt in MTS]
    base = crit_of(MTS, I0)
    regmax = max(abs(x["rel"]) for d in jobs.values() for x in d["regression"])
    summary = dict(columns_mt=MTS, base_crit=base, regression_max_rel_gamma=regmax, deltas={})
    for fam, dl in (("pos", DPOS), ("neg", DNEG)):
        if not all((fam, round(float(u), 4)) in jobs for u in W.UN11):
            continue
        for dlt in dl:
            key = "%.6g" % dlt
            Iup, Ilo, nb = [], [], 0
            nodeinfo = []
            for j, mt in enumerate(MTS):
                g, g_lo = [], []
                for u in W.UN11:
                    c = jobs[(fam, round(float(u), 4))]["results"][key]["cols"][j]
                    g.append(c["gamma"])
                    g_lo.append(c["gamma"] if c["ok"] else 1e-300)
                    if not c["ok"]:
                        nb += 1
                Iup.append(W.integ(W.UN11, np.array(g)))
                # lower bound: unsolved nodes dropped (integrand set to zero there; piecewise-linear in u)
                uf = np.linspace(0, 5, 20001)
                gl = np.interp(uf, W.UN11, np.array(g_lo))
                Ilo.append(float(simpson(gl / (HLB * np.sqrt(np.cosh(2 * uf))), x=uf)))
                if j in (1, 2):
                    nodeinfo.append(dict(mt=mt, gamma=g, ok=[jobs[(fam, round(float(u), 4))]["results"][key]["cols"][j]["ok"]
                                                            for u in W.UN11]))
            cu, cl = crit_of(MTS, Iup), crit_of(MTS, Ilo)
            summary["deltas"][key] = dict(
                delta=dlt, n_unsolved_node_cols=nb,
                crit=cu, crit_lowerI=cl,
                dmc={k: (cu[k] - base[k]) if (cu.get(k) is not None and base.get(k) is not None) else None for k in W.TGT},
                dmc_lowerI={k: (cl[k] - base[k]) if (cl.get(k) is not None and base.get(k) is not None) else None for k in W.TGT},
                I_over_I0={"%.1f" % mt: Iup[j] / I0[j] for j, mt in enumerate(MTS)},
                nodes=nodeinfo)
    W.wjson(os.path.join(OUT, "E5_portal_nodes_summary.json"), summary)
    for k, v in summary["deltas"].items():
        print("delta %9s  dmc(P=.5) %+.4f [lowerI %+.4f]  dmc(.9) %s dmc(.1) %s  unsolved %d  I/I0(173.0) %.4f" % (
            k, v["dmc"]["P1=0.5"] if v["dmc"]["P1=0.5"] is not None else float("nan"),
            v["dmc_lowerI"]["P1=0.5"] if v["dmc_lowerI"]["P1=0.5"] is not None else float("nan"),
            v["dmc"]["P1=0.9"], v["dmc"]["P1=0.1"], v["n_unsolved_node_cols"], v["I_over_I0"]["173.0"]))
    print("base", base, "regression max rel", regmax)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    md = sys.argv[1] if len(sys.argv) > 1 else ""
    if md == "test":
        os.makedirs(SH, exist_ok=True)
        o = job(dict(tag="TEST_u0.0000", u=0.0, cols=[172.6, 173.0], deltas=[1.0, 5.0, 20.0]))
        print(json.dumps(W.clean(dict(reg=o["regression"], t=o["time_s"], tb=o["time_build_s"],
                                      res={k: v["cols"] for k, v in o["results"].items()})), indent=1))
    elif md == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "all")
    elif md == "post":
        post()
    else:
        raise SystemExit(__doc__)
