# PROVENANCE: 04_calculations/code/20261201_restructure/E5_scope/E5_summary.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
r"""E5 (2026-12-01): assemble the scope numbers (portal / mixed non-minimal / seesaw / singlet) into results.json.

Inputs: <E5_WORK>/E5/portal/E5_portal_nodes_summary.json (E5_portal_nodes.py post), <E5_WORK>/E5/bsm_running.json
(E5_bsm_running.py), and the archived real-time survival table of the run05 model
(08_release/.../higgs/07_realtime_xi/expected/w/claims_run05/run01/xi_run05/C157_xi_quick.json; read only).

Mapping.  delta = Delta xi_eff = m^2/(12 h^2); portal (lambda_hphi/2) phi^2 Phi^dag Phi: delta = lambda_hphi phi_b^2/(24 h^2);
mixed non-minimal zeta (phi^2/MPbar^2) R Phi^dag Phi: delta = zeta phi_b^2/MPbar^2.
delta > 0: node-direct widths with the mass term (production 2D run05 model), hazard integral, m_c.
delta < 0: real-time survival at xi_H = 1/6 + delta (run05 model; lambda(1/L) and lambda(phi) prescriptions), m_c where
P_surv = 1/2, relative to the same calculation at xi_H = 1/6.
"""
import os
import json
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

ROOTP = None  # package: the research tree is not shipped
PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # package root
WORK = os.environ.get("E5_WORK") or os.environ.get("DNEC_HIGGS_WORK") or os.path.join(PKG, "output", "higgs", "manual")  # package: work tree of the higgs chain
RESDIR = os.path.join(WORK, "v13", "E5_scope")  # package: work tree
RT = os.path.join(PKG, "higgs", "07_realtime_xi", "expected", "w", "claims_run05",
                  "run01", "xi_run05", "C157_xi_quick.json")  # package: archive of higgs/07
MPBAR = 2.435e18
MUB = MPBAR / 722.0
HLB = 0.00437243
H = HLB * MUB
PHIB = 5.58
DELTA_PER_LAMHPHI = PHIB ** 2 * (MPBAR / H) ** 2 / 24.0
DELTA_PER_ZETA = PHIB ** 2
LIMS = (0.05, 0.35)


def realtime_dmc():
    d = json.load(open(RT, encoding="utf-8"))["P"]
    mts = [172.20, 172.60, 172.95, 172.96, 173.00]
    xis = ["0.0000", "0.0200", "0.0400", "0.0600", "0.0800", "0.1000", "0.1200", "0.1400", "0.1667"]
    out, extrap = {}, {}
    for pres, key in (("lambda_1L", "P_surv"), ("lambda_phi", "P_surv_rg")):
        mc = {}
        for xi in xis:
            P = np.array([d["%s|mt=%.2f|u_sw=6.0" % (key, m)][xi] for m in mts])
            f = PchipInterpolator(mts, np.log(-np.log(P)))
            target = math.log(math.log(2.0))
            if f(mts[0]) > target:       # m_c below 172.2 GeV: linear extrapolation of ln(-ln P) from 172.2/172.6
                y0, y1 = math.log(-math.log(P[0])), math.log(-math.log(P[1]))
                mc[xi] = float(mts[0] - (y0 - target) / ((y1 - y0) / (mts[1] - mts[0])))
                extrap[(pres, xi)] = True
            else:
                mc[xi] = float(brentq(lambda z: f(z) - target, mts[0], mts[-1]))
        ref = mc["0.1667"]
        out[pres] = {xi: dict(xi=float(xi), delta=(0.0 if xi == "0.1667" else float(xi) - 1.0 / 6.0), m_c=v,
                              dmc=(v - ref) if v is not None else None, extrapolated=bool(extrap.get((pres, xi))))
                     for xi, v in mc.items()}
    mid = {}
    for xi in out["lambda_1L"]:
        a, b = out["lambda_1L"][xi]["dmc"], out["lambda_phi"][xi]["dmc"]
        mid[xi] = dict(delta=out["lambda_1L"][xi]["delta"],
                       dmc_mid=(0.5 * (a + b) if (a is not None and b is not None) else None),
                       dmc_halfdiff=(0.5 * abs(a - b) if (a is not None and b is not None) else None), dmc_1L=a, dmc_phi=b,
                       extrapolated=out["lambda_1L"][xi]["extrapolated"])
    return out, mid


def cross(xs, ys, lim):
    """first crossing of |y| = lim along xs (ordered by |x|), linear interpolation in x."""
    for (x0, y0), (x1, y1) in zip(zip(xs[:-1], ys[:-1]), zip(xs[1:], ys[1:])):
        if y0 is None or y1 is None:
            continue
        if abs(y0) <= lim < abs(y1) or (abs(y0) < lim <= abs(y1)):
            return x0 + (lim - abs(y0)) * (x1 - x0) / (abs(y1) - abs(y0))
    return None


def main():
    port = json.load(open(os.path.join(WORK, "E5", "portal", "E5_portal_nodes_summary.json"), encoding="utf-8"))
    bsm = json.load(open(os.path.join(WORK, "E5", "bsm_running.json"), encoding="utf-8"))
    rt_full, rt_mid = realtime_dmc()
    # ---- portal, delta > 0 (nodes)
    pos = sorted((v for v in port["deltas"].values() if v["delta"] > 0), key=lambda v: v["delta"])
    neg_nodes = sorted((v for v in port["deltas"].values() if v["delta"] < 0), key=lambda v: -v["delta"])
    ptab = [dict(delta=v["delta"], lambda_hphi=v["delta"] / DELTA_PER_LAMHPHI, zeta=v["delta"] / DELTA_PER_ZETA,
                 dmc_P05=v["dmc"]["P1=0.5"], dmc_P09=v["dmc"]["P1=0.9"], dmc_P01=v["dmc"]["P1=0.1"],
                 dmc_P05_unsolved_nodes_dropped=v["dmc_lowerI"]["P1=0.5"], n_unsolved=v["n_unsolved_node_cols"],
                 I_ratio_173=v["I_over_I0"]["173.0"]) for v in pos]
    ntab_nodes = [dict(delta=v["delta"], xi=1 / 6 + v["delta"], dmc_P05_hazard_only=v["dmc"]["P1=0.5"],
                       n_unsolved=v["n_unsolved_node_cols"]) for v in neg_nodes]
    xs = [0.0] + [r["delta"] for r in ptab]
    ys = [0.0] + [r["dmc_P05"] for r in ptab]
    win_pos = {str(l): cross(xs, ys, l) for l in LIMS}
    # ---- delta < 0 (real time)
    nk = sorted(rt_mid, key=lambda k: -float(k))
    xn = [rt_mid[k]["delta"] for k in nk]
    yn = [rt_mid[k]["dmc_mid"] for k in nk]
    win_neg = {str(l): cross(xn, yn, l) for l in LIMS}
    for pres in ("dmc_1L", "dmc_phi"):
        for l in LIMS:
            win_neg["%s_%s" % (l, pres)] = cross(xn, [rt_mid[k][pres] for k in nk], l)
    windows = {}
    for l in LIMS:
        dp, dn = win_pos[str(l)], win_neg[str(l)]
        windows[str(l)] = dict(
            delta=[dn, dp], lambda_hphi=[dn / DELTA_PER_LAMHPHI if dn else None, dp / DELTA_PER_LAMHPHI if dp else None],
            zeta=[dn / DELTA_PER_ZETA if dn else None, dp / DELTA_PER_ZETA if dp else None],
            delta_neg_prescriptions=[win_neg["%s_dmc_1L" % l], win_neg["%s_dmc_phi" % l]])
    # reviewers' estimate
    lam_rev = 5e-10
    d_rev = lam_rev * DELTA_PER_LAMHPHI
    rev = dict(lambda_hphi=lam_rev, delta=d_rev,
               dmc_P05_pos=float(np.interp(d_rev, xs, ys)),
               xi_eff_neg=1 / 6 - d_rev,
               note="for lambda_hphi = -5e-10, xi_eff = 1/6 - 17.7 << 0: the zero mode runs away (xi_H = 0 already leaves "
                    "P_surv = 0.15 at m_t = 172.6 and m_c < 172.2)")
    # ---- seesaw/singlet extracts
    ss = {}
    for k, v in bsm["seesaw_lines"].items():
        ss[k] = dict(boundary=v["boundary"],
                     table=[dict(M=r["M"], y=r["y"], dlam_mub=r["dlam_b"], dmc=r["dmc"]) for r in v["rows"][::10]])
    res = dict(
        task="E5: scope of assumptions S3 (SM up to 2 pi mu_b) and S4 (no inflaton-Higgs coupling)",
        conventions=dict(potential="V = lambda (Phi^dag Phi)^2, Phi^dag Phi = r^2/2; portal (lambda_hphi/2) phi^2 Phi^dag Phi; "
                                   "mixed non-minimal zeta (phi^2/MPbar^2) R Phi^dag Phi",
                         delta_definition="delta = Delta xi_eff = m^2/(12 h^2), m^2 = extra Higgs mass^2 at the turn",
                         h_GeV=H, mu_b_GeV=MUB, phi_b_over_MPbar=PHIB,
                         delta_per_lambda_hphi=DELTA_PER_LAMHPHI, delta_per_zeta=DELTA_PER_ZETA,
                         conformal_mass_term="(1/2) M2(u) r^2, M2(u) = 12 delta (h L_b)^2 cosh 2u = 2.294e-4 delta cosh 2u"),
        portal=dict(base_crit=port["base_crit"], regression_max_rel_gamma=port["regression_max_rel_gamma"],
                    positive_delta_nodes=ptab, negative_delta_realtime=rt_mid, negative_delta_realtime_full=rt_full,
                    negative_delta_nodes_hazard_only=ntab_nodes, windows=windows, reviewers_estimate=rev),
        seesaw=dict(lines=ss, ymax_vs_M=bsm["seesaw_ymax"], node_weights=bsm["node_weights"]),
        singlet=bsm["singlet"], checks=bsm["checks"])
    os.makedirs(RESDIR, exist_ok=True)
    with open(os.path.join(RESDIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("delta per lambda_hphi %.4e, per zeta %.3f, h = %.4e GeV" % (DELTA_PER_LAMHPHI, DELTA_PER_ZETA, H))
    print("positive delta (nodes):")
    for r in ptab:
        print("  delta %7.2f lam %.2e zeta %.3f  dmc(.9/.5/.1) %+.4f %+.4f %+.4f  [drop %+.4f] unsolved %d I/I0 %.3f" % (
            r["delta"], r["lambda_hphi"], r["zeta"], r["dmc_P09"], r["dmc_P05"], r["dmc_P01"] if r["dmc_P01"] is not None else float("nan"),
            r["dmc_P05_unsolved_nodes_dropped"], r["n_unsolved"], r["I_ratio_173"]))
    print("negative delta (real time; midpoint, 1L, phi):")
    for k in nk:
        v = rt_mid[k]
        print("  xi %s delta %+.4f dmc %s %s %s" % (k, v["delta"], v["dmc_mid"], v["dmc_1L"], v["dmc_phi"]))
    print("negative delta (node hazard only):", [(round(r["delta"], 4), r["dmc_P05_hazard_only"], r["n_unsolved"]) for r in ntab_nodes])
    print("windows", json.dumps(windows, indent=1))
    print("reviewers", rev)


if __name__ == "__main__":
    main()
