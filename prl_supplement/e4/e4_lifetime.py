# -*- coding: utf-8 -*-
"""Lifetime of the electroweak state: half-lives N* = ln2/Gamma of the static boxes against the top mass, the
effective duration N_eff of the small phase of the expanding torus, a later start on the same branch, and the bound
without the zero-point barrier.  Post-processing of archived widths only (about 10 s).

Inputs (read only):
  static boxes (this supplement): results/C170/S1/C170_S1_gamma_lambda.csv (box, mu_GeV, lambda, x, Gamma,
      status), results/C170/S1/C170_S1_lambdaSM_Nstar.csv, results/C170/S1/C170_S1_summary.json (boxes.A.N_eff);
      the comment lines of the output files call the first two C170_gamma_lambda_boxes.csv and
      C170_lambdaSM_Nstar_boxes.csv (identical files)
  expanding torus (final model, alpha_s 0.1180), copied from the code release by setup_from_release.py into
      e4_release_data/: higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u*.json (cols[].gamma
      at nodes u = 0..5, m_t = 172.0..173.8), .../run05/C149_run05_summary.json (crit, P1, lam_c)
  SM quartic: higgs/zmlib/sm_provider.py coup_point(m_t, 0.1180, 125.13, mu, 'central') (NNLO mapping of the release)
  m0 (lambda(mu_b) = 0): e4_release_data/higgs/09_claims/expected/w/claims_run05/run01/C154_summary.json
Output: rerun/E4 (or env E4_OUT); compare with results/E4.
Recipes (production): box widths = cubic spline of ln Gamma in x = |lambda|^(-1/2) over status ok/ok_broad
(c170_post.interp_table); hazard = cubic spline of ln gamma in u over the 11 nodes + Simpson on 20001 points
(C150_twod.integ), hL_b = 0.00437243; m_c = root of a cubic spline of ln I in m_t (C150_twod.crit).
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import quad, simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e4_sm  # noqa: E402

SUPP = e4_sm.SUPP
C170 = os.path.join(SUPP, "results", "C170")
BOXES_CSV = os.path.join(C170, "S1", "C170_S1_gamma_lambda.csv")      # = C170_gamma_lambda_boxes.csv
BOXSM_CSV = os.path.join(C170, "S1", "C170_S1_lambdaSM_Nstar.csv")    # = C170_lambdaSM_Nstar_boxes.csv
HIG = os.path.join(SUPP, "e4_release_data", "higgs")                  # filled by setup_from_release.py
RUN05 = os.path.join(HIG, "04_cross_terms", "expected", "r3", "holonomy_cross", "run05")
C154 = os.path.join(HIG, "09_claims", "expected", "w", "claims_run05", "run01", "C154_summary.json")
OUT = os.environ.get("E4_OUT") or os.path.join(SUPP, "rerun", "E4")
HLB = 0.00437243
ETA_INF = 1.31102877714606 / HLB
LN2 = math.log(2.0)
MU_B = e4_sm.MU_B
UN11 = np.round(np.arange(0.0, 5.0001, 0.5), 6)
MT_MAIN = [round(172.0 + 0.2 * i, 2) for i in range(10)]
GOOD = ("ok", "ok_broad")


def rcsv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader([ln for ln in fh if not ln.startswith("#")]))


def wcsv(name, header, rows, comment):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as fh:
        fh.write("# " + comment + "\n")
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([("%.10g" % v) if isinstance(v, float) else v for v in r])


# ------------------------------------------------------------------ static boxes
class Box:
    def __init__(self, rows):
        self.mu = float(rows[0]["mu_GeV"])
        g = [r for r in rows if r["status"] in GOOD and float(r["lambda"]) < 0]
        x = np.array([float(r["x_abs_lambda_m1_2"]) for r in g])
        lg = np.log(np.array([float(r["Gamma"]) for r in g]))
        o = np.argsort(x)
        x, lg = x[o], lg[o]
        keep = np.concatenate([[True], np.diff(x) > 1e-9])
        self.x, self.lg = x[keep], lg[keep]
        self.sp = CubicSpline(self.x, self.lg)
        self.xmin_narrow = min(float(r["x_abs_lambda_m1_2"]) for r in g if r["status"] == "ok")

    def gamma(self, lam):
        """(Gamma, flag); linear extrapolation in x beyond the table, flagged"""
        x = abs(lam) ** -0.5
        if x > self.x[-1]:
            s = (self.lg[-1] - self.lg[-2]) / (self.x[-1] - self.x[-2])
            return math.exp(self.lg[-1] + s * (x - self.x[-1])), "extrap_x>%.2f" % self.x[-1]
        if x < self.x[0]:
            return math.exp(float(self.sp(x))), "below_table"
        return math.exp(float(self.sp(x))), ("broad" if x < self.xmin_narrow else "interp")


def load_boxes():
    rows = rcsv(BOXES_CSV)
    return {b: Box([r for r in rows if r["box"] == b]) for b in "DABCE"}


# ------------------------------------------------------------------ expanding torus
def load_nodes():
    G = {}
    sh = os.path.join(RUN05, "shards")
    for fn in sorted(os.listdir(sh)):
        if not fn.startswith("X_main_u"):
            continue
        d = json.load(open(os.path.join(sh, fn), encoding="utf-8"))
        for c in d["cols"]:
            if abs(c["als"] - 0.1180) < 1e-9:
                G[(round(c["mt"], 2), round(c["u"], 4))] = (c["gamma"], c["lam"])
    out = {}
    for mt in MT_MAIN:
        out[mt] = dict(gamma=np.array([G[(mt, round(float(u), 4))][0] for u in UN11]),
                       lam=np.array([G[(mt, round(float(u), 4))][1] for u in UN11]))
    return out


def lng_spline(g):
    return CubicSpline(UN11, np.log(np.maximum(g, 1e-300)))


def I_from(g, u0, umax=5.0, n=20001):
    uf = np.linspace(u0, umax, n)
    wf = 1.0 / (HLB * np.sqrt(np.cosh(2 * uf)))
    return float(simpson(np.exp(lng_spline(g)(uf)) * wf, x=uf))


def eta_from(u0, umax=5.0):
    f = lambda t: math.sqrt(2.0 * math.exp(-2 * t) / (1.0 + math.exp(-4 * t))) / HLB  # 1/(hLb sqrt cosh 2t), overflow-safe  # noqa: E731
    return quad(f, u0, umax, epsabs=0, epsrel=1e-12, limit=200)[0], quad(f, u0, np.inf, epsabs=0, epsrel=1e-12,
                                                                        limit=400)[0]


def crit_from(Ivals, target=LN2):
    x = np.array(MT_MAIN, float)
    y = np.log(np.array(Ivals))
    sp = CubicSpline(x, y)
    t = math.log(target)
    try:
        return float(brentq(lambda z: sp(z) - t, x[0], x[-1], xtol=1e-12)), "interp"
    except ValueError:
        if t > y[-1]:
            s = (y[-1] - y[-2]) / (x[-1] - x[-2])
            return float(x[-1] + (t - y[-1]) / s), "extrap_mt>173.8 (linear ln I, last segment)"
        s = (y[1] - y[0]) / (x[1] - x[0])
        return float(x[0] + (t - y[0]) / s), "extrap_mt<172.0 (linear ln I, first segment)"


def main():
    os.makedirs(OUT, exist_ok=True)
    res = dict(meta=dict(hLb=HLB, eta_inf=ETA_INF, mu_b=MU_B, alpha_s=0.1180, M_h=125.13))
    boxes = load_boxes()
    A = boxes["A"]
    s1 = json.load(open(os.path.join(C170, "S1", "C170_S1_summary.json"), encoding="utf-8"))
    summ = json.load(open(os.path.join(RUN05, "C149_run05_summary.json"), encoding="utf-8"))
    nodes = load_nodes()

    # ---------------- Task 1: N_eff definition and reproduction
    ne = s1["boxes"]["A"]["N_eff"]
    t1 = {}
    for lv, p in (("P=0.9", 0.9), ("P=0.5", 0.5), ("P=0.1", 0.1)):
        lc = ne[lv]["lam_c_hazard"]
        gA, fl = A.gamma(lc)
        t1[lv] = dict(lam_c_hazard=lc, lam_c_summary=summ["lam_c"]["P1=" + lv[2:]], Gamma_A_mine=gA,
                      Gamma_A_archived=ne[lv]["Gamma_A"], N_eff_mine=-math.log(p) / gA,
                      N_eff_archived=ne[lv]["N_eff"], N_eff_over_eta=-math.log(p) / gA / ETA_INF, flag=fl)
    res["task1_Neff_definition"] = t1
    NEFF = ne["P=0.5"]["N_eff"]
    # hazard per top mass, reproduction of P1
    I0 = {mt: I_from(nodes[mt]["gamma"], 0.0) for mt in MT_MAIN}
    rows = []
    for mt in MT_MAIN:
        lsm = e4_sm.lam(mt, MU_B)
        gA, fl = A.gamma(lsm)
        g0 = float(nodes[mt]["gamma"][0])
        P1 = math.exp(-I0[mt])
        Ns = LN2 / gA
        rows.append([mt, lsm, float(nodes[mt]["lam"][0]), I0[mt], P1, summ["P1"].get("%.1f" % mt, ""), gA, Ns, g0,
                     LN2 / g0, 2.0 ** (-NEFF / Ns), 2.0 ** (-250.0 / Ns), I0[mt] / gA, I0[mt] / g0,
                     I0[mt] / g0 / ETA_INF])
    hdr = ["m_t", "lambda_SM_mu_b", "lambda_node_u0", "I", "P1", "P1_archived", "Gamma_A_boxA", "Nstar_A",
           "gamma_u0_own", "Nstar_own", "P_identity_Neff247.85", "P_identity_Neff250", "Neff_A(m_t)=I/Gamma_A",
           "Neff_own(m_t)=I/gamma_u0", "Neff_own/eta_inf"]
    wcsv("E4_identity_vs_mt.csv", hdr, rows,
         "E4: P1 = exp(-I) (run05 node widths, production recipe) vs 2^(-N_eff/N*), N* = ln2/Gamma_A(lambda_SM(mu_b; m_t)) "
         "from the C170 box-A table (couplings of 172.60); N_eff = 247.8506 (C170_S1_summary boxes.A.N_eff.P=0.5)")
    res["task1_identity_rows"] = [dict(zip(hdr, r)) for r in rows]
    # N_eff as function of m_t over 172.2..173.4
    sel = [r for r in rows if 172.19 < r[0] < 173.41]
    res["task1_Neff_range_172.2_173.4"] = dict(Neff_A=[min(r[12] for r in sel), max(r[12] for r in sel)],
                                               Neff_own=[min(r[13] for r in sel), max(r[13] for r in sel)])
    # N_eff at m_c: Gamma_A at lambda_SM(mu_b; m_c) vs hazard lam_c
    mc = summ["crit"]["0.1180"]["P1=0.5"]
    res["task1_check_mc"] = dict(m_c=mc, lam_SM_at_mc=e4_sm.lam(mc, MU_B), lam_c_summary=summ["lam_c"]["P1=0.5"])

    # ---------------- Task 2: N*(mu_b; m_t) grid, box A; other boxes at 3 masses
    grid = [round(171.5 + 0.05 * i, 2) for i in range(51)]
    rows2 = []
    for mt in grid:
        lsm = e4_sm.lam(mt, MU_B)
        if lsm >= 0:
            rows2.append([mt, lsm, "", "", "lambda>=0: no barrier-bound resonance (stable)"])
            continue
        gA, fl = A.gamma(lsm)
        rows2.append([mt, lsm, gA, LN2 / gA, fl])
    wcsv("E4_Nstar_boxA_grid.csv", ["m_t", "lambda_SM_mu_b", "Gamma_A", "Nstar_A", "flag"], rows2,
         "E4: half-life N* = ln2/Gamma at mu_b (box A), Gamma from a cubic spline of ln Gamma in |lambda|^(-1/2) over "
         "C170_gamma_lambda_boxes.csv box A (status ok/ok_broad); box couplings g2, gY, y_t, g3 those of m_t = 172.60; "
         "lambda_SM(mu_b; m_t) from sm_provider central (alpha_s 0.1180, M_h 125.13); flag extrap = linear "
         "extrapolation of ln Gamma in x beyond the table (x > 18, lambda > -0.00309)")
    res["task2_grid_rows"] = len(rows2)
    sm_rows = rcsv(BOXSM_CSV)
    rows2b = []
    for r in sm_rows:
        b, mt = r["box"], float(r["m_t"])
        lsm = e4_sm.lam(mt, float(r["mu_GeV"]))
        g, fl = boxes[b].gamma(lsm)
        rows2b.append([b, float(r["mu_GeV"]), mt, lsm, float(r["lambda_SM"]), g, float(r["Gamma_direct"]),
                       LN2 / g, float(r["Nstar"]), fl])
    wcsv("E4_Nstar_boxes.csv", ["box", "mu_GeV", "m_t", "lambda_SM_mine", "lambda_SM_C170", "Gamma_spline",
                                "Gamma_direct_C170", "Nstar_spline", "Nstar_C170", "flag"], rows2b,
         "E4: N* = ln2/Gamma(lambda_SM(mu_box; m_t)) in the five C170 boxes (box couplings of 172.60); C170 columns "
         "from C170_lambdaSM_Nstar_boxes.csv (Gamma_direct, Nstar)")

    # ---------------- Task 3: later start
    taus = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    mts3 = [172.2, 172.6, 173.0, 173.4]
    rows3 = []
    res["task3"] = {}
    crit3 = {}
    for t0 in taus:
        et5, etinf = eta_from(t0)
        L0 = math.sqrt(math.cosh(2 * t0))
        mu0 = MU_B / L0
        Iall = [I_from(nodes[mt]["gamma"], t0) for mt in MT_MAIN]
        mc, mcf = crit_from(Iall)
        crit3[t0] = (mc, mcf)
        for mt in mts3:
            g = nodes[mt]["gamma"]
            It = I_from(g, t0)
            gt = math.exp(float(lng_spline(g)(t0)))
            lam0 = e4_sm.lam(mt, mu0)
            rows3.append([t0, L0, mu0, et5, etinf, mt, lam0, It, math.exp(-It), gt, LN2 / gt, It / gt, It / gt / et5,
                          mc, mcf])
    hdr3 = ["tau0", "L0_over_Lb", "mu0_GeV", "eta_rem_to_tau5", "eta_rem_to_inf", "m_t", "lambda_SM_mu0", "I_tau0",
            "P_tau0", "gamma_tau0", "Nstar_tau0=ln2/gamma", "Neff_rem=I/gamma_tau0", "Neff_rem/eta_rem", "m_c_tau0",
            "m_c_flag"]
    wcsv("E4_later_start.csv", hdr3, rows3,
         "E4: start at tau0 on the same branch; I(tau0) = int_tau0^5 gamma dtau/(hLb sqrt(cosh 2tau)) with the run05 "
         "node widths (X_main shards, column gamma; cubic spline of ln gamma in u, Simpson 20001 pts); gamma at "
         "non-node tau0 from that spline; m_c = root of a cubic spline of ln I(tau0; m_t) over m_t = 172.0..173.8 at "
         "P = 1/2; eta in units of L_b (light-crossing times of the instantaneous box)")
    res["task3"]["rows"] = [dict(zip(hdr3, r)) for r in rows3]
    mono = {}
    for mt in mts3:
        ps = [r[8] for r in rows3 if r[5] == mt]
        mono["%.1f" % mt] = bool(all(b > a for a, b in zip(ps, ps[1:])))
    res["task3"]["P_monotone_in_tau0"] = mono
    # cross-check of extrapolated m_c(tau0): alpha_s = 0.1189 shards (m_t 172.4..174.0, step 0.4), m_c shifted by the
    # tau0 = 0 difference m_c(0.1189) - m_c(0.1180) (assumes the alpha_s shift of m_c is independent of tau0)
    G = {}
    sh = os.path.join(RUN05, "shards")
    for fn in sorted(os.listdir(sh)):
        if fn.startswith("X_als_u"):
            for c in json.load(open(os.path.join(sh, fn), encoding="utf-8"))["cols"]:
                if abs(c["als"] - 0.1189) < 1e-9:
                    G[(round(c["mt"], 2), round(c["u"], 4))] = c["gamma"]
    mts89 = sorted({k[0] for k in G})
    xc = {}
    for t0 in taus:
        I89 = [I_from(np.array([G[(m, round(float(u), 4))] for u in UN11]), t0) for m in mts89]
        sp = CubicSpline(np.array(mts89), np.log(I89))
        try:
            xc[t0] = float(brentq(lambda z: sp(z) - math.log(LN2), mts89[0], mts89[-1], xtol=1e-12))
        except ValueError:
            xc[t0] = None
    d0 = xc[0.0] - crit3[0.0][0]
    res["task3"]["m_c_crosscheck_alphas0.1189"] = {
        "%.2f" % t: dict(m_c_main=crit3[t][0], flag=crit3[t][1], m_c_0p1189=xc[t],
                         m_c_0p1189_shifted=(xc[t] - d0) if xc[t] else None) for t in taus}
    res["task3"]["alphas_shift_tau0_0"] = d0
    # fine-tau monotonicity and the race pairs
    rows5 = []
    for t0 in np.round(np.arange(0.0, 4.5001, 0.1), 4):
        L0 = math.sqrt(math.cosh(2 * t0))
        et5, _ = eta_from(float(t0))
        for mt in (172.2, 172.6, 173.0):
            g = nodes[mt]["gamma"]
            It = I_from(g, float(t0))
            gt = math.exp(float(lng_spline(g)(float(t0))))
            rows5.append(["branch", float(t0), MU_B / L0, mt, LN2 / gt, It / gt, et5, math.exp(-It), ""])
    for r in rows2b:
        rows5.append(["box_" + r[0], "", r[1], r[2], r[8], "", "", "", "C170 Nstar (box couplings of 172.60)"])
    wcsv("E4_race_panel.csv", ["series", "tau0", "mu_GeV", "m_t", "Nstar", "Neff_remaining", "eta_remaining_to_tau5",
                               "P", "note"], rows5,
         "E4 figure data 'the race': static half-life N*(mu) of the five C170 boxes (Nstar column of "
         "C170_lambdaSM_Nstar_boxes.csv) and, along the expanding branch, for a start at tau0 (mu0 = mu_b/sqrt(cosh 2tau0)): "
         "the half-life of a static box at mu0 with the couplings of each m_t (ln2/gamma(tau0), run05 node widths) and "
         "the effective remaining duration Neff = I(tau0)/gamma(tau0) in light-crossing times of that box; "
         "P = 2^(-Neff/N*) = exp(-I)")
    res["task5_fine_monotone"] = {"%.1f" % mt: bool(all(b[7] > a[7] for a, b in zip(
        [r for r in rows5 if r[0] == "branch" and r[3] == mt], [r for r in rows5 if r[0] == "branch" and r[3] == mt][1:])))
        for mt in (172.2, 172.6, 173.0)}

    # ---------------- Task 4: baseline
    m0 = brentq(lambda m: e4_sm.lam(m, MU_B), 170.0, 172.6, xtol=1e-10)
    c154 = json.load(open(C154, encoding="utf-8"))
    res["task4"] = dict(m0_mine=m0, m0_C154=c154["relative_form"]["m0"], m_c=(mc_ := summ["crit"]["0.1180"]["P1=0.5"]),
                        m_c_C154=c154["critical_mt"]["0.1180"]["P1=0.5"], diff=mc_ - m0)

    with open(os.path.join(OUT, "E4_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    # console summary
    print(json.dumps(res["task1_Neff_definition"], indent=1))
    print(json.dumps(res["task1_Neff_range_172.2_173.4"]), json.dumps(res["task1_check_mc"]))
    for r in rows:
        print("%.1f P1=%.4f arch=%s NstarA=%.1f Pid=%.4f Pid250=%.4f NeffA=%.1f Neffown=%.1f" % (
            r[0], r[4], r[5], r[7], r[10], r[11], r[12], r[13]))
    for r in rows2b:
        print(r[0], r[2], "lam %.3e vs %.3e" % (r[3] - r[4], 0), "Ns %.4g vs %.4g" % (r[7], r[8]), r[9])
    for r in rows3:
        print("t0=%.2f L0=%.3f mu0=%.3e eta5=%.2f etainf=%.2f mt=%.1f P=%.4f Ns=%.4g Neff=%.1f r=%.3f mc=%.4f %s" % (
            r[0], r[1], r[2], r[3], r[4], r[5], r[8], r[10], r[11], r[12], r[13], r[14]))
    print(mono, res["task5_fine_monotone"])
    print(res["task4"])
    for r in rows2[:6] + rows2[-3:]:
        print(r)


if __name__ == "__main__":
    main()
