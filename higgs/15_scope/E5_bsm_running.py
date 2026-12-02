# PROVENANCE: 04_calculations/code/20261201_restructure/E5_scope/E5_bsm_running.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
r"""E5 (2026-12-01): heavy states below 2 pi mu_b and the critical top mass.

(a) Type-I seesaw: n_N right-handed neutrinos of mass M_N with Yukawa y (Y = y * 1 on n_N flavours), L = -y Lbar H~ N.
    Below M_N: SM.  At mu = M_N (MS-bar, one loop): lambda_full = lambda_SM + n_N y^4/(16 pi^2) (heavy eigenvalue of the
    (nu, N) mass matrix: f(x) = x^2 (ln x/M^2 - 3/2), x = M^2 (1 + 2a - a^2), a = y^2 h^2/(2 M^2); the a^2 M^4 term).
    Above M_N, one-loop extra terms (V = lambda (H^dag H)^2):
       16pi^2 beta_lambda += 4 lambda T - 2 n y^4,  T = n y^2;   16pi^2 beta_yt += yt T;
       16pi^2 beta_y = y (3 yt^2 + T + 3/2 y^2 - 9/4 g2^2 - 3/4 gY^2).
    Seesaw relation: m_nu = y^2 v^2 / (2 M_N), v = 246.22 GeV.
(b) Real singlet S: V ⊃ (lam_HS/2) S^2 H^dag H + (lam_S/4) S^4 (+ A S H^dag H).  One loop (checked with the general
    quartic-tensor formula below): 16pi^2 beta_lambda += lam_HS^2/2; 16pi^2 beta_lamHS = lam_HS (12 lambda + 6 yt^2
    - 9/2 g2^2 - 3/2 gY^2 + 6 lam_S) + 4 lam_HS^2; 16pi^2 beta_lamS = 18 lam_S^2 + 2 lam_HS^2.
    Tree threshold (S integrated out at m_S with cubic A or vev): lambda_above = lambda_below + A^2/(2 m_S^2).
    Zero-mode estimate (m_S << mu_b): the constant S mode is an oscillator of frequency sqrt(lam_HS/2) r, adding
    Delta sigma = sqrt(lam_HS/8) to sigma_0 = 1.31.

SM couplings at the starting scale: production provider (sm_provider 'central', NNLO + 3-loop RGE), m_t = m_c = 172.96,
alpha_s = 0.1180, M_h = 125.13.  New-physics shifts are differences of two one-loop runs (with/without the new state)
from the same initial values, evaluated at mu_b and at the 11 hazard nodes mu(u) = mu_b / sqrt(cosh 2u).
Conversion to Delta m_c: node-weighted, Delta m_c = - sum_u W_u s_u Dlam_u / sum_u W_u s_u dlam_u/dm_t, with
W_u = Simpson weight x gamma_u / (h L_b sqrt(cosh 2u)) and s_u = d ln gamma_u / d lambda_u from the run05 node widths
(172.8 / 173.0 columns); plus the y_t shift of lambda_c (|lambda_c| ∝ y_t^0.63 at the first node).
Usage: python -B E5_bsm_running.py   -> <E5_WORK>/E5/bsm_running.json
"""
import os
import sys
import json
import math
import glob
import itertools

import numpy as np
from scipy.integrate import solve_ivp, simpson

ROOTP = None  # package: the research tree is not shipped
PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # package root
WORK = os.environ.get("E5_WORK") or os.environ.get("DNEC_HIGGS_WORK") or os.path.join(PKG, "output", "higgs", "manual")  # package: work tree of the higgs chain
os.environ["DNEC_HIGGS_WORK"] = WORK
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "higgs", "zmlib"))
import sm_provider as SP  # noqa: E402

PI = math.pi
K16 = 16 * PI ** 2
MUB = SP.MU_B
HLB = 0.00437243
V_EW = 246.22
MT, ALS, MH = 172.96, 0.1180, 125.13
UN = np.round(np.arange(0.0, 5.0001, 0.5), 6)
MU_NODES = MUB / np.sqrt(np.cosh(2 * UN))
LAMC = -0.0121
YT_EXP = 0.63
SIGMA0 = 1.31
DLAM_DMT_PAPER = -0.0066


# ----------------------------------------------------------------------------------------------- one-loop RGE
def rhs(t, y, M_N, n_N, sing):
    gY, g2, g3, yt, lam, yn, lhs, ls = y
    mu = math.exp(t)
    on = (n_N > 0) and (mu >= M_N)
    T = n_N * yn * yn if on else 0.0
    b = np.zeros(8)
    b[0] = 41.0 / 6 * gY ** 3
    b[1] = -19.0 / 6 * g2 ** 3
    b[2] = -7.0 * g3 ** 3
    b[3] = yt * (4.5 * yt ** 2 + T - 8 * g3 ** 2 - 2.25 * g2 ** 2 - 17.0 / 12 * gY ** 2)
    b[4] = (24 * lam ** 2 + 12 * lam * yt ** 2 - 6 * yt ** 4 - 3 * lam * (3 * g2 ** 2 + gY ** 2)
            + 3.0 / 8 * (2 * g2 ** 4 + (g2 ** 2 + gY ** 2) ** 2))
    if on:
        b[4] += 4 * lam * T - 2 * n_N * yn ** 4
        b[5] = yn * (3 * yt ** 2 + T + 1.5 * yn ** 2 - 2.25 * g2 ** 2 - 0.75 * gY ** 2)
    if sing is not None and mu >= sing["mS"]:
        b[4] += lhs ** 2 / 2
        b[6] = lhs * (12 * lam + 6 * yt ** 2 - 4.5 * g2 ** 2 - 1.5 * gY ** 2 + 6 * ls) + 4 * lhs ** 2
        b[7] = 18 * ls ** 2 + 2 * lhs ** 2
    return b / K16


def run(mu0, y0, mus, M_N=1e99, n_N=0, sing=None):
    mus = np.atleast_1d(mus)
    t1 = math.log(max(mus.max(), mu0))
    sol = solve_ivp(rhs, (math.log(mu0), t1), y0, args=(M_N, n_N, sing), dense_output=True, rtol=1e-11, atol=1e-14,
                    method="DOP853", max_step=0.25)
    out = []
    for m in mus:
        out.append(sol.sol(math.log(m)) if m >= mu0 else np.array(y0, float))
    return np.array(out)


def sm_at(mu):
    c = SP.coup_point(MT, ALS, MH, mu, "central")
    return [c["gY"], c["g2"], c["g3"], c["yt"], c["lam"]]


MUS = np.concatenate([[MUB], MU_NODES])


def shifts(mu0, extra0, M_N=1e99, n_N=0, sing=None, thr=0.0):
    """Delta lambda and Delta y_t at [mu_b, nodes] from new state starting at mu0 (< mu_b)."""
    base = sm_at(mu0)
    y_sm = run(mu0, base + [0.0, 0.0, 0.0], MUS)
    y_bsm0 = base + list(extra0)
    y_bsm0[4] += thr
    y_n = run(mu0, y_bsm0, MUS, M_N, n_N, sing)
    # scales below mu0: unchanged (EFT = SM below the threshold)
    dl = np.where(MUS >= mu0, y_n[:, 4] - y_sm[:, 4], 0.0)
    dyt = np.where(MUS >= mu0, y_n[:, 3] / y_sm[:, 3] - 1.0, 0.0)
    return dl, dyt


# ----------------------------------------------------------------------------------------------- node weights
def node_weights():
    sh = os.path.join(WORK, "r3", "holonomy_cross", "run05", "shards")
    R = {}
    for f in glob.glob(os.path.join(sh, "X_main_*.json")):
        for x in json.load(open(f, encoding="utf-8"))["cols"]:
            R[(round(x["mt"], 2), round(x["u"], 4))] = x
    sw = np.ones(len(UN))
    sw[1:-1:2], sw[2:-1:2] = 4.0, 2.0
    sw *= 0.5 / 3.0
    om = 1.0 / (HLB * np.sqrt(np.cosh(2 * UN)))
    g8 = np.array([R[(172.8, round(u, 4))]["gamma"] for u in UN])
    g0 = np.array([R[(173.0, round(u, 4))]["gamma"] for u in UN])
    l8 = np.array([R[(172.8, round(u, 4))]["lam"] for u in UN])
    l0 = np.array([R[(173.0, round(u, 4))]["lam"] for u in UN])
    gm = np.sqrt(g8 * g0)
    s = (np.log(g0) - np.log(g8)) / (l0 - l8)            # d ln gamma / d lambda at the node
    dldm = (l0 - l8) / 0.2                                # d lambda_u / d m_t
    Wt = sw * om * gm
    return dict(W=Wt, s=s, dldm=dldm, lam=np.sqrt(l8 * l0) * -1 if False else 0.5 * (l8 + l0),
                frac=(Wt / Wt.sum()).tolist(), dlnI_dmt=float(np.sum(Wt * s * dldm) / np.sum(Wt)))


NW = None


def dmc(dl_all, dyt_all):
    """Delta m_c (GeV) from Delta lambda at [mu_b, nodes] and relative Delta y_t."""
    dl = dl_all[1:]
    num = np.sum(NW["W"] * NW["s"] * dl)
    den = np.sum(NW["W"] * NW["s"] * NW["dldm"])
    d_lam = -num / den
    d_yt = abs(LAMC) * YT_EXP * dyt_all[1] / abs(DLAM_DMT_PAPER)
    return float(d_lam + d_yt), float(d_lam), float(d_yt), float(dl_all[0] / abs(DLAM_DMT_PAPER))


# ----------------------------------------------------------------------------------------------- singlet beta check
def tensor_check():
    """general one-loop scalar quartic beta (16pi^2 b_abcd = sum of three channels) for H (4 real) + S."""
    lam, lhs, ls = 0.13, 0.27, 0.41
    n = 5

    def V(p):
        h2 = sum(p[i] ** 2 for i in range(4))
        return lam * (h2 / 2) ** 2 + lhs / 2 * (h2 / 2) * p[4] ** 2 + ls / 4 * p[4] ** 4
    # quartic tensor by exact polynomial differentiation (finite differences on a quartic are exact up to rounding)
    L = np.zeros((n,) * 4)
    e = np.eye(n)
    hh = 0.5
    for a, b, c, d in itertools.product(range(n), repeat=4):
        if not (a <= b <= c <= d):
            continue
        s = 0.0
        for sa, sb, sc, sd in itertools.product((1, -1), repeat=4):
            s += sa * sb * sc * sd * V(hh * (sa * e[a] + sb * e[b] + sc * e[c] + sd * e[d]))
        val = s / (16 * hh ** 4)
        for p in set(itertools.permutations((a, b, c, d))):
            L[p] = val
    B = (np.einsum("abef,efcd->abcd", L, L) + np.einsum("acef,efbd->abcd", L, L) + np.einsum("adef,efbc->abcd", L, L))
    return dict(lam_check=L[0, 0, 0, 0] / 6 - lam, lhs_check=L[0, 0, 4, 4] - lhs, ls_check=L[4, 4, 4, 4] / 6 - ls,
                beta_lam_scalar=B[0, 0, 0, 0] / 6, expect_lam=24 * lam ** 2 + lhs ** 2 / 2,
                beta_lhs_scalar=B[0, 0, 4, 4], expect_lhs=lhs * (12 * lam + 6 * ls) + 4 * lhs ** 2,
                beta_ls_scalar=B[4, 4, 4, 4] / 6, expect_ls=18 * ls ** 2 + 2 * lhs ** 2)


def seesaw_threshold_check():
    """numerical check of the one-loop quartic threshold: heavy-eigenvalue CW at mu = M, coefficient of h^4."""
    M, y = 1.0, 1.0
    out = []
    for h in (1e-2, 5e-3):
        mD = y * h / math.sqrt(2)
        mp = 0.5 * (M + math.sqrt(M * M + 4 * mD * mD))
        x = mp * mp
        f = x * x * (math.log(x / M ** 2) - 1.5)
        out.append((h, f))
    # remove constant and h^2 parts: f = -1.5 - 2*(2a) + c4 h^4, a = mD^2/M^2 -> quartic coefficient via Richardson
    (h1, f1), (h2, f2) = out
    q1 = f1 + 1.5 + 2 * (y * y * h1 * h1)          # -2 eps (linear part) = -4a = -2 y^2 h^2
    q2 = f2 + 1.5 + 2 * (y * y * h2 * h2)
    c4 = (q1 / h1 ** 4 + q2 / h2 ** 4) / 2
    # V_heavy = -(2/(64 pi^2)) f  ->  Delta lambda (V = lam h^4/4) = -(2/(64 pi^2)) * 4 * c4
    return dict(c4=c4, expect_c4=y ** 4 / 2, dlam_threshold_EFT_minus_full=-(8 / (64 * PI ** 2)) * c4,
                expect=-y ** 4 / K16)


def main():
    global NW
    NW = node_weights()
    out = dict(inputs=dict(mt=MT, alpha_s=ALS, Mh=MH, mu_b=MUB, nodes_mu=MU_NODES.tolist(), v=V_EW),
               node_weights=dict(frac=NW["frac"], s=NW["s"].tolist(), dldm=NW["dldm"].tolist(),
                                 dlnI_dmt_per_GeV=NW["dlnI_dmt"]),
               checks=dict(tensor=tensor_check(), seesaw_threshold=seesaw_threshold_check()))
    # uniform-shift check of the conversion (must give Delta lambda / 0.0066 up to the node-slope difference)
    dl_u = np.full(len(MUS), 1e-3)
    out["checks"]["uniform_dlam_1e-3"] = dict(dmc=dmc(dl_u, np.zeros(len(MUS)))[0], paper=1e-3 / 0.0066,
                                              dlam_b_dmt_provider=(SP.lam_b(173.06) - SP.lam_b(172.86)) / 0.2)
    # ---------------- (a) seesaw grid
    Ms = 10 ** np.arange(10.0, math.log10(MUB) + 1e-9, 0.25)
    ys = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0])
    grid = {}
    for n_N in (1, 3):
        rows = []
        for M in Ms:
            for y in ys:
                thr = n_N * y ** 4 / K16
                dl, dyt = shifts(M, [y, 0.0, 0.0], M_N=M, n_N=n_N, thr=thr)
                d = dmc(dl, dyt)
                rows.append(dict(M=float(M), y=float(y), dlam_b=float(dl[0]), dmc=d[0], dmc_lam=d[1], dmc_yt=d[2],
                                 dmc_mub_only=d[3], thr=thr))
        grid[str(n_N)] = rows
    out["seesaw_grid"] = grid
    # seesaw line: y^2 = 2 M m_nu / v^2
    lines = {}
    for n_N, mnu in ((1, 0.05), (1, 0.0087), (3, 0.04)):
        rows = []
        for M in 10 ** np.arange(10.0, math.log10(MUB) + 1e-9, 0.05):
            y = math.sqrt(2 * M * mnu * 1e-9 / V_EW ** 2)
            thr = n_N * y ** 4 / K16
            dl, dyt = shifts(M, [y, 0.0, 0.0], M_N=M, n_N=n_N, thr=thr)
            d = dmc(dl, dyt)
            rows.append(dict(M=float(M), y=y, dlam_b=float(dl[0]), dmc=d[0], dmc_yt=d[2], dmc_nothr=None))
        # boundaries
        bd = {}
        for lim in (0.05, 0.35):
            Mx = None
            for a, b in zip(rows[:-1], rows[1:]):
                if abs(a["dmc"]) < lim <= abs(b["dmc"]):
                    la, lb = math.log10(a["M"]), math.log10(b["M"])
                    Mx = 10 ** (la + (lim - abs(a["dmc"])) * (lb - la) / (abs(b["dmc"]) - abs(a["dmc"])))
                    yx = math.sqrt(2 * Mx * mnu * 1e-9 / V_EW ** 2)
                    bd[str(lim)] = dict(M=Mx, y=yx)
                    break
            if Mx is None:
                bd[str(lim)] = None
        lines["n%d_mnu%g" % (n_N, mnu)] = dict(rows=rows, boundary=bd)
    out["seesaw_lines"] = lines
    # boundary in the (M, y) plane: y_max(M) for |dmc| < 0.05 / 0.35 (n_N = 1, 3), by bisection in y
    ymax = {}
    for n_N in (1, 3):
        rr = []
        for M in 10 ** np.arange(10.0, math.log10(MUB) + 1e-9, 0.5):
            res = {}
            for lim in (0.05, 0.35):
                def f(y):
                    dl, dyt = shifts(M, [y, 0.0, 0.0], M_N=M, n_N=n_N, thr=n_N * y ** 4 / K16)
                    return abs(dmc(dl, dyt)[0]) - lim
                lo, hi = 1e-3, 4.0
                if f(hi) < 0:
                    res[str(lim)] = ">4"
                    continue
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    if f(mid) < 0:
                        lo = mid
                    else:
                        hi = mid
                res[str(lim)] = 0.5 * (lo + hi)
            rr.append(dict(M=float(M), ymax=res,
                           M_from_seesaw_at_ymax_mnu0p05={k: (v * v * V_EW ** 2 / (2 * 0.05e-9) if isinstance(v, float) else None)
                                                          for k, v in res.items()}))
        ymax[str(n_N)] = rr
    out["seesaw_ymax"] = ymax
    # ---------------- (b) singlet
    sing_rows = []
    for mS in (1e3, 1e9, 1e13):
        for lhs in (0.01, 0.03, 0.1, 0.3, 1.0):
            sg = dict(mS=mS)
            dl, dyt = shifts(mS, [0.0, lhs, 0.1], sing=sg)
            d = dmc(dl, dyt)
            dsig = math.sqrt(lhs / 8)
            dmc_zm = abs(LAMC) * dsig / SIGMA0 / abs(DLAM_DMT_PAPER)
            sing_rows.append(dict(mS=mS, lam_HS=lhs, lam_S0=0.1, dlam_b=float(dl[0]), dmc_running=d[0],
                                  analytic_dlam_b_fixed_coupling=lhs ** 2 / (2 * K16) * math.log(MUB / mS),
                                  dsigma_zero_mode=dsig, dmc_zero_mode_estimate=dmc_zm))
    out["singlet"] = dict(rows=sing_rows,
                          tree_threshold=dict(formula="Delta lambda(mu_b) = A^2/(2 m_S^2) [= lam_HS^2/(4 lam_S) for a vev]",
                                              dmc_per_dlam_1em3=1e-3 / abs(DLAM_DMT_PAPER),
                                              window_0p05=0.05 * abs(DLAM_DMT_PAPER), window_0p35=0.35 * abs(DLAM_DMT_PAPER)))
    os.makedirs(os.path.join(WORK, "E5"), exist_ok=True)
    fn = os.path.join(WORK, "E5", "bsm_running.json")
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    # console summary
    print("checks", json.dumps(out["checks"], indent=1))
    print("node frac", np.round(NW["frac"], 3), "dlnI/dmt", NW["dlnI_dmt"])
    for k, v in lines.items():
        print(k, "boundaries", v["boundary"])
        for r in v["rows"][::8]:
            print("   M %.2e y %.3f dlam_b %+.2e dmc %+.4f (yt part %+.4f)" % (r["M"], r["y"], r["dlam_b"], r["dmc"], r["dmc_yt"]))
    for n_N, rr in ymax.items():
        print("n_N", n_N)
        for r in rr:
            print("   M %.2e ymax %s" % (r["M"], r["ymax"]))
    for r in sing_rows:
        print("singlet mS %.0e lamHS %.2f dlam_b %+.2e (fixed-coupling %+.2e) dmc_run %+.4f dmc_zm %+.3f" % (
            r["mS"], r["lam_HS"], r["dlam_b"], r["analytic_dlam_b_fixed_coupling"], r["dmc_running"], r["dmc_zero_mode_estimate"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
