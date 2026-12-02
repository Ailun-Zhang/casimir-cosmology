# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_escape.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 step 3: extra loss of the zero mode from the superhorizon non-zero Higgs modes (separate-universe kicks).

For every Wigner trajectory of the production classical stage (u_sw = 6, m_t = 172.6, run05 tables) that survives
without kicks, the local Hubble-patch value of the Higgs radial field at time u_c is y(u_c) + dy, where dy is the
superhorizon part of the non-zero radial modes, Gaussian with the variance S_r(u_c) computed by e3_modes along that
trajectory's own history.  A superhorizon mode obeys the same linear equation as a perturbation of the zero mode,
so the kicked patch is evolved with the production nonlinear classical equation and fate rule (hr_core.classical_
fates).  Delta_c(u_c) = smallest outward kick along (dy, dv) = Delta (1, c), c = S_yv/S_yy, that turns the
trajectory into a runaway (bisection).  The Goldstone-like modes shift |Phi| outward by d_G = sqrt(y^2 + 3 S_G) - y
(added deterministically: conservative).  Escape probability of the patch:
    estimate: p_i = max_{u_c} Phibar((Delta_c - d_G)/sigma_r),  sigma_r^2 = S_r(k < aH)
    bound:    2 max_{u_c} Phibar((Delta_c - d_G2)/sigma_r2),     sigma_r2^2 = S_r(k < 2aH) (adds the sub-Hubble modes
              that are tachyonic at the barrier top), i.e. the reflection-principle factor 2 (reflection-principle factor for the first passage of the accumulating displacement),
positive Wigner weights only, and no credit for runaway trajectories that a kick would bring back.
Usage: python -I e3_escape.py <xi> <presc: L|phi>
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as E  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import erfc  # noqa: E402
import hr_core as HC  # noqa: E402
from hr_potential import PotentialTable, H_GEV, MU_B  # noqa: E402
import e3_modes as EM  # noqa: E402

UC = np.arange(7.5, 16.01, 0.5)   # no superhorizon n != 0 mode exists before u = 7.62 (n = 1 crosses 2 pi = hL)
D_TEST = 2.5          # pre-filter kick (y units); the largest sigma_r found on the candidates is checked below
U_HIST = 16.0
N_NC = 3000


def phibar(x):
    return 0.5 * erfc(np.asarray(x, float) / math.sqrt(2))


def acc(yy, vv, uu, xi, tab, rg):        # copy of hr_core.classical_fates.acc (production force)
    hl = float(HC.hL(uu))
    a = -3 * math.tanh(2 * uu) * vv - 12 * xi * yy - tab.dU_on(hl * np.maximum(yy, 1e-9), uu) / hl ** 3
    if rg:
        ph = yy * H_GEV
        mu = np.sqrt(ph * ph + H_GEV ** 2 + (MU_B / math.sqrt(math.cosh(2 * min(uu, 8.0)))) ** 2)
        lr, br = tab.lam_of_mu(mu)
        a = a - (lr - tab.lam(uu)) * yy ** 3 - br * (ph * ph / (mu * mu)) * yy ** 3 / 4
    return a


def integrate(y, v, u0, u1, xi, tab, rg, y_run, rec_du=None):
    """production RK4 stepping (du = 0.01 for u < 8, 0.04 later), no fate decisions; runaways frozen."""
    y, v = np.array(y, float), np.array(v, float)
    u = float(u0)
    gone = np.zeros(len(y), bool)
    recu, recy = [u], [y.copy()]
    while u < u1 - 1e-12:
        du = min(0.01 if u < 8 else 0.04, u1 - u)
        m = ~gone
        ya, va = y[m], v[m]
        k1y, k1v = va, acc(ya, va, u, xi, tab, rg)
        k2y, k2v = va + 0.5 * du * k1v, acc(ya + 0.5 * du * k1y, va + 0.5 * du * k1v, u + 0.5 * du, xi, tab, rg)
        k3y, k3v = va + 0.5 * du * k2v, acc(ya + 0.5 * du * k2y, va + 0.5 * du * k2v, u + 0.5 * du, xi, tab, rg)
        k4y, k4v = va + du * k3v, acc(ya + du * k3y, va + du * k3v, u + du, xi, tab, rg)
        y[m] = ya + du / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v[m] = va + du / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        u += du
        gone |= (y > y_run) | ~np.isfinite(y)
        if rec_du is not None:
            recu.append(u)
            recy.append(y.copy())
    if rec_du is not None:
        return y, v, gone, np.array(recu), np.array(recy)
    return y, v, gone


def runaway(y, v, u0, xi, tab, rg):
    f, _, _ = HC.classical_fates(y, v, u0, xi, tab, rg=rg)
    return f == 2


def log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def main(xi, presc):
    t0 = time.time()
    rg = presc == "phi"
    tab = PotentialTable(E.TABLE)
    d = np.load(E.sample_path(xi))
    y0, v0, w = d["y0"], d["v0"], d["w"]
    f0, tdec0, info = HC.classical_fates(y0, v0, 6.0, xi, tab, rg=rg)
    P0 = float(w[f0 != 2].sum())
    y_run = info["y_run"]
    surv = np.nonzero(f0 != 2)[0]
    # states at the check times (all surviving trajectories, no decisions)
    ys, vs = y0[surv].copy(), v0[surv].copy()
    states = {}
    u = 6.0
    for uc in UC:
        if uc > u:
            ys, vs, _ = integrate(ys, vs, u, uc, xi, tab, rg, y_run)
            u = uc
        states[uc] = (ys.copy(), vs.copy())
    log("states done", len(surv))
    # reference covariance (y0 = 0 history) for the pre-filter directions
    lam = EM.Lam(tab, "phi" if rg else "L")
    # pre-filter: outward kick D_TEST with dv = 0 and with dv = +D_TEST (fast outward)
    cand, base_w = {}, {}
    base_any = np.zeros(len(surv), bool)
    for uc in UC:
        ys_, vs_ = states[uc]
        hit = np.zeros(len(surv), bool)
        fin = np.isfinite(ys_) & np.isfinite(vs_) & (np.abs(ys_) < y_run)
        base = ~fin
        base[fin] = runaway(ys_[fin], vs_[fin], uc, xi, tab, rg)
        base_w[uc] = float(w[surv[base]].sum())
        base_any |= base
        for cv in (0.0, 1.0):
            hit[fin] |= runaway(ys_[fin] + D_TEST, vs_[fin] + cv * D_TEST, uc, xi, tab, rg)
        hit &= ~base
        cand[uc] = np.nonzero(hit)[0]
        log("prefilter u_c=%.1f candidates %d (no-kick restart runaway: n=%d, w=%.2e)"
            % (uc, len(cand[uc]), int(base.sum()), base_w[uc]))
    allc = np.unique(np.concatenate([cand[uc] for uc in UC])) if len(UC) else np.array([], int)
    res = dict(xi=xi, presc=presc, P_surv_noKick=P0, n_traj=int(len(w)), n_surv=int(len(surv)),
               n_candidates=int(len(allc)), cand_per_uc={"%.1f" % uc: int(len(cand[uc])) for uc in UC},
               W_candidates=float(w[surv[allc]].sum()) if len(allc) else 0.0,
               restart_artifact_weight={"%.1f" % uc: base_w[uc] for uc in UC})
    if len(allc) == 0:
        res.update(P_extra_est=0.0, P_extra_bound=0.0, time_s=time.time() - t0)
        return res
    # dense histories of the candidates and their own linear-mode covariances
    yc0, vc0 = y0[surv[allc]], v0[surv[allc]]
    _, _, _, ru, ry = integrate(yc0, vc0, 6.0, U_HIST, xi, tab, rg, y_run, rec_du=True)

    def yhist(uu):
        if uu <= 6.0:
            return ry[0]
        j = min(int(np.searchsorted(ru, uu)), len(ru) - 1)
        j = max(j, 1)
        a = (uu - ru[j - 1]) / max(ru[j] - ru[j - 1], 1e-15)
        return (1 - a) * ry[j - 1] + a * ry[j]
    keys = ("Syy_r", "Syv_r", "Syy_G", "Syy_r_e2", "Syy_G_e2")
    cov = {k: np.zeros((len(UC), len(allc))) for k in keys}
    CH = 1500
    for a0 in range(0, len(allc), CH):
        sl = slice(a0, min(a0 + CH, len(allc)))
        cv = EM.evolve(xi, lam, lambda uu, sl=sl: yhist(uu)[sl], UC, per_efold=8)
        for k in keys:
            cov[k][:, sl] = cv[k]
        log("modes chunk", a0, "n_modes", cv["n_modes"])
    Syy = np.maximum(cov["Syy_r"], 1e-30)
    Syy2 = np.maximum(cov["Syy_r_e2"], 1e-30)
    cfac = np.where(cov["Syy_r"] > 0, cov["Syv_r"] / Syy, 0.0)
    pmax = np.zeros(len(allc))
    pmax2 = np.zeros(len(allc))
    best = [None] * len(allc)
    for iu, uc in enumerate(UC):
        loc = np.searchsorted(allc, cand[uc])
        if len(loc) == 0:
            continue
        ys_, vs_ = states[uc][0][cand[uc]], states[uc][1][cand[uc]]
        c = cfac[iu, loc]
        lo, hi = np.zeros(len(loc)), np.full(len(loc), D_TEST)
        ok = runaway(ys_ + hi, vs_ + c * hi, uc, xi, tab, rg)
        hi = np.where(ok, hi, 3 * D_TEST)     # direction (1, c) differs from the pre-filter directions
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            r = runaway(ys_ + mid, vs_ + c * mid, uc, xi, tab, rg)
            hi = np.where(r, mid, hi)
            lo = np.where(r, lo, mid)
        Dc = hi
        dG = np.sqrt(ys_ ** 2 + 3 * np.maximum(cov["Syy_G"][iu, loc], 0)) - ys_
        p = phibar((Dc - dG) / np.sqrt(Syy[iu, loc]))
        dG2 = np.sqrt(ys_ ** 2 + 3 * np.maximum(cov["Syy_G_e2"][iu, loc], 0)) - ys_
        p2 = phibar((Dc - dG2) / np.sqrt(Syy2[iu, loc]))
        pmax2[loc] = np.maximum(pmax2[loc], p2)
        log("u_c=%.1f bisection done, min Delta_c %.3f, max p %.3e, max p2 %.3e" % (uc, Dc.min(), p.max(), p2.max()))
        upd = p > pmax[loc]
        for j in np.nonzero(upd)[0]:
            best[loc[j]] = dict(u_c=float(uc), Delta_c=float(Dc[j]), sigma=float(math.sqrt(Syy[iu, loc[j]])),
                                d_G=float(dG[j]), y=float(ys_[j]), p=float(p[j]),
                                sigma2=float(math.sqrt(Syy2[iu, loc[j]])), p2=float(p2[j]))
        pmax[loc] = np.maximum(pmax[loc], p)
    # non-candidates: Delta_c > D_TEST at every u_c.  sigma from their own modes on a random sample (N_NC);
    # bound 2 Phibar((D_TEST - d_G)/(1.5 sigma_max_sample)) x their positive weight
    nc = np.setdiff1d(np.arange(len(surv)), allc)
    nc = nc[~base_any[nc]]        # restart artefacts (no-kick restart runs away; weight reported above)
    rng = np.random.default_rng(12345)
    smp = rng.choice(nc, size=min(N_NC, len(nc)), replace=False) if len(nc) else nc
    nc_bound, nc_worst, s_nc, dG_nc = 0.0, 0.0, 0.0, 0.0
    if len(smp):
        _, _, _, ru2, ry2 = integrate(y0[surv[smp]], v0[surv[smp]], 6.0, U_HIST, xi, tab, rg, y_run, rec_du=True)

        def yh2(uu):
            if uu <= 6.0:
                return ry2[0]
            j = max(min(int(np.searchsorted(ru2, uu)), len(ru2) - 1), 1)
            a = (uu - ru2[j - 1]) / max(ru2[j] - ru2[j - 1], 1e-15)
            return (1 - a) * ry2[j - 1] + a * ry2[j]
        cv = EM.evolve(xi, lam, yh2, UC, per_efold=8)
        s_nc = float(np.sqrt(np.max(cv["Syy_r_e2"])))
        ys_all = np.array([states[uc][0][smp] for uc in UC])
        dG_nc = float(np.nanmax(np.sqrt(ys_all ** 2 + 3 * np.maximum(cv["Syy_G_e2"], 0)) - ys_all))
        wnc = float(np.maximum(w[surv[nc]], 0).sum())
        dGj = np.sqrt(ys_all ** 2 + 3 * np.maximum(cv["Syy_G_e2"], 0)) - ys_all
        pj = np.max(np.minimum(1.0, 2 * phibar((D_TEST - dGj) / (1.5 * np.sqrt(np.maximum(cv["Syy_r_e2"], 1e-30))))), 0)
        wj = np.maximum(w[surv[smp]], 0)
        nc_bound = wnc * float((wj * pj).sum() / max(wj.sum(), 1e-300))          # sample-weighted mean
        nc_worst = wnc * float(min(1.0, 2 * phibar((D_TEST - dG_nc) / (1.5 * s_nc))))   # worst sigma with worst d_G
        log("non-candidates: n=%d, sample sigma2 max %.3f, d_G max %.3f, bound %.2e" % (len(nc), s_nc, dG_nc, nc_bound))
    wc = w[surv[allc]]
    est = float((wc * pmax).sum())
    bound_c = float((np.maximum(wc, 0) * np.minimum(2 * pmax2, 1)).sum())
    bound = bound_c + nc_bound
    order = np.argsort(-np.abs(wc) * pmax)[:8]
    # ensemble-level variance diagnostics on the candidates
    sig = np.sqrt(Syy2)
    res.update(P_extra_est=est, P_extra_bound=bound, P_extra_bound_candidates=bound_c,
               P_extra_bound_noncandidates=nc_bound, P_extra_noncand_worstcase=nc_worst, noncand_sample_sigma2_max=s_nc, noncand_dG_max=dG_nc,
               W_candidates_positive=float(np.maximum(wc, 0).sum()),
               top=[dict(w=float(wc[k]), **(best[k] or {})) for k in order],
               sigma_r_candidates={"%.1f" % uc: [float(np.min(sig[i])), float(np.median(sig[i])), float(np.max(sig[i]))]
                                   for i, uc in enumerate(UC)},
               sigma_max_candidates=float(sig.max()), prefilter_margin=float(D_TEST / sig.max()),
               time_s=time.time() - t0)
    return res


if __name__ == "__main__":
    xi = float(sys.argv[1])
    presc = sys.argv[2]
    r = main(xi, presc)
    fn = os.path.join(E.OUT, "escape", "escape_xi%.4f_%s.json" % (xi, presc))
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("top", "sigma_r_candidates")}), flush=True)
