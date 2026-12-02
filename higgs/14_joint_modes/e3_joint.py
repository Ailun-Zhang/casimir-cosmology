# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_joint.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 5: joint survival of the zero mode and the non-zero modes across the Hubble exit of the torus.

For each (m_t, xi, running prescription):
  1. the zero-mode phase-space ensemble at tau_sw (production Wigner cells, or the Madelung ensemble) is evolved
     classically to a matching time tau_m, when every near-critical trajectory sits on the unstable manifold of the
     saddle (top of the curvature barrier);
  2. for each trajectory near the separatrix the margin is its unstable coordinate at the saddle, c = -[(s_+ + 3)
     (y - y_b) + y'] / (2 s_+ + 3) (it equals the critical shift along (1, s_+) found by bisection to 5e-4);
     c_ref = c exp(-s_+ (tau_m - tau_1)) refers it to the exit time tau_1 of the lowest shell; every Wigner cell is
     spread uniformly over its rectangle;
  3. a region of the torus runs away iff c_ref < max_x C(x), where C is the growing-mode amplitude field of the
     non-zero modes, <|C_n|^2> = F_nu^2 |n|^-(3+2 s_+) / (16 pi^3) (Bunch-Davies vacuum, mass^2 = -kappa h^2 at the top);
  4. Delta P = sum_i w_i Prob[max_x C > c_ref,i]  over the trajectories that are bounded as zero modes.
Usage:
  python -B e3_joint.py run <mt> <tag> [xi ...]      tag in main | um76 | um90 | sw65 | mad
  python -B e3_joint.py shells <mt> <xi>             first-shell factors along actual near-critical trajectories
  python -B e3_joint.py post <mt>
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.interpolate import PchipInterpolator

import e3_common as E
import e3_classical as K
import e3_modes as Md
from hr_potential import PotentialTable   # noqa: E402

TAU1 = Md.TAU1
VARIANTS = dict(main=dict(usw=6.0, kind="wig", um=8.0), um76=dict(usw=6.0, kind="wig", um=7.6),
                best=dict(usw=6.0, kind="wig", um=7.6), bestmad=dict(usw=6.0, kind="mad", um=7.6),
                best65=dict(usw=6.5, kind="wig", um=7.6),
                um90=dict(usw=6.0, kind="wig", um=9.0), sw65=dict(usw=6.5, kind="wig", um=8.0),
                mad=dict(usw=6.0, kind="mad", um=8.0))
XIS = [0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 1.0 / 6]


# ---------------------------------------------------------------- maximum of the growing-mode field
class MaxField:
    """E[max]/sigma and the distribution of the maximum for all shells (K -> infinity), as a function of p."""

    def __init__(self, fn=None, scale=1.0):
        d = np.load(fn or os.path.join(E.RES, "maxfield_main.npz"))
        self.ps, self.Ks, self.mx = d["ps"], d["Ks"], d["mx"]
        self.m_top = self.mx[:, -1, :].mean(axis=1)                    # E[max_K], K = largest
        self.inc = (self.mx[:, -1, :] - self.mx[:, -2, :]).mean(axis=1)   # last octave increment
        self._m = PchipInterpolator(self.ps, self.m_top)
        self._i = PchipInterpolator(self.ps, np.log(self.inc))
        self.scale = scale

    def M_K(self, p):
        return float(self._m(p))

    def M_inf(self, p):
        r = 2.0 ** (-0.5 * (p - 3.0))
        return self.scale * (float(self._m(p)) + math.exp(float(self._i(p))) * r / (1.0 - r))

    def survival(self, p):
        """x -> Prob[max_x C / sigma_ref > x] (samples of the nearest p, shifted to M_inf(p))."""
        i = int(np.argmin(np.abs(self.ps - p)))
        s = np.sort(self.mx[i, -1, :] - self.m_top[i] + self.M_inf(p))
        n = len(s)
        return lambda x: 1.0 - np.searchsorted(s, np.asarray(x, float), side="right") / n

    def survival_obs(self, p, depths, fvals):
        """x -> E[ f(max/sigma - x) ; max/sigma > x ]: probability that the region {C > x sigma} meets the past
        light cone of a random observer (f = coverage of the dilated excursion set at depth t below the maximum)."""
        i = int(np.argmin(np.abs(self.ps - p)))
        s = self.mx[i, -1, :] - self.m_top[i] + self.M_inf(p)
        depths, fvals = np.asarray(depths, float), np.asarray(fvals, float)

        def fun(x):
            x = np.asarray(x, float)
            t = s.reshape((-1,) + (1,) * x.ndim) - x[None]
            return np.mean(np.where(t > 0, np.interp(t, depths, fvals), 0.0), axis=0)
        return fun


# ---------------------------------------------------------------- ensembles
def load_ensemble(mt, xi, usw, kind):
    d = np.load(E.wpath(mt, xi))
    t = "u%.1f" % usw
    if kind == "wig":
        return d[t + "_y"], d[t + "_v"], d[t + "_w"], d[t + "_fate"], d[t + "_fate_rg"]
    return d[t + "_mad_y"], d[t + "_mad_v"], d[t + "_mad_w"], d[t + "_mad_fate"], None


def sigma_ref(sd, shell_corr=0.0):
    """rms of the growing-mode field at tau_1 (all shells), in units of h."""
    p = 3.0 + 2.0 * sd["sp"]
    Z = Md.epstein(p, N=120)
    return Md.F_nu(sd["nu"]) / (4.0 * math.pi ** 1.5) * math.sqrt(Z * (1.0 + shell_corr)), p, Z


def cell_widths(y0, v0):
    """Half-widths of the Wigner cells: rows y_i with weights np.gradient(rows) (midpoint rule), uniform p-cells."""
    rows = np.unique(y0)
    wy = np.gradient(rows) if len(rows) > 1 else np.array([0.0])
    hy = 0.5 * wy[np.searchsorted(rows, y0)]
    vs = np.unique(np.round(v0, 9))
    hv = 0.5 * float(np.median(np.diff(vs))) if len(vs) > 1 else 0.0
    return hy, hv


GL7 = np.polynomial.legendre.leggauss(7)
GL3 = np.polynomial.legendre.leggauss(3)


def analyse(mt, xi, rg, usw=6.0, kind="wig", um=8.0, band=2.8, mf=None, full=False, bisect=False, smooth=True,
            nl=None, obs=None):
    """nl = (psi_of_D, R_nl): nonlinear version (margins mapped to the linearising coordinate Psi, maximum scaled by
    the cascade ratio R_nl);  obs = (depths, f): light-cone criterion."""
    t0 = time.time()
    tab = PotentialTable(E.tpath(mt))
    sd = K.saddle(xi, tab, rg, u=9.0)
    y0, v0, w, f1, f2 = load_ensemble(mt, xi, usw, kind)
    fprod = f2 if rg else f1
    yb, sp = sd["yb"], sd["sp"]
    cand = np.ones(len(w), bool) if full else ((y0 + np.maximum(v0, 0.0) / 3.0 > 0.45 * yb) | (y0 > 0.35 * yb))
    y, v = K.evolve(y0[cand], v0[cand], usw, um, xi, tab, rg)
    wc = w[cand]
    c_lin, d_lin = K.lin_coords(y, v, sd)
    g = math.exp(-sp * (um - TAU1))                         # refers amplitudes at um to tau_1
    inb = np.isfinite(y) & (np.abs(c_lin) * g < band) & (y < 190.0)
    c_ref = -c_lin[inb] * g                                 # margin (> 0: bounded as a zero mode), linear coordinate
    wb = wc[inb]
    lin_vs_bis = None
    if bisect:
        cs, _ = K.margins2(y[inb], v[inb], um, xi, tab, rg, sd)
        fin = np.isfinite(cs)
        lin_vs_bis = float(np.sqrt(np.mean((cs[fin] * g - c_ref[fin]) ** 2)))
    sig, p, Z = sigma_ref(sd)
    mf = mf or MaxField()
    S = mf.survival(p)
    # sub-cell smoothing: each cell is a uniform distribution over its rectangle (Wigner) or segment (Madelung)
    yc0, vc0 = y0[cand][inb], v0[cand][inb]
    if smooth and kind == "wig":
        hy, hv = cell_widths(y0, v0)
        hy = hy[cand][inb]
        e = 0.02
        ya, va = K.evolve(yc0 + e, vc0, usw, um, xi, tab, rg)
        yb_, vb_ = K.evolve(yc0, vc0 + e, usw, um, xi, tab, rg)
        Jy = -(K.lin_coords(ya, va, sd)[0] - c_lin[inb]) * g / e
        Jv = -(K.lin_coords(yb_, vb_, sd)[0] - c_lin[inb]) * g / e
        cc = (c_ref[:, None, None] + (Jv * hv)[:, None, None] * GL7[0][None, :, None]
              + (Jy * hy)[:, None, None] * GL3[0][None, None, :])
        wq = 0.25 * GL7[1][None, :, None] * GL3[1][None, None, :]
        half = np.abs(Jv * hv) + np.abs(Jy * hy)
    elif smooth and kind == "mad":
        o = np.argsort(yc0)
        dc = np.zeros(len(c_ref))
        dc[o] = 0.5 * np.gradient(c_ref[o])
        cc = c_ref[:, None, None] + dc[:, None, None] * GL7[0][None, :, None] + 0.0 * GL3[0][None, None, :]
        wq = 0.25 * GL7[1][None, :, None] * GL3[1][None, None, :]
        half = np.abs(dc)
    else:
        cc = c_ref[:, None, None]
        wq = np.ones((1, 1, 1))
        half = np.zeros(len(c_ref))
    pos = cc > 0
    pesc = np.sum(wq * np.where(pos, S(np.where(pos, cc, 0.0) / sig), 0.0), axis=(1, 2))
    fb = np.sum(wq * pos, axis=(1, 2))                       # bounded fraction of each cell
    dP = float(np.sum(wb * pesc))
    out = dict(mt=mt, xi=xi, rg=bool(rg), usw=usw, kind=kind, um=um, yb=float(yb), kappa=float(sd["kappa"]),
               s_plus=float(sp), nu_top=float(sd["nu"]), F_top=float(Md.F_nu(sd["nu"])), p=p, Z3=Z,
               sigma_ref=sig, M_inf=mf.M_inf(p), M_K32=mf.M_K(p), Emax=mf.M_inf(p) * sig,
               n_cand=int(cand.sum()), n_band=int(inb.sum()), dP=dP, dP_centres=None, lin_vs_bis_rms=lin_vs_bis,
               cell_halfwidth_median=float(np.median(half)), cell_halfwidth_q90=float(np.quantile(half, 0.9)))
    bc = c_ref > 0
    out["dP_centres"] = float(np.sum(wb[bc] * S(c_ref[bc] / sig)))
    cpos = np.where(pos, cc, 0.0)
    if obs is not None:
        So = mf.survival_obs(p, obs[0], obs[1])
        out["dP_obs"] = float(np.sum(wb * np.sum(wq * np.where(pos, So((cpos / sig).ravel()).reshape(cc.shape), 0.0),
                                                 axis=(1, 2))))
    if nl is not None:
        psi_fun, Rnl = nl
        pc = np.abs(psi_fun(-cpos))
        out["R_nl"] = float(Rnl)
        out["dP_nl"] = float(np.sum(wb * np.sum(wq * np.where(pos, S(pc / (Rnl * sig)), 0.0), axis=(1, 2))))
        if obs is not None:
            out["dP_nl_obs"] = float(np.sum(wb * np.sum(wq * np.where(
                pos, So((pc / (Rnl * sig)).ravel()).reshape(cc.shape), 0.0), axis=(1, 2))))
    # band weights with the smoothed cells (bounded side: 0 < c_ref < c; runaway side: -c < c_ref < 0)
    for c in (0.25, 0.5, 1.0, 1.5, 2.0):
        out["W_in_%.2f" % c] = float(np.sum(wb * np.sum(wq * ((cc > 0) & (cc < c)), axis=(1, 2))))
        out["W_out_%.2f" % c] = float(np.sum(wb * np.sum(wq * ((cc < 0) & (cc > -c)), axis=(1, 2))))
    out["rho_sep"] = 0.5 * (out["W_in_0.50"] + out["W_out_0.50"]) / 0.5
    out["rho_in_1"] = out["W_in_1.00"]
    out["dP_lin"] = out["rho_sep"] * out["Emax"]
    # baselines: production classification (stored), side-and-direction rule, smoothed cells
    out["P_surv_prod"] = float(w[fprod != 2].sum()) if fprod is not None else None
    f_out = K.fates2(y[~inb], v[~inb], um, xi, tab, rg, sd)
    P_rest = float(w[~cand].sum() + wc[~inb][f_out != 2].sum())
    out["P_surv_fates2"] = P_rest + float(wb[bc].sum())
    out["P_surv_smooth"] = P_rest + float(np.sum(wb * fb))
    out["P_noncand_runaway_prod"] = float(w[~cand][fprod[~cand] == 2].sum()) if fprod is not None else None
    out["d_stable_q99"] = float(np.quantile(np.abs(d_lin[inb]), 0.99)) if inb.any() else None
    out["time_s"] = time.time() - t0
    return out, dict(c_ref=c_ref, w=wb, y=y[inb], v=v[inb], half=half)


def nl_setup(mt, xi, sd, deep):
    """Nonlinear ingredients for the quartic with the same barrier top: Psi(D) and the cascade ratio R (K -> inf)."""
    import e3_cascade as Cs
    lam_eff = -12.0 * xi / sd["yb"] ** 2
    P, _, _ = Cs.load_table(xi, lam_eff)
    man = Cs.Manifold(P)
    Rs = {}
    for K, n in ((4, 40), (8, 40)) + (((16, 30),) if deep else ()):
        fn = os.path.join(E.RES, "cascade_mc_xi%.4f_lam%.5f_K%d.json" % (xi, abs(P["lam"]), K))
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                Rs[K] = json.load(f)["mean_ratio"]
        else:
            Rs[K] = Cs.mc(xi, K, n, lam_eff)["mean_ratio"]
    if 16 in Rs:
        r = (Rs[16] - Rs[8]) / (Rs[8] - Rs[4])
        Rinf = Rs[16] + (Rs[16] - Rs[8]) * r / (1 - r)
    else:
        r = 0.67
        Rinf = Rs[8] + (Rs[8] - Rs[4]) * r / (1 - r)
    return (man.psi_of_D, Rinf), dict(lam_eff=lam_eff, R_K={str(k): v for k, v in Rs.items()}, r=r, R_inf=Rinf)


def run(mt, tag, xis):
    var = VARIANTS[tag]
    mf = MaxField()
    obs = None
    if tag.startswith("best"):
        with open(os.path.join(E.RES, "obsfrac.json"), encoding="utf-8") as f:
            ob = json.load(f)
        obs = (ob["depths"], ob["f_mean"])
    fn = os.path.join(E.RES, "joint_mt%.2f_%s.json" % (mt, tag))
    res = {}
    if os.path.exists(fn):
        with open(fn, encoding="utf-8") as f:
            res = json.load(f)
    for xi in xis:
        for rg in (False, True):
            if var["kind"] == "mad" and rg and False:
                continue
            key = "%.4f|%s" % (xi, "rg" if rg else "1L")
            if tag.startswith("best") and xi < 0.16:
                tab_ = PotentialTable(E.tpath(mt))
                nl, info = nl_setup(mt, xi, K.saddle(xi, tab_, rg, u=9.0), deep=(abs(mt - 172.6) < 1e-6))
                o, arr = analyse(mt, xi, rg, mf=mf, nl=nl, obs=obs, **var)
                o["nl_info"] = info
            else:
                o, arr = analyse(mt, xi, rg, mf=mf, obs=obs, **var)
            res[key] = o
            np.savez_compressed(os.path.join(E.RES, "wigner", "band_mt%.2f_xi%.4f_%s_%s.npz" % (
                mt, xi, "rg" if rg else "1L", tag)), **arr)
            if "dP_nl" in o or "dP_obs" in o:
                print("   nonlinear: R=%s dP_nl=%s | light cone: dP_obs=%s dP_nl_obs=%s" % (
                    ("%.4f" % o["R_nl"]) if "R_nl" in o else "-", ("%.3e" % o["dP_nl"]) if "dP_nl" in o else "-",
                    ("%.3e" % o["dP_obs"]) if "dP_obs" in o else "-",
                    ("%.3e" % o["dP_nl_obs"]) if "dP_nl_obs" in o else "-"), flush=True)
            print("%s xi=%.4f %s: yb=%.3f s+=%.4f sig=%.4f Emax=%.3f | rho=%.3e W_in(1)=%.3e W_out(1)=%.3e | "
                  "dP=%.3e (centres %.3e, lin %.3e) | P_prod=%s P_f2=%.6f P_sm=%.6f | nband=%d  %.1fs" % (
                      tag, xi, "rg" if rg else "1L", o["yb"], o["s_plus"], o["sigma_ref"], o["Emax"], o["rho_sep"],
                      o["W_in_1.00"], o["W_out_1.00"], o["dP"], o["dP_centres"], o["dP_lin"],
                      ("%.6f" % o["P_surv_prod"]) if o["P_surv_prod"] is not None else "-", o["P_surv_fates2"],
                      o["P_surv_smooth"], o["n_band"], o["time_s"]), flush=True)
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)


# ---------------------------------------------------------------- first shells along actual trajectories
def shell_factors(mt, xi, rg, usw=6.0, um=8.0, nsamp=8, cwin=1.5):
    """Growing-mode amplitude of the lowest shells along actual near-critical zero-mode trajectories, relative to
    the constant-kappa Hankel value:  R_m = |u|^2 e^{-2 s_+ (tau - tau_1)} 16 pi^3 m^{(3+2s_+)/2} / F_nu^2."""
    tab = PotentialTable(E.tpath(mt))
    sd = K.saddle(xi, tab, rg, u=9.0)
    sp = sd["sp"]
    y0, v0, w, _, _ = load_ensemble(mt, xi, usw, "wig")
    yb = sd["yb"]
    cand = (y0 + np.maximum(v0, 0.0) / 3.0 > 0.45 * yb) | (y0 > 0.35 * yb)
    yc, vc, wc = y0[cand], v0[cand], w[cand]
    ye, ve = K.evolve(yc, vc, usw, um, xi, tab, rg)
    c_lin, _ = K.lin_coords(ye, ve, sd)
    g = math.exp(-sp * (um - TAU1))
    sel = np.nonzero(np.isfinite(ye) & (np.abs(c_lin) * g < cwin))[0]
    order = sel[np.argsort(-np.abs(wc[sel]))][:nsamp]
    taus, Y, V = K.evolve_path(yc[order], vc[order], usw, um, xi, tab, rg, du=0.02)
    F2 = Md.F_nu(sd["nu"]) ** 2
    ms = (1, 2, 3, 4, 5, 6)
    R = np.zeros((len(order), len(ms)))
    for j in range(len(order)):
        m2tab = np.array([K.m2_of(Y[i, j], taus[i], xi, tab, rg) for i in range(len(taus))])

        def m2(t, m2tab=m2tab):
            if t <= taus[0]:
                return m2tab[0]
            if t >= taus[-1]:
                return -sd["kappa"]
            return float(np.interp(t, taus, m2tab))
        for k, m in enumerate(ms):
            na = math.sqrt(m)
            tf = TAU1 + math.log(na) + 5.0
            ts, u, _ = Md.integrate_mode(na, m2, 4.6, tf, n_out=50)
            R[j, k] = abs(u[-1]) ** 2 * math.exp(-2 * sp * (tf - TAU1)) * 16 * math.pi ** 3 * m ** (0.5 * (3 + 2 * sp)) / F2
    wt = np.abs(wc[order])
    Rm = (R * wt[:, None]).sum(axis=0) / wt.sum()
    p = 3 + 2 * sp
    Z = Md.epstein(p, N=120)
    v_, c_ = Md.shells(9)
    mult = dict(zip(v_.tolist(), c_.tolist()))
    corr = sum(mult[m] * m ** (-0.5 * p) * (Rm[k] - 1.0) for k, m in enumerate(ms)) / Z
    return dict(mt=mt, xi=xi, rg=bool(rg), shells=list(ms), R_mean=Rm.tolist(), R_min=R.min(axis=0).tolist(),
                R_max=R.max(axis=0).tolist(), variance_correction=corr, n=len(order),
                y_at_usw=[float(Y[0].min()), float(Y[0].max())])


# ---------------------------------------------------------------- post-processing
def xi_c(P, frac=0.99):
    """Production recipe (zmlib/hr_post.xi_c): linear interpolation of P(xi)/P(1/6) to frac."""
    X16 = max(P)
    xs = sorted(P)
    R = [P[x] / P[X16] for x in xs]
    js = [j for j in range(len(xs)) if R[j] < frac and xs[j] < X16]
    if not js:
        return None
    j = max(js)
    x1, x2, r1, r2 = xs[j], xs[j + 1], R[j], R[j + 1]
    return x1 + (frac - r1) * (x2 - x1) / (r2 - r1)


def post(mt):
    out = {}
    for tag in VARIANTS:
        fn = os.path.join(E.RES, "joint_mt%.2f_%s.json" % (mt, tag))
        if not os.path.exists(fn):
            continue
        with open(fn, encoding="utf-8") as f:
            res = json.load(f)
        for pr in ("1L", "rg"):
            rows = {float(k.split("|")[0]): v for k, v in res.items() if k.endswith(pr)}
            if len(rows) < 3 or max(rows) < 0.16:
                continue
            P0 = {x: r["P_surv_prod"] if r["P_surv_prod"] is not None else r["P_surv_fates2"] for x, r in rows.items()}
            P2 = {x: r["P_surv_fates2"] for x, r in rows.items()}
            o = dict(xi_c_zero=xi_c(P0), xi_c_zero_f2=xi_c(P2), xi_c={}, shift={}, xi_c_f2={}, shift_f2={}, table={})
            for key in ("dP", "dP_obs", "dP_nl", "dP_nl_obs"):
                if not all((key in r) or x > 0.16 for x, r in rows.items()):
                    continue
                d = {x: (r[key] if key in r else r.get("dP_obs" if key.endswith("obs") else "dP", r["dP"]))
                     for x, r in rows.items()}
                o["xi_c"][key] = xi_c({x: P0[x] - d[x] for x in rows})
                o["shift"][key] = o["xi_c"][key] - o["xi_c_zero"] if o["xi_c"][key] and o["xi_c_zero"] else None
                # baseline with the side-and-direction classification (corrects the lambda(phi) rule, e3_rgcheck)
                o["xi_c_f2"][key] = xi_c({x: P2[x] - d[x] for x in rows})
                o["shift_f2"][key] = (o["xi_c_f2"][key] - o["xi_c_zero_f2"]
                                      if o["xi_c_f2"][key] and o["xi_c_zero_f2"] else None)
            for x in sorted(rows):
                r = rows[x]
                o["table"]["%.4f" % x] = dict(P_zero=P0[x], P_f2=P2[x], dP=r["dP"], dP_obs=r.get("dP_obs"),
                                              dP_nl=r.get("dP_nl"), dP_nl_obs=r.get("dP_nl_obs"),
                                              rel_loss_zero=1 - P0[x] / P0[max(P0)], rho=r["rho_sep"], Emax=r["Emax"],
                                              sigma=r["sigma_ref"], s_plus=r["s_plus"], yb=r["yb"], M_inf=r["M_inf"],
                                              W_in_1=r["W_in_1.00"], W_out_1=r["W_out_1.00"])
            out["%s|%s" % (tag, pr)] = o
    with open(os.path.join(E.RES, "joint_mt%.2f_post.json" % mt), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print("%-12s xi_c zero = %s (f2 %s) | joint: %s" % (
            k, "%.5f" % v["xi_c_zero"] if v["xi_c_zero"] else None,
            "%.5f" % v["xi_c_zero_f2"] if v["xi_c_zero_f2"] else None,
            "  ".join("%s %.5f (%+.5f)" % (a_, c_, v["shift"][a_]) for a_, c_ in v["xi_c"].items() if c_)))
        if k.endswith("rg"):
            print("%-12s   with the side-rule baseline: %s" % ("", "  ".join(
                "%s %.5f (%+.5f)" % (a_, c_, v["shift_f2"][a_]) for a_, c_ in v["xi_c_f2"].items() if c_)))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        mt, tag = float(sys.argv[2]), sys.argv[3]
        xis = [(1.0 / 6 if "/" in a else float(a)) for a in sys.argv[4:]] or XIS
        run(mt, tag, xis)
    elif mode == "shells":
        mt, xi = float(sys.argv[2]), float(sys.argv[3])
        cwin = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
        res = [dict(shell_factors(mt, xi, rg, cwin=cwin), cwin=cwin) for rg in (False, True)]
        for r in res:
            print(json.dumps(r))
        with open(os.path.join(E.RES, "shell_factors_mt%.2f_xi%.4f_cwin%.2f.json" % (mt, xi, cwin)), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    elif mode == "post":
        post(float(sys.argv[2]))
