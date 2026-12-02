# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_tables.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 9: tables for the report -- the zero mode against the barrier and against the non-zero modes, in time.

For each xi (m_t = 172.6, lambda(1/L) prescription, Madelung ensemble = positive weights):
  zero-mode quantiles y_50, y_99, y_99.9 of the trajectories that stay bounded, at tau = 6, 7.6, 9, 11;
  barrier top y_b; inflection point y_b/sqrt(3) (V'' < 0 between them);
  rms of the superhorizon non-zero modes in the bulk background (mass^2 = 12 xi h^2), sigma_nz(tau);
  the same for a background that sits at the top of the barrier (growing mode, mass^2 = -24 xi h^2).
Writes RES/tables_zero_vs_modes.json and prints the table.
"""
import json
import math
import os
import numpy as np
from scipy.special import hankel1

import e3_common as E
import e3_classical as K
import e3_modes as Md
from hr_potential import PotentialTable   # noqa: E402

XIS = [0.02, 0.04, 0.06, 0.07, 0.08, 0.10, 0.12, 1.0 / 6]
TAUS = [6.0, 7.617, 9.0, 11.0]


def sig_modes(tau, m2, qmax=1.0):
    """rms of the modes with q_n < qmax at time tau for constant mass^2 = m2 (lattice sum over the shells)."""
    v, c = Md.shells(70 * 70)
    nabs = np.sqrt(v.astype(float))
    q = 2 * math.pi * nabs / float(Md.hL(tau))
    sup = q < qmax
    if not sup.any():
        return 0.0, 0
    nu = math.sqrt(2.25 - m2)
    u2 = 0.25 * math.pi * q[sup] ** 3 * np.abs(hankel1(nu, q[sup])) ** 2 / (2 * math.pi * nabs[sup]) ** 3
    return float(math.sqrt(np.sum(c[sup] * u2))), int(c[sup].sum())


def main(mt=172.60):
    tab = PotentialTable(E.tpath(mt))
    out = {}
    for xi in XIS:
        d = np.load(E.wpath(mt, xi))
        y0, v0, w, f = d["u6.0_mad_y"], d["u6.0_mad_v"], d["u6.0_mad_w"], d["u6.0_mad_fate"]
        sd = K.saddle(xi, tab, False, u=9.0)
        row = dict(yb=sd["yb"], y_infl=sd["yb"] / math.sqrt(3), kappa=sd["kappa"], s_plus=sd["sp"],
                   P_bounded=float(w[f != 2].sum()), times={})
        b = f != 2
        y, v, t = y0[b].copy(), v0[b].copy(), 6.0
        wb = w[b]
        for tau in TAUS:
            if tau > t:
                y, v = K.evolve(y, v, t, tau, xi, tab, False, du=0.01)
                t = tau
            o = np.argsort(y)
            cw = np.cumsum(wb[o]) / wb.sum()
            qs = {q: float(y[o][min(np.searchsorted(cw, q), len(y) - 1)]) for q in (0.5, 0.99, 0.999)}
            yb_t = K.saddle(xi, tab, False, u=tau)["yb"]
            s_b, n_b = sig_modes(tau, 12 * xi)
            s_t, _ = sig_modes(tau, -sd["kappa"])
            row["times"]["%.3f" % tau] = dict(y50=qs[0.5], y99=qs[0.99], y999=qs[0.999], y_top=yb_t,
                                              n_modes_out=n_b, sig_bulk=s_b, sig_top=s_t,
                                              frac_spinodal=float(wb[(y > yb_t / math.sqrt(3))].sum()),
                                              dist999_over_sig=((yb_t - qs[0.999]) / s_b) if s_b > 0 else None)
        out["%.4f" % xi] = row
        print("xi=%.4f y_b=%.2f y_infl=%.2f s+=%.3f" % (xi, row["yb"], row["y_infl"], row["s_plus"]))
        for tk, r in row["times"].items():
            print("   tau=%s: y50=%.2f y99=%.2f y99.9=%.2f | top=%.2f | modes out %4d: rms bulk %.3f, at top %.3f | "
                  "weight in spinodal band %.2e | (top - y99.9)/rms = %s" % (
                      tk, r["y50"], r["y99"], r["y999"], r["y_top"], r["n_modes_out"], r["sig_bulk"], r["sig_top"],
                      r["frac_spinodal"], ("%.0f" % r["dist999_over_sig"]) if r["dist999_over_sig"] else "-"))
    with open(os.path.join(E.RES, "tables_zero_vs_modes.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
