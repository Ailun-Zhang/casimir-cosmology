# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_rgcheck.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 side check: classification of slow trajectories in the lambda(phi) prescription of the production code.

hr_core.classical_fates declares a trajectory bounded when, at tau > max(tau_sw + 2, 7.5), y < y_b and
E < 0.9 V_b, with y_b, V_b and E computed with the FROZEN lambda(1/L) potential also when the force is that of
the lambda(phi) prescription (rg=True), whose barrier top lies further in.  Trajectories that sit between the two
tops with small velocity are then counted as bounded although they are beyond the top of the potential that moves
them.  Here the cells classified 'bounded' by the production rule and 'runaway' by the side-and-direction rule
(e3_classical.fates2) are integrated with the production acceleration, without any energy rule, to tau = 60.

Usage: python -B e3_rgcheck.py   -> RES/rgcheck.json
"""
import json
import os
import numpy as np

import e3_common as E
import e3_classical as K
from hr_potential import PotentialTable   # noqa: E402

CASES = [(172.20, 0.03), (172.20, 0.04), (172.60, 0.06), (172.60, 0.07)]


def main():
    out = {}
    for mt, xi in CASES:
        tab = PotentialTable(E.tpath(mt))
        d = np.load(E.wpath(mt, xi))
        y0, v0, w, f_rg = d["u6.0_y"], d["u6.0_v"], d["u6.0_w"], d["u6.0_fate_rg"]
        sd = K.saddle(xi, tab, True, u=9.0)
        sd1 = K.saddle(xi, tab, False, u=9.0)
        f2 = K.fates2(y0, v0, 6.0, xi, tab, True, sd, u_end=30.0)
        dis = (f_rg != 2) & (f2 == 2)                     # production: survives; side-and-direction rule: runaway
        rev = (f_rg == 2) & (f2 != 2)
        y, v = K.evolve(y0[dis], v0[dis], 6.0, 60.0, xi, tab, True, du=0.02, ycut=60.0)
        ran = ~np.isfinite(y) | (y > 30.0)
        y8, v8 = K.evolve(y0[dis], v0[dis], 6.0, 8.0, xi, tab, True, du=0.01)
        o = dict(yb_rg=sd["yb"], yb_1L=sd1["yb"], y_E09=0.827 * sd1["yb"], n_discordant=int(dis.sum()),
                 w_discordant=float(w[dis].sum()), w_discordant_runaway_at_tau60=float(w[dis][ran].sum()),
                 w_reverse=float(w[rev].sum()), y_at_tau8_range=[float(np.min(y8)), float(np.max(y8))] if dis.any() else None,
                 P_surv_rg_production=float(w[f_rg != 2].sum()), P_surv_rg_side_rule=float(w[f2 != 2].sum()))
        out["%.2f|%.4f" % (mt, xi)] = o
        print("mt=%.2f xi=%.3f: y_b(rg)=%.3f y_b(1L)=%.3f  discordant cells %d, weight %.3e, of which beyond y=30 at "
              "tau=60: %.3e ; y(tau=8) in [%.2f, %.2f] ; P_prod=%.6f P_side=%.6f" % (
                  mt, xi, o["yb_rg"], o["yb_1L"], o["n_discordant"], o["w_discordant"],
                  o["w_discordant_runaway_at_tau60"], o["y_at_tau8_range"][0], o["y_at_tau8_range"][1],
                  o["P_surv_rg_production"], o["P_surv_rg_side_rule"]), flush=True)
    with open(os.path.join(E.RES, "rgcheck.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
