# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_variance.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 step 2: variance of the non-zero Higgs modes (patch-coarse-grained, superhorizon k < aH) from the turn to
u = 26 (20 e-folds after u_sw = 6) for reference zero-mode histories:
  A: y0 = 0 (the surviving zero mode relaxes to the origin; masses 12 xi for all components);
  B: y0 = y_b(u) at all times (sits on the barrier top: radial m^2 = -24 xi, Goldstone-like massless) -- an
     envelope, not a trajectory (no trajectory stays on the separatrix; used only to show the growth rate).
plus mode-sum convergence (continuum density, start depth K_START, discrete shell N2_DISC).
Usage: python -I e3_variance.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as E  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from hr_potential import PotentialTable  # noqa: E402
import e3_modes as EM  # noqa: E402

UO = np.array([6.0, 7.0, 7.62, 8.0, 8.5, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0, 26.0])


def yb_of(lam, xi, u):
    g = lambda y: 12 * xi + lam.f(np.array([y]), u)[0] / y  # noqa: E731
    return brentq(g, 0.5, 200.0)


def main():
    tab = PotentialTable(E.TABLE)
    out = dict(u=UO.tolist(), units="y = phi/h; sigma^2 in units of h^2", runs={})
    for presc in ("L", "phi"):
        lam = EM.Lam(tab, presc)
        for xi in E.XIS:
            rA = EM.evolve(xi, lam, lambda uu: np.array([0.0]), UO, per_efold=10)
            ybs = {round(u, 3): yb_of(lam, xi, u) for u in np.arange(3.0, 26.01, 0.25)}

            def yB(uu):
                return np.array([yb_of(lam, xi, uu)])
            rB = EM.evolve(xi, lam, yB, UO[UO <= 12.0], per_efold=10)
            key = "xi=%.4f|%s" % (xi, presc)
            out["runs"][key] = dict(
                A_Syy_r=rA["Syy_r"][:, 0].tolist(), A_Syy_G=rA["Syy_G"][:, 0].tolist(),
                A_Syy_r_e2=rA["Syy_r_e2"][:, 0].tolist(), A_Syy_r_vsub=rA["Syy_r_vsub"][:, 0].tolist(),
                A_nmodes_superhorizon=rA["nmodes_sh"][:, 0].tolist(),
                B_Syy_r=rB["Syy_r"][:, 0].tolist(), B_Syy_G=rB["Syy_G"][:, 0].tolist(),
                B_Syy_r_vsub=rB["Syy_r_vsub"][:, 0].tolist(), B_Syy_r_e2=rB["Syy_r_e2"][:, 0].tolist(),
                y_b={"%.2f" % u: ybs[round(u, 3)] for u in (6.0, 8.0, 12.0, 26.0)},
                analytic_light_field_eq=1 / (32 * math.pi ** 2 * xi), n_modes=rA["n_modes"])
            print(key, "A sigma_r:", np.round(np.sqrt(rA["Syy_r"][:, 0]), 4).tolist(),
                  "B sigma_r:", np.round(np.sqrt(rB["Syy_r"][:, 0]), 3).tolist(), flush=True)
    # convergence (xi = 0.074, L): continuum density, start depth, discrete shell
    lam = EM.Lam(tab, "L")
    conv = {}
    for tag, kw in {"base": {}, "dense": dict(per_efold=20), "deep": "K60", "disc400": "N400"}.items():
        ks, nd = EM.K_START, EM.N2_DISC
        if kw == "K60":
            EM.K_START, kw = 60.0, {}
        if kw == "N400":
            EM.N2_DISC, kw = 400, {}
        kw = dict(dict(per_efold=10), **kw)
        r = EM.evolve(0.074, lam, lambda uu: np.array([0.0]), UO, **kw)
        conv[tag] = r["Syy_r"][:, 0].tolist()
        EM.K_START, EM.N2_DISC = ks, nd
    out["convergence_xi0.074_L_A"] = conv
    with open(os.path.join(E.OUT, "variance.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for k, v in conv.items():
        print(k, np.round(v, 5).tolist())


if __name__ == "__main__":
    main()
