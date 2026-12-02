# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_post.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 post: shift of xi_c (P_surv(xi_c) = 0.99 P_surv(1/6), m_t = 172.6, u_sw = 6) from the extra loss of e3_escape.
P(xi): archived production curve (C157_xi_quick.json, run05) plus the E3 re-run at xi = 0.074; Delta P(xi): linear
interpolation between the E3 xi values.  estimate: P - dP_est on both sides of the definition;
bound: P - dP_bound on the left, reference 0.99 P(1/6) without its own loss.
Usage: python -I e3_post.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as E  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402
from scipy.optimize import brentq  # noqa: E402


def xi_c(xs, P, ref):
    f = PchipInterpolator(xs, P)
    g = lambda x: f(x) - ref  # noqa: E731
    return float(brentq(g, xs[0], xs[-1])) if g(xs[0]) < 0 < g(xs[-1]) else None


def main():
    arch = json.load(open(E.ARCHIVE, encoding="utf-8"))["P"]
    rer = {round(r["xi"], 4): r for r in json.load(open(os.path.join(E.OUT, "rerun_summary.json"), encoding="utf-8"))}
    esc = {}
    for fn in glob.glob(os.path.join(E.OUT, "escape", "escape_xi*_*.json")):
        d = json.load(open(fn, encoding="utf-8"))
        esc[(round(d["xi"], 4), d["presc"])] = d
    out = dict(definition=__doc__, per_presc={})
    for presc, key, rkey in (("L", "P_surv|mt=172.60|u_sw=6.0", "P_surv"),
                             ("phi", "P_surv_rg|mt=172.60|u_sw=6.0", "P_surv_rg")):
        Pd = {float(k): v for k, v in arch[key].items()}
        Pd[0.074] = rer[0.074][rkey]
        xs = np.array(sorted(x for x in Pd if x >= 0.02))
        P = np.array([Pd[x] for x in xs])
        ex = sorted(x for (x, p) in esc if p == presc)
        if not ex:
            continue
        dE = np.interp(xs, ex, [esc[(x, presc)]["P_extra_est"] for x in ex])
        dB = np.interp(xs, ex, [esc[(x, presc)]["P_extra_bound"] for x in ex])
        P16 = Pd[max(Pd)]
        c0 = xi_c(xs, P, 0.99 * P16)
        cE = xi_c(xs, P - dE, 0.99 * (P16 - dE[-1]))
        cB = xi_c(xs, P - dB, 0.99 * P16)
        out["per_presc"][presc] = dict(
            xi_c_noKick=c0, xi_c_est=cE, xi_c_bound=cB, shift_est=cE - c0, shift_bound=cB - c0,
            P16=P16, dP_est={"%.4f" % x: esc[(x, presc)]["P_extra_est"] for x in ex},
            dP_bound={"%.4f" % x: esc[(x, presc)]["P_extra_bound"] for x in ex},
            W_candidates={"%.4f" % x: esc[(x, presc)]["W_candidates"] for x in ex},
            n_candidates={"%.4f" % x: esc[(x, presc)]["n_candidates"] for x in ex})
    pp = out["per_presc"]
    if "L" in pp and "phi" in pp:
        for t in ("noKick", "est", "bound"):
            a, b = pp["L"]["xi_c_" + t], pp["phi"]["xi_c_" + t]
            out["merged_" + t] = dict(mid=0.5 * (a + b), half=0.5 * abs(a - b))
    with open(os.path.join(E.OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "definition"}, indent=1))


if __name__ == "__main__":
    main()
