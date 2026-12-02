# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_rerun.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 step 0: re-run the production real-time chain (run05 tables, m_t = 172.6, u_sw = 6) for the xi values of E3
and store the Wigner ensemble handed to the classical stage (y0, v0, weight) together with the production fates.

The production functions are used unchanged (rt_quick seed rule, hr_part2.run_one, hr_core); only wigner_cells is
wrapped to keep its output, and the output file names are redirected.  The archived P_surv values
(C157_xi_quick.json) are the regression target.
Usage: python -I e3_rerun.py [nworkers]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as E  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import rt_quick as RQ  # noqa: E402  (sets the C144 seed rule on hr_core.resonance)
import hr_core as HC  # noqa: E402
import hr_part2 as P2M  # noqa: E402

PDIR = os.path.join(E.OUT, "part2")
P2M.RES, P2M.P2 = E.OUT, PDIR
P2M.tpath = lambda mt: E.TABLE
P2M.fname = lambda mt, xi, tag: os.path.join(PDIR, "p2_%s_mt%.2f_xi%.4f.json" % (tag, mt, xi))

_orig_wc = HC.wigner_cells
_STORE = {}


def _wc(Phi, g, ycap, ny=320, npc=200, qcut=1e-7):
    wc = _orig_wc(Phi, g, ycap, ny=ny, npc=npc, qcut=qcut)
    _STORE["wc"] = wc
    return wc


HC.wigner_cells = _wc


def one(xi):
    t0 = time.time()
    o = P2M.run_one((E.MT, xi, dict(usw=[6.0], mad=False), "e3"))
    wc = _STORE["wc"]
    P = wc["P"]
    ii, kk = np.nonzero(np.abs(P) > 1e-12 * np.abs(P).max())
    M = float(HC.hL(6.0)) ** 3
    y0, v0, w = wc["y"][ii], wc["p"][kk] / M, P[ii, kk]
    np.savez_compressed(E.sample_path(xi), y0=y0, v0=v0, w=w, u0=6.0, xi=xi)
    h = [r for r in o["hist"] if "P_surv" in r][0]
    return dict(xi=xi, P_surv=h["P_surv"], P_surv_rg=h["P_surv_rg"], n=int(len(w)), W_sum=float(w.sum()),
                time_s=time.time() - t0)


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with open(E.ARCHIVE, encoding="utf-8") as f:
        arch = json.load(f)["P"]
    res = []
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for r in ex.map(one, E.XIS):
            k = "%.4f" % r["xi"]
            r["archived_P_surv"] = arch["P_surv|mt=172.60|u_sw=6.0"].get(k)
            r["archived_P_surv_rg"] = arch["P_surv_rg|mt=172.60|u_sw=6.0"].get(k)
            print(json.dumps(r), flush=True)
            res.append(r)
    with open(os.path.join(E.OUT, "rerun_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
