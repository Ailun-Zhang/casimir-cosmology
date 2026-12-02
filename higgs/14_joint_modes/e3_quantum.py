# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_quantum.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 1: quantum stage of the production zero-mode chain, re-run to keep the phase-space ensemble.

Replicates zmlib/hr_part2.run_one (with the rt_quick seed rule for the u = 0 resonance) line by line: r-frame TDSE
tau in [0, 4.5], lens map, y-frame TDSE to tau = 6.5 with the production check list, and at tau_sw in {6.0, 6.5} the
p-cell Wigner weights (and the Madelung ensemble).  The production code only stores sums over the cells; here the
cells themselves are written to RES/wigner/wig_mt*_xi*.npz, together with the production classification
(P_surv, P_surv_rg) for regression against the archived runs.

Usage: python -B e3_quantum.py <mt> <xi> [<xi> ...]
"""
import sys
import json
import math
import time
import numpy as np

import e3_common as E
import hr_core as C                       # noqa: E402  (production, read-only)
from hr_potential import PotentialTable   # noqa: E402

BASE = dict(dr=0.01, rmax=16.0, r_c=10.0, cap0_r=20.0, deta=0.025, u_m=4.5, dy=0.003, ymax=64.0, fac=1.5,
            yfloor=10.0, cap0_y=10.0, du_max=0.002, cE=0.25, ny=320, npc=200, u_end=60.0,
            usw=[5.0, 5.5, 6.0, 6.5])
KEEP = (6.0, 6.5)

_orig_resonance = C.resonance


def _resonance(g, V, sigma, k=1, inner=None):          # rt_quick seed rule (ground level of the walled well)
    if inner is not None:
        n = int(inner)
        sub = C.Grid(g.dx, n * g.dx)
        Hs = C.h_sparse(sub, 0.5, np.ascontiguousarray(np.real(V[:n]))).toarray().real
        sigma = complex(float(np.linalg.eigvalsh(Hs)[0]), -0.0005)
    return _orig_resonance(g, V, sigma, k=k, inner=inner)


def run_one(mt, xi):
    t0 = time.time()
    o = dict(BASE)
    tab = PotentialTable(E.tpath(mt))
    gr = C.Grid(o["dr"], o["rmax"])
    fr = C.RFrame(tab, gr, xi, r_c=o["r_c"], cap0=o["cap0_r"])
    x, dx = gr.x, gr.dx
    lm = C.landmarks(x, fr.U_real(0.0), 4.4)
    E0, v0 = _resonance(gr, fr.V(0.0), 4.4 - 0.0005j, k=8, inner=lm["i_top"])
    lm0 = C.landmarks(x, fr.U_real(0.0), E0.real)
    psi = np.real(v0).astype(complex)
    psi[x > lm0["r_exit"]] = 0
    psi /= math.sqrt(np.sum(np.abs(psi) ** 2) * dx)
    um = o["u_m"]
    psi = C.evolve_r(psi, fr, 0.0, um, o["deta"], E0.real)
    try:
        rtop_m = C.landmarks(x, fr.U_real(um), E0.real)["r_top"]
    except Exception:
        rtop_m = 3.8
    gy = C.Grid(o["dy"], o["ymax"])
    Phi = C.map_r_to_y(psi, gr, gy, um, r_cut=x[fr.ic])
    yf = C.YFrame(tab, gy, xi, ytop0=rtop_m / float(C.hL(um)), fac=o["fac"], yfloor=o["yfloor"], cap0=o["cap0_y"])
    out, hist = {}, []

    def chk_y(u, Ph):
        _, M, W = yf.V(u)
        a2 = np.abs(Ph) ** 2
        ic = yf.icap
        rec = dict(u=u, M=M, hL=float(C.hL(u)), ytop=yf.ytop, ycap=yf.ycap, norm=float(np.sum(a2[:ic]) * gy.dx),
                   P_top=float(np.sum(a2[:yf.itop]) * gy.dx))
        if any(abs(u - s) < 1e-9 for s in KEEP):
            wc = C.wigner_cells(Ph, gy, yf.ycap, ny=o["ny"], npc=o["npc"])
            P = wc["P"]
            ii, kk = np.nonzero(np.abs(P) > 1e-12 * np.abs(P).max())
            y0, vv, w = wc["y"][ii], wc["p"][kk] / M, P[ii, kk]
            fate, _, info = C.classical_fates(y0, vv, u, xi, tab, u_end=o["u_end"])
            f2, _, _ = C.classical_fates(y0, vv, u, xi, tab, u_end=o["u_end"], rg=True)
            md = wc["mad"]
            f3, _, _ = C.classical_fates(md["y"], md["pm"] / M, u, xi, tab, u_end=o["u_end"])
            rec.update(W_sum=float(w.sum()), norm_in_taper=wc["norm_in"], P_surv=float(w[fate != 2].sum()),
                       P_und=float(w[fate == 0].sum()), P_surv_rg=float(w[f2 != 2].sum()),
                       P_und_rg=float(w[f2 == 0].sum()), P_surv_mad=float(md["w"][f3 != 2].sum()), cl=info,
                       n_traj=int(len(w)))
            tag = "u%.1f" % u
            out[tag + "_y"], out[tag + "_v"], out[tag + "_w"] = y0, vv, w
            out[tag + "_fate"], out[tag + "_fate_rg"] = fate.astype(np.int8), f2.astype(np.int8)
            out[tag + "_mad_y"], out[tag + "_mad_v"], out[tag + "_mad_w"] = md["y"], md["pm"] / M, md["w"]
            out[tag + "_mad_fate"] = f3.astype(np.int8)
            out[tag + "_rho_y"] = a2[:ic:4].astype(np.float32)          # |Phi|^2 on every 4th grid point
        hist.append(rec)

    C.evolve_y(Phi, yf, um, max(o["usw"]), checks=sorted(set([4.5] + list(o["usw"]))), on_check=chk_y,
               du_max=o["du_max"], cE=o["cE"])
    meta = dict(mt=mt, xi=xi, opt=o, E0=[E0.real, E0.imag], hist=hist, time_s=time.time() - t0,
                table=E.tpath(mt).replace("\\", "/"))
    np.savez_compressed(E.wpath(mt, xi), meta=json.dumps(meta), dy4=4 * gy.dx, **out)
    return meta


def archived(mt, xi):
    import os
    fn = os.path.join(E.ARCH, "part2", "p2_main_mt%.2f_xi%.4f.json" % (mt, xi))
    if not os.path.exists(fn):
        return None
    with open(fn, encoding="utf-8") as f:
        d = json.load(f)
    return {h["u"]: h for h in d["hist"] if "P_surv" in h}


if __name__ == "__main__":
    mt = float(sys.argv[1])
    for a in sys.argv[2:]:
        xi = float(a) if "/" not in a else 1.0 / 6.0
        m = run_one(mt, xi)
        ar = archived(mt, xi)
        for h in m["hist"]:
            if "P_surv" not in h:
                continue
            line = "mt=%.2f xi=%.4f u_sw=%.1f P_surv=%.9f P_surv_rg=%.9f mad=%.9f n=%d" % (
                mt, xi, h["u"], h["P_surv"], h["P_surv_rg"], h["P_surv_mad"], h["n_traj"])
            if ar and h["u"] in ar:
                a_ = ar[h["u"]]
                line += " | archive diff %.1e %.1e %.1e" % (h["P_surv"] - a_["P_surv"], h["P_surv_rg"] - a_["P_surv_rg"],
                                                           h["P_surv_mad"] - a_["P_surv_mad"])
            print(line, flush=True)
        print("  time %.1f s" % m["time_s"], flush=True)
