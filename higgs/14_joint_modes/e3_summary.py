# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_summary.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 10: collect the results (no computation): RES/E3_results.json, E3_dP_table.csv, E3_xic.csv.
Usage: python -B e3_summary.py
"""
import csv
import json
import math
import os
import numpy as np

import e3_common as E
import e3_joint as J
import e3_modes as Md


def jl(name):
    with open(os.path.join(E.RES, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    out = dict(units="y = phi/h, tau = h t; xi at mu_b; m_t in GeV; alpha_s = 0.1180, M_h = 125.13",
               tau_T=Md.TAU_T, tau_1=Md.TAU1, N_T=0.5 * math.log(math.cosh(2 * Md.TAU_T)),
               N_1=0.5 * math.log(math.cosh(2 * Md.TAU1)))
    # maximum of the growing-mode field
    mf = J.MaxField()
    d = np.load(os.path.join(E.RES, "maxfield_main.npz"))
    dd = np.load(os.path.join(E.RES, "maxfield_deep.npz"))
    rows = []
    for i, p in enumerate(d["ps"]):
        m = d["mx"][i].mean(axis=1)
        e = d["mx"][i].std(axis=1) / math.sqrt(d["mx"].shape[2])
        inc = np.diff(d["mx"][i], axis=0)
        r = 2.0 ** (-0.5 * (p - 3))
        rows.append(dict(p=float(p), s_plus=0.5 * (p - 3), Z3=float(d["Z"][i]), M_K8=m[0], M_K16=m[1], M_K32=m[2],
                         sem=float(e[2]), inc_8_16=float(inc[0].mean()), inc_16_32=float(inc[1].mean()),
                         inc_sem=float(inc[1].std() / math.sqrt(inc.shape[1])),
                         ratio_measured=float(inc[1].mean() / inc[0].mean()), ratio_theory=r, M_inf=mf.M_inf(float(p)),
                         std_max=float(d["mx"][i, 2].std())))
    out["maxfield"] = rows
    deep = []
    for i, p in enumerate(dd["ps"]):
        inc = np.diff(dd["mx"][i], axis=0)
        j = int(np.argmin(np.abs(d["ps"] - p)))
        pred = (d["mx"][j, 2] - d["mx"][j, 1]).mean() * (1 + 2.0 ** (-0.5 * (p - 3)))
        deep.append(dict(p=float(p), inc_16_32=float(inc[0].mean()), inc_32_64=float(inc[1].mean()),
                         sum_16_64=float(inc.sum(axis=0).mean()), sum_sem=float(inc.sum(axis=0).std() / math.sqrt(inc.shape[1])),
                         sum_predicted_from_main=float(pred)))
    out["maxfield_deep"] = deep
    print("maximum of the growing-mode field, E[max]/sigma_ref:")
    for r in rows:
        print("  p=%.2f s+=%.3f: K=8 %.3f  K=16 %.3f  K=32 %.3f(+-%.3f) | increments %.3f %.3f  ratio %.3f (2^-s = %.3f)"
              " | K->inf %.3f | std %.2f" % (r["p"], r["s_plus"], r["M_K8"], r["M_K16"], r["M_K32"], r["sem"],
                                           r["inc_8_16"], r["inc_16_32"], r["ratio_measured"], r["ratio_theory"],
                                           r["M_inf"], r["std_max"]))
    for r in deep:
        print("  deep p=%.2f: increments 16->32 %.3f, 32->64 %.3f, sum %.3f +- %.3f (predicted %.3f)" % (
            r["p"], r["inc_16_32"], r["inc_32_64"], r["sum_16_64"], r["sum_sem"], r["sum_predicted_from_main"]))
    out["obsfrac"] = jl("obsfrac.json")
    out["rgcheck"] = jl("rgcheck.json")
    out["shell_factors_critical"] = jl("shell_factors_mt172.60_xi0.0700_cwin0.10.json")
    out["shell_factors_band"] = jl("shell_factors_mt172.60_xi0.0700_cwin1.50.json")
    out["cascade"] = {}
    for fn in sorted(os.listdir(E.RES)):
        if fn.startswith("cascade_mc_"):
            c = jl(fn)
            out["cascade"][fn[11:-5]] = dict(xi=c["xi"], lam=c["P"]["lam"], K=c["K"], n=c["n_ok"],
                                              ratio=c["mean_ratio"], sem=c["sem_ratio"])
    out["langevin"] = {}
    for fn in sorted(os.listdir(E.RES)):
        if fn.startswith("langevin_"):
            c = jl(fn)
            out["langevin"][fn[9:-5]] = dict(K=c["K"], eps=c["eps"], mode=c.get("mode", "full"), n=c["n_ok"],
                                              ratio=c["mean_ratio"], sem=c["sem_ratio"])
    # thresholds
    xic_rows = []
    out["xi_c"] = {}
    for mt in (172.20, 172.60, 172.96):
        post = J.post(mt)
        out["xi_c"]["%.2f" % mt] = post
        for k, v in post.items():
            tag, pr = k.split("|")
            row = dict(m_t=mt, variant=tag, prescription=pr, xi_c_zero=v["xi_c_zero"], xi_c_zero_side_rule=v["xi_c_zero_f2"])
            for key in ("dP", "dP_obs", "dP_nl", "dP_nl_obs"):
                row["xi_c_" + key] = v["xi_c"].get(key)
                row["shift_" + key] = v["shift"].get(key)
                row["xi_c_side_rule_" + key] = v["xi_c_f2"].get(key)
            xic_rows.append(row)
    with open(os.path.join(E.RES, "E3_xic.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(xic_rows[0].keys()))
        wr.writeheader()
        wr.writerows(xic_rows)
    # Delta P tables
    dprows = []
    for mt in (172.20, 172.60, 172.96):
        for tag in ("main", "best"):
            fn = os.path.join(E.RES, "joint_mt%.2f_%s.json" % (mt, tag))
            if not os.path.exists(fn):
                continue
            res = jl("joint_mt%.2f_%s.json" % (mt, tag))
            for k in sorted(res, key=lambda s_: (s_.split("|")[1], float(s_.split("|")[0]))):
                r = res[k]
                dprows.append(dict(m_t=mt, variant=tag, tau_m=r["um"], xi=r["xi"], prescription="rg" if r["rg"] else "1L",
                                   y_b=r["yb"], kappa=r["kappa"], s_plus=r["s_plus"], F_top=r["F_top"],
                                   sigma_ref=r["sigma_ref"], M_inf=r["M_inf"], E_max=r["Emax"], rho_sep=r["rho_sep"],
                                   W_in_1=r["W_in_1.00"], W_out_1=r["W_out_1.00"], P_zero_production=r["P_surv_prod"],
                                   P_zero_side_rule=r["P_surv_fates2"], dP_linear=r["dP"], dP_light_cone=r.get("dP_obs"),
                                   dP_nonlinear=r.get("dP_nl"), dP_nonlinear_light_cone=r.get("dP_nl_obs"),
                                   R_nl=r.get("R_nl")))
    with open(os.path.join(E.RES, "E3_dP_table.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(dprows[0].keys()))
        wr.writeheader()
        wr.writerows(dprows)
    print("\nDelta P (m_t, variant, xi, prescription): P_zero, dP_lin, dP_obs, dP_nl, dP_nl_obs, rho, E_max")
    for r in dprows:
        print("  %.2f %-4s tau_m=%.1f xi=%.4f %s: y_b=%6.3f s+=%.4f sig=%.4f Emax=%.3f rho=%.3e | P0=%.6f | dP %.3e  obs %s  nl %s"
              "  nl+obs %s" % (r["m_t"], r["variant"], r["tau_m"], r["xi"], r["prescription"], r["y_b"], r["s_plus"],
                               r["sigma_ref"], r["E_max"], r["rho_sep"], r["P_zero_production"] or float("nan"),
                               r["dP_linear"], "%.3e" % r["dP_light_cone"] if r["dP_light_cone"] is not None else "-",
                               "%.3e" % r["dP_nonlinear"] if r["dP_nonlinear"] is not None else "-",
                               "%.3e" % r["dP_nonlinear_light_cone"] if r["dP_nonlinear_light_cone"] is not None else "-"))
    # headline numbers
    head = {}
    for mt in (172.20, 172.60, 172.96):
        p = out["xi_c"]["%.2f" % mt]
        a, b = p["best|1L"], p["best|rg"]
        z = 0.5 * (a["xi_c_zero"] + b["xi_c_zero"])
        key = "dP_nl_obs"
        jn = 0.5 * (a["xi_c"][key] + b["xi_c"][key])
        jb = 0.5 * (a["xi_c"]["dP"] + b["xi_c"]["dP"])
        jf = 0.5 * (a["xi_c_f2"][key] + b["xi_c_f2"][key])
        head["%.2f" % mt] = dict(zero_1L=a["xi_c_zero"], zero_rg=b["xi_c_zero"], zero_mid=z,
                                 zero_half=0.5 * abs(a["xi_c_zero"] - b["xi_c_zero"]),
                                 joint_1L=a["xi_c"][key], joint_rg=b["xi_c"][key], joint_mid=jn,
                                 joint_half=0.5 * abs(a["xi_c"][key] - b["xi_c"][key]), shift_mid=jn - z,
                                 joint_mid_linear_any_region=jb, shift_mid_linear_any_region=jb - z,
                                 zero_rg_side_rule=b["xi_c_zero_f2"], joint_rg_side_rule=b["xi_c_f2"][key],
                                 joint_mid_side_rule=jf, joint_half_side_rule=0.5 * abs(a["xi_c_f2"][key] - b["xi_c_f2"][key]))
    out["headline"] = head
    print("\nheadline (midpoint of the two running prescriptions +- half difference):")
    for mt, h in head.items():
        print("  m_t=%s: zero mode %.4f(%.4f) -> joint %.4f(%.4f), shift %+.4f [linear, any region: %+.4f]; "
              "with the side-rule lambda(phi) baseline: %.4f(%.4f)" % (
                  mt, h["zero_mid"], h["zero_half"], h["joint_mid"], h["joint_half"], h["shift_mid"],
                  h["shift_mid_linear_any_region"], h["joint_mid_side_rule"], h["joint_half_side_rule"]))
    with open(os.path.join(E.RES, "E3_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
