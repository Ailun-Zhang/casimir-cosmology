# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""Numbers that the PRD quotes from E3 (work tree v13/E3_joint_modes/), at m_t = 172.60 GeV, variant 'best' (Wigner
cells at tau_sw = 6, matching at tau_m = 7.6, nonlinear and light-cone corrections):
  N_1                   e-folds after the turn at which the lowest non-zero modes leave the Hubble radius
  kappa_over_xi         mass squared of the non-zero modes at the top of the curvature barrier, -kappa h^2, per xi_H
                        (E3_dP_table.csv column kappa at xi = 0.07)
  dP_1L, dP_rg          further loss of probability at xi_H = 0.07 in the two prescriptions (lambda at 1/L, at the field)
  xi_c_zero_mid/half    threshold of the zero mode alone: midpoint and half difference of the two prescriptions
  xi_c_joint_mid/half   the same with the non-zero modes;  shift = xi_c_joint_mid - xi_c_zero_mid
Writes v13/E3_joint_modes/derived_E3.json."""
import csv
import json
import os

W = os.path.join(os.environ.get("DNEC_HIGGS_WORK") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "output", "higgs", "manual"), "v13", "E3_joint_modes")


def main():
    res = json.load(open(os.path.join(W, "E3_results.json"), encoding="utf-8"))
    with open(os.path.join(W, "E3_xic.csv"), encoding="utf-8") as f:
        xic = {(r["m_t"], r["variant"], r["prescription"]): r for r in csv.DictReader(f)}
    with open(os.path.join(W, "E3_dP_table.csv"), encoding="utf-8") as f:
        dp = {(r["m_t"], r["variant"], r["prescription"], r["xi"]): r for r in csv.DictReader(f)}
    a, b = xic[("172.6", "best", "1L")], xic[("172.6", "best", "rg")]
    z1, z2 = float(a["xi_c_zero"]), float(b["xi_c_zero"])
    j1, j2 = float(a["xi_c_dP_nl_obs"]), float(b["xi_c_dP_nl_obs"])
    r1, r2 = dp[("172.6", "best", "1L", "0.07")], dp[("172.6", "best", "rg", "0.07")]
    out = dict(N_1=res["N_1"], tau_1=res["tau_1"], kappa_over_xi=float(r1["kappa"]) / 0.07,
               dP_1L=float(r1["dP_nonlinear_light_cone"]), dP_rg=float(r2["dP_nonlinear_light_cone"]),
               xi_c_zero=[z1, z2], xi_c_joint=[j1, j2],
               xi_c_zero_mid=0.5 * (z1 + z2), xi_c_zero_half=0.5 * abs(z2 - z1),
               xi_c_joint_mid=0.5 * (j1 + j2), xi_c_joint_half=0.5 * abs(j2 - j1))
    out["shift"] = out["xi_c_joint_mid"] - out["xi_c_zero_mid"]
    out["shift_1L"], out["shift_rg"] = j1 - z1, j2 - z2
    with open(os.path.join(W, "derived_E3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
