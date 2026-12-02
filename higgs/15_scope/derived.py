# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""E5 numbers for checks.json (work tree v13/E5_scope/):

* sections.json: the parts of results.json that do not need the portal node jobs, rebuilt from fresh outputs with the
  mapping of E5_summary.py: conventions (numbers), negative_delta_realtime(_full) (archived real-time table of
  higgs/07), seesaw (lines, ymax_vs_M, node_weights), singlet, checks (from E5_bsm_running.py), and the regression of
  the portal test node (largest |relative width difference| at M^2 = 0, if E5/portal/shards/TEST_u0.0000.json exists);
* named.json: the numbers that the PRD prints, read from v13/E5_scope/results.json (recomputed in --full, the archived
  file in --quick): delta per lambda_hphi and per zeta, the 0.05 GeV windows, the seesaw bound for one neutrino with
  m_nu = 0.05 eV, the singlet shifts at lambda_HS = 0.1, and lambda_hphi at the 1 % condition xi_H = 0.074.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import E5_summary as S  # noqa: E402

W = os.path.join(S.WORK, "v13", "E5_scope")


def main():
    os.makedirs(W, exist_ok=True)
    out = dict(conventions=dict(h_GeV=S.H, mu_b_GeV=S.MUB, phi_b_over_MPbar=S.PHIB,
                                delta_per_lambda_hphi=S.DELTA_PER_LAMHPHI, delta_per_zeta=S.DELTA_PER_ZETA))
    full, mid = S.realtime_dmc()
    out["portal"] = dict(negative_delta_realtime=mid, negative_delta_realtime_full=full)
    bf = os.path.join(S.WORK, "E5", "bsm_running.json")
    if os.path.exists(bf):
        bsm = json.load(open(bf, encoding="utf-8"))
        ss = {k: dict(boundary=v["boundary"], table=[dict(M=r["M"], y=r["y"], dlam_mub=r["dlam_b"], dmc=r["dmc"])
                                                    for r in v["rows"][::10]]) for k, v in bsm["seesaw_lines"].items()}
        out["seesaw"] = dict(lines=ss, ymax_vs_M=bsm["seesaw_ymax"], node_weights=bsm["node_weights"])
        out["singlet"], out["checks"] = bsm["singlet"], bsm["checks"]
    tf = glob.glob(os.path.join(S.WORK, "E5", "portal", "shards", "TEST_u0.0000.json"))
    if tf:
        t = json.load(open(tf[0], encoding="utf-8"))
        out["test_node_regression_max_rel"] = max(abs(x["rel"]) for x in t["regression"])
    with open(os.path.join(W, "sections.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    r = json.load(open(os.path.join(W, "results.json"), encoding="utf-8"))
    win = r["portal"]["windows"]["0.05"]
    rows = {(x["mS"], x["lam_HS"]): x for x in r["singlet"]["rows"]}
    nm = dict(delta_per_lambda_hphi=r["conventions"]["delta_per_lambda_hphi"],
              delta_per_zeta=r["conventions"]["delta_per_zeta"],
              lambda_hphi_window=win["lambda_hphi"], zeta_window=win["zeta"],
              seesaw_MN_n1_mnu0p05=r["seesaw"]["lines"]["n1_mnu0.05"]["boundary"]["0.05"]["M"],
              singlet_running_lamHS0p1_mS1e9=rows[(1e9, 0.1)]["dmc_running"],
              singlet_zero_mode_lamHS0p1=rows[(1e9, 0.1)]["dmc_zero_mode_estimate"],
              lambda_hphi_at_xi_0p074=(0.074 - 1.0 / 6.0) / r["conventions"]["delta_per_lambda_hphi"])
    with open(os.path.join(W, "named.json"), "w", encoding="utf-8") as f:
        json.dump(nm, f, indent=1)
    print(json.dumps(nm, indent=1), "\nregression", out.get("test_node_regression_max_rel"))


if __name__ == "__main__":
    main()
