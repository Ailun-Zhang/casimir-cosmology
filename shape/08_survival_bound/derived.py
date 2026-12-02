# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""Numbers that the PRD prints in a form derived from the E2 outputs (work tree v13/E2_survival_bound/):

* N_D = (Area D / (4 pi sigma_floor^2))^2, the number of states of the two aspect modes (Eq. v13-count),
* disk checks of the eigenvalue code: largest |2D panel value - Hankel value| (both resolutions),
* discretisation convergence of lambda_0 on D: largest |lambda_0(x1.5) - lambda_0(x1)| over the main 2D rows,
* effect of the cusp refinement on B: largest |B(48 directions) - B(refined)| (B_interp_check),
* dependence of the boundary on beta_- and the angle modes (A_dep): largest relative shift away from the rod cusp
  (both bracket ends), the bracket of the largest outward and inward shift at the cusp (theta = 270 deg), and the
  largest relative radius of a surviving history (lower bracket end, which survives), to compare with 1.05 D.
Writes v13/E2_survival_bound/derived_E2.json.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _shape_paths as WP  # noqa: E402

W = WP.wdir("v13/E2_survival_bound")


def main():
    r = json.load(open(os.path.join(str(W), "results.json"), encoding="utf-8"))
    b = json.load(open(os.path.join(str(W), "B_lambda0.json"), encoding="utf-8"))
    out = {"area_over_sigma_floor2": r["A"]["area_over_sigma_floor2"],
           "N_D": (r["A"]["area_over_sigma_floor2"] / (4 * math.pi)) ** 2}
    out["disk_check_max_abs_diff"] = max(max(abs(d["panels2d"] - d["hankel"]), abs(d["panels2d_x1p5"] - d["hankel_x1p5"]))
                                         for d in b["disk_checks"])
    out["region_D_max_dlam"] = max(x["dlam"] for x in b["rows"] if x["variant"] == "main" and x["method"] == "panels2d")
    out["cusp_refinement_max_dB"] = max(abs(x["B_unrefined48"] - x["B_main"]) for x in r["B_interp_check"])
    dep = r["A_dep"]
    cusp = [x for x in dep if abs(x["theta_deg"] - 270.0) < 1e-6]
    away = [x for x in dep if abs(x["theta_deg"] - 270.0) >= 1e-6]
    out["dep_away_from_cusp_max_abs_shift"] = max(max(abs(x["shift_lo"]), abs(x["shift_hi"])) for x in away)
    out["dep_cusp_max_outward_bracket"] = max((x for x in cusp), key=lambda x: x["shift_lo"])["shift_lo"], \
        max((x for x in cusp), key=lambda x: x["shift_lo"])["shift_hi"]
    out["dep_cusp_max_inward_bracket"] = min((x for x in cusp), key=lambda x: x["shift_hi"])["shift_lo"], \
        min((x for x in cusp), key=lambda x: x["shift_hi"])["shift_hi"]
    out["dep_largest_surviving_radius_rel"] = max(x["shift_lo"] for x in dep)
    out["thresholds_h_tx"] = {k: (v["tx"] if isinstance(v, dict) else v) for k, v in r["C_thresholds"].items()}
    with open(os.path.join(str(W), "derived_E2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
