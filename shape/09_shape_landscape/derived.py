# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""Counts that the PRD prints from the E8 outputs (work tree v13/E8_shape_landscape/): number of classes of stationary
points found by the multistart search, number of symmetric lattice families scanned (each with all 7 twist
placements), the largest shear |beta| at which the AAA twist is still the minimum of Z_2 over flat connections and the
smallest at which it is not (t5, cube and BCC).  Writes v13/E8_shape_landscape/derived_E8.json."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _shape_paths as WP  # noqa: E402

W = WP.wdir("v13/E8_shape_landscape")


def main():
    t2 = json.load(open(os.path.join(str(W), "t2_search.json"), encoding="utf-8"))
    t5 = json.load(open(os.path.join(str(W), "t5_shear_holonomy.json"), encoding="utf-8"))
    fams = sorted({x["family"] for k in ("families_1d", "families_2d", "monoclinic") for x in t2[k]})
    out = {"n_classes": len(t2["classes"]), "class_hits": [c["count"] for c in t2["classes"]], "n_families": len(fams),
           "families": fams}
    for nm in ("cube", "BCC"):
        ok = [r["beta"] for r in t5[nm] if r["AAA_is_min"]]
        bad = [r["beta"] for r in t5[nm] if not r["AAA_is_min"]]
        out["AAA_min_largest_beta_" + nm] = max(ok)
        out["AAA_not_min_smallest_beta_" + nm] = min(bad) if bad else None
    with open(os.path.join(str(W), "derived_E8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
