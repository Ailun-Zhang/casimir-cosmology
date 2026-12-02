# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""Numbers that the PRD prints in a form derived from the E9 outputs (work tree v13/E9_beginnings/):

* edge ratio c/a at the two ends of the tetragonal survival interval, c/a = exp(-sqrt(3/2) beta) (p2_tetragonal.py),
* edge angle at the end of the survival interval of a single angle mode, G = exp(2 s X_12) with the basis of e9lib.py
  (p4_rhombo_bcc.py, cube: single angle X_12),
* curvature needed to cap a cycle of length L_b smoothly, (2 pi/L_b)^2, in units of the curvature 2V/M^2 supplied by
  the stress (REPORT Sec. 5.1), with V and C_free from p1_products.json and L_b^4 = (1 - f0) C_free/V, f0 = 0.299897.
* p4_runs_by_key: the runs of p4_rhombo_bcc.json keyed by kind, f0, name or angle (p4 collects them in the order in
  which its worker processes finish, so the list order differs between runs).
Writes v13/E9_beginnings/derived_E9.json; with --archived it reads the archived outputs in expected/ instead and writes
v13/E9_beginnings/archived/derived_E9.json, so that checks.json can compare the two.
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import _shape_paths as WP  # noqa: E402
import e9lib as E  # noqa: E402

W = WP.wdir("v13/E9_beginnings")


SRC = os.path.join(HERE, "expected", "v13", "E9_beginnings") if "--archived" in sys.argv else str(W)


def load(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return json.load(f)


def key(r):
    tag = r.get("name") if "name" in r else "alpha=%g" % r.get("alpha", float("nan"))
    return "%s | f0=%g | %s" % (r.get("kind"), r.get("f0", float("nan")), tag)


def main():
    p1, p2, p4 = load("p1_products.json"), load("p2_tetragonal.json"), load("p4_rhombo_bcc.json")
    s32 = np.sqrt(1.5)
    tet = p2["f0=0.30"]
    out = {"c_over_a_slab_boundary": float(np.exp(-s32 * tet["slab_boundary"])),
           "c_over_a_rod_boundary": float(np.exp(-s32 * tet["rod_boundary"]))}
    out["edge_shortening_max"] = 1.0 - out["c_over_a_slab_boundary"]
    run = [r for r in p4["runs"] if r.get("name") == "cube: single angle X_12" and abs(r.get("f0", -1) - 0.3) < 0.01]
    s_c = run[0]["s_c"]
    G = expm(2 * s_c * E.BASIS[2])
    ang = float(np.degrees(np.arccos(G[0, 1] / np.sqrt(G[0, 0] * G[1, 1]))))
    out.update(angle_mode_s_c=s_c, edge_angle_min_deg=min(ang, 180 - ang), edge_angle_max_deg=max(ang, 180 - ang),
               edge_angle_max_deviation_deg=abs(90 - ang))
    rb = {r["alpha_c"] for r in p4["rhombo_boundaries"] if "alpha_c" in r and abs(r["f0"] - 0.3) < 0.01}
    out["rhombohedral_angle_interval_deg"] = sorted(rb)
    f0 = 0.299897
    lb = ((1 - f0) * p1["C_free"] / p1["V"]) ** 0.25
    out.update(L_b=lb, cap_curvature_ratio=(2 * np.pi / lb) ** 2 / (2 * p1["V"]))
    out["p4_runs_by_key"] = {key(r): r for r in sorted(p4["runs"], key=key)}
    dst = os.path.join(str(W), "archived") if "--archived" in sys.argv else str(W)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "derived_E9.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "p4_runs_by_key"}, indent=1))


if __name__ == "__main__":
    main()
