# PROVENANCE: 04_calculations/code/20261201_restructure/E0_entropy_bound/e0b_budget_shapes.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E0b (2026-12-01): the emptiness budget of a time-symmetric turning point away from the cube.

At a turning point with K_ij = 0 and shape G the Friedmann constraint bounds the excitation energy by the vacuum energy
net of the shape-independent zero-mode energy Q/L, so in units of the cubic value the budget is

    b(G) / b(cube) = [Z_eff(G) - f0 Z_eff(cube)] / [(1 - f0) Z_eff(cube)],

with Z_eff = 15 Z_2(G, 0) - 45 Z_2(G, (1/2,1/2,1/2)) the AAA Standard Model plus static graviton (E8 core). The shapes are
those of the surviving set of time-symmetric beginnings (E9 REPORT.md sec. 3): the tetragonal axis (slab side down to
c/a = 0.912, rod spike up to c/a = 2.03), a single shear of the cube up to s = 0.381 (edge angle 60.5 deg), the
rhombohedral family (56.75 to 111.6 deg) and the body-centred cubic shape.
Used by PRD Sec. III A ("does not exceed its value at the cube by more than 2%, apart from three thin spikes ... 1.9
times") and report Sec. 13.6.
Run: python -I e0b_budget_shapes.py   (writes results/20261201_restructure/E0_entropy_bound/e0b_budget_shapes.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "09_shape_landscape"))  # package: E8 core of shape/09
from e8_core import Ewald, G_of, gram_from_basis, BCC_B  # noqa: E402

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wfile("v13/E0_entropy_bound/e0b_budget_shapes.json")
F0 = 0.299897
EW = Ewald(1.0)
Z0 = EW.zeff(np.eye(3))


def ratio(G):
    return float((EW.zeff(G) - F0 * Z0) / ((1.0 - F0) * Z0))


def tetragonal(r):
    a = r ** (-1.0 / 3.0)
    c = r ** (2.0 / 3.0)
    return np.diag([a * a, a * a, c * c])


def rhombo(alpha_deg):
    c = np.cos(np.radians(alpha_deg))
    G = np.array([[1, c, c], [c, 1, c], [c, c, 1]], float)
    return G / np.linalg.det(G) ** (1.0 / 3.0)


def main():
    res = {"f0": F0, "Zeff_cube": float(Z0), "tetragonal_c_over_a": {}, "single_shear_s": {}, "rhombohedral_deg": {}}
    for r in (0.912, 0.95, 1.0, 1.06, 1.13, 1.28, 1.44, 1.63, 1.84, 2.03):
        res["tetragonal_c_over_a"][f"{r:.3f}"] = ratio(tetragonal(r))
    for s in (0.1, 0.2, 0.3, 0.381):
        b = np.zeros(5)
        b[2] = s
        res["single_shear_s"][f"{s:.3f}"] = ratio(G_of(b))
    for al in (56.75, 60.0, 75.0, 90.0, 100.0, 109.4712, 111.6):
        res["rhombohedral_deg"][f"{al:.4f}"] = ratio(rhombo(al))
    res["bcc"] = ratio(gram_from_basis(BCC_B))
    # boundary of the surviving set in the aspect plane (E9 p3_aspect_map.json, f0 = 0.30): G = exp(2 rho (cos th X_d +
    # sin th X_d2)), X_d = diag(1,-1,0)/sqrt2, X_d2 = diag(1,1,-2)/sqrt6; slab axis th = 90, rod axis th = 30
    e9 = WP.find_archived("v13/E9_beginnings/p3_aspect_map.json") or HERE / "missing"  # package: archive of shape/10
    if e9.exists():
        rays = json.loads(e9.read_text())["rays"]
        Xd = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
        Xd2 = np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0)
        bnd = {}
        for ray in rays:
            if abs(ray.get("f0", 0) - F0) > 1e-3:
                continue
            last = None
            for rho, fate in ray["scan"]:
                if fate == "inflate3d":
                    last = rho
                else:
                    break
            if last is None:
                continue
            th = np.radians(ray["th"])
            M = 2 * last * (np.cos(th) * Xd + np.sin(th) * Xd2)
            G = np.diag(np.exp(np.diag(M)))
            bnd[f"{ray['th']:.1f}"] = {"rho_last_surviving": last, "budget_ratio": ratio(G)}
        res["aspect_boundary_last_surviving"] = bnd
    body = [v for k, v in res["tetragonal_c_over_a"].items() if float(k) <= 1.13]
    res["max_body_tetragonal_le_1.13"] = max(body)
    res["spike_tip_2.03"] = res["tetragonal_c_over_a"]["2.030"]
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
