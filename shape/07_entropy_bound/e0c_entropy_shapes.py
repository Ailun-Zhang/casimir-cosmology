# PROVENANCE: 04_calculations/code/20261201_restructure/E0_entropy_bound/e0c_entropy_shapes.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E0c (2026-12-01): the largest entropy of the non-zero modes at a time-symmetric turning point away from the cube.

For a unimodular shape G the non-zero modes have energies (2 pi / L) e, e = sqrt((n - theta)^T G^{-1} (n - theta)), with
30 bosonic states per n != 0 (theta = 0) and 90 fermionic states per n (theta = (1/2,1/2,1/2), AAA). The emptiness
budget in units of 2 pi / L is b(G) = 0.2666 N_C^eff ratio(G), ratio from e0b_budget_shapes.py. The Gibbs state whose mean
energy equals b(G) has the largest entropy compatible with a bound on the mean energy (as in e0_entropy_bound.py for the
cube). Shapes: the cube (check: 33.14), the slab end of the surviving set (c/a = 0.912), the boundary at 45 deg in the
aspect plane, the tip of a rod spike (c/a = 2.03), the body-centred cubic shape and the rhombohedral end at 111.6 deg.
Run: python -I e0c_entropy_shapes.py   (writes results/.../E0_entropy_bound/e0c_entropy_shapes.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "09_shape_landscape"))  # package: E8 core of shape/09
sys.path.insert(0, str(HERE))
from e8_core import gram_from_basis, BCC_B  # noqa: E402
from e0b_budget_shapes import ratio, tetragonal, rhombo  # noqa: E402

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
OUT = WP.wfile("v13/E0_entropy_bound/e0c_entropy_shapes.json")
F0 = 0.299897
B_CUBE = 0.2666 * (1.0 - F0) * 25.515307   # 4.7614 at f0 = 0.30 (E0)
GB, GF = 30, 90
R = 14


def levels(G):
    Gi = np.linalg.inv(G)
    r = np.arange(-R, R + 1)
    n = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T.astype(float)
    eb = np.sqrt(np.einsum("ni,ij,nj->n", n, Gi, n))
    eb = eb[eb > 1e-12]
    k = n - 0.5
    ef = np.sqrt(np.einsum("ni,ij,nj->n", k, Gi, k))
    return eb, ef


def gibbs(eb, ef, b):
    def mean_E(beta):
        xb = np.exp(-beta * eb)
        xf = np.exp(-beta * ef)
        return GB * np.sum(eb * xb / (1 - xb)) + GF * np.sum(ef * xf / (1 + xf))

    beta = brentq(lambda t: mean_E(t) - b, 0.2, 200.0)
    xb = np.exp(-beta * eb)
    xf = np.exp(-beta * ef)
    lnZ = -GB * np.sum(np.log1p(-xb)) + GF * np.sum(np.log1p(xf))
    return float(lnZ + beta * b), float(1.0 / beta)


def main():
    Xd = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    Xd2 = np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    th = np.radians(45.0)
    G45 = np.diag(np.exp(np.diag(2 * 0.12 * (np.cos(th) * Xd + np.sin(th) * Xd2))))
    shapes = {"cube": np.eye(3), "slab_end_c/a=0.912": tetragonal(0.912), "boundary_45deg_rho=0.12": G45,
              "rod_spike_tip_c/a=2.03": tetragonal(2.03), "bcc": gram_from_basis(BCC_B),
              "rhombohedral_111.6deg": rhombo(111.6)}
    res = {"B_cube": B_CUBE}
    for name, G in shapes.items():
        rt = ratio(G)
        eb, ef = levels(G)
        S, T = gibbs(eb, ef, B_CUBE * rt)
        res[name] = {"budget_ratio": rt, "budget": B_CUBE * rt, "S_gibbs": S, "T_in_2pi_over_L": T}
        print("%-26s budget ratio %.4f  S_max %.2f  T %.4f" % (name, rt, S, T))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
