# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/e2lib.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E2 common library: production nonlinear shape model (read-only import of the release package) and linear data.

Units and normalisation are those of the production code (shape/shapelib, C142/C153): leading cosh background,
h = 1, L_b = 1, Pi = L^3 beta' / C32, [beta, Pi] = 2 i delta with delta = DELTA0 (1 - r)^(-3/4) = 2.077e-4.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np

ROOT = None  # package: the research tree is not shipped
import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
RES = WP.wdir("v13/E2_survival_bound")
# keep every work-tree directory the release package creates inside our own results folder
pass  # package: DNEC_SHAPE_WORK is the work tree set by run.py
pass  # package: DNEC_OUT is left as set by the caller
LIB = Path(__file__).resolve().parents[1] / "shapelib"  # package: shape/shapelib of this package
sys.path.insert(0, str(LIB))
import C142_shape_nonlinear_threshold as C142   # noqa: E402
import C76_nonlinear_zero_mode as C76           # noqa: E402

R_SM = C76.R_ZM
KAP, DELTA, S_NAT = C76.widths(R_SM)
KAPPA_E, KAPPA_T = float(KAP[0]), float(KAP[2])
M_A = C142.lin_M(KAPPA_E, 0.0)          # transfer turn -> t = 14 (far future)
M_T = C142.lin_M(KAPPA_T, 0.0)
m11, m12 = float(M_A[0, 0]), float(M_A[0, 1])
SIG_FLOOR2 = 2 * m11 * m12 * DELTA


def G_of(tx):
    """G(|t_x|) = |M11 M12|_{-|t_x| -> inf} / |m11 m12| for the aspect modes."""
    M = C142.lin_M(KAPPA_E, -abs(float(tx)))
    return abs(M[0, 0] * M[0, 1]) / abs(m11 * m12)


def turn_data(b, beta_minus=(0.0, 0.0), ang_beta=(0, 0, 0), ang_Pi=(0, 0, 0)):
    """Turning-point data with outgoing linear amplitude b (2-vector) and mirror amplitude beta_minus:
    beta_+ = m11 beta0 + m12 Pi0 = b,  beta_- = m11 beta0 - m12 Pi0 = beta_minus."""
    b, bm = np.asarray(b, float), np.asarray(beta_minus, float)
    beta0 = np.zeros(5)
    Pi0 = np.zeros(5)
    beta0[:2] = (b + bm) / (2 * m11)
    Pi0[:2] = (b - bm) / (2 * m12)
    beta0[2:] = ang_beta
    Pi0[2:] = ang_Pi
    return beta0, Pi0


_MODEL = {}


def model():
    if "m" not in _MODEL:
        _MODEL["m"] = C142.NLR(R_SM)
    return _MODEL["m"]


def fate(b, beta_minus=(0.0, 0.0), ang_beta=(0, 0, 0), ang_Pi=(0, 0, 0)):
    beta0, Pi0 = turn_data(b, beta_minus, ang_beta, ang_Pi)
    rec = model().run_one(beta0, Pi0, 0.0)
    keep = {k: rec.get(k) for k in ("fate", "status", "survivor", "runtime_s", "nfev", "min_eigG_path", "t_stop",
                                     "beta_plus", "H_end", "s0_over_smax")}
    return keep


def direction(theta):
    """Unit vector in the (d, d2) aspect plane at angle theta from the +d axis."""
    return np.array([np.cos(theta), np.sin(theta)])
