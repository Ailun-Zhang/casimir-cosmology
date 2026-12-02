# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/e3_common.py (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 common: paths and read-only imports of the production real-time chain (higgs/07_realtime_xi, zmlib).

Nothing in the production tree is modified; the work tree of the package path shim (_zpaths) is redirected
into this calculation's results directory before import, and all outputs go there.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = None  # package: the research tree is not shipped
_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # package root
OUT = os.environ.get("E3X_OUT") or os.path.join(_PKG, "output", "validation", "E3_crosscheck")  # package: work tree
os.environ["DNEC_HIGGS_WORK"] = os.path.join(OUT, "work")
PKG_HIGGS = os.path.join(_PKG, "higgs")  # package: higgs chain of this package
ZMLIB = os.path.join(PKG_HIGGS, "zmlib")
RTDIR = os.path.join(PKG_HIGGS, "07_realtime_xi")
TABLE = os.path.join(PKG_HIGGS, "14_joint_modes", "inputs", "tables",
                     "U_table_eff_mt172.60.npz")  # package: the same table (SHA-256 in higgs/14_joint_modes/inputs/MANIFEST.json)
ARCHIVE = os.path.join(RTDIR, "expected/w/claims_run05/run01/xi_run05/C157_xi_quick.json")
for p in (ZMLIB, RTDIR):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.dont_write_bytecode = True

MT = 172.6
XIS = [0.04, 0.074, 0.08, 0.12, 1.0 / 6]
SAMPLES = os.path.join(OUT, "samples")
os.makedirs(SAMPLES, exist_ok=True)


def sample_path(xi):
    return os.path.join(SAMPLES, "wigner_mt172.60_xi%.4f.npz" % xi)
