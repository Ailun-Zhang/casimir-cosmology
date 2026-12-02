# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_common.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# -*- coding: utf-8 -*-
"""E3 (fable): joint evolution of the Higgs zero mode and the non-zero modes across the Hubble exit of the torus.

Common paths and constants.  The production zero-mode machinery (08_release/casimir-cosmology/higgs/zmlib) and the
production potential tables are used READ-ONLY; the path shim of zmlib is pointed to a scratch folder.
Units: field y = phi/h, time tau = h t, h = asymptotic Hubble rate of the turning solution; hbar = 1.
"""
import os
import sys
import tempfile

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

R = None  # package: the research tree is not shipped
HERE = os.path.dirname(os.path.abspath(__file__))
_WORK = os.environ.get("DNEC_HIGGS_WORK") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", "higgs", "manual")  # package: work tree of the higgs chain
RES = os.path.join(_WORK, "v13", "E3_joint_modes")
ZMLIB = os.path.join(os.path.dirname(HERE), "zmlib")  # package: higgs/zmlib
TABDIR = os.path.join(HERE, "inputs", "tables")  # package: copies of the run05 potential tables (inputs/MANIFEST.json)
ARCH = os.path.join(os.path.dirname(HERE), "07_realtime_xi", "expected", "w", "claims_run05", "run01",
                    "xi_run05")  # package: archive of higgs/07
SCRATCH = os.environ.get("E3_SCRATCH") or _WORK  # package: the zmlib path shim writes into the work tree
os.makedirs(SCRATCH, exist_ok=True)
os.makedirs(RES, exist_ok=True)
os.environ["DNEC_HIGGS_WORK"] = SCRATCH          # zmlib path shim writes only here
if ZMLIB not in sys.path:
    sys.path.insert(0, ZMLIB)

HLB = 0.00437243                                  # h L_b
X16 = 1.0 / 6.0


def tpath(mt, kind="eff"):
    return os.path.join(TABDIR, "U_table_%s_mt%.2f.npz" % (kind, mt))


def wpath(mt, xi):
    d = os.path.join(RES, "wigner")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "wig_mt%.2f_xi%.4f.npz" % (mt, xi))
