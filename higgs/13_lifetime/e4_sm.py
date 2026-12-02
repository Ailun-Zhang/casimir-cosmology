# PROVENANCE: 04_calculations/code/20261201_restructure/E4_lifetime/e4_sm.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# E4 lifetime (2026-12-01): thin wrapper around the production SM mapping (sm_provider 'central', read only).
import os
import sys

R = None  # package: the research tree is not shipped
ZM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zmlib")  # package: higgs/zmlib
SCR = os.environ.get("E4_SCRATCH") or os.environ.get("DNEC_HIGGS_WORK") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", "higgs", "manual")
# package: the work tree of the higgs chain (set by run.py)
os.environ["DNEC_HIGGS_WORK"] = SCR  # keep any work-tree side effect out of the release folder
sys.dont_write_bytecode = True
if ZM not in sys.path:
    sys.path.insert(0, ZM)
import sm_provider as SP  # noqa: E402

MU_B = SP.MU_B


def lam(mt, mu, als=0.1180, mh=125.13):
    return SP.coup_point(mt, als, mh, mu, "central")["lam"]


def coup(mt, mu, als=0.1180, mh=125.13):
    return SP.coup_point(mt, als, mh, mu, "central")


if __name__ == "__main__":
    import time
    t = time.time()
    for mt in (172.2, 172.6, 173.0):
        print(mt, repr(lam(mt, MU_B)))
    print("t", time.time() - t, "MU_B", MU_B)
