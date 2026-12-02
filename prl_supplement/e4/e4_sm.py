# Thin wrapper around the SM mapping of the code release (higgs/zmlib/sm_provider.py, scheme 'central', unchanged;
# copied into ../c170_modules by ../c170/setup_from_release.py).
import os
import sys

SUPP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ZM = os.path.join(SUPP, "c170_modules", "higgs", "zmlib")
SCR = os.environ.get("E4_SCRATCH") or os.path.join(SUPP, "rerun", "E4", "_work")
os.environ["DNEC_HIGGS_WORK"] = SCR  # work tree of the SM mapping (nothing is written there by 'central')
if not os.path.isfile(os.path.join(ZM, "sm_provider.py")):
    sys.exit("run ../c170/setup_from_release.py first (copies the production modules into c170_modules/)")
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
