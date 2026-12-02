# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""shape/08_survival_bound: state-independent bound on two-branch shape survival (E2).

--full : fate map of the outgoing aspect amplitude (a_fatemap.py stages scan, bisect, refine, conv, dep; about
         1500 nonlinear trajectories, about 37 CPU-min, min(workers, 4) processes), then the concentration eigenvalue
         (b_eigen.py, b_lowG.py), thresholds and Gaussian check (cd_analysis.py), draw-by-draw check on the archived
         run01 draws (d_run01_check.py) and derived.py.
--quick: the archived fate map and the small-G eigenvalues (B_lowG.json, about 7 min) are staged from expected/;
         three of the 48 directions (0, 30, 90 deg) are re-bisected with the production code (quick_fatemap.py) and
         compared with the archive; b_eigen.py, cd_analysis.py, d_run01_check.py and derived.py run as in --full.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402

W = "v13/E2_survival_bound/"


def main():
    st = Step(__file__, chain="shape")
    a = st.parse()
    procs = str(min(a.workers, 4))
    st.py("t0_check.py", label="E2 normalisation")
    if a.mode == "full":
        for stage in ("scan", "bisect", "refine", "conv", "dep"):
            st.py("a_fatemap.py", stage, "--procs", procs, label="E2 fate map " + stage)
    else:
        st.stage([W + "fatemap"])
        st.py("quick_fatemap.py", "--procs", procs, label="E2 fate map, three directions")
    st.py("b_eigen.py", label="E2 concentration eigenvalue")
    if a.mode == "full":
        st.py("b_lowG.py", label="E2 eigenvalue at small G")
    else:
        st.stage([W + "B_lowG.json"], overwrite=True)
    st.py("cd_analysis.py", label="E2 thresholds and Gaussian check")
    st.py("d_run01_check.py", label="E2 run01 draws")
    st.py("derived.py", label="E2 derived numbers")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
