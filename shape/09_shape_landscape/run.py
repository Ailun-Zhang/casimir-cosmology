# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""shape/09_shape_landscape: stationary shapes of the AAA Casimir energy, the body-centred cubic shape, holonomy (E8).

--full : t1_verify_bcc (about 8 min), t2_search (3 processes, about 1-2 min), t2b_sign (about 6 min), t3_zero_modes,
         t4_holonomy (2 processes, about 4 min), t5_shear_holonomy, make_results, the exploratory scan
         explore_landscape.py (run in <work>/v13/E8_shape_landscape/explore/), derived.py.
--quick: t2_search, t3_zero_modes, t5_shear_holonomy, make_results and derived.py recomputed; the outputs of t1, t2b
         and t4 are staged from expected/ (make_results and t3 read them).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402

W = "v13/E8_shape_landscape/"


def main():
    st = Step(__file__, chain="shape")
    a = st.parse()
    full = a.mode == "full"
    if full:
        st.py("t1_verify_bcc.py", label="E8 t1 BCC verification")
    else:
        st.stage([W + "t1_verify_bcc.json", W + "t2b_sign.json", W + "t4_holonomy.json"], overwrite=True)
    st.py("t2_search.py", label="E8 t2 multistart search")
    if full:
        st.py("t2b_sign.py", label="E8 t2b sign of Z_eff")
    st.py("t3_zero_modes.py", label="E8 t3 zero-mode numbers")
    if full:
        st.py("t4_holonomy.py", label="E8 t4 holonomy")
    st.py("t5_shear_holonomy.py", label="E8 t5 sheared holonomy")
    st.py("make_results.py", label="E8 results")
    if full:
        ex = st.w(W + "explore")
        os.makedirs(ex, exist_ok=True)
        st.py("explore_landscape.py", label="E8 exploratory scan", cwd=ex)
    st.py("derived.py", label="E8 derived numbers")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
