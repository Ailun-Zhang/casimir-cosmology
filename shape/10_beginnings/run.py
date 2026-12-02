# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""shape/10_beginnings: time-symmetric beginnings away from the stationary shapes, product solutions, Euclidean cap (E9).

--full: t0_checks, p1_products, p2_tetragonal, p3_aspect_map, p4_rhombo_bcc, p5_quantum, p6_euclid_inflaton,
        p7_edge_checks (p3-p5 in parallel with min(workers, 4) processes; about 4.5 min with 3), then derived.py
        on the fresh and on the archived outputs.
--quick: as --full without p3_aspect_map (about 2 min of 4.5); its archived output is staged from expected/ (p7 reads
        it).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402

W = "v13/E9_beginnings/"
ORDER = [("t0_checks.py", False), ("p1_products.py", False), ("p2_tetragonal.py", False), ("p3_aspect_map.py", True),
         ("p4_rhombo_bcc.py", True), ("p5_quantum.py", True), ("p6_euclid_inflaton.py", False),
         ("p7_edge_checks.py", False)]
QUICK_SET = {"t0_checks.py", "p1_products.py", "p2_tetragonal.py", "p4_rhombo_bcc.py", "p5_quantum.py",
             "p6_euclid_inflaton.py", "p7_edge_checks.py"}


def main():
    st = Step(__file__, chain="shape")
    a = st.parse()
    procs = str(min(a.workers, 4))
    for script, par in ORDER:
        if a.mode == "quick" and script not in QUICK_SET:
            st.stage([W + script.replace(".py", ".json")], overwrite=True)
            continue
        st.py(script, *([procs] if par else []), label="E9 " + script[:-3])
    st.py("derived.py", label="E9 derived numbers")
    st.py("derived.py", "--archived", label="E9 derived numbers of the archive")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
