# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""shape/07_entropy_bound: number of states and largest entropy at a turning point (E0).

--quick = --full: e0_entropy_bound.py (exact count of the Fock states of the non-zero modes below the emptiness bound,
Gibbs entropies with and without zero-mode oscillators), e0b_budget_shapes.py (emptiness budget over the surviving
time-symmetric shapes, with the E8 Ewald core of shape/09 and the archived boundary of shape/10), e0c_entropy_shapes.py
(largest entropy at those shapes); about 1 min.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402


def main():
    st = Step(__file__, chain="shape")
    a = st.parse()
    st.py("e0_entropy_bound.py", label="E0 states and entropy")
    st.py("e0b_budget_shapes.py", label="E0b budget over the surviving shapes")
    st.py("e0c_entropy_shapes.py", label="E0c entropy over the surviving shapes")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
