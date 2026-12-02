# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""higgs/13_lifetime: the Higgs zero-mode result as a lifetime -- half-life N* of the static boxes, effective duration
N_eff of the expanding branch, later starts (E4).  Post-processing of archived widths (C170 static boxes in inputs/,
run05 node widths of higgs/04, claims of higgs/09) with the production SM mapping of higgs/zmlib.

--quick = --full: e4_lifetime.py (about 10 s), derived.py on the fresh and on the archived outputs.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402


def main():
    st = Step(__file__, chain="higgs")
    a = st.parse()
    st.py("e4_lifetime.py", label="E4 lifetime")
    st.py("derived.py", label="E4 derived numbers")
    st.py("derived.py", "--archived", label="E4 derived numbers of the archive")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
