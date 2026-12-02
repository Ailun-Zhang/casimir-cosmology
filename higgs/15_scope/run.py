# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""higgs/15_scope: scope of the assumptions 'Standard Model up to 2 pi mu_b' and 'no inflaton-Higgs coupling' (E5).

--quick (about 1.5 min): E5_portal_nodes.py test (one node, u = 0, m_t = 172.6 and 173.0, delta = 1, 5, 20: the
         production run05 model with the extra mass term; checks that at M^2 = 0 it reproduces the run05 widths) and
         E5_bsm_running.py (seesaw and singlet running, node weights); derived.py rebuilds from these and from the
         archived real-time table of higgs/07 every part of results.json that does not need the 22 portal node jobs
         and compares it with the archive; the archived results.json is staged for the quoted numbers.
--full  (several hours on 2 processes: 11 positive-delta node jobs of about 13 min each and 11 negative-delta jobs):
         E5_portal_nodes.py run all, post; E5_bsm_running.py; E5_summary.py (writes v13/E5_scope/results.json);
         derived.py. Profiles of the 2D zero-mode model are taken from higgs/03 --full in the same work tree if
         present, otherwise computed (C149_direct).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402

W = "v13/E5_scope/"


def main():
    st = Step(__file__, chain="higgs")
    a = st.parse()
    if a.mode == "full":
        st.py("E5_portal_nodes.py", "run", "all", label="E5 portal nodes")
        st.py("E5_portal_nodes.py", "post", label="E5 portal post")
        st.py("E5_bsm_running.py", label="E5 seesaw and singlet")
        st.py("E5_summary.py", label="E5 summary")
    else:
        st.py("E5_portal_nodes.py", "test", label="E5 portal test node")
        st.py("E5_bsm_running.py", label="E5 seesaw and singlet")
        st.stage([W + "results.json"], overwrite=True)
    st.py("derived.py", label="E5 derived numbers")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
