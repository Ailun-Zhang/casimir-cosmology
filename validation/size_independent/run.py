# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""validation/size_independent: second, independent route to the size problem (PRD Sec. VI B), compared with the
first route (casimir/04_size) and with the PRD.  The seven scripts in code/ are kept byte-identical (SHA-256 in
validation/SOURCES.json); they print their results.  run.py runs each of them (about 25 s in all), assembles
<work>/v13/SIZE_problem/independent/run_log.txt (one section per script), turns it into JSON (log_numbers.py) and
checks it against the log of the first package run (expected/) and against the numbers quoted in the PRD.

--quick = --full.  calc_route5_highr_and_bounds.py stops with an IndexError in its last section (no turning point
found by its final shooting); its earlier sections are complete and are compared like the others.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step, log_tag  # noqa: E402

W = "v13/SIZE_problem/independent/"
SCRIPTS = ["calc_baseline_and_2dwdw.py", "calc_cigar_cap.py", "calc_final_checks.py", "calc_higgs_shift_check.py",
           "calc_route3_jordan_rg.py", "calc_route4_hilltop.py", "calc_route5_highr_and_bounds.py"]


def main():
    st = Step(__file__, chain="validation")
    a = st.parse()
    parts, rcs = [], {}
    for s in SCRIPTS:
        label = "python " + s
        rcs[s] = st.py(os.path.join("code", s), label=label, check=False, cwd=os.path.join(HERE, "code"))
        with open(st.w(os.path.join("logs", st.name, log_tag(label) + ".out.txt")), encoding="utf-8") as f:
            parts.append("################ python %s\n%s" % (s, f.read()))
    log = st.w(W + "run_log.txt")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(parts))
    import json
    with open(st.w(W + "return_codes.json"), "w", encoding="utf-8") as f:
        json.dump(rcs, f, indent=1)
    st.py("log_numbers.py", log, st.w(W + "run_log_numbers.json"), label="numbers of the fresh log")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
