# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""casimir/04_size: what fixes the present size of the torus -- barrier action, size prior and the stationarity rule
(PRD Sec. VI B).  The scripts print their results; run.py writes each standard output into the work tree, assembles
<work>/v13/SIZE_problem/fable/run_log.txt in the format of the archived log (one section per command), and
log_numbers.py turns the fresh and the archived log into JSON that checks.json compares number by number.

--full : all ten commands of the archived log (about 5.5 min on one core).
--quick: s1_background, s2_barrier_filter, casimir_massive, s5_stationary, s7_summary_numbers, s8_shape_regular
         (about 75 s; these give every number the PRD quotes); the sections of s4_trap, s5b_threshold and s6_wdw_trap
         are compared in --full only.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step, log_tag  # noqa: E402

W = "v13/SIZE_problem/fable/"
CMDS = ["s1_background.py", "s2_barrier_filter.py", "casimir_massive.py", "s4_trap.py", "s5_stationary.py",
        "s5b_threshold.py", "s6_wdw_trap.py 200 30", "s6_wdw_trap.py 30 20", "s7_summary_numbers.py",
        "s8_shape_regular.py 30"]
QUICK = {"s1_background.py", "s2_barrier_filter.py", "casimir_massive.py", "s5_stationary.py", "s7_summary_numbers.py",
         "s8_shape_regular.py 30"}


def main():
    st = Step(__file__, chain="casimir")
    a = st.parse()
    parts = []
    for cmd in CMDS:
        if a.mode == "quick" and cmd not in QUICK:
            continue
        script, *args = cmd.split()
        label = "python " + cmd
        st.py(script, *args, label=label)
        with open(st.w(os.path.join("logs", st.name, log_tag(label) + ".out.txt")), encoding="utf-8") as f:
            parts.append("################ python %s\n%s" % (cmd, f.read()))
    log = st.w(W + "run_log.txt")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(parts))
    st.py("log_numbers.py", log, st.w(W + "run_log_numbers.json"), label="numbers of the fresh log")
    st.py("log_numbers.py", os.path.join(HERE, "expected", *W.split("/"), "run_log.txt"),
          st.w(W + "archived_run_log_numbers.json"), label="numbers of the archived log")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
