# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0.
"""higgs/14_joint_modes: the non-zero Higgs modes across the Hubble exit of the torus and their effect on xi_c (E3).

Inputs: the production zero-mode chain (higgs/zmlib), the run05 potential tables (inputs/tables, copies of the
higgs/07 --full tables) and the archived real-time runs of higgs/07 (regression of the quantum stage).

--quick (about 1-2 min): the archived outputs are staged from expected/; e3_modes.py (exit times, mode functions),
         e3_quantum.py for m_t = 172.60, xi = 0.07 (Wigner cells, regression against higgs/07), e3_joint.py run for the
         same point in the variant 'best' (margins, Delta P, nonlinear and light-cone corrections; replaces the two
         archived rows xi = 0.07 of joint_mt172.60_best.json), then e3_joint.py post for the three masses and
         e3_summary.py, compared with the archive.
--full  (about 25 CPU-min; one process at a time): every archived output is recomputed by the script that wrote it,
         in the order of REPORT.md Sec. 10: quantum stage (18 ensembles), modes, maximum field (main 250, deep 16),
         light-cone coverage, cascade tables and Monte Carlo, joint runs of all variants, shell factors, Langevin
         control, post, tables, rg check, summary. The command arguments are read from the names and contents of the
         archived files (`full_commands()`); check_full_ensemble_xi0.07_1L.json was written outside these scripts and
         is shipped as an archived record only.
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dnec_common.runner import Step  # noqa: E402

W = "v13/E3_joint_modes"
EXP = os.path.join(HERE, "expected", W)
MTS = ("172.20", "172.60", "172.96")


def xi_arg(x):
    return "1/6" if abs(float(x) - 1.0 / 6.0) < 1e-3 else ("%g" % float(x))


def find_lam(o):
    if isinstance(o, dict):
        if "lam" in o and isinstance(o["lam"], float):
            return o["lam"]
        for v in o.values():
            r = find_lam(v)
            if r is not None:
                return r
    return None


def full_commands():
    cmd = []
    q = {"172.60": ["0.02", "0.04", "0.06", "0.07", "0.08", "0.09", "0.1", "0.12", "0.14", "1/6"],
         "172.20": ["0.03", "0.04", "0.05", "1/6"], "172.96": ["0.11", "0.12", "0.13", "1/6"]}
    for mt, xs in q.items():
        cmd.append(("e3_quantum.py", [mt] + xs))
    cmd += [("e3_modes.py", []), ("e3_maxfield.py", ["main", "250"]), ("e3_maxfield.py", ["deep", "16"])]
    ob = json.load(open(os.path.join(EXP, "obsfrac.json"), encoding="utf-8"))
    cmd.append(("e3_obsfrac.py", [str(ob["K"]), str(ob["nreal"]), str(ob["p"])]))
    lam = {}
    for f in sorted(glob.glob(os.path.join(EXP, "cascade_table_*.json"))):
        m = re.search(r"xi([0-9.]+)_lam([0-9.]+)\.json", f)
        lv = find_lam(json.load(open(f, encoding="utf-8")))
        lam[(m.group(1), m.group(2))] = lv
        cmd.append(("e3_cascade.py", ["table", m.group(1), repr(lv)]))
    for f in sorted(glob.glob(os.path.join(EXP, "cascade_mc_*.json"))):
        m = re.search(r"xi([0-9.]+)_lam([0-9.]+)_K(\d+)\.json", f)
        d = json.load(open(f, encoding="utf-8"))
        cmd.append(("e3_cascade.py", ["mc", m.group(1), m.group(3), str(d["nreal"]), repr(lam[(m.group(1), m.group(2))])]))
    for f in sorted(glob.glob(os.path.join(EXP, "joint_mt*_*.json"))):
        m = re.search(r"joint_mt([0-9.]+)_([a-z0-9]+)\.json", f)
        if m.group(2) == "post":
            continue
        xs = sorted({k.split("|")[0] for k in json.load(open(f, encoding="utf-8"))}, key=float)
        cmd.append(("e3_joint.py", ["run", m.group(1), m.group(2)] + [xi_arg(x) for x in xs]))
    for f in sorted(glob.glob(os.path.join(EXP, "shell_factors_*.json"))):
        m = re.search(r"mt([0-9.]+)_xi([0-9.]+)_cwin([0-9.]+)\.json", f)
        cmd.append(("e3_joint.py", ["shells", m.group(1), m.group(2), m.group(3)]))
    for f in sorted(glob.glob(os.path.join(EXP, "langevin_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        cmd.append(("e3_langevin.py", ["%g" % d["xi"], str(d["K"]), str(d["nreal"]), "%g" % d["eps"], d["mode"]]))
    cmd += [("e3_joint.py", ["post", mt]) for mt in MTS]
    cmd += [("e3_tables.py", []), ("e3_rgcheck.py", []), ("e3_summary.py", [])]
    return cmd


def main():
    st = Step(__file__, chain="higgs")
    a = st.parse()
    if a.mode == "full":
        st.clear([W])
        os.makedirs(st.w(W), exist_ok=True)
        for script, args in full_commands():
            st.py(script, *args, label="E3 %s %s" % (script[:-3], " ".join(args)))
        # the archived record written outside the scripts
        st.stage([W + "/check_full_ensemble_xi0.07_1L.json"], overwrite=True)
    else:
        st.stage([W], overwrite=True)
        st.py("e3_modes.py", label="E3 modes")
        st.py("e3_quantum.py", "172.60", "0.07", label="E3 quantum 172.60 0.07")
        st.py("e3_joint.py", "run", "172.60", "best", "0.07", label="E3 joint 172.60 best 0.07")
        for mt in MTS:
            st.py("e3_joint.py", "post", mt, label="E3 post " + mt)
        st.py("e3_summary.py", label="E3 summary")
    st.py("derived.py", label="E3 derived numbers")
    if not a.no_verify:
        st.verify("checks.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
