# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (post-processing only; no new numerics).
"""Numbers that the Letter prints from the E4 outputs (work tree v13/E4_lifetime/): half-life N*_A and effective
duration N_eff(m_t) = I/Gamma_A of box A at m_t = 172.2, 172.6, 173.0 GeV, the ratios of N* for a change of 0.4 GeV,
P1(172.6), the mass m0 at which lambda(mu_b) = 0, and for a start at tau0 = 0.25, 0.5, 1 the size L0/L_b and the shift
of the critical mass m_c(tau0) - m_c(0).  It also holds the five CSV tables (which start with one comment line) as
lists of rows, so that checks.json can compare them.  Writes v13/E4_lifetime/derived_E4.json; with --archived it reads
the archived outputs in expected/ instead and writes v13/E4_lifetime/archived/derived_E4.json."""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(os.environ.get("DNEC_HIGGS_WORK") or os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "output", "higgs", "manual"), "v13", "E4_lifetime")
ARCH = "--archived" in sys.argv
SRC = os.path.join(HERE, "expected", "v13", "E4_lifetime") if ARCH else W
TABLES = ("E4_identity_vs_mt.csv", "E4_Nstar_boxA_grid.csv", "E4_Nstar_boxes.csv", "E4_later_start.csv",
          "E4_race_panel.csv")


def rows(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        lines = list(f)
    comments = [ln.rstrip("\r\n") for ln in lines if ln.startswith("#")]
    return list(csv.DictReader([ln for ln in lines if not ln.startswith("#")])), comments


def main():
    idt = {round(float(r["m_t"]), 2): r for r in rows("E4_identity_vs_mt.csv")[0]}
    out = {}
    for mt in (172.2, 172.6, 173.0):
        out["Nstar_A_%.1f" % mt] = float(idt[mt]["Nstar_A"])
        out["Neff_A_%.1f" % mt] = float(idt[mt]["Neff_A(m_t)=I/Gamma_A"])
        out["P1_%.1f" % mt] = float(idt[mt]["P1"])
    out["Nstar_ratio_172.2_over_172.6"] = out["Nstar_A_172.2"] / out["Nstar_A_172.6"]
    out["Nstar_ratio_172.6_over_173.0"] = out["Nstar_A_172.6"] / out["Nstar_A_173.0"]
    res = json.load(open(os.path.join(SRC, "E4_results.json"), encoding="utf-8"))
    out["m0"] = res["task4"]["m0_mine"]
    out["m_c"] = res["task4"]["m_c"]
    ls = [r for r in rows("E4_later_start.csv")[0] if abs(float(r["m_t"]) - 172.6) < 1e-9]
    mc0 = float([r for r in ls if float(r["tau0"]) == 0.0][0]["m_c_tau0"])
    for tau in (0.25, 0.5, 1.0):
        r = [x for x in ls if abs(float(x["tau0"]) - tau) < 1e-9][0]
        out["L0_over_Lb_tau%.2f" % tau] = float(r["L0_over_Lb"])
        out["m_c_shift_tau%.2f" % tau] = float(r["m_c_tau0"]) - mc0
    out["tables"] = {}
    for n in TABLES:
        r, com = rows(n)
        out["tables"][n] = dict(comment=com, rows=r)
    dst = os.path.join(W, "archived") if ARCH else W
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "derived_E4.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "tables"}, indent=1))


if __name__ == "__main__":
    main()
