# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (reads a run log; no numerics of its own).
"""Turn the run log of the second size-problem route (code/calc_*.py) into JSON: per section (one per script) the
lines with numbers replaced by '#' ("text") and the numbers ("nums"); "named" holds the numbers that are compared with
the first route (casimir/04_size) and with the PRD:

  S_E_1D        barrier action at phi_b = 5.579357 (calc_baseline_and_2dwdw.py, section 2, column S_1D)
  P_cond        P(readable | no circles) for alpha = 1.793 (calc_route3_jordan_rg.py, section 0)
  N_force_free  N_post of the force-free turning point of the Jordan-frame scalaron (calc_route3_jordan_rg.py)
  N_min_SE, sigma_min_SE   N_post of the minimum of S_E in the same model and its spread

    python log_numbers.py LOG OUT.json
"""
import json
import re
import sys

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
HEAD = "################ python "


def main():
    text = open(sys.argv[1], encoding="utf-8").read().replace("\r\n", "\n")
    secs, raw, cur = {}, {}, None
    for ln in text.split("\n"):
        if ln.startswith(HEAD):
            cur = ln[len(HEAD):].strip()
            secs[cur], raw[cur] = [], []
        elif cur:
            secs[cur].append(dict(text=NUM.sub("#", ln), nums=[float(x) for x in NUM.findall(ln)]))
            raw[cur].append(ln)
    for k in secs:
        while secs[k] and not secs[k][-1]["text"].strip():
            secs[k].pop()

    def grab(sec, pat, g=1):
        for ln in raw.get(sec, []):
            m = re.search(pat, ln)
            if m:
                return float(m.group(g))
        return None
    b, r3 = "calc_baseline_and_2dwdw.py", "calc_route3_jordan_rg.py"
    named = dict(S_E_1D=grab(b, r"^phi_b= 5\.579357\s+S_1D=([0-9.]+)"),
                 P_cond=grab(r3, r"P_cond\(alpha=1\.793\) = ([0-9.]+)%"),
                 N_force_free=grab(r3, r"phi_ff = .*N_post = ([0-9.]+)"),
                 N_min_SE=grab(r3, r"phi_min = .*N_post = ([0-9.]+) \+- ([0-9.]+)", 1),
                 sigma_min_SE=grab(r3, r"phi_min = .*N_post = ([0-9.]+) \+- ([0-9.]+)", 2))
    if named["P_cond"] is not None:
        named["P_cond"] /= 100.0
    res = dict(sections=secs, named={k: v for k, v in named.items() if v is not None})
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["named"], indent=1))


if __name__ == "__main__":
    main()
