# PROVENANCE: new script written 2026-12-01 for package version 1.3.0 (reads a run log; no numerics of its own).
"""Turn a run log of the size-problem scripts into JSON for checks.json.

The log is a sequence of sections, each opened by a line '################ python <script> [args]' and followed by
the standard output of that command.  For every section the JSON holds, line by line, the text with each number
replaced by '#' ("text") and the numbers ("nums"), so that two logs can be compared number by number.  "named" holds
the numbers that the PRD quotes (see README.md):

  S_E          barrier action at the benchmark turning point (s1_background.py, line 'X = ... S_E = ...')
  alpha_HH     local slope -d(2 S_E)/dN at phi_b = 5.5794 (s1_background.py table)
  P_cond       P(readable | no circles) for p ~ exp(-alpha y), alpha = 1.79, u_max = 1.027 (s7_summary_numbers.py)
  N_s, sigma_N stationary point of the anomaly-coupled scalaron for D'/D = 0.00112 and the spread of N_post
               (s5_stationary.py)
  N_hilltop, sigma_hilltop   Z2 hilltop with |eta_top| = 0.0175, phi_e = 10 (s7_summary_numbers.py)
  N_hilltop_gt_250           whether N_hilltop exceeds 250, the lower limit that the PRD states

    python log_numbers.py LOG OUT.json
"""
import json
import re
import sys

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
HEAD = "################ python "


def parse(text):
    secs, cur = {}, None
    for ln in text.replace("\r\n", "\n").split("\n"):
        if ln.startswith(HEAD):
            cur = ln[len(HEAD):].strip()
            secs[cur] = []
            continue
        if cur is None:
            continue
        secs[cur].append(dict(text=NUM.sub("#", ln), nums=[float(x) for x in NUM.findall(ln)]))
    for k in secs:                                   # drop trailing empty lines of a section
        while secs[k] and not secs[k][-1]["text"].strip():
            secs[k].pop()
    return secs


def first(lines, pat, group=1):
    for d in lines:
        m = re.search(pat, d["raw"])
        if m:
            return float(m.group(group))
    return None


def named(text):
    raw = {}
    cur = None
    for ln in text.replace("\r\n", "\n").split("\n"):
        if ln.startswith(HEAD):
            cur = ln[len(HEAD):].strip()
            raw[cur] = []
        elif cur:
            raw[cur].append(dict(raw=ln))
    out = {}
    s1, s5, s7 = raw.get("s1_background.py", []), raw.get("s5_stationary.py", []), raw.get("s7_summary_numbers.py", [])
    out["S_E"] = first(s1, r"^X = .*S_E = ([0-9.]+)")
    for d in s1:
        if d["raw"].strip().startswith("5.5794 "):
            out["alpha_HH"] = float(d["raw"].split()[5])
    out["P_cond"] = first(s7, r"u_max = 1\.027: P_cond = ([0-9.]+)")
    out["N_s"] = first(s5, r"rD=0\.00112: .*N_s=\s*([0-9.]+)")
    out["sigma_N"] = first(s5, r"rD=0\.00112: .*sigma_N\(natural\)=([0-9.]+)")
    out["N_hilltop"] = first(s7, r"phi_e=10: N = ([0-9.]+) \+- ([0-9.]+)", 1)
    out["sigma_hilltop"] = first(s7, r"phi_e=10: N = ([0-9.]+) \+- ([0-9.]+)", 2)
    if out.get("N_hilltop") is not None:
        out["N_hilltop_gt_250"] = out["N_hilltop"] > 250
    return {k: v for k, v in out.items() if v is not None}


def main():
    text = open(sys.argv[1], encoding="utf-8").read()
    res = dict(sections=parse(text), named=named(text))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["named"], indent=1))


if __name__ == "__main__":
    main()
