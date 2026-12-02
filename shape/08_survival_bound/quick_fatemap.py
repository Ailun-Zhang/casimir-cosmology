# PROVENANCE: new driver written 2026-12-01 for package version 1.3.0 (calls the production code of a_fatemap.py).
"""Quick check of the E2 fate map: re-bisects three of the 48 directions of a_fatemap.py stage 'bisect' -- 0 deg
(boundary between the cusps), 30 deg (cusp, rod direction) and 90 deg (minimum, slab direction) -- with
a_fatemap.job_bisect and writes them to <work>/v13/E2_survival_bound/fatemap_quick/bisect/<name>.json in the format
of the production stage, so that checks.json can compare a_crit with the archived bisections.

    python quick_fatemap.py [--procs N]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a_fatemap as A  # noqa: E402

NAMES = ("dir_00", "dir_04", "dir_12")


def one(spec):
    return spec, A.job_bisect(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    specs = [s for s in A.specs("bisect") if s["name"] in NAMES]
    out = A.OUT.parent / "fatemap_quick" / "bisect"
    out.mkdir(parents=True, exist_ok=True)
    with Pool(max(1, min(a.procs, len(specs), 4))) as pool:
        for spec, res in pool.imap_unordered(one, specs):
            (out / (spec["name"] + ".json")).write_text(json.dumps({"spec": spec, "result": res}, default=float))
            print(spec["name"], "a_crit = %.6f" % res["a_crit"], "trajectories", res["n_traj"], flush=True)


if __name__ == "__main__":
    main()
