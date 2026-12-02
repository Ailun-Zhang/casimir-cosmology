# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/a_fatemap.py (copied 2026-12-01 for package version 1.3.0)
"""Task A: deterministic fate map of the outgoing linear aspect amplitude b (turning-point data, beta_- = 0).

Stages (resumable; one JSON per job in RES/fatemap/<stage>/):
  scan   : 12 directions, radii geometric 0.2 ... 3.0 (factor 1.08), monotonicity check along the ray
  bisect : 48 directions (7.5 deg), bisection of a_crit in [0.2, 2.5] to relative width 0.5 %
  conv   : 6 directions re-bisected with rtol 1e-9/atol 1e-11 and with Ewald cut 60 (integrator/force convergence)
  dep    : 8 directions, bisection with beta_- = +-1, +-3 sigma_floor (parallel and perpendicular to b) and with
           angle-mode data drawn from the natural turning-point state (x1, x3)
    python a_fatemap.py <stage> --procs 4
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from multiprocessing import Pool
import e2lib as E

OUT = E.RES / "fatemap"
SF = float(np.sqrt(E.SIG_FLOOR2))
NDIR = 48
TOL = 0.005


def model_with(cut=42.0, rtol=1e-11, atol=1e-13):
    key = (cut, rtol, atol)
    if key not in E._MODEL:
        E._MODEL[key] = E.C142.NLR(E.R_SM, cut=cut, rtol=rtol, atol=atol)
    return E._MODEL[key]


def fate_full(b, bm, ab, ap, mkw):
    beta0, Pi0 = E.turn_data(b, bm, ab, ap)
    rec = model_with(**mkw).run_one(beta0, Pi0, 0.0)
    return {k: rec.get(k) for k in ("fate", "status", "survivor", "runtime_s", "nfev", "min_eigG_path", "t_stop",
                                     "H_end", "beta_plus")}


def job_scan(spec):
    th = spec["theta"]
    u = E.direction(th)
    rows = []
    for a in spec["radii"]:
        r = fate_full(a * u, (0, 0), (0, 0, 0), (0, 0, 0), {})
        rows.append(dict(a=a, **r))
    return rows


def bisect(th, bm_fn, ab, ap, mkw, lo, hi, tol=TOL):
    """bm_fn(u) gives beta_- for the unit direction u. Returns a_crit bracket and the trajectory log."""
    u = E.direction(th)
    log = []

    def ev(a):
        r = fate_full(a * u, bm_fn(u), ab, ap, mkw)
        log.append(dict(a=a, **r))
        return bool(r["survivor"])
    # make sure lo survives and hi does not (widen if needed)
    for _ in range(6):
        if ev(lo):
            break
        lo /= 1.5
    for _ in range(6):
        if not ev(hi):
            break
        hi *= 1.5
    while hi / lo > 1 + tol:
        mid = np.sqrt(lo * hi)
        if ev(mid):
            lo = mid
        else:
            hi = mid
    return dict(lo=lo, hi=hi, a_crit=float(np.sqrt(lo * hi)), log=log)


def job_bisect(spec):
    th = spec["theta"]
    pv = spec.get("bm", [0.0, 0.0])          # beta_- in units of sigma_floor, (parallel, perpendicular) to b

    def bm_fn(u):
        perp = np.array([-u[1], u[0]])
        return SF * (pv[0] * u + pv[1] * perp)
    t0 = time.perf_counter()
    res = bisect(th, bm_fn, spec.get("ab", [0, 0, 0]), spec.get("ap", [0, 0, 0]), spec.get("mkw", {}),
                 spec.get("lo", 0.2), spec.get("hi", 2.5))
    res.update(spec=spec, wall_s=time.perf_counter() - t0, n_traj=len(res["log"]))
    return res


def job_probe(spec):
    """dep stage: fate just inside (x0.97) and outside (x1.03) of the beta_- = 0 boundary; bisect only on a flip."""
    pv = spec.get("bm", [0.0, 0.0])
    u = E.direction(spec["theta"])
    perp = np.array([-u[1], u[0]])
    bm = SF * (pv[0] * u + pv[1] * perp)
    ab, ap = spec.get("ab", [0, 0, 0]), spec.get("ap", [0, 0, 0])
    a0 = spec["a_ref"]
    fin = fate_full(0.97 * a0 * u, bm, ab, ap, {})
    fout = fate_full(1.03 * a0 * u, bm, ab, ap, {})
    res = dict(inside=dict(a=0.97 * a0, **fin), outside=dict(a=1.03 * a0, **fout))
    if fin["survivor"] and not fout["survivor"]:
        res.update(flip=False, a_crit_range=[0.97 * a0, 1.03 * a0], a_crit=a0)
    else:
        b = job_bisect(dict(spec, lo=0.6 * a0, hi=1.6 * a0))
        res.update(flip=True, a_crit=b["a_crit"], a_crit_range=[b["lo"], b["hi"]], log=b["log"])
    return res


def work(spec):
    path = OUT / spec["stage"] / (spec["name"] + ".json")
    if path.exists():
        return 0
    res = (job_scan(spec) if spec["stage"] == "scan" else job_probe(spec) if spec["stage"] == "dep"
           else job_bisect(spec))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"spec": spec, "result": res}, default=float))
    os.replace(tmp, path)
    return 1


def thetas(n):
    return [2 * np.pi * k / n for k in range(n)]


def specs(stage):
    S = []
    if stage == "scan":
        radii = [float(x) for x in 0.2 * 1.08 ** np.arange(0, 36) if x <= 3.0]
        for k, th in enumerate(thetas(12)):
            S.append(dict(stage=stage, name="scan_%02d" % k, theta=th, radii=radii))
    elif stage == "bisect":
        for k, th in enumerate(thetas(NDIR)):
            S.append(dict(stage=stage, name="dir_%02d" % k, theta=th))
    elif stage == "refine":                      # resolve the cusp at the rod direction 30 deg (one side)
        for j, deg in enumerate((23.5, 25.0, 26.25, 27.5, 28.25, 28.75, 29.25, 29.625, 29.875)):
            S.append(dict(stage=stage, name="ref_%02d" % j, theta=float(np.radians(deg)), lo=1.2, hi=2.6))
        for j, deg in enumerate((150.0 - 6.5, 270.0 + 2.0, 150.0 - 3.0)):   # symmetry spot checks
            S.append(dict(stage=stage, name="refsym_%02d" % j, theta=float(np.radians(deg)), lo=1.2, hi=2.6))
    elif stage in ("conv", "dep"):
        base = {}
        for p in (OUT / "bisect").glob("dir_*.json"):
            d = json.loads(p.read_text())
            base[d["spec"]["name"]] = d["result"]["a_crit"]
        if stage == "conv":
            for k in range(0, NDIR, 8):
                ac = base["dir_%02d" % k]
                for lab, mkw in (("rtol9", dict(rtol=1e-9, atol=1e-11)), ("cut60", dict(cut=60.0))):
                    S.append(dict(stage=stage, name="dir_%02d_%s" % (k, lab), theta=thetas(NDIR)[k], mkw=mkw,
                                  lo=ac * 0.9, hi=ac * 1.1, a_ref=ac))
        else:
            rng = np.random.default_rng(20261201)
            zs = rng.standard_normal((2, 6))
            s_t = E.S_NAT[2]
            variants = []
            for m in (1, 3):
                for sg in (1, -1):
                    variants.append(("bmpar%+d" % (sg * m), dict(bm=[sg * m, 0.0])))
                    variants.append(("bmperp%+d" % (sg * m), dict(bm=[0.0, sg * m])))
            for j in range(2):
                for fac in (1, 3):
                    ab = (fac * np.sqrt(s_t) * zs[j, :3]).tolist()
                    ap = (fac * E.DELTA / np.sqrt(s_t) * zs[j, 3:]).tolist()
                    variants.append(("ang%d_x%d" % (j, fac), dict(ab=ab, ap=ap)))
            for k in range(0, NDIR, 6):
                ac = base["dir_%02d" % k]
                for lab, kw in variants:
                    S.append(dict(stage=stage, name="dir_%02d_%s" % (k, lab), theta=thetas(NDIR)[k],
                                  lo=ac * 0.8, hi=ac * 1.25, a_ref=ac, **kw))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scan", "bisect", "refine", "conv", "dep"])
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    S = specs(a.stage)
    todo = [s for s in S if not (OUT / s["stage"] / (s["name"] + ".json")).exists()]
    print("%s: %d specs, %d todo" % (a.stage, len(S), len(todo)), flush=True)
    t0 = time.time()
    with Pool(min(a.procs, 4)) as pool:
        for k, _ in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            if (k + 1) % 8 == 0:
                print("  %d/%d  %.0f s" % (k + 1, len(todo), time.time() - t0), flush=True)
    print("%s done in %.0f s wall" % (a.stage, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
