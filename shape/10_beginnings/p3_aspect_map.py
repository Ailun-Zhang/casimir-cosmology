# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/p3_aspect_map.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""p3: survival set of time-symmetric beginnings (K_ij = 0) in the orthorhombic (aspect) plane
G = exp(2 beta_d X_d + 2 beta_d2 X_d2), beta = rho (cos th, sin th).

The plane has the D3 symmetry of edge permutations: slab axes (one edge short) at th = 90, 210, 330 deg and rod axes
(one edge long) at 30, 150, 270 deg; the wedge th in [30, 90] is a fundamental domain.
  (a) boundary radius rho_c(th) of the connected surviving region around the cube (bisection along rays);
  (b) radial scans to test monotonicity and to find surviving shapes beyond rho_c;
  (c) transverse half-width of the surviving set about the rod axis as a function of the elongation;
  (d) frozen shapes of survivors.
    python -I p3_aspect_map.py [procs]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import e9lib as E

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
HERE = str(WP.wdir('v13/E9_beginnings'))  # package: outputs go to the work tree
F0 = 0.299897
_M = {}


def model(f0):
    if f0 not in _M:
        _M[f0] = E.DiagModel(f0)
    return _M[f0]


def fate_at(f0, bd, bd2, full=False):
    m = model(f0)
    y0 = m.turn_data(E.g_from_aspect(bd, bd2))
    if y0 is None:
        return ("no_turn", None) if full else "no_turn"
    r = m.evolve(y0, tmax=60.0)
    if full:
        return r["fate"], (E.aspect_from_g(r["x_final"]) if r["fate"] == "inflate3d" else None)
    return r["fate"]


def ray_job(args):
    f0, th_deg = args
    th = np.radians(th_deg)
    u = np.array([np.cos(th), np.sin(th)])
    # coarse scan first (monotonicity, survivors beyond the first collapse)
    radii = np.concatenate((np.arange(0.02, 0.2, 0.02), np.arange(0.2, 1.01, 0.1), [1.5, 2.0, 3.0]))
    scan = [(float(r), fate_at(f0, *(r * u))) for r in radii]
    lo = 0.0
    hi = None
    for r, f in scan:
        if f == "inflate3d" and hi is None:
            lo = r
        elif f != "inflate3d" and hi is None:
            hi = r
    res = dict(f0=f0, th=th_deg, scan=scan)
    if hi is None:
        res["rho_c"] = None
        return res
    while hi - lo > 2e-5:
        mid = 0.5 * (lo + hi)
        if fate_at(f0, *(mid * u)) == "inflate3d":
            lo = mid
        else:
            hi = mid
    res["rho_c"] = lo
    # frozen shapes at fractions of the boundary radius
    fr = []
    for q in (0.25, 0.5, 0.75, 0.9, 0.97):
        f, bf = fate_at(f0, *(q * lo * u), full=True)
        fr.append((q, bf))
    res["frozen"] = fr
    return res


def spike_job(args):
    """Half-width in beta_d of the surviving set at fixed beta_d2 < 0 (rod axis = -d2)."""
    f0, bd2 = args
    if fate_at(f0, 0.0, bd2) != "inflate3d":
        return dict(f0=f0, bd2=bd2, width=0.0)
    lo, hi = 0.0, 0.3
    while fate_at(f0, hi, bd2) == "inflate3d" and hi < 3:
        lo, hi = hi, 2 * hi
    while hi - lo > max(1e-7, 1e-4 * hi):
        mid = 0.5 * (lo + hi)
        if fate_at(f0, mid, bd2) == "inflate3d":
            lo = mid
        else:
            hi = mid
    return dict(f0=f0, bd2=bd2, width=lo)


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.perf_counter()
    ths = [30.0, 31.0, 32.5, 35.0, 37.5, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0]
    jobs = [(f0, th) for f0 in (F0, 0.0) for th in ths]
    sp = [(F0, b) for b in (-0.05, -0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -0.4, -0.45, -0.5, -0.55, -0.57)]
    sp += [(0.0, b) for b in (-0.1, -0.2, -0.3, -0.5, -0.75, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0)]
    with Pool(procs) as pool:
        rays = pool.map(ray_job, jobs, chunksize=1)
        spikes = pool.map(spike_job, sp, chunksize=1)
    out = dict(rays=rays, spikes=spikes)
    json.dump(out, open(os.path.join(HERE, "p3_aspect_map.json"), "w"), indent=1, default=float)
    for f0 in (F0, 0.0):
        print("\n=== f0 = %.3f : boundary of the surviving region of time-symmetric data, beta = rho (cos th, sin th) ===" % f0)
        print("  th    rho_c     non-monotone?   frozen |beta| at 0.5, 0.9, 0.97 rho_c   (ratio to start)")
        for r in rays:
            if r["f0"] != f0:
                continue
            fl = [f == "inflate3d" for _, f in r["scan"]]
            first_dead = fl.index(False) if False in fl else len(fl)
            later = [r["scan"][i][0] for i in range(first_dead, len(fl)) if fl[i]]
            if r["rho_c"] is None:
                print(" %5.1f  none up to 3.0" % r["th"])
                continue
            fz = {q: (np.hypot(*bf) if bf is not None else np.nan) for q, bf in r["frozen"]}
            print(" %5.1f  %.5f  %-14s  %.3f  %.3f  %.3f   (%.2f, %.2f, %.2f)" %
                  (r["th"], r["rho_c"], ("survivors at " + str(later)) if later else "-",
                   fz[0.5], fz[0.9], fz[0.97], fz[0.5] / (0.5 * r["rho_c"]), fz[0.9] / (0.9 * r["rho_c"]),
                   fz[0.97] / (0.97 * r["rho_c"])))
        print("  rod-axis spike: half-width in beta_d at fixed beta_d2 (c/a at the turn = exp(-1.2247 beta_d2)):")
        for s in spikes:
            if s["f0"] == f0:
                print("    beta_d2 = %+.2f  c/a = %7.2f  half-width = %.3e" % (s["bd2"], np.exp(-np.sqrt(1.5) * s["bd2"]), s["width"]))
    print("wall %.1f s" % (time.perf_counter() - t0))
