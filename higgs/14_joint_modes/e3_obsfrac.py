# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_obsfrac.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 8: light-cone criterion.  A region that runs away during the first e-folds after the Hubble exit of the
torus is fatal for an observer only if it lies in the past light cone.  With the torus edge 6/H_0 today and the
light-cone radius 3.21/H_0 (D127), a point of the torus is seen by the fraction 0.630 of the observers.  For the
excursion set {x: C(x) > level} of the growing-mode field the fraction of observers whose light cone meets the set
is the volume fraction of its dilation by the ball of radius R = 3.21/6 (torus units).

f(t) = E[ coverage of the dilation of {C > max - t sigma} ],  t = depth below the maximum in units of sigma_ref.
Usage: python -B e3_obsfrac.py [K] [nreal] [p]     -> RES/obsfrac.json
"""
import json
import math
import os
import sys
import numpy as np
import scipy.fft as sfft

import e3_common as E
from e3_modes import epstein

R_LC = 3.21 / 6.0
DEPTHS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def main(K=16, nreal=60, p=3.965, seed=5):
    N = 4 * K
    k = np.fft.fftfreq(N, 1.0 / N)
    kz = np.fft.rfftfreq(N, 1.0 / N)
    n2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    Z = epstein(p, N=120)
    S = np.where((n2 > 0) & (n2 <= K * K), np.where(n2 > 0, n2, 1.0) ** (-0.5 * p) / Z, 0.0)
    x = np.minimum(np.arange(N), N - np.arange(N)) / N                 # periodic distance per axis
    d2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    ball = (d2 < R_LC ** 2).astype(np.float64)
    f_point = float(ball.mean())
    Bh = sfft.rfftn(ball, workers=1)
    rng = np.random.default_rng(seed)
    f = np.zeros((nreal, len(DEPTHS)))
    vol = np.zeros((nreal, len(DEPTHS)))
    for r in range(nreal):
        G = sfft.rfftn(rng.standard_normal((N, N, N)), workers=1)
        C = sfft.irfftn(G * np.sqrt(S), s=(N, N, N), workers=1) * N ** 1.5
        m = C.max()
        for i, t in enumerate(DEPTHS):
            ind = (C >= m - t).astype(np.float64)
            cov = sfft.irfftn(sfft.rfftn(ind, workers=1) * Bh, s=(N, N, N), workers=1) > 0.5
            f[r, i] = cov.mean()
            vol[r, i] = ind.mean()
    fm = f.mean(axis=0)
    out = dict(K=K, N=N, nreal=nreal, p=p, R_lc=R_LC, f_point=f_point, f_point_analytic=0.9812 * 4 * math.pi / 3 * 3.21 ** 3 / 216,
               depths=DEPTHS, f_mean=fm.tolist(), f_sem=(f.std(axis=0) / math.sqrt(nreal)).tolist(),
               excursion_volume=vol.mean(axis=0).tolist(),
               deficit_integral=float(np.trapezoid(1.0 - fm, DEPTHS)))
    with open(os.path.join(E.RES, "obsfrac.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("point coverage %.4f (analytic %.4f)" % (f_point, out["f_point_analytic"]))
    print("depth t   :", " ".join("%5.2f" % t for t in DEPTHS))
    print("coverage f:", " ".join("%5.3f" % v for v in fm))
    print("volume    :", " ".join("%5.3f" % v for v in out["excursion_volume"]))
    print("integral of (1 - f) dt = %.4f sigma" % out["deficit_integral"])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 16, int(a[1]) if len(a) > 1 else 60, float(a[2]) if len(a) > 2 else 3.965)
