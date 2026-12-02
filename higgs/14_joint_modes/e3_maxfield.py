# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes_fable/e3_maxfield.py (copied 2026-12-01 for package version 1.3.0)
# -*- coding: utf-8 -*-
"""E3 step 4: maximum over the torus of the growing-mode amplitude field of the non-zero modes.

C(x) = sum_{n != 0} a_n exp(2 pi i n.x),  <|a_n|^2> = |n|^-p / Z_3(p)   (unit variance for all shells),
p = 3 + 2 s_+.  The field is synthesised by FFT with the shells |n| <= K on a grid of 4K points per edge; the same
random numbers are used for K = 8, 16, 32 (and 64 in the 'deep' run), so that the increments max_2K - max_K are
measured pathwise and the limit K -> infinity follows from their geometric decay (ratio 2^-s_+ per octave).

Usage: python -B e3_maxfield.py main [nreal]   |   python -B e3_maxfield.py deep [nreal]   |   test
Writes RES/maxfield_main.npz, RES/maxfield_deep.npz.
"""
import math
import os
import sys
import time
import numpy as np
import scipy.fft as sfft

import e3_common as E
from e3_modes import epstein

P_MAIN = (3.30, 3.65, 4.00, 4.50, 5.00)
P_DEEP = (3.30, 4.00, 4.50)


def n2_rfft(N):
    k = np.fft.fftfreq(N, 1.0 / N).astype(np.float32)
    kz = np.fft.rfftfreq(N, 1.0 / N).astype(np.float32)
    return k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2


def block(G, N, Nn):
    """Low-frequency block (grid Nn < N) of an rfft array of grid N."""
    h = Nn // 2
    ix = np.r_[0:h, N - h:N]
    return G[np.ix_(ix, ix, np.arange(h + 1))]


def fields_max(G, N, p, Ks, Z):
    """Maxima of the field truncated at |n| <= K for each K in Ks (G: rfftn of unit white noise on grid N)."""
    out, var = [], []
    for K in Ks:
        Nn = 4 * K
        Gb = G if Nn == N else block(G, N, Nn)
        n2 = n2_rfft(Nn)
        S = np.zeros_like(n2)
        m = (n2 > 0) & (n2 <= K * K)
        S[m] = n2[m] ** (-0.5 * p) / Z
        a = (Gb * np.sqrt(S)).astype(np.complex64)
        C = sfft.irfftn(a, s=(Nn, Nn, Nn), workers=1) * (Nn ** 3 / N ** 1.5)
        out.append(float(C.max()))
        var.append(float(C.var()))
    return out, var


def run(N, Ks, ps, nreal, seed, fn):
    rng = np.random.default_rng(seed)
    Zs = {p: epstein(p, N=120) for p in ps}
    mx = np.zeros((len(ps), len(Ks), nreal))
    vr = np.zeros((len(ps), len(Ks), nreal))
    t0 = time.time()
    for r in range(nreal):
        w = rng.standard_normal((N, N, N), dtype=np.float32)
        G = sfft.rfftn(w, workers=1)
        del w
        for i, p in enumerate(ps):
            mx[i, :, r], vr[i, :, r] = fields_max(G, N, p, Ks, Zs[p])
    np.savez(fn, ps=np.array(ps), Ks=np.array(Ks), mx=mx, var=vr, Z=np.array([Zs[p] for p in ps]), N=N, seed=seed,
             time_s=time.time() - t0)
    for i, p in enumerate(ps):
        m = mx[i].mean(axis=1)
        e = mx[i].std(axis=1) / math.sqrt(nreal)
        d = np.diff(mx[i], axis=0)
        print("p=%.2f Z=%.3f  var(K)=%s  E[max_K]=%s +- %s  increments=%s +- %s" % (
            p, Zs[p], np.round(vr[i].mean(axis=1), 4), np.round(m, 4), np.round(e, 4), np.round(d.mean(axis=1), 4),
            np.round(d.std(axis=1) / math.sqrt(nreal), 4)), flush=True)
    print("time %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    nreal = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if mode == "test":
        run(32, (4, 8), (4.0,), nreal or 20, 1, os.path.join(E.SCRATCH, "maxfield_test.npz"))
    elif mode == "main":
        run(128, (8, 16, 32), P_MAIN, nreal or 100, 20261201, os.path.join(E.RES, "maxfield_main.npz"))
    elif mode == "deep":
        run(256, (16, 32, 64), P_DEEP, nreal or 10, 20261202, os.path.join(E.RES, "maxfield_deep.npz"))
