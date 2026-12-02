# PROVENANCE: 04_calculations/code/20261201_restructure/E0_entropy_bound/e0_entropy_bound.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E0: how many states, and how much entropy, a Casimir turning point can hold.

At a turning point of a flat three-torus the Friedmann constraint gives E_exc < |E_C| for the energy of the
light fields above their ground state (PRD Sec. VI A, Eq. (s-emptiness)).  In units of 2 pi / L_b the budget is
b = N_C^eff gamma_C / (2 pi): 4.76 for the Standard Model with zero-mode fraction 0.30, 6.80 for free fields.

(1) Non-zero modes of the Standard Model on the cube with antiperiodic fermions:
      bosons   30 states per momentum n != 0 (12 gauge x 2, Higgs 4, graviton 2), energy |n|,
      fermions 90 states per momentum (45 Weyl x particle/antiparticle),          energy |n - (1/2,1/2,1/2)|.
    (a) exact number of Fock states with total energy below b (no momentum or charge constraint: an upper bound);
    (b) the largest entropy at mean energy b (Gibbs state).
(2) Zero modes (gauge and Higgs constant modes): their spectrum is not known in full.  The report (Sec. 13,
    "The gate does not select the vacuum") quotes the lowest levels 1.47/L (SU(3)) and 1.24/L (SU(2)) above the
    ground state and a variational bound of 0.46/L for the hypercharge mode.  As an estimate the 28 physical
    coordinates (24 + 16 constant modes minus 12 Gauss constraints) are modelled as oscillators: 16 of 1.47/L,
    9 of 1.24/L and 3 of 0.46/L, with all gaps varied by a factor of two either way.
Exploratory estimate for the restructuring round, 2026-12-01.  Run: python -I e0_entropy_bound.py
"""
import itertools
import json
import math
from collections import defaultdict
from math import comb, log

import numpy as np
from scipy.optimize import brentq

GAMMA_C = 1.6750738
B_SM = 17.86 * GAMMA_C / (2 * math.pi)      # 4.76
B_FREE = 25.515 * GAMMA_C / (2 * math.pi)   # 6.80
G_B, G_F = 30, 90


def levels(bmax):
    """Lists of (energy, degeneracy) below bmax for bosons and fermions (units 2 pi / L)."""
    R = int(bmax) + 2
    bos, fer = defaultdict(int), defaultdict(int)
    for n in itertools.product(range(-R, R + 1), repeat=3):
        q = n[0] ** 2 + n[1] ** 2 + n[2] ** 2
        if 0 < q < bmax ** 2:
            bos[q] += G_B
        m = (2 * n[0] - 1) ** 2 + (2 * n[1] - 1) ** 2 + (2 * n[2] - 1) ** 2   # 4 |n - theta|^2
        if m < 4 * bmax ** 2:
            fer[m] += G_F
    return (sorted((math.sqrt(q), g) for q, g in bos.items()),
            sorted((math.sqrt(m) / 2, g) for m, g in fer.items()))


def count_states(bmax):
    """Number of Fock states of the non-zero modes with total energy < bmax (exact enumeration over levels)."""
    bos, fer = levels(bmax)
    lv = [(e, g, 'b') for e, g in bos] + [(e, g, 'f') for e, g in fer]

    def rec(i, left):
        if i == len(lv):
            return 1
        e, g, kind = lv[i]
        tot, k = 0, 0
        while k * e < left:
            ways = comb(g + k - 1, k) if kind == 'b' else (comb(g, k) if k <= g else 0)
            if ways:
                tot += ways * rec(i + 1, left - k * e)
            k += 1
        return tot

    return rec(0, bmax)


def gibbs(bmax, zero_modes=None):
    """Maximal entropy at mean energy bmax: non-zero modes, optionally with zero-mode oscillators [(omega, number)]."""
    bos, fer = levels(14.0)
    eb = np.array([e for e, _ in bos]); gb = np.array([g for _, g in bos], float)
    ef = np.array([e for e, _ in fer]); gf = np.array([g for _, g in fer], float)
    zm = zero_modes or []

    def U_S(T):
        xb, xf = eb / T, ef / T
        nb = 1 / np.expm1(xb)
        nf = 1 / (np.exp(xf) + 1)
        U = float(np.sum(gb * eb * nb) + np.sum(gf * ef * nf))
        S = float(np.sum(gb * ((1 + nb) * np.log1p(nb) - nb * np.log(nb)))
                  + np.sum(gf * (-nf * np.log(nf) - (1 - nf) * np.log1p(-nf))))
        Uz = Sz = 0.0
        for w, num in zm:
            n = 1 / math.expm1(w / T)
            Uz += num * w * n
            Sz += num * ((1 + n) * math.log1p(n) - n * math.log(n))
        return U + Uz, S + Sz, U, S, Uz, Sz

    T = brentq(lambda t: U_S(t)[0] - bmax, 0.02, 3.0, xtol=1e-12)
    Ut, St, U, S, Uz, Sz = U_S(T)
    return dict(T=T, S_total=St, U_nonzero=U, S_nonzero=S, U_zero=Uz, S_zero=Sz)


def main():
    out = {}
    twopi = 2 * math.pi
    for name, b in (('SM_f0_0.30', B_SM), ('free_fields', B_FREE)):
        n = count_states(b)
        g0 = gibbs(b)
        rec = dict(budget=b, n_states_nonzero=n, ln_n_states=log(n), gibbs_nonzero_only=g0)
        zm_sets = {}
        for fac in (0.5, 1.0, 2.0):
            zm = [(1.47 * fac / twopi, 16), (1.24 * fac / twopi, 9), (0.46 * fac / twopi, 3)]
            zm_sets[f'gap_x{fac}'] = gibbs(b, zm)
        rec['gibbs_with_zero_mode_oscillators'] = zm_sets
        out[name] = rec
        print(f"{name}: budget {b:.3f} (2 pi/L);  Fock states of non-zero modes below it: {n:.3e}  (ln = {log(n):.1f})")
        print(f"   Gibbs, non-zero modes only:  T = {g0['T']:.3f},  S_max = {g0['S_total']:.1f}")
        for k, g in zm_sets.items():
            print(f"   Gibbs with zero-mode oscillators ({k}):  T = {g['T']:.3f},  S_max = {g['S_total']:.1f} "
                  f"(zero modes carry U = {g['U_zero']:.2f}, S = {g['S_zero']:.1f})")
    bos, fer = levels(B_SM)
    print('lowest levels (energy, states): bosons', [(round(e, 3), g) for e, g in bos[:4]],
          ' fermions', [(round(e, 3), g) for e, g in fer[:3]])
    out['note'] = ('No momentum or charge constraint imposed, so the count is an upper bound. Zero-mode part is an '
                   'oscillator estimate with the quoted gaps; the entropy of the observable universe today is of '
                   'order 1e88-1e90 in radiation.')
    import pathlib
    import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import _shape_paths as WP
    res = WP.wdir('v13/E0_entropy_bound')
    res.mkdir(parents=True, exist_ok=True)
    (res / 'e0_entropy_bound.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
