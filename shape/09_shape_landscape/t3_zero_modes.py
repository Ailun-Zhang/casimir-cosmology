# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/t3_zero_modes.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""E8 task 3: quantum-shape numbers at the stationary shapes with Z_eff > 0 (cube, BCC), with the zero-mode energy.

Inputs: Z_eff and kappa from t1_verify_bcc.json (method A median). Q shape independent:
    f0' = 0.30 * N_C(cube) / N_C,  kappa' = kappa / (1 - f0'),  N_C^eff = N_C (1 - f0') = N_C - 0.30 N_C(cube).
Gain G(k) = sqrt2 cosh((pi/4) sqrt(4k-1)); T12 = Gamma(7/4) Gamma(3/4) / |Gamma(5/4 + i mu)|^2, mu = sqrt(4k-1)/4
(PRD Eq. s-T12), checked against direct integration of the mode equation (T12 = 2 m11 m12, as in C68).
Scaling from the cube benchmark (N_C^eff = 17.86): L_b = 722 (N^eff/N^eff_cube)^(1/4), X = 2282.5 (...)^(3/4),
delta = sqrt2 / (3X), sigma_floor = sqrt(delta |T12|) per anti-restoring mode.
At BCC the meaning of an rms deformation sigma in the unstable triplet is evaluated by Monte Carlo on the
conventional cubic cell (edges = a2+a3, a1+a3, a1+a2 of the primitive basis) at full nonlinearity.
Run: python -I t3_zero_modes.py   (single process, < 1 min)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_core import gain, T12, G_of, gram_from_basis, BCC_B, Ewald, kappa_spectrum, XS

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
RES = WP.wdir('v13/E8_shape_landscape')
F0_CUBE, LB_CUBE, X_CUBE = 0.30, 722.0, 2282.5
C32 = 3 / 2 ** 1.5


def T12_ode(kappa, T=14.0):
    """Mode equation on L = L_b sqrt(cosh 2t) (units h = 1): beta' = C32 Pi / l^3, Pi' = (kappa/C32) l^3 sech^2(2t) beta.
    M = transfer 0 -> T; T12 = 2 m11 m12 by time symmetry."""
    def f(t, y):
        l3 = np.cosh(2 * t) ** 1.5
        s2 = 1 / np.cosh(2 * t) ** 2
        return [C32 * y[1] / l3, (kappa / C32) * l3 * s2 * y[0], C32 * y[3] / l3, (kappa / C32) * l3 * s2 * y[2]]
    s = solve_ivp(f, (0, T), [1, 0, 0, 1], method='DOP853', rtol=1e-12, atol=1e-14)
    y = s.y[:, -1]
    m11, m12 = y[0], y[2]
    return 2 * m11 * m12, m11


def main():
    t1 = json.loads((RES / 't1_verify_bcc.json').read_text())
    NC_cube = t1['cube']['N_C']
    Q_equiv = F0_CUBE * NC_cube                       # zero-mode energy in N_C units (shape independent)
    Neff_cube = NC_cube - Q_equiv
    out = {'inputs': dict(f0_cube=F0_CUBE, Lb_cube=LB_CUBE, X_cube=X_CUBE, N_C_cube=NC_cube,
                          Neff_cube=Neff_cube, zero_mode_in_NC_units=Q_equiv)}
    for name in ('cube', 'BCC'):
        r = t1[name]
        NC = r['N_C']
        kap = np.array(r['kappa'])
        f0p = Q_equiv / NC
        kp = kap / (1 - f0p)
        Neff = NC - Q_equiv
        s = Neff / Neff_cube
        Lb = LB_CUBE * s ** 0.25
        X = X_CUBE * s ** 0.75
        delta = np.sqrt(2) / (3 * X)
        modes = []
        for k0, k in zip(kap, kp):
            m = dict(kappa_free=float(k0), kappa=float(k), gain=gain(k))
            if k > 0.25:
                t12 = T12(k)
                t12o, m11 = T12_ode(k)
                t12o2, _ = T12_ode(k, T=18.0)
                m.update(T12=t12, T12_ode_T14=float(t12o), T12_ode_T18=float(t12o2), gain_ode_m11=float(m11),
                         sigma_floor=float(np.sqrt(delta * abs(t12))))
            modes.append(m)
        out[name] = dict(N_C=NC, f0=f0p, N_C_eff=Neff, sum_kappa=float(kp.sum()), sum_kappa_expected=8 / (1 - f0p),
                         L_b=Lb, X=X, delta=delta, modes=modes,
                         n_unstable=int(np.sum(kp > 0)))
        print(name, json.dumps(out[name], indent=0)[:2000], flush=True)
    # cube benchmark reproduction: delta 2.065e-4, kappa_E 19.32, gain 674, T12 52.1, floor 0.1037
    cE = [m for m in out['cube']['modes'] if m['kappa'] > 0][0]
    out['cube_benchmark_check'] = dict(delta=out['cube']['delta'], kappa_E=cE['kappa'], gain=cE['gain'], T12=cE['T12'],
                                       floor=cE['sigma_floor'])
    # ---------------------------------------------------------------- BCC: geometric meaning of the floor
    G0 = gram_from_basis(BCC_B)
    z, g, H = Ewald(1.0).zeff(G0, derivs=2)
    k, lam, V = kappa_spectrum(z, H)
    trip = V[:, np.argsort(k)[2:]]
    sig = [m['sigma_floor'] for m in out['BCC']['modes'] if 'sigma_floor' in m][0]
    N = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float).T          # conventional edges in primitive coordinates
    rng = np.random.default_rng(3)
    ang_dev, len_lr, prim_dev = [], [], []
    for _ in range(20000):
        beta = trip @ rng.normal(0, sig, 3)
        G = G_of(beta, G0)
        h = N.T @ G @ N
        L = np.sqrt(np.diag(h))
        for (i, j) in [(0, 1), (0, 2), (1, 2)]:
            ang_dev.append(np.degrees(np.arccos(h[i, j] / (L[i] * L[j]))) - 90.0)
            len_lr.append(np.log(L[i] / L[j]))
        Lp = np.sqrt(np.diag(G))
        for (i, j) in [(0, 1), (0, 2), (1, 2)]:
            prim_dev.append(np.degrees(np.arccos(G[i, j] / (Lp[i] * Lp[j]))) - np.degrees(np.arccos(-1 / 3)))
    ang_dev, len_lr, prim_dev = map(np.array, (ang_dev, len_lr, prim_dev))
    out['BCC_floor_geometry'] = dict(
        sigma_floor=sig,
        conventional_angle_dev_rms_deg=float(np.sqrt(np.mean(ang_dev ** 2))),
        conventional_angle_dev_linear_prediction_deg=float(np.degrees(np.sqrt(2) * sig)),
        conventional_angle_dev_mean_abs_deg=float(np.mean(np.abs(ang_dev))),
        conventional_ln_edge_ratio_rms=float(np.sqrt(np.mean(len_lr ** 2))),
        primitive_angle_dev_rms_deg=float(np.sqrt(np.mean(prim_dev ** 2))),
        n_samples=20000)
    print(json.dumps(out['BCC_floor_geometry'], indent=1))
    print(json.dumps(out['cube_benchmark_check'], indent=1))
    (RES / 't3_zero_modes.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
