# PROVENANCE: 04_calculations/code/20261201_restructure/E8_shape_landscape/make_results.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""Collect the E8 outputs (t1, t2, t2b, t3, t4) into results.json (summary numbers; full data stay in t*.json)."""
import json
from pathlib import Path

import sys  # package: work-tree path shim of the shape chain (shape/_shape_paths.py)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import _shape_paths as WP  # noqa: E402
RES = WP.wdir('v13/E8_shape_landscape')
t1, t2, t2b, t3, t4 = (json.loads((RES / f).read_text()) for f in
                       ('t1_verify_bcc.json', 't2_search.json', 't2b_sign.json', 't3_zero_modes.json', 't4_holonomy.json'))
out = {'twist': 'AAA, Z_eff = 15 Z_2(G,0) - 45 Z_2(G,(1/2,1/2,1/2))'}
out['stationary_points'] = [dict(Zeff=c['Zeff'], N_C=c['N_C'], kappa=c['kappa'], n_unstable=c['n_unstable'],
                                 grad_max=c['grad_max'], twist_preserving_automorphisms=c['n_twist_preserving'],
                                 reduced_lengths=c['reduced_lengths'], reduced_angles_deg=c['reduced_angles_deg'],
                                 multistart_hits=c['count']) for c in t2['classes']]
out['multistart'] = t2['multistart'] | {'escaped_final_ratio': None}
for nm in ('cube', 'BCC'):
    r = t1[nm]
    out[f'verification_{nm}'] = dict(Zeff=r['Zeff'], N_C=r['N_C'], kappa=r['kappa'], Zeff_spread_methodA=r['Zeff_spread_A'],
                                     kappa_spread_methodA=r['kappa_spread_A'],
                                     Zeff_mpmath=[r['methodB_mpmath']['Zeff_lam0.45'], r['methodB_mpmath']['Zeff_lam2.2']],
                                     kappa_mpmath_fd_h0p001=r['methodB_mpmath']['fd_hessian_lam2.2']['0.001']['kappa'],
                                     direct_sum_R120=r['methodC_direct_sum_plus_tail']['120'],
                                     symmetry=r['symmetry'])
out['BCC_mode_identification'] = t1['BCC']['mode_identification']
out['sign_of_Zeff'] = {k: t2b[k] for k in ('min_ratio_with_negative_Z', 'frac_negative_with_chi_plus', 'zero_radius_cube',
                                           'zero_radius_BCC', 'frac_negative_by_ratio')}
out['zero_modes'] = {nm: {k: v for k, v in t3[nm].items()} for nm in ('cube', 'BCC')}
out['zero_modes']['cube_benchmark_check'] = t3['cube_benchmark_check']
out['zero_modes']['BCC_floor_geometry'] = t3['BCC_floor_geometry']
out['holonomy'] = {}
for nm in ('cube', 'BCC'):
    h = t4[nm]
    out['holonomy'][nm] = dict(Zeff_trivial=h['Zeff_trivial'], Z2_min_over_theta=h['Z2_min_over_theta'],
                               bound_holds=h['bound_holds'], cone_coefficient_min=h['cone_coefficient_min'],
                               fermion_hessian_eigs=h['hessian_regular_part']['fermions_only']['eigs'],
                               regular_part_hessian_eigs=h['hessian_regular_part']['regular_total']['eigs'],
                               centre_scan=h['centre_scan'],
                               random_local_maxima={k: v for k, v in h['random_local_maxima'].items() if k != 'rows'})
(RES / 'results.json').write_text(json.dumps(out, indent=1))
print('written', RES / 'results.json')
