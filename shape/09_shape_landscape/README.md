# 09_shape_landscape — stationary shapes of the Casimir energy, the body-centred cubic shape, flat holonomies

**Question.** Is the cube the only stationary shape of the AAA Standard-Model Casimir energy on the three-torus? What
are the stiffnesses, the gain through the turn and the fossil at any other stationary shape? Is trivial holonomy the
lowest-energy flat connection at these shapes and at sheared shapes?

**Method.** Z_eff(G) = 15 Z₂(G, 0) − 45 Z₂(G, (½,½,½)) (bosons incl. static graviton, antiperiodic fermions),
N_C = Z_eff/16.5323159598, κ_A = 3λ_A/Z_eff. `e8_core.py`: Ewald sum with free split parameter and adaptive cutoff,
analytic gradient and Hessian along the five shape geodesics.
`t1_verify_bcc.py`: the body-centred cubic (BCC) point by three methods (Ewald at several split parameters and
cutoffs; mpmath Ewald at 30 digits with finite-difference Hessian; direct sum plus tail), symmetry group, mode
identification. `t2_search.py`: multistart Newton from 1200 starting shapes (800 with eigenvalue ratio of G ≤ 6, 400
with ratio ≤ 12), nine symmetric lattice families with all 7 twist placements, distance to Z_eff = 0.
`t2b_sign.py`: sign of Z_eff over 6000 random shapes. `t3_zero_modes.py`: zero-mode numbers, gain, T12, L_b, floor and
the BCC floor geometry (Monte Carlo of the conventional-cell angles). `t4_holonomy.py`: holonomy bound, cone
coefficient, centre elements, random local maxima. `t5_shear_holonomy.py`: whether the AAA twist is the minimum of
Z₂(G, θ) over θ along a shear of the cube and of BCC. `make_results.py`: summary. `explore_landscape.py`: the
exploratory scan that preceded these (its own Ewald copy of `casimir/01`). `derived.py`: counts quoted in the paper.
Status: computed (two stationary points found; their stationarity at BCC and the cube is forced by the O_h symmetry).

**Run.**
```
python run.py --quick   # about 3 min: t2, t3, t5, results (t1, t2b, t4 staged from expected/)
python run.py --full    # about 35 min on a shared machine: all scripts (t2 uses 3 processes, t4 2)
```

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T00:58:10Z | 14/14 | 0 | E8 t2 multistart search 142; E8 t3 zero-mode numbers 2; E8 t5 sheared holonomy 12; E8 results 0; E8 derived numbers 0 |
| full | 2026-12-02T00:39:26Z | 18/18 | 0 | E8 t1 BCC verification 588; E8 t2 multistart search 91; E8 t2b sign of Z_eff 1048; E8 t3 zero-mode numbers 2; E8 t4 holonomy 324; E8 t5 sheared holonomy 7; E8 results 0; E8 exploratory scan 70; E8 derived numbers 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E8_shape_landscape/` (work tree `output/shape/<mode>/`; archived copies below `expected/`).

| Paper location | number | output : key | check |
|---|---|---|---|
| PRD Sec. II C (`sec:pa-image`) | search from 1200 starting shapes, eigenvalue ratios of G up to 12 (a setting of `t2_search.py`: 800 starts with ratio ≤ 6 and `N_WIDE` = 400 with ratio ≤ 12; not an output, not checked), nine symmetric families | `results.json` : `multistart`; `derived_E8.json` : `n_families` | `n_starts`, `n_families`, `t2_search` |
| PRD Sec. II C; Sec. VII | exactly one other stationary shape: BCC (two classes, 979 and 221 hits) | `derived_E8.json` : `n_classes`, `class_hits` | `n_classes` |
| PRD Sec. II C; Sec. VII | at BCC N_C = 22.25 (22.2495); aspect modes stable, three shears unstable with κ = 8.78 (free fields) | `results.json` : `stationary_points/1/{N_C,kappa}` | `NC_BCC`, `kappa_BCC_free` |
| PRD Sec. IV B; Sec. VII | at BCC with the zero-mode energy κ = 13.4 (13.390), gain 210 (210.07) | `t3_zero_modes.json` : `BCC/modes/2/{kappa,gain}` | `kappa_BCC_zm`, `gain_BCC` |
| PRD Sec. VII | conventional-cell angles deviate by 5.8° rms (5.75°, Monte Carlo; 5.80° linear) | `t3_zero_modes.json` : `BCC_floor_geometry` | `angle_rms_BCC` |
| PRD Sec. II C; App. B 1 | AAA twist is the minimum of Z₂ over flat connections for shears \|β\| ≤ 0.25 of the cube and of BCC (lost at 0.30); trivial holonomy is the global maximum of Z_eff at both shapes | `t5_shear_holonomy.json`; `derived_E8.json` : `AAA_min_largest_beta_*`; `results.json` : `holonomy` | `holonomy_cube`, `holonomy_BCC`, `t5_shear_holonomy`, `results` |
| — | cube: N_C = 25.5153, κ = −6.3524 (×3), +13.5286 (×2); verification of BCC by three methods | `results.json` : `verification_*` | `results`, `t1_verify_bcc` |

Archived sources: `04_calculations/results/20261201_restructure/E8_shape_landscape/` (8 files), the exploratory
`landscape_explore.json` (`explore/`) and the run logs `t1.log`, `t2.log`, `t2b.log`, `t4.log` of the research code
folder (`logs/`); `expected/MANIFEST.json`.
