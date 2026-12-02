# 07_entropy_bound — number of states and largest entropy at a turning point

**Question.** At a turning point of the flat three-torus the Friedmann constraint bounds the energy of the light fields
above their ground state by the Casimir energy, E_exc < |E_C| (the emptiness bound of `shape/01_emptiness_gate`). How
many states fit below this bound, and how large can the entropy of a turning point be?

**Method.** `e0_entropy_bound.py`. Budget b = N_C^eff γ_C/(2π) in units of 2π/L: 4.761 for the Standard Model with
zero-mode share f0 = 0.30, 6.802 for free fields. (1) Non-zero modes on the cube with antiperiodic fermions: 30 bosonic
states per momentum n ≠ 0 with energy |n| (12 gauge fields × 2, Higgs 4, graviton 2) and 90 fermionic states per
momentum with energy |n − (½,½,½)|; (a) exact enumeration of the Fock states with total energy below b (no momentum or
charge constraint imposed, so the count is an upper limit); (b) largest entropy at mean energy b (Gibbs state).
(2) Zero modes: the 28 physical coordinates (24 + 16 constant modes minus 12 Gauss constraints) modelled as
oscillators with the lowest gaps 1.47/L (SU(3), 16), 1.24/L (SU(2), 9) and 0.46/L (hypercharge, 3), all gaps varied by
a factor of two either way. Status: exact count (upper limit) and an oscillator estimate for the zero modes.
`e0b_budget_shapes.py`: the budget at a time-symmetric turning point of shape G in units of the cubic value,
[Z_eff(G) − f0 Z_eff(cube)]/[(1 − f0) Z_eff(cube)], with the Ewald core of `shape/09_shape_landscape` (`e8_core.py`),
over the surviving set of `shape/10_beginnings` (tetragonal axis, single shear, rhombohedral family, BCC, and the
boundary in the aspect plane read from the archived `p3_aspect_map.json`). `e0c_entropy_shapes.py`: the Gibbs entropy
at that budget for six of these shapes (mode energies with G⁻¹).

**Run.** `python run.py --quick` (= `--full`; about 2 s).

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T03:40:42Z | 13/13 | 0 | E0 states and entropy 1; E0b budget over the surviving shapes 0; E0c entropy over the surviving shapes 0 |
| full | 2026-12-02T03:40:44Z | 13/13 | 0 | E0 states and entropy 1; E0b budget over the surviving shapes 0; E0c entropy over the surviving shapes 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Output (work tree `output/shape/<mode>/`, archived copy below `expected/`): `v13/E0_entropy_bound/e0_entropy_bound.json`.

| Paper location | number | output : key | check |
|---|---|---|---|
| PRD abstract; Sec. I; Sec. III B; Sec. VII | entropy of a turning point at most a few tens | `SM_f0_0.30/*` | `E0` |
| PRD Sec. III B (`sec:v13-entropy`) | 5.3×10¹² Fock states of the non-zero modes below the bound at f0 = 0.30 (5.2765×10¹²) | `SM_f0_0.30/n_states_nonzero` | `n_states` |
| PRD Sec. III B | entropy at most ln N = 29 (29.29) | `SM_f0_0.30/ln_n_states` | `ln_n_states` |
| PRD Sec. III B | Gibbs state at the bound S_max = 33 (33.14) | `SM_f0_0.30/gibbs_nonzero_only/S_total` | `S_gibbs` |
| PRD Sec. III B | with zero-mode oscillators S_max ≈ 44 (43.67); 37 (36.63) and 55 (55.21) for gaps doubled and halved | `SM_f0_0.30/gibbs_with_zero_mode_oscillators/gap_x{1.0,2.0,0.5}/S_total` | `S_zero_modes*` |
| — | free fields: 3.44×10¹⁷ states, ln N = 40.4, S_max = 44.7 | `free_fields/*` | `E0` |
| PRD Sec. III A | the budget exceeds its cubic value by at most about 10 % outside the three thin spikes: largest ratio 1.115 on the boundary rays at 31°–32.5° in the aspect plane, on the flanks of the rod spikes (1.06–1.12 at 31°–40°; 1.044 at 45°; at most 1.031 at 50°–90°, on the tetragonal axes below c/a = 1.13 and in the angle directions) | `e0b_budget_shapes.json` : `aspect_boundary_last_surviving/32.5/budget_ratio` | `budget_10pct`, `E0b` |
| PRD Sec. III A | 1.9 times the cubic value at the tip of a spike (c/a = 2.03: 1.867) | `e0b_budget_shapes.json` : `spike_tip_2.03` | `budget_spike` |
| PRD Sec. III B | entropy over the surviving shapes between 29 (BCC, 28.59) and 55 (tip of a rod spike, 55.25) | `e0c_entropy_shapes.json` : `bcc/S_gibbs`, `rod_spike_tip_c/a=2.03/S_gibbs` | `entropy_low`, `entropy_high`, `E0c` |

Archived source: `04_calculations/results/20261201_restructure/E0_entropy_bound/` (`e0_entropy_bound.json`, `e0b_budget_shapes.json`, `e0c_entropy_shapes.json`)
(`expected/MANIFEST.json`).
