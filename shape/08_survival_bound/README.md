# 08_survival_bound — survival on both branches: the region D and a bound for every time-symmetric state

**Question.** A shape state that does not distinguish the two branches is time-symmetric about some instant t_x. How
far from the turn may t_x lie if the shape is to survive on both branches with probability 90% (99%), for every such
state and not only for Gaussian states? How many states of the two aspect modes keep both branches regular?

**Method.** Production nonlinear shape model of `shape/shapelib` (C142 `NLR`: Standard Model, f0 = 0.299897,
twisted Ewald force, DOP853 rtol 1e-11; survival = bounce, H_end > 0.9, smallest eigenvalue of G above 1e-3), imported
read-only through `e2lib.py`.
A. `a_fatemap.py`: fate of single histories started at the turn with outgoing linear aspect amplitude
   b = (β_{d,+}, β_{d2,+}) and β₋ = 0; stages `scan` (12 rays, monotonic fate), `bisect` (48 directions, boundary to
   0.5 %), `refine` (cusp at the rod direction), `conv` (rtol 1e-9 and Ewald cut 60) and `dep` (β₋ = ±1, ±3 σ_floor
   parallel and perpendicular, angle-mode data of the natural state). The boundary of D has the threefold symmetry of
   the cube; area 372 σ_floor².
B. `b_eigen.py`, `b_lowG.py`: largest eigenvalue λ₀ of 1_D(X) 1_D(Y) 1_D(X) with [Y, X] = iħ_x, ħ_x = 2Gσ_floor²
   (Nyström on angular Gauss–Legendre panels × radial Gauss–Legendre; disk checks against the Hankel form and the
   small-c limit); the bound B = (1 + √λ₀)/2 ≥ P(survival on both branches) for every time-symmetric state, pure or
   mixed (Landau–Pollak).
C, D. `cd_analysis.py`: thresholds h|t_x| where B crosses 99 %, 90 % (also for D enlarged by 5 %), Gaussian check
   P(X ∈ D) against the archived surviving fractions, draw-by-draw "survival iff X ∈ D" on the archived run02 draws
   of `shape/02`; `d_run01_check.py`: the same on the run01 draws.
`derived.py` (package post-processing) writes the derived numbers quoted in the paper (N_D, convergence and
dependence summaries). Status: numerical (state-independent bound given the fate map; exact if the fate depends on
the outgoing amplitude alone, which holds to the displacement of the boundary listed below).

**Run.**
```
python run.py --quick   # about 3.5 min: 3 of the 48 directions re-bisected, then B (without small G), C, D on the archived fate map
python run.py --full    # about 32 min on 2 processes: the whole fate map (about 1500 trajectories, 37 CPU-min), then B, C, D
```

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T01:19:13Z | 35/35 | 0 | E2 normalisation 5; E2 fate map, three directions 100; E2 concentration eigenvalue 94; E2 thresholds and Gaussian check 5; E2 run01 draws 2; E2 derived numbers 0 |
| full | 2026-12-02T01:19:13Z | 33/33 | 0 | E2 normalisation 5; E2 fate map scan 375; E2 fate map bisect 485; E2 fate map refine 103; E2 fate map conv 94; E2 fate map dep 455; E2 concentration eigenvalue 125; E2 eigenvalue at small G 286; E2 thresholds and Gaussian check 6; E2 run01 draws 2; E2 derived numbers 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E2_survival_bound/` (work tree `output/shape/<mode>/`; archived copies below `expected/`).

| Paper location | number | output : key | check |
|---|---|---|---|
| PRD abstract; Sec. I; Sec. IV D (`sec:s-theorem`); Fig. 3 (`fig:v13-timesym`) | 90 % (99 %) on both branches requires h\|t_x\| ≤ 0.41 (0.31) for every time-symmetric state (0.4107, 0.3062 for D enlarged by 5 %; 0.396, 0.293 for D) | `results.json` : `C_thresholds`; `derived_E2.json` : `thresholds_h_tx` | `tx_90`, `tx_99`, `tx_90_abstract` |
| PRD Sec. IV D (0.24, 0.36; 0.237, 0.355); report Sec. 15.9.3 (0.631) | Gaussian states 0.24 (0.36); thresholds 0.237, 0.355, 0.631 (archived, `shape/02`) | `results.json` : `C_gaussian_thresholds` | `gauss_*` |
| PRD Sec. IV D; Fig. 4 (`fig:v13-region`) | boundary of D at \|b\| = 0.79 (slab directions), 0.94 between them, 2.46 at the cusps | `results.json` : `A/min`, `A/a_crit/0`, `A/max`; `A_fatemap.csv` | `D_min`, `D_between`, `D_cusp`, `A_fatemap` |
| PRD Sec. IV D (about 3.7×10²) | Area D = 372 σ_floor² (372.18) | `derived_E2.json` : `area_over_sigma_floor2` | `D_area` |
| PRD abstract; Sec. I; Sec. IV D, Eq. `eq:v13-count` | N_D = (Area D/4πσ_floor²)² ≈ 9×10² (877) | `derived_E2.json` : `N_D` | `N_D` |
| PRD Sec. IV D | P(X ∈ D) = 0.9082 against the surviving fraction 0.9087 at h\|t_x\| = 0.35 | `results.json` : `D_gaussian/3` | `gauss_PXinD`, `gauss_S2` |
| PRD Sec. IV D | B = 0.9988, 0.930, 0.773, 0.547 at G = 8.26, 20, 45.1, 313.8 | `results.json` : `B_table/{8,24,42,59}/B`; `B_lambda0.csv` | `B_*` |
| PRD App. C 3 (`app:v13-lp`) | disk eigenvalues to 1e-6; λ₀ on D converged to 1e-5; boundary uncertainty changes B by at most 0.007 (0.0066 at G = 101; 0.0057 at G = 45.1) | `derived_E2.json` : `disk_check_max_abs_diff`, `region_D_max_dlam`, `cusp_refinement_max_dB` | `disk_check`, `conv_1e-5`, `boundary_0.007` |
| PRD App. C 3 | boundary moves by at most 3.5 % away from the cusps (3.51 %), at the cusps up to 5 % outward (bracket 4.98–5.38 %) and 11 % inward (10.3–10.6 %); all surviving histories inside D enlarged by 5 % (largest 4.98 %) | `derived_E2.json` : `dep_*`; `A_dep.csv` | `dep_*` |
| — | normalisation: κ_E, m11, m12, δ, σ_floor² (code units), G(\|t_x\|) | `results.json` : `normalisation`, `G_check` | `results` |

Archived source: `04_calculations/results/20261201_restructure/E2_survival_bound/` (all 196 files, including the 180
fate-map jobs in `fatemap/` and the run logs `log_*.txt`; `expected/MANIFEST.json`). The keys `B_lowG`, `cost` and
`A_dep_summary` of the archived `results.json` were added to it outside `cd_analysis.py`; the comparison ignores them.
