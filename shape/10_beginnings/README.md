# 10_beginnings — time-symmetric beginnings away from the stationary shapes, product solutions, Euclidean cap

**Question.** Time symmetry alone leaves the mean shape at the turn free: every shape with negative vacuum energy admits
an instant of vanishing extrinsic curvature, and a shape that is not stationary starts to deform from rest. Which such
beginnings inflate in all three directions on both branches? What are the histories on the boundary of that set? Does
a smooth Euclidean cap select the shape?

**Method.** Bianchi I on T³ with constant potential V = 3M²h² and the vacuum energy of free massless fields (SM plus
static graviton, AAA) plus the shape-independent zero-mode energy (f0 = 0.299897); code units h = 1, L_b = 1.
`e9lib.py`: an implementation independent of `shape/shapelib` (Ewald sums with gradients for general, diagonal and
rod-limit lattices; DOP853, rtol 1e-9; classification inflate3d / collapse / linger).
`t0_checks.py` (validation against E8 and the paper's transfer matrix), `p1_products.py` (coefficients c₁, c₂, sizes of
dS₃×S¹ and dS₂×T², stability, exit rates, Euclidean hemisphere), `p2_tetragonal.py` (tetragonal family), `p3_aspect_map.py`
(boundary of the surviving set in the aspect plane), `p4_rhombo_bcc.py` (rhombohedral family, single angle at the
cube, neighbourhood of BCC), `p5_quantum.py` (two-branch survival of displaced Gaussian states, using the region D of
`08_survival_bound`), `p6_euclid_inflaton.py` (Euclidean caps, rolling inflaton), `p7_edge_checks.py` (boundary
histories, five-dimensional shell). `derived.py` (package post-processing) converts the boundary parameters into edge
ratios and angles and keys the runs of p4 by job (p4 stores them in completion order). Status: computed (product
solutions and the uniqueness of the hemisphere proved in the report of the calculation, `expected/.../REPORT.md`).

**Run.**
```
python run.py --quick   # about 2.5 min: all scripts except p3_aspect_map (archived output staged)
python run.py --full    # about 4.5 min with 3 processes
```

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T01:19:13Z | 17/17 | 0 | E9 t0_checks 1; E9 p1_products 8; E9 p2_tetragonal 36; E9 p4_rhombo_bcc 34; E9 p5_quantum 70; E9 p6_euclid_inflaton 2; E9 p7_edge_checks 14; E9 derived numbers 1; E9 derived numbers of the archive 1 |
| full | 2026-12-02T01:19:13Z | 17/17 | 0 | E9 t0_checks 2; E9 p1_products 9; E9 p2_tetragonal 38; E9 p3_aspect_map 127; E9 p4_rhombo_bcc 29; E9 p5_quantum 50; E9 p6_euclid_inflaton 2; E9 p7_edge_checks 14; E9 derived numbers 1 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E9_beginnings/` (work tree `output/shape/<mode>/`; archived copies below `expected/`).

| Paper location | number | output : key | check |
|---|---|---|---|
| PRD Sec. II C; Sec. IV D | both branches keep their shape if the edges agree to within about 9 % (c/a > 0.912) | `p2_tetragonal.json` : `f0=0.30/slab_boundary`; `derived_E9.json` : `edge_shortening_max` | `edges_9pct` |
| PRD Secs. II C, IV D ("up to twice as long") | thin spikes of elongated shapes up to c/a = 2.03 | `derived_E9.json` : `c_over_a_rod_boundary` | `rod_spike` |
| PRD Sec. II C; Sec. IV D | an edge angle may differ from 90° by about 30° (computed 60.53°–119.47°, deviation 29.47°); rhombohedral 56.75°–111.61° | `p4_rhombo_bcc.json`; `derived_E9.json` : `edge_angle_*`, `rhombohedral_angle_interval_deg` | `angle_30deg` |
| PRD Sec. IV D | on the boundary one cycle stays at 755 M̄_P⁻¹ (755.41); at the tips of the spikes two cycles at 676 M̄_P⁻¹ (675.67) | `p1_products.json` : `a0`, `B0` | `a0_755`, `B0_676` |
| PRD Sec. IV D | a time-symmetric Gaussian of natural width survives on both branches with 90 % only if its mean aspect offset is below 0.06–0.085 (computed 0.059 slab axis, 0.070 at 60°, 0.085 at 45°; 0.136 on the rod axis, where the shortcut is not valid) | `p5_quantum.json` : `shortcut/*/rho90` | `offset_low`, `offset_high` |
| PRD Sec. IV D (Euclidean continuation) | hemisphere × two-torus of side 676 M̄_P⁻¹; one cycle 627 times longer (627.32) | `p1_products.json` : `B0`, `ratio_Euclid` | `B0_676`, `ratio_627` |
| PRD Sec. IV D | capping a cycle of length L_b needs 3×10⁵ times the curvature 2V/M̄_P² (3.44×10⁵) | `derived_E9.json` : `cap_curvature_ratio` | `cap_3e5` |
| — | validation: Z_eff(cube), Z_eff(BCC), κ, m₁₁ = 10.557, region D reproduced from time-symmetric data | `t0_checks.json` | `t0_checks` |

Archived source: `04_calculations/results/20261201_restructure/E9_beginnings/` (8 JSON outputs and `REPORT.md`;
`expected/MANIFEST.json`).
