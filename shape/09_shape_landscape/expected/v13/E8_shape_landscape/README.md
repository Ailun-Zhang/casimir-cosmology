# E8 (+E6): stationary shapes of the SM Casimir energy on T^3 (AAA twist) and holonomy stability

Brief: `00_HANDOFF/20261201_Claude_Restructure/briefs/BRIEF_E8_shape_landscape.md`.
Code: `04_calculations/code/20261201_restructure/E8_shape_landscape/` (run each with `python -I <script>`).
Z_eff(G) = 15 Z_2(G,0) - 45 Z_2(G,(1/2,1/2,1/2)), N_C = Z_eff / 16.5323159598, kappa_A = 3 lambda_A / Z_eff.

| file | content |
|---|---|
| `e8_core.py` | own Ewald sum with free split parameter lam and adaptive cutoff; **analytic** gradient and Hessian along the five shape geodesics (no finite differences) |
| `t1_verify_bcc.py` -> `t1_verify_bcc.json` | task 1: three methods at cube and BCC, symmetry group, mode identification (~8 min, 1 process) |
| `t2_search.py` -> `t2_search.json` | task 2: 1200-start Newton, symmetric families with all 7 twist placements, zero level (72 s, 3 processes) |
| `t2b_sign.py` -> `t2b_sign.json` | task 2: sign of Z_eff over 6000 random shapes; distance to Z_eff = 0 (~6 min, 1 process) |
| `t3_zero_modes.py` -> `t3_zero_modes.json` | task 3: zero-mode numbers, gain, T12, L_b, X, delta, floor, BCC cell geometry (<1 min) |
| `t4_holonomy.py` -> `t4_holonomy.json` | task 4 (E6): holonomy bound, cone, Hessians, centre scan, random local maxima (218 s, 3 processes) |
| `make_results.py` -> `results.json` | summary |

## 1. BCC stationary point (verification)

Methods. (A) `e8_core`, lam = 0.6, 1, 1.7 and cutoff exponent 40, 55; analytic derivatives checked against value
second differences (error falls as h^2). (B) separate mpmath Ewald (30 digits) at lam = 0.45 and 2.2, gradient
and Hessian by 4th-order differences at h = 2e-3 and 1e-3. (C) brute-force direct sum over Q < R^2 plus the
mean-weight tail 15*4pi/R, R = 40...120.

| | cube | BCC |
|---|---|---|
| Z_eff (A, 6 variants; spread) | 421.82711072027 (3e-13) | 367.83596045036 (3e-13) |
| Z_eff (B, lam 0.45 / 2.2) | 421.8271107202714 / same | 367.8359604503643 / same |
| Z_eff (C, R = 120) | 421.82697 (converging as ~1/R^2, 1e-4 at R=120) | 367.83602 (oscillating within 2e-3) |
| N_C | 25.515306612 | 22.249511886 |
| max abs gradient (A) | 7e-14 | 3e-13 |
| kappa (A; spread over variants 3e-14) | -6.3523859 (x3, T2), +13.5285788 (x2, E) | **-9.1750243 (x2), +8.7833495 (x3)** |
| kappa (B, h = 1e-3) | agrees to 1e-9 | agrees to 1e-9 |
| sum kappa | 8 to 1e-14 | 8 to 1e-14 |

The exploratory numbers (N_C 22.250, kappa -9.175 x2, +8.783 x3) are confirmed; no disagreement.

**Mode identification.** The BCC primitive vectors a1 = (-1,1,1)/2, ... give the conventional cubic edges
a2+a3, a1+a3, a1+a2. Mapping the five trace-free deformations of the conventional (Cartesian) metric into the
shape space at BCC (an isometry), the two diagonal ones (edge-length ratios of the conventional cell; the Bain
direction is one of them) lie entirely (to 1e-16) in the kappa = -9.175 eigenspace, and the three off-diagonal
ones (shears: angles between conventional edges) lie entirely in the kappa = +8.783 eigenspace. So at BCC the
**aspect doublet E is restoring and the shear triplet T2 is anti-restoring**, the reverse of the cube.

**Symmetry argument.** In conventional coordinates the twist character chi(n) = (-1)^(n1+n2+n3) is +1 on the
simple-cubic sublattice (cell corners) and -1 on body centres. Both sublattices are invariant under the full
cubic point group O_h, so the stabiliser of (lattice, twist) in GL(3,Z) has 48 elements (computed: 48 lattice
automorphisms, all 48 preserve the twist; likewise 48/48 at the cube). Z_eff(M^T G M) = Z_eff(G) for these M, so
the gradient at BCC is an O_h-invariant vector of the tangent space. The tangent space is the trace-free
symmetric tensors, the l = 2 representation, which restricts to O_h as E_g + T_2g with no trivial summand
(computed: trace of the group-averaged 5x5 representation = 1e-17). Hence grad = 0, and by Schur's lemma the
Hessian has one eigenvalue on E (x2) and one on T2 (x3) (computed: max |[R(M), H]| = 2e-12). The same argument
holds at the cube (sublattice of even-sum points = FCC). Only cubic groups lack an invariant in l = 2, and among
SC, BCC, FCC with their index-2 sublattices only SC/AAA and BCC/AAA are O_h-invariant (FCC's index-2 sublattices
are not), so these are the only symmetry-forced stationary points.

## 2. All stationary points

Multi-start Newton on the analytic gradient (800 starts with eigenvalue ratio of G <= 6, 400 with ratio <= 12,
Haar orientations): **1200/1200 converged** (max|grad| < 1e-9), none escaped, to exactly two classes
(invariants Z_eff and Hessian spectrum; members include GL(3,Z) images with eigenvalue ratio up to 34):

| point | Z_eff | N_C | kappa | unstable (kappa>0) | symmetry | hits |
|---|---|---|---|---|---|---|
| cube (SC, twist on all 3 edges) | 421.8271107 | 25.5153066 | -6.3524 (x3), +13.5286 (x2) | 2 (E) | O_h | 979 |
| BCC (rhombohedral 109.4712 deg) | 367.8359605 | 22.2495119 | -9.1750 (x2), +8.7833 (x3) | 3 (T2) | O_h | 221 |

Both are saddles of Z_eff (and of E_C); there is no local maximum of Z_eff (no shape-stable vacuum).

Family scans (all 7 twist placements in each family's basis; restricted stationary points polished in 5D):
tetragonal, rhombohedral (40-116 deg), hexagonal, body-centred tetragonal including the Bain path (BCC at
c/a = 1, FCC at c/a = sqrt2), orthorhombic, body-/base-/face-centred orthorhombic (2-parameter, 41x41 grids +
Newton) and simple monoclinic (3-parameter, 40 Newton starts per twist). Every point with full gradient < 1e-6
is the cube or BCC. Restricted stationary points of non-invariant (family, twist) pairs (for example FCC,
Z_eff = 266.81, or the hexagonal point Z_eff = 355.56) have full gradients 2e2-7e2 and are not stationary.

**Sign of Z_eff.** Z_eff > 0 everywhere within geodesic distance 0.936 of the cube and 0.778 of BCC (minimum of
Z_eff over geodesic spheres, 30 local minimisations per radius). In 6000 random shapes (eigenvalue ratio up to
40) no shape with ratio < 14.5 has Z_eff < 0 (fraction negative: 0 below ratio 10, 0.1% at 10-15, 1.5% at 15-20,
6-8% at 20-40), and every negative shape has its shortest lattice vector in the even sublattice (fermions
periodic along the shortest cycle). Along the BCT/Bain family Z_eff changes sign at ln(c/a) = -0.952 and +1.074;
the tetragonal, rhombohedral and orthorhombic families with the AAA twist stay positive in the scanned ranges.
Both stationary points lie well inside the Z_eff > 0 region, so both admit a turning point.

## 3. Numbers with the zero-mode energy (Q shape independent, f0 = 0.30 at the cube)

| | cube | BCC |
|---|---|---|
| f0' = 0.30 x 25.515 / N_C | 0.300 | 0.3440 |
| N_C^eff | 17.861 | 14.595 |
| unstable kappa/(1-f0') | 19.327 (x2) | **13.390 (x3)** |
| stable kappa/(1-f0') | -9.075 (x3) | -13.987 (x2) |
| gain sqrt2 cosh((pi/4) sqrt(4k-1)) | 674.6 | **210.1** |
| T12 (closed form; ODE check) | 52.127 | **21.308** (ODE agrees to 3e-13) |
| L_b (x 1/M_P-bar) | 722 | 686.5 |
| X | 2282.5 | 1961.7 |
| delta = sqrt2/(3X) | 2.0653e-4 | 2.4030e-4 |
| sigma_floor = sqrt(delta T12) per unstable mode | 0.10376 | **0.07156** |

The cube column reproduces the paper (kappa_E 19.32, gain 674, T12 52.1, floor 0.1037). Errors: N_C and kappa
are exact to 1e-12; T12 closed form vs direct integration (DOP853, rtol 1e-12, end time 14 and 18) agree to
3e-13; the remaining uncertainty is that of the inputs f0 = 0.30, L_b, X (scaling L_b ~ N^eff^(1/4) at fixed
H_eff as instructed). sum kappa' = 8/(1-f0') checked.

**Meaning at BCC.** The floor sits in the three shear modes of the conventional cell. Monte Carlo (20000 draws,
full nonlinear map, each triplet mode Gaussian with rms 0.0716): the angles between conventional cube edges
deviate from 90 deg by 5.75 deg rms (linear prediction sqrt2 sigma = 5.80 deg; mean |dev| 4.6 deg); the
conventional edge lengths stay equal to 0.5% rms in ln ratio (second order); the angles between primitive
vectors deviate from 109.47 deg by 2.74 deg rms. The stable aspect doublet does not grow.

## 4. Holonomy stability (E6)

Content as in C68 (Weyl basis, three generations; Higgs two complex components; gluons and W with their roots);
12 Cartan angles: SU(3) (a_i, b_i), SU(2) c_i, U(1)_Y g_i on the three cycles.

* **Bound (global).** Z_2(G,theta) <= Z_2(G,0) termwise, and the global minimum of Z_2(G,theta) over theta
  (32^3 grid + 12 Nelder-Mead refinements, no other local minimum) sits at (1/2,1/2,1/2) at both shapes
  (cube: -3.8631638072, BCC: -2.8501723726, difference to the grid-refined minimum < 4e-15). Since every fermion
  enters as -Z_2(theta_f + 1/2), Z_eff(phi) <= 15 Z_2(G,0) - 45 min Z_2 = Z_eff(0) for all flat connections:
  **trivial holonomy is the global maximum at both shapes.** (At BCC the AAA point is the octahedral deep hole of
  the dual FCC lattice, as at the cube.) Equality holds only where all boson twists vanish and all fermion twists
  stay at the AAA class: the 6^3 = 216 elements of the Z_6 that acts trivially on all SM fields.
* **Local structure.** The Hessian at phi = 0 does not exist in charged-boson directions: massless charged bosons
  (gluons, W, Higgs) give a conical maximum, Z_eff = Z_eff(0) - 2 pi^3 sum_b w_b |theta_b|_{G^-1} + O(phi^2),
  and every Cartan direction charges at least one boson. Minimum cone coefficient over unit directions: 62.0
  (cube), 54.2 (BCC) > 0, so phi = 0 is a strict local maximum. The fermion contribution alone has a negative
  definite Hessian (eigenvalues -1194 ... -332 at the cube, -2575 ... -179 at BCC; Richardson change < 0.02).
  The regular remainder of the boson part has positive eigenvalues (up to +918 / +2841), dominated by the cone
  for |phi| below about 0.07 / 0.02 and covered globally by the bound.
* **Centre elements** (k in Z_3, SU(2) sign, g in {0..5}, all 46656 combinations on the three cycles): maximum
  equals the trivial value (216 degenerate Z_6 points); the largest value below it is N_C = 22.740 at the cube
  (C68's AAA centre value 22.74) and N_C = 19.072 at BCC.
* **Random local maximisation** (Powell, 24 starts per shape, reduced from 60 for the CPU budget; Powell stops
  ~1e-3 short of the cusp): no value above trivial. Cube: 14/24 return to the trivial class, largest elsewhere
  N_C = 22.73 (the centre point). BCC: largest N_C = 21.23 < 22.25.

## Remarks
* No disagreement with the exploratory scan. New: the full landscape (ratio <= 12 starts) has exactly these two
  stationary points; BCC's unstable modes are the conventional-cell shears, so BCC with zero modes has a weaker
  instability (kappa 13.39 vs 19.33), gain 210 vs 674 and floor 0.072 vs 0.104, but three unstable modes
  instead of two, and a lower Casimir weight (N_C 22.25 vs 25.52; E_C less negative), so it is not preferred
  energetically.
* The direct sum (method C) converges slowly (lattice-point fluctuations) and only confirms Z_eff to 1e-5
  relative; the 1e-13 agreement is between methods A and B.
