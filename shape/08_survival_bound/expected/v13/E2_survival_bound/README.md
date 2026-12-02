# E2: state-independent survival bound (numerical ingredients)

Code: `04_calculations/code/20261201_restructure/E2_survival_bound/` (`e2lib.py`, `a_fatemap.py`, `b_eigen.py`,
`b_lowG.py`, `cd_analysis.py`, `d_run01_check.py`). Model: production `shape/shapelib` C142 `NLR` (read-only import;
SM, xi = 0.299897, twisted Ewald force, DOP853 rtol 1e-11, survival = bounce, H_end > 0.9, min eig G > 1e-3).

## Normalisation
Code units (leading cosh background, h = 1): kappa_E = 19.3237, m11 = 10.5542, m12 = 2.46848 (= brief),
delta = 2.0772e-4 (C60/C76 convention; the paper quotes 2.065e-4 in 1/H_eff units), sigma_floor^2 = 2 m11 m12 delta
= 0.010823 (paper 0.01075). The fate map and the archived S_2 runs use the code values, so they are used throughout.
G(|t_x|) = 2.3954, 8.2649, 45.113, 313.96 at 0.1, 0.25, 0.5, 1 (paper 2.395, 8.263, 45.10, 313.8).
Checked: [Y, X] = 2 M11 M12 [beta, Pi] = 4 i M11 M12 delta, so hbar_eff = 4 M11 M12 delta = 2 G sigma_floor^2; for
P = 1_D(X), Q = 1_D(Y), <P> = <Q> = p, Landau-Pollak gives 2 arccos sqrt(p) >= arccos ||PQ||, i.e.
p <= (1 + sqrt(lambda_0))/2. The setup is correct. Consequence: B >= 1/2 identically, so no state-independent
statement exists at the 50 % level (a real "cat" superposition g + Tg of a state with X in D and its time reverse
reaches p -> 1/2 for any G).

## A. Fate map (A_fatemap.csv, A_conv.csv, A_dep.csv)
* Cost: median 1.09 s, mean 1.41 s per trajectory (max 24 s). Total 1458 trajectories, 37 CPU-min (scan 8.6,
  bisection 12.4, cusp refinement 2.6, convergence 2.0, dependence test 11.2), 11 min wall on 4 processes: above the
  20 CPU-min target; the map proper (48 directions + cusp) is 15 CPU-min.
* Along 12 rays (0.2 to 3.0) the fate is monotone: one survive -> pinch transition per ray.
* a_crit (theta from +d toward +d2): min 0.794 at 90, 210, 330 deg (+d2 images: one cycle short, slab),
  0.939 at 0, 60, ... deg, max 2.457 at 30, 150, 270 deg (rod directions), where the boundary has a cusp
  (1.50 at +-7.5 deg, 2.35 at +-0.125 deg; refined with 9 extra directions mapped by symmetry, 3 spot checks agree).
  Symmetry: D3 (120 deg rotations, reflections through the +d2 axis) holds exactly at the bisection level; inversion
  is not a symmetry (rod vs slab). Area 4.028 (= 372 sigma_floor^2); 48 directions without refinement: 4.289.
* Convergence: bisection brackets <= 0.5 %; rtol 1e-9 and Ewald cut 60 move a_crit by < 0.05 % (6 directions).
* Fate depends on b only, to within +-3 %, in 7 of 8 directions for beta_- = +-1, +-3 sigma_floor (parallel and
  perpendicular) and angle data x1, x3 of the natural state (exception: theta = 0, angle x3, -3.3 %). At the rod cusp
  (270 deg) the boundary moves: parallel beta_- = +3 sigma_floor: +5 %; -3: -5 %; perpendicular +-1: -5.5 %, +-3: -10.5 %.
  All tested survivors lie in 1.05 D (the necessary region; thresholds below also given for it). For real states at
  t_x < 0 the rms beta_- is 0.24-0.52 sigma_floor (archived draws), so the relevant beta_- is small.

## B. Concentration eigenvalue (B_lambda0.csv, B_lowG.json, B_disk_checks.csv)
Nystrom on angular Gauss-Legendre panels between boundary knots x radial Gauss-Legendre; disk: panel code = Hankel
form to <= 1e-6 (complex64 floor) for c = a^2/hbar = 0.1 ... 8, and -> (c/2)^2 at small c. x1.5 (x1.25 at G < 8)
resolution changes lambda_0 by <= 1e-5; the cusp refinement changes B by <= 0.006 (G = 45), <= 0.003 near the
thresholds; the 0.5 % radius bracket is worth about +-0.002 in B.

| G | 1 | 2.395 | 5.55 | 8.263 | 12 | 15 | 20 | 25 | 45.1 | 101 | 313.8 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lambda_0 | 1-1e-12 | 1-1e-8 | 0.99992 | 0.99536 | 0.95212 | 0.88155 | 0.73940 | 0.60855 | 0.29720 | 0.07794 | 0.00882 | 0.00545 |
| B | 1.0000 | 1.0000 | 0.99998 | 0.99884 | 0.98788 | 0.96946 | 0.92994 | 0.89005 | 0.77258 | 0.63959 | 0.54695 | 0.53691 |

## C. Thresholds (C_B_vs_tx.csv)
B >= 0.99 for h|t_x| <= 0.293 (1.05 D: 0.306) vs Gaussian 0.237; B >= 0.90 for h|t_x| <= 0.396 (0.411) vs 0.355;
50 %: none (B > 1/2 always) vs Gaussian 0.631. B exceeds every archived S_2 (table in C_thresholds_and_D.csv).

## D. Gaussian check (C_thresholds_and_D.csv, D_archived_draws.csv, D_archived_run01.csv)
Exact Gaussian P(X in D) at h|t_x| = 0.20, 0.25, 0.30, 0.35, 0.5, 1: 0.9984, 0.9891, 0.9613, 0.9082, 0.652, 0.165
vs archived S_2 0.9990, 0.9868, 0.9604, 0.9087, 0.609, 0.152. Draw by draw on the archived production draws
(run02: t_x sets at 0.15-0.35 and the turning-point amplitude sets s = 2.5-3.5, which have beta_- of 2.5-3.5
sigma_floor rms; run01 grid 0-1.1 and width variants; about 22 000 draws): survival and X in D disagree in 0-1.4 % of
the draws of a set, almost all "died with X just inside D" at 0.91 <= |X|/R(theta) < 1 (5 draws survived with X outside
D, those of run02 at |X|/R <= 1.013); at
h|t_x| = 0.5 the run01 draws give 156 survivors vs 158 with X in D, so the 0.65 vs 0.61 gap is sampling noise of
N = 256. "Survival iff X in D" holds to the accuracy of the boundary.

## Caveats
* P_surv <= P(X in D) needs survival to be a function of X (then 1_D(X) is the survival projector). The residual
  beta_-/angle dependence (A) is handled by 1.05 D; at the trajectory level it is exact only for W >= 0.
* As in the archived runs, evolution from t_x to the turn is the production nonlinear one for the draws, but X is
  the linear outgoing amplitude.
