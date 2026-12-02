# E3 — Non-zero Higgs modes after the torus leaves the Hubble radius: linearized bound on the shift of xi_c

Code: `04_calculations/code/20261201_restructure/E3_joint_modes/` (`e3_common.py`, `e3_rerun.py`, `e3_modes.py`,
`e3_variance.py`, `e3_escape.py`, `e3_post.py`, `run_all.sh`). Results: this directory (`results.json`,
`variance.json`, `rerun_summary.json`, `escape/escape_xi*_{L,phi}.json`, `samples/`, `logs/`).
Production code used read-only: `08_release/casimir-cosmology/higgs/{zmlib,07_realtime_xi}` (run05 tables,
`claims_run05/run01/xi_run05/tables/U_table_eff_mt172.60.npz`).

## 0. Result

m_t = 172.6 GeV, run05 model, u_sw = 6. The linear treatment bounds the effect, and the bound is small.

**Variance of the non-zero radial modes** (patch value, superhorizon modes k < aH, units of h; y_b = barrier top
in the same units, lambda(1/L) prescription; lambda(phi) is identical for y0 = 0):

| xi_H | y_b | sigma_r at u = 7.62 / 10 / 26 (zero mode at origin) | median sigma_r on near-barrier trajectories, u = 8 / 10 / 12 | barrier-top envelope u = 8 / 10 / 12 |
|---|---|---|---|---|
| 0.04 | 9.1 | 0.14 / 0.22 / 0.27 | 0.31 / 0.43 / 0.53 | 0.24 / 0.54 / 1.0 |
| 0.074 | 12.4 | 0.13 / 0.17 / 0.19 | 0.35 / 0.55 / 0.60 | 0.31 / 0.97 / 2.7 |
| 0.08 | 12.9 | 0.13 / 0.17 / 0.18 | 0.36 / 0.57 / 0.62 | 0.33 / 1.1 / 3.2 |
| 0.12 | 15.8 | 0.12 / 0.14 / 0.14 | 0.44 / 0.82 / 0.65 | 0.44 / 2.2 / 9.9 |
| 1/6 | 18.6 | 0.11 / 0.11 / 0.12 | 0.59 / 1.2 / 0.58 | 0.63 / 4.7 / 35 |

At the origin the variance saturates within ~3 e-folds at the massive-de Sitter value (3/(8 pi^2 m^2) for
m << H gives 0.21 at xi = 0.074; here m^2 = 0.89 H^2, sigma = 0.19). Goldstone-like modes: same as radial at the
origin. "Near-barrier trajectories" are those a kick of 2.5 would push into runaway (weight 1e-3 at xi_c).
The envelope is a field sitting on the barrier top at all times (not a trajectory).

**Extra loss and shift of xi_c** (dP = additional runaway probability; estimate / conservative bound):

| xi_H | lambda(1/L) | lambda(phi) |
|---|---|---|
| 0.04 | 4.7e-4 / 1.3e-3 | 8.4e-4 / 3.3e-3 |
| 0.074 | 2.5e-5 / 8.5e-5 | 3.4e-5 / 2.2e-4 |
| 0.08 | 1.9e-5 / 6.8e-5 | 4.2e-5 / 1.5e-4 |
| 0.12 | 1.7e-6 / 5.2e-6 | 3.2e-6 / 1.2e-5 |
| 1/6 | < 1e-6 / 5e-7 | < 1e-6 / 1.6e-6 |

The 1% tolerance is 0.0084 in P_surv; dP/dxi near xi_c is 0.24 (lambda(1/L)) and 0.31 (lambda(phi)).
xi_c shifts by +2.1e-4 (L) and +0.9e-4 (phi), merged **+1.5e-4**; conservative bound **+5.5e-4**
(+5.8e-4 / +5.2e-4). The quoted xi_c = 0.0737 +- 0.0025 becomes at most 0.0743 +- 0.0024; the headline
xi_H >~ 0.08 is unchanged. The sign is as stated in the papers (raises xi_c), and the magnitude is below the
prescription half-difference by a factor ~4 (bound) to ~16 (estimate).

What makes the bound conservative: k < 2aH (barely sub-Hubble tachyonic modes included); factor 2 for the
first-passage of the accumulating displacement; gauge-induced mass of the n != 0 modes dropped; Goldstone shift added
deterministically outward; positive Wigner weights only; patches that a kick would rescue from runaway not credited;
1.5 x sigma for the non-candidates; no subtraction of the loss at xi = 1/6 from the reference.

Caveats. (i) For trajectories that linger on the separatrix the linear variance grows to O(1-20) by u ~ 12-16 and
linearization fails; the bound handles them by capping their escape probability at 1, and their total positive weight
(1.6e-3 / 5.1e-3 at xi = 0.074) is the ceiling of what any nonlinear treatment could add: even that ceiling moves
xi_c by < 0.007 / 0.017. (ii) Separate-universe treatment: gradient coupling between neighbouring patches and
mode-mode scattering are neglected; the Hartree back-reaction on the zero mode, 3 lambda (S_r + S_G) ~ 2e-3 h^2,
shifts 12 xi by < 2e-3, i.e. xi by < 2e-4, and is not included in the numbers above. (iii) The per-patch survival
measure is used (our Hubble patch); a "whole torus" measure is not meaningful after the torus is superhorizon, where
the light-cone count of the inflationary bound takes over. (iv) Same reduced zero-mode model and running
prescriptions as production; xi_c(no kick) from PCHIP here differs from the production interpolation by < 5e-4, so
only the shift is quoted.

A classical-statistical lattice simulation is not needed for the claim. If wanted as a check of caveat (i):
4 real Higgs components (optionally SU(2) x U(1) links in temporal gauge) on the comoving torus, N^3 = 256^3
(k_max = pi N / L resolves k > 5 aH until hL ~ 160, u ~ 10.5) or 512^3 (u ~ 11), from u = 6 to ~12, initial zero mode
from the Wigner candidates (~5000, weight 1e-3) and TWA vacuum noise for n != 0; Hubble friction and xi R mass as in
production. Cost ~ 4-30 core-hours per realisation (256^3 / 512^3, scalar only; gauge links x3), ~200 realisations
-> 1e3-6e3 core-hours; embarrassingly parallel over realisations, each OpenMP/MPI parallel.

## 1. Equations

Units of the production classical stage: y = phi/h, u = h t, hL(u) = hL_b sqrt(cosh 2u), hL_b = 0.00437243,
H/h = tanh 2u. For this background R = 6(Hdot + 2H^2) = 12 h^2 exactly (constant), so the curvature mass is
12 xi_H h^2 (this is what the production zero-mode equation uses; the "12 xi H^2 with H = h tanh 2u" of the task
statement would differ only for u < 1, where all n != 0 modes are deep inside the Hubble radius).

Non-zero mode of the doublet with comoving index n in Z^3 (|n| = s, physical momentum k = 2 pi s / hL in units of h),
linearized around the zero-mode history y0(u) of one classical trajectory:

    g'' + 3 tanh(2u) g' + [k^2 + m^2(u)] g = 0,   g g'* - g* g' = i / M,   M = (hL)^3

(the same normalisation as the y-frame zero mode, D111 Sec. 1.1). Numerically chi = M^{1/2} g,
chi'' + [k^2 + m^2 - (9/4) tanh^2 2u - 3 sech^2 2u] chi = 0, Wronskian i.

Masses (h units), with the production quartic force f(y) = lam(u) y^3 [variant phi: plus the production RG terms,
lambda(sqrt(phi^2 + h^2 + L^-2)) and its beta-function term]:

    radial:          m_r^2 = 12 xi + f'(y0)       ( = 12 xi + 3 lam y0^2 )
    Goldstone-like:  m_G^2 = 12 xi + f(y0)/y0     ( = 12 xi + lam y0^2 )

Two prescriptions as in production: L = lambda(1/L) frozen for u > 7 (lam = -0.00576), phi = lambda(field).
At the barrier top y_b (12 xi + f/y = 0) the radial mass is -24 xi (tachyonic) and the Goldstone-like modes are
massless.

Approximations:
- Linear in the non-zero modes; zero mode = the production classical trajectory (Wigner ensemble at u_sw = 6).
- Gauge-induced confinement of the n != 0 modes dropped. In the zero-mode channel this force is <= 2.4 % of the
  xi R force for u >= 6 (D111 Sec. 3); it is a positive mass, so dropping it enlarges the variance (conservative).
  The 3/(8 r^2) term of the reduced potential is a radial-measure term of the quantum zero mode and is not a mass
  of the n != 0 modes.
- Goldstone-like modes treated as physical scalars (no gauge-field dynamics); at linear order they do not move |Phi|;
  their second-order outward shift d_G = sqrt(y^2 + 3 S_G) - y is added deterministically (conservative).
- Modes start in the adiabatic vacuum at k = 30 h (deep inside the Hubble radius; error O(30^-2)); earlier
  evolution from the turn is adiabatic. For u <= 6 the history is frozen at the u = 6 value of the trajectory
  (k >= 5 there; |3 lam y^2| <= 1, so this is immaterial).
- Mode sum: exact lattice degeneracies r_3(n^2) for n^2 <= 100, continuum 4 pi s^2 ds beyond (10 points per
  e-fold). Convergence for the variance (xi = 0.074, history y0 = 0): doubling the continuum density, starting at
  k = 60, or extending the exact shell to n^2 <= 400 changes S_r by <= 3 % (`variance.json`,
  `convergence_xi0.074_L_A`).
- Hubble-patch value: superhorizon modes, k < aH (estimate) or k < 2aH (bound; adds the barely sub-Hubble modes
  that are tachyonic at the barrier top, k^2 < 24 xi). The vacuum-subtracted sum over all modes is ill-defined
  near horizon crossing (Omega^2 changes sign) and is stored only as a diagnostic.
- No n != 0 mode is superhorizon before u = 7.62 (n = 1 crosses 2 pi = hL), i.e. 1.6 e-folds after u_sw = 6.

## 2. Separate-universe kick and escape test

A superhorizon radial mode obeys the same linear equation as a perturbation of the zero mode, so the patch value of
the radial field at u_c is y(u_c) + dy with dy Gaussian of variance S_r(u_c), computed along each trajectory's own
history. For every trajectory that survives in production, and u_c = 7.5, 8.0, ..., 16.0:
1. Pre-filter: outward kick 2.5 (dv = 0 and dv = +2.5); trajectories that stay bounded are "non-candidates".
2. Candidates: bisection for the critical kick Delta_c(u_c) along (dy, dv) = Delta (1, S_yv/S_yy); the kicked state is
   evolved with the unchanged production equation and fate rule (`hr_core.classical_fates`, runaway at
   y > max(3 y_b, 30)).
3. p_i = max_{u_c} Phibar((Delta_c - d_G)/sigma_r).
   Estimate: sum_i w_i p_i with sigma_r^2 = S_r(k < aH).
   Bound: sum_i max(w_i, 0) min(1, 2 p_i) with S_r(k < 2aH) (factor 2 = reflection principle for the first passage
   of the accumulating displacement), plus the non-candidates: their positive weight x
   2 Phibar((2.5 - d_G,max)/(1.5 sigma_max)), sigma_max from their own modes on a random sample of 3000.
   No credit for runaway trajectories that a kick would bring back.
4. xi_c from P(xi) - dP(xi) = 0.99 P(1/6) (bound; the reference keeps its full value) or
   = 0.99 (P(1/6) - dP_est(1/6)) (estimate); P(xi) = archived production curve (C157_xi_quick.json) plus the E3
   re-run at xi = 0.074; dP linear in xi between the E3 points.

Restart artefacts: about 10^4 low-weight Wigner cells that production declares bounded the moment they enter the core
(y < 0.3) run away when restarted from a later u_c without any kick. Their total weight is <= 6e-5 in magnitude; they
are excluded (listed as `restart_artifact_weight`).

Re-run check: the production chain re-run here (m_t = 172.6, u_sw = 6) reproduces the archived P_surv for
xi = 0.04, 0.08, 0.12, 1/6 to 1e-13 (`rerun_summary.json`).
