# Lifetime of the electroweak state: half-lives, effective duration, later start, bound without the barrier

Code: `e4/e4_lifetime.py` (with `e4/e4_sm.py`, a wrapper of the SM mapping `higgs/zmlib/sm_provider.py` of the code
release). Run time about 10 s. No width is recomputed: the script post-processes archived widths. alpha_s(M_Z) = 0.1180
and M_h = 125.13 GeV throughout. Lengths and times are in units of the box edge L (light-crossing times); widths
Gamma are dimensionless (units of 1/L).

## Inputs (read only)
| file | columns / keys used |
|---|---|
| `results/C170/S1/C170_S1_gamma_lambda.csv` (called `C170_gamma_lambda_boxes.csv` in the comment lines of the outputs) | box, mu_GeV, lambda, x_abs_lambda_m1_2, Gamma, status |
| `results/C170/S1/C170_S1_lambdaSM_Nstar.csv` (called `C170_lambdaSM_Nstar_boxes.csv`) | lambda_SM, Gamma_direct, Nstar |
| `results/C170/S1/C170_S1_summary.json` | boxes.A.N_eff.{P=0.9,P=0.5,P=0.1}.{lam_c_hazard, Gamma_A, N_eff} |
| release: `higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u*.json` | cols[].{mt, u, gamma, lam}: widths of the expanding torus at the nodes u = ht = 0, 0.5, ..., 5 (alpha_s 0.1180, m_t = 172.0-173.8 GeV in steps of 0.2) |
| release: same folder, `X_als_u*.json` | cols[].gamma at alpha_s 0.1189 (cross-check of the later-start masses only) |
| release: `.../run05/C149_run05_summary.json` | crit.0.1180, P1, lam_c |
| release: `higgs/09_claims/expected/w/claims_run05/run01/C154_summary.json` | relative_form.m0, critical_mt.0.1180 |
| release: `higgs/zmlib/sm_provider.py`, `coup_point(m_t, 0.1180, 125.13, mu, 'central')` | lam (reproduces lambda_SM of the C170 table to 5e-12 and the lam of the node files exactly) |

The release files are copied by `e4/setup_from_release.py` (SHA-256 verified), the modules by
`c170/setup_from_release.py`.

Methods as in the main calculation: box widths from a cubic spline of ln Gamma in x = |lambda|^(-1/2) over the points
with status ok/ok_broad; survival exponent I = int Gamma d eta from a cubic spline of ln gamma in u over the 11 nodes
and Simpson's rule on 20 001 points, with h L_b = 0.00437243 (eta_inf = 299.84); critical masses from the root of a
cubic spline of ln I in m_t.

## 1. Effective duration N_eff
N_eff = -ln P1 / Gamma_A(lambda_c), where lambda_c = lambda_SM(mu_b; m_c) = -0.0121415 is the threshold of the expanding
torus at P1 = 1/2 and Gamma_A is the width of the static box A (1/L = mu_b = 3.37e15 GeV) at the couplings of
m_t = 172.60 GeV. Since N*_A(m_t) = ln 2 / Gamma_A(lambda_SM(mu_b; m_t)), N_eff = N*_A(m_c), and P1 = 2^(-N_eff/N*)
holds exactly at m_c. Reproduced: Gamma_A = 0.00279663, N_eff = 247.85 (P = 0.9 and 0.1 give 236.55 and 255.20).

As a function of the top mass, N_eff(m_t) = I(m_t) / Gamma_A(lambda_SM(mu_b; m_t)) (`E4_identity_vs_mt.csv`, column
`Neff_A(m_t)=I/Gamma_A`) runs from 224.4 (172.2 GeV) through 239.6 (172.6 GeV), 247.85 (m_c) and 248.7 (173.0 GeV)
to 255.0 (173.4 GeV). With the width of each mass at its own couplings (`Neff_own`, I/gamma(u = 0)): 219.6 to 262.7.

| m_t (GeV) | P1 = exp(-I) | N*_A | 2^(-247.85/N*_A) | 2^(-250/N*_A) |
|---|---|---|---|---|
| 172.2 | 0.9850 | 1.029e4 | 0.9834 | 0.9833 |
| 172.6 | 0.8426 | 969.8 | 0.8377 | 0.8364 |
| 173.0 | 0.4549 | 218.9 | 0.4562 | 0.4531 |
| 173.4 | 0.1093 | 79.8 | 0.1162 | 0.1141 |

(columns `P1`, `Nstar_A`, `P_identity_Neff247.85`, `P_identity_Neff250` of `E4_identity_vs_mt.csv`; P1 equals the
archived value `P1_archived`.)

## 2. Half-life against the top mass and the box size
`E4_Nstar_boxA_grid.csv`: N*(mu_b; m_t) for m_t = 171.50-174.00 GeV in steps of 0.05. The box couplings g2, gY, y_t,
g3 are those of m_t = 172.60 GeV; only lambda follows m_t. At 172.2 and 173.0 GeV the couplings of each mass would
change Gamma by about +2.2% and -1.7% (`Nstar_A` against `Nstar_own` in `E4_identity_vs_mt.csv`: 1.029e4 against
1.007e4, 218.9 against 222.6). Flags: 171.50 and 171.55 GeV lie beyond the table (lambda > -0.00309, x > 18) and are
linear extrapolations of ln Gamma in x; 173.85-174.00 GeV use broad resonances (Gamma > 0.018). N* diverges at
lambda = 0 (m_t = 171.09 GeV).

`E4_Nstar_boxes.csv`: the five boxes at 172.2, 172.6 and 173.0 GeV; the spline reproduces the directly computed
half-lives of `C170_S1_lambdaSM_Nstar.csv` to better than 3e-4.

| box (1/L) | 172.2 GeV | 172.6 GeV | 173.0 GeV |
|---|---|---|---|
| D (10 mu_b) | 4.91e3 | 587 | 152 |
| A (mu_b) | 1.03e4 | 970 | 219 |
| B (mu_b/10) | 3.95e4 | 2.32e3 | 404 |
| C (mu_b/100) | 4.76e5 | 1.05e4 | 1.14e3 |
| E (mu_b/1000) | 9.79e7 | 1.81e5 | 7.07e3 |

## 3. A later start (`E4_later_start.csv`)
A torus that joins the solution L = L_b (cosh 2ht)^(1/2) at ht = tau0, with the zero mode in the resonance, survives
with P(tau0) = exp(-int_{tau0}^5 gamma d eta), with the same node widths. eta_rem is the remaining conformal time to
ht = 5 (to infinity add 2.18). N_eff,rem = I(tau0)/gamma(tau0) is counted in light-crossing times of the box at
mu0 = mu_b/(cosh 2 tau0)^(1/2), with the couplings of each m_t.

| tau0 | L0/L_b | mu0 (GeV) | eta_rem | P(172.2) | P(172.6) | P(173.0) | P(173.4) | m_c(tau0) (GeV) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 3.37e15 | 297.7 | 0.9850 | 0.8426 | 0.4549 | 0.1093 | 172.959 |
| 0.25 | 1.062 | 3.18e15 | 241.6 | 0.9888 | 0.8768 | 0.5411 | 0.1750 | 173.040 |
| 0.5 | 1.242 | 2.72e15 | 191.5 | 0.9920 | 0.9076 | 0.6300 | 0.2648 | 173.137 |
| 1 | 1.940 | 1.74e15 | 116.6 | 0.9963 | 0.9516 | 0.7799 | 0.4783 | 173.373 |
| 1.5 | 3.173 | 1.06e15 | 70.0 | 0.9983 | 0.9759 | 0.8783 | 0.6708 | 173.663 |
| 2 | 5.226 | 6.45e14 | 41.6 | 0.9993 | 0.9884 | 0.9359 | 0.8087 | 173.99 (extrapolated) |
| 3 | 14.20 | 2.38e14 | 13.9 | 0.9999 | 0.9976 | 0.9842 | 0.9457 | 174.6 (extrapolated) |

P rises monotonically with tau0 at every m_t (checked on a grid of 0.1 up to tau0 = 4.5; `E4_results.json`,
`task3.P_monotone_in_tau0` and `task5_fine_monotone`). For tau0 >= 2, m_c lies above the node grid (173.8 GeV) and is a
linear extrapolation of ln I. The alpha_s = 0.1189 nodes, shifted by the tau0 = 0 difference (0.349 GeV), reproduce
the interpolated m_c to 0.001 GeV for tau0 <= 1 (`task3.m_c_crosscheck_alphas0.1189`).

## 4. Bound without the zero-point barrier
m0, the top mass at which lambda(mu_b) = 0, is 171.0921 GeV (root of the SM mapping; C154 relative_form.m0 =
171.09212). m_c(P1 = 1/2) = 172.95945 GeV (C149 crit and C154 critical_mt). m_c - m0 = 1.867 GeV
(`E4_results.json`, `task4`).

## 5. Data of Fig. 1(b) (`E4_race_panel.csv`)
Rows `box_*`: N*(mu) of the five boxes at three masses (Nstar of `C170_S1_lambdaSM_Nstar.csv`). Rows `branch`:
tau0 = 0 to 4.5 in steps of 0.1, mu0, N* = ln 2/gamma(tau0) and N_eff,rem at 172.2, 172.6 and 173.0 GeV;
P = 2^(-N_eff,rem/N*) = exp(-I).

## Remarks
- The relation P1 = 2^(-N_eff/N*) with a single N_eff holds exactly at m_c. At 172.6 GeV the effective duration is
  N_eff = 239.6; with 247.85 (250) the relation gives 0.8377 (0.8364) instead of P1 = 0.8426.
- m_c(tau0 >= 2) is an extrapolation in m_t; a firm value needs node widths above 173.8 GeV.
