# E4: the Higgs zero-mode result as a lifetime (post-processing, 2026-12-01)

Code: `04_calculations/code/20261201_restructure/E4_lifetime/e4_lifetime.py` (+ `e4_sm.py`, wrapper of the production
SM mapping). Run: `python -B e4_lifetime.py` (about 10 s; set `E4_SCRATCH` to a scratch folder for the SM-mapping work
tree). No width was recomputed; all widths are archived. alpha_s(M_Z) = 0.1180, M_h = 125.13 throughout.

## Sources (read only)
| tag | file | columns / keys used |
|---|---|---|
| BOX | `04_calculations/results/20261019_prl_independence/C170/C170_gamma_lambda_boxes.csv` | box, mu_GeV, lambda, x_abs_lambda_m1_2, Gamma, status |
| BOXSM | `.../C170/C170_lambdaSM_Nstar_boxes.csv` | lambda_SM, Gamma_direct, Nstar |
| S1 | `.../C170/S1/C170_S1_summary.json` | boxes.A.N_eff.{P=0.9,0.5,0.1}.{lam_c_hazard, Gamma_A, N_eff} |
| NODES | `08_release/casimir-cosmology/higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u*.json` | cols[].{mt, u, gamma, lam} (alpha_s 0.1180, m_t 172.0-173.8 step 0.2, u = 0..5 step 0.5) |
| NODES89 | same folder, `X_als_u*.json` | cols[].gamma at alpha_s 0.1189 (cross-check only) |
| SUMM | `.../run05/C149_run05_summary.json` | crit.0.1180, P1, lam_c |
| C154 | `higgs/09_claims/expected/w/claims_run05/run01/C154_summary.json` | relative_form.m0, critical_mt.0.1180 |
| SM | `higgs/zmlib/sm_provider.py`, `coup_point(m_t, 0.1180, 125.13, mu, 'central')` | lam (reproduces BOXSM lambda_SM to 5e-12 and NODES lam exactly) |

Recipes are the production ones: box widths from a cubic spline of ln Gamma in x = |lambda|^(-1/2) over the status
ok/ok_broad points (`c170_post.interp_table`); hazard from a cubic spline of ln gamma in u over the 11 nodes and Simpson
on 20 001 points (`C150_twod.integ`, hL_b = 0.00437243); m_c from a cubic spline of ln I in m_t (`C150_twod.crit`).

## 1. Definition of N_eff
`\NeffHalf` = 250 is S1 `boxes.A.N_eff.P=0.5.N_eff` = 247.8506, defined (README_C170 S1, report Eq. v11-Neff) as

    N_eff = -ln P1 / Gamma_A(lambda_c^haz),   P1 = 1/2,   lambda_c^haz = lambda_SM(mu_b; m_c) = -0.0121415 (SUMM lam_c),

with Gamma_A the box-A width at fixed couplings of m_t = 172.60. Since N*_A(m_t) = ln2/Gamma_A(lambda_SM(mu_b; m_t)),
N_eff = N*_A(m_c): it is defined at one top mass, the critical mass, where P1 = 2^(-N_eff/N*) holds exactly by
construction. Reproduced: Gamma_A = 0.00279663 (S1: 0.00279663), N_eff = 247.8506; P = 0.9/0.1 give 236.55/255.20.

As a function of m_t, N_eff(m_t) = I(m_t)/Gamma_A(lambda_SM(mu_b; m_t)) (`E4_identity_vs_mt.csv`, column
`Neff_A(m_t)=I/Gamma_A`) runs from 224.4 (172.2) through 239.6 (172.6), 247.85 (m_c), 248.7 (173.0) to 255.0 (173.4):
-9.5% / +2.9% around 247.85. With the first-node widths at each mass's own couplings (`Neff_own`, I/gamma(u=0)):
219.6 to 262.7.

| m_t | P1 = e^-I (this, = SUMM P1) | N*_A | 2^(-247.85/N*_A) | 2^(-250/N*_A) |
|---|---|---|---|---|
| 172.2 | 0.9850 | 1.029e4 | 0.9834 | 0.9833 |
| 172.6 | 0.8426 | 969.8 | 0.8377 | 0.8364 |
| 173.0 | 0.4549 | 218.9 | 0.4562 | 0.4531 |
| 173.4 | 0.1093 | 79.8 | 0.1162 | 0.1141 |

(columns `P1`, `Nstar_A`, `P_identity_Neff247.85`, `P_identity_Neff250` of `E4_identity_vs_mt.csv`.)

## 2. Half-life against m_t and box size
`E4_Nstar_boxA_grid.csv`: N*(mu_b; m_t), m_t = 171.50-174.00 step 0.05. The box couplings g2, gY, y_t, g3 are those
of m_t = 172.60; only lambda follows m_t. At 172.2/173.0 own couplings would change Gamma by about +2.2%/-1.7%
(compare `Nstar_A` with `Nstar_own` in `E4_identity_vs_mt.csv`: 1.029e4 vs 1.007e4, 218.9 vs 222.6).
Flags: 171.50 and 171.55 lie beyond the table (lambda > -0.00309, x > 18) and are linear extrapolations of ln Gamma in x;
173.85-174.00 use ok_broad points (Gamma > 0.018). N* -> infinity at lambda = 0 (m_t = 171.09).
`E4_Nstar_boxes.csv`: five boxes at 172.2/172.6/173.0 reproduce BOXSM Nstar to < 3e-4 (spline vs direct).

| box (mu) | 172.2 | 172.6 | 173.0 |
|---|---|---|---|
| D (10 mu_b) | 4.91e3 | 587 | 152 |
| A (mu_b) | 1.03e4 | 970 | 219 |
| B (mu_b/10) | 3.95e4 | 2.32e3 | 404 |
| C (mu_b/100) | 4.76e5 | 1.05e4 | 1.14e3 |
| E (mu_b/1000) | 9.79e7 | 1.81e5 | 7.07e3 |

## 3. A later start (`E4_later_start.csv`)
P(tau0) = exp(-int_{tau0}^5 gamma d eta), NODES widths. The zero mode is assumed to be in the metastable resonance
at tau0 (hazard = survival conditional on the metastable sector, preparation weight w0 = 1, as in report Sec. 9
"Real initial states"); the widths at tau >= tau0 are the same nodal widths (the quasi-static resonance does not
remember when it was prepared). eta_rem is to tau = 5 (production cut; to infinity add 2.18).
N_eff,rem = I(tau0)/gamma(tau0) in light-crossing times of the box at mu0 with the couplings of each m_t.

| tau0 | L0/L_b | mu0 (GeV) | eta_rem | P(172.2) | P(172.6) | P(173.0) | P(173.4) | m_c(tau0) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 3.37e15 | 297.7 | 0.9850 | 0.8426 | 0.4549 | 0.1093 | 172.959 |
| 0.25 | 1.062 | 3.18e15 | 241.6 | 0.9888 | 0.8768 | 0.5411 | 0.1750 | 173.040 |
| 0.5 | 1.242 | 2.72e15 | 191.5 | 0.9920 | 0.9076 | 0.6300 | 0.2648 | 173.137 |
| 1 | 1.940 | 1.74e15 | 116.6 | 0.9963 | 0.9516 | 0.7799 | 0.4783 | 173.373 |
| 1.5 | 3.173 | 1.06e15 | 70.0 | 0.9983 | 0.9759 | 0.8783 | 0.6708 | 173.663 |
| 2 | 5.226 | 6.45e14 | 41.6 | 0.9993 | 0.9884 | 0.9359 | 0.8087 | 173.99 (extrap.) |
| 3 | 14.20 | 2.38e14 | 13.9 | 0.9999 | 0.9976 | 0.9842 | 0.9457 | 174.6 (extrap.) |

P rises monotonically with tau0 at every m_t (checked on a 0.1 grid to tau0 = 4.5). m_c for tau0 >= 2 lies above the
NODES grid (173.8) and is a linear extrapolation of ln I; the alpha_s = 0.1189 shards, shifted by the tau0 = 0
difference (0.349 GeV), reproduce the in-range m_c to 0.001 GeV for tau0 <= 1 but do not reach tau0 >= 1.5.
N_eff,rem/eta_rem = 0.74 / 0.81 / 0.85 at tau0 = 0 and 0.58 / 0.69 / 0.77 at tau0 = 3 (172.2 / 172.6 / 173.0).

## 4. Baseline
m0 (lambda(mu_b) = 0) = 171.0921 (SM root; C154 relative_form.m0 = 171.09212); m_c(P1 = 1/2) = 172.95945 (SUMM
crit.0.1180.P1=0.5 = C154 critical_mt); m_c - m0 = 1.867 GeV.

## 5. Figure data (`E4_race_panel.csv`)
Rows `box_*`: N*(mu) of the five boxes at three masses (BOXSM Nstar). Rows `branch`: tau0 = 0..4.5 step 0.1, mu0,
N* = ln2/gamma(tau0) and N_eff,rem at 172.2/172.6/173.0; P = 2^(-N_eff,rem/N*) = exp(-I).

## Not reproduced / caveats
- The Letter's sentence "P1 = static box at mu_b lasting N_eff = 250" holds exactly only at m_c; at 172.6 GeV the
  identity with N_eff = 247.85 (250) gives 0.8377 (0.8364) against P1 = 0.8426, i.e. N_eff(172.6) = 239.6.
- m_c(tau0 >= 2) is extrapolated in m_t; it needs node widths above 173.8 GeV for a firm value.
