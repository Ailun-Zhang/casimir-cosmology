# 13_lifetime — the Higgs zero-mode result as a lifetime

**Question.** How long does the electroweak state of a static box of edge 1/μ live (half-life N* in light-crossing
times), how does it depend on m_t and on the box size, and what static box has the same survival probability as the
expanding branch that starts at the turning point (effective duration N_eff)? How does a later start change the
critical top mass?

**Method.** `e4_lifetime.py`: post-processing of archived widths only; no width is recomputed. Static boxes: widths
Γ(λ) of the five C170 boxes (`inputs/C170/`, copies of the static-box results that also back the Letter's Figs. 1 and 2 and
`figures/data/higgs/static_box_c170/`), cubic spline of ln Γ in |λ|^(-1/2) over the converged points; N* = ln 2/Γ at
λ_SM(μ; m_t) from the production SM mapping (`higgs/zmlib/sm_provider.py`, wrapped by `e4_sm.py`). Expanding branch:
run05 node widths of `higgs/04_cross_terms` (cubic spline of ln γ in u, Simpson on 20 001 points, hL_b = 0.00437243),
P₁ = e^(−I), N_eff(m_t) = I/Γ_A(λ_SM(μ_b; m_t)); a start at τ₀ uses the same widths from τ₀ on; m_c from a cubic
spline of ln I in m_t. Baseline m₀ (λ(μ_b) = 0) from the SM mapping and `higgs/09_claims`. `derived.py` (package
post-processing) collects the quoted numbers and the five tables. α_s(M_Z) = 0.1180, M_h = 125.13 GeV.

**Run.** `python run.py --quick` (= `--full`; about 10 s).

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T01:24:00Z | 18/18 | 0 | E4 lifetime 5; E4 derived numbers 0; E4 derived numbers of the archive 0 |
| full | 2026-12-02T01:18:55Z | 18/18 | 0 | E4 lifetime 5; E4 derived numbers 0; E4 derived numbers of the archive 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E4_lifetime/` (work tree `output/higgs/<mode>/`; archived copies below `expected/`).

| Paper location | number | output : key | check |
|---|---|---|---|
| Letter, introduction | N* = 1.0×10⁴ (10 294) and 219 (218.9) for m_t = 172.2 and 173.0 GeV; N* = 970 (969.8, macro `\NstarA`) for 172.60 GeV | `E4_identity_vs_mt.csv` : `Nstar_A`; `derived_E4.json` : `Nstar_A_*` | `Nstar_*` |
| Letter, introduction and "Top-quark criterion" | without the zero-point barrier λ(μ_b) ≥ 0 needs m_t < 171.1 GeV (171.0921) | `E4_results.json` : `task4/m0_mine` | `m0` |
| Letter, "A universe that begins small" | N_eff = 240 for m_t = 172.60 GeV (239.58; 224.4–255.0 for 172.2–173.4 GeV) | `E4_identity_vs_mt.csv` : `Neff_A(m_t)=I/Gamma_A` | `Neff_172.6` |
| Letter, "A universe that begins small" | P₁ = 0.84 for 172.60 GeV (0.8426) | `E4_identity_vs_mt.csv` : `P1` | `P1_172.6` |
| Letter, "A universe that begins small" (1.94 L_b: 0.41 GeV); Fig. 2; report Table 9.B (Sec. 9.10) | starts at 1.06, 1.24, 1.94 L_b raise the critical mass by 0.08, 0.18, 0.41 GeV (173.040, 173.137, 173.373 against 172.959) | `E4_later_start.csv` : `L0_over_Lb`, `m_c_tau0` | `start_*`, `shift_*` |
| Letter Fig. 2 | N*(μ) of the five boxes; N_eff,rem along the branch | `E4_Nstar_boxes.csv`, `E4_race_panel.csv`, `E4_later_start.csv` (also `figures/data/higgs/prl_fig1_story/`) | `E4_Nstar_boxes`, `E4_race_panel`, `E4_later_start` |
| — | N_eff at the critical mass 247.85 (= C170 S1); N*(μ_b; m_t) grid 171.50–174.00 GeV | `E4_results.json` : `task1_Neff_definition`; `E4_Nstar_boxA_grid.csv` | `E4_results`, `E4_Nstar_boxA_grid` |

Archived source: `04_calculations/results/20261201_restructure/E4_lifetime/` (7 files; `expected/MANIFEST.json`).
Inputs: `inputs/MANIFEST.json` (C170 results of 2026-10-19).
