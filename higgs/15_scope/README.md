# 15_scope — scope of the assumptions "Standard Model up to 2π μ_b" and "no inflaton–Higgs coupling"

**Question.** How far can an inflaton–Higgs coupling (portal λ_hφ, mixed non-minimal ζ) or heavy states below 2π μ_b
(type-I seesaw, real singlet) go before the critical top mass moves by 0.05 GeV (or by its α_s uncertainty, 0.35 GeV)?

**Method.** Reference point m_c = 172.96 GeV (P₁ = 1/2), α_s = 0.1180, M_h = 125.13 GeV. An extra Higgs mass² at the turn
is a shift δ of the curvature coupling, δ = λ_hφ φ_b²/(24h²) = 3.54×10¹⁰ λ_hφ, δ = ζ φ_b²/M̄_P² = 31.1 ζ.
`E5_portal_nodes.py`: for δ > 0 the production run05 model (2D_ex + NNLO + one-loop cross terms, unchanged package
modules of `higgs/zmlib` and `higgs/04_cross_terms`) with the mass term at all 11 nodes, Siegert roots by continuation
in M² from the run05 root (test node: the M² = 0 widths reproduce run05 to 2×10⁻¹¹), hazard and m_c; `post` collects
them. For δ < 0 the archived real-time survival of `higgs/07_realtime_xi` (`E5_summary.py`). `E5_bsm_running.py`:
one-loop running with a seesaw neutrino or a singlet from its threshold to μ_b and to the node scales, weighted with the
run05 hazard weights. `E5_summary.py` writes `results.json`. `derived.py` (package post-processing) rebuilds the parts
that do not need the node jobs and collects the quoted numbers. Archived report of the calculation:
`expected/v13/E5_scope/README.md`. Status: computed at fixed φ = φ_b over the turn; one-loop running for the new states;
the zero-mode singlet effect is an estimate (factor of 2).

**Run.**
```
python run.py --quick   # about 1.5 min: test node, seesaw/singlet running, real-time part; quoted numbers from the archive
python run.py --full    # several hours on 2 processes: 22 node jobs (about 13 min each for delta > 0), post, summary
```
The full mode was not rerun for the package; its archived output is `expected/v13/E5_scope/results.json`.

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T01:26:03Z | 17/17 | 0 | E5 portal test node 40; E5 seesaw and singlet 51; E5 derived numbers 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E5_scope/` (work tree `output/higgs/<mode>/`): `sections.json` (fresh), `named.json`, `results.json`
(recomputed in --full; the archived file in --quick).

| Paper location | number | results.json key | check |
|---|---|---|---|
| PRD Sec. V D (scope); Letter End Matter B | a portal acts as Δξ_H ≈ 3.5×10¹⁰ λ_hφ (3.537×10¹⁰); a mixed term as 31ζ (31.14) | `conventions/delta_per_lambda_hphi`, `delta_per_zeta` | `delta_lam`, `delta_zeta`, `conventions` |
| PRD Sec. V D, Fig. 7; Letter End Matter B | m_c moves by less than 0.05 GeV for −3.6×10⁻¹² < λ_hφ < 6.8×10⁻¹¹ and −0.004 < ζ < 0.08 (−0.0041, 0.077) | `portal/windows/0.05` | `lam_*`, `zeta_*` |
| PRD Sec. V D | the 1 % condition ξ_H ≥ 0.074 corresponds to λ_hφ ≥ −2.6×10⁻¹² | (0.074 − 1/6)/`delta_per_lambda_hphi` (`named.json`) | `one_percent` |
| PRD Sec. V D | one neutrino with m_ν = 0.05 eV: less than 0.05 GeV for M_N < 5×10¹³ GeV (4.76×10¹³, y < 0.28) | `seesaw/lines/n1_mnu0.05/boundary/0.05` | `seesaw_MN`, `seesaw` |
| PRD Sec. V D | singlet, λ_HS = 0.1, m_S = 10⁹ GeV: +0.07 GeV through the running (0.0725); about 0.16 GeV through its constant mode (0.156, an estimate) | `singlet/rows` | `singlet_run`, `singlet_zm`, `singlet` |
| — | δ < 0 from the real-time table; seesaw and singlet tables; checks of the running | `portal/negative_delta_realtime*`, `seesaw`, `singlet`, `checks` | `realtime_neg*`, `bsm_checks` |

Archived source: `04_calculations/results/20261201_restructure/E5_scope/` (`results.json`, `README.md`;
`expected/MANIFEST.json`). The node shards of the research run were not kept.
