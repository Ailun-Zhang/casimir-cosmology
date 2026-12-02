# 14_joint_modes — the non-zero Higgs modes across the Hubble exit of the torus and their effect on ξ_c

**Question.** The ξ_H condition of `07_realtime_xi` follows the Higgs zero mode alone. Once the lowest non-zero modes
leave the Hubble radius after the turn, a region of the torus can run away while the mean field does not. Does this
change the survival probability and the threshold ξ_c?

**Method.** Units y = φ/h, τ = ht. `e3_quantum.py`: production quantum stage of the run05 model (higgs/zmlib, potential
tables in `inputs/tables/`, copies of the higgs/07 --full tables) with the Wigner cells and the Madelung ensemble kept at
τ_sw = 6.0 and 6.5; regression against the archived real-time runs of higgs/07 (difference ≤ 2×10⁻¹³). `e3_modes.py`:
exit times (torus edge = Hubble radius at τ_T = 5.78, lowest shell at τ_1 = 7.62), Hankel mode functions, growth
factors. At the top of the curvature barrier the non-zero modes have mass squared −24ξ_H h² and grow at the rate
s₊ = −3/2 + (9/4 + 24ξ_H)^½ of the zero mode's displacement; their growing amplitudes form a Gaussian field C(x).
`e3_maxfield.py`: distribution of max_x C. `e3_classical.py`, `e3_joint.py`: zero-mode trajectories evolved to τ_m,
margin c to the separatrix, ΔP = Σ wᵢ P[max C > cᵢ] (variants: matching time, switch time, Wigner or Madelung
ensemble); `e3_cascade.py` (nonlinear cascade), `e3_obsfrac.py` (light-cone coverage), `e3_langevin.py` (stochastic
separate-universe control), `e3_rgcheck.py` (classification of slow trajectories in the λ(φ) prescription),
`e3_tables.py`, `e3_summary.py`. `derived.py` (package post-processing) collects the quoted numbers. The method and all
tables are in the archived `REPORT.md` (`expected/v13/E3_joint_modes/`). Status: computed (linear theory at the saddle
with nonlinear and light-cone corrections; error budget in REPORT Sec. 6.6).

**Run.**
```
python run.py --quick   # about 1 min: modes, one quantum ensemble (172.60, 0.07), its joint row, post, summary
python run.py --full    # about 15 min, one process: every archived output recomputed (command list in run.py)
```

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T01:24:30Z | 20/20 | 0 | E3 modes 3; E3 quantum 172.60 0.07 17; E3 joint 172.60 best 0.07 8; E3 post 172.20 1; E3 post 172.60 1; E3 post 172.96 1; E3 summary 1; E3 derived numbers 0 |
| full | 2026-12-02T01:33:26Z | 34/34 | 0 | E3 e3_quantum 172.60 0.02 0.04 0.06 0.07 0.08 0.09 0.1 0.12 0.14 1/6 224; E3 e3_quantum 172.20 0.03 0.04 0.05 1/6 66; E3 e3_quantum 172.96 0.11 0.12 0.13 1/6 66; E3 e3_modes  3; E3 e3_maxfield main 250 44; E3 e3_maxfield deep 16 15; E3 e3_obsfrac 16 60 3.965 4; E3 e3_cascade table 0.0300 -0.0032359614436603718 1; E3 e3_cascade table 0.0300 -0.005849566137717499 1; E3 e3_cascade table 0.0400 -0.0032358695566026556 1; E3 e3_cascade table 0.0400 -0.005760644629914035 1; E3 e3_cascade table 0.0400 -0.005924243423621473 1; E3 e3_cascade table 0.0400 -0.008418787330615803 1; E3 e3_cascade table 0.0500 -0.003235821120174858 1; E3 e3_cascade table 0.0500 -0.005981188245028582 1; E3 e3_cascade table 0.0600 -0.0057604573510825485 1; E3 e3_cascade table 0.0600 -0.008528011466406357 1; E3 e3_cascade table 0.0700 -0.0057602336562802715 1; E3 e3_cascade table 0.0700 -0.008568722782556883 1; E3 e3_cascade table 0.0800 -0.005760378947350056 1; E3 e3_cascade table 0.0800 -0.008603623735217083 1; E3 e3_cascade table 0.0900 -0.005760355417075766 1; E3 e3_cascade table 0.0900 -0.008634125935940765 1; E3 e3_cascade table 0.1000 -0.005760337616988132 1; E3 e3_cascade table 0.1000 -0.008661168725376844 1; E3 e3_cascade table 0.1100 -0.008052197909582582 1; E3 e3_cascade table 0.1100 -0.010976423438430211 1; E3 e3_cascade table 0.1200 -0.008052179440070613 1; E3 e3_cascade table 0.1200 -0.010999407053773207 1; E3 e3_cascade table 0.1300 -0.008052164452264829 1; E3 e3_cascade table 0.1300 -0.011020413974984045 1; E3 e3_cascade mc 0.0300 4 40 -0.0032359614436603718 1; E3 e3_cascade mc 0.0300 8 40 -0.0032359614436603718 1; E3 e3_cascade mc 0.0300 4 40 -0.005849566137717499 1; E3 e3_cascade mc 0.0300 8 40 -0.005849566137717499 1; E3 e3_cascade mc 0.0400 4 40 -0.0032358695566026556 1; E3 e3_cascade mc 0.0400 8 40 -0.0032358695566026556 1; E3 e3_cascade mc 0.0400 16 30 -0.005760644629914035 6; E3 e3_cascade mc 0.0400 4 40 -0.005760644629914035 1; E3 e3_cascade mc 0.0400 8 40 -0.005760644629914035 1; E3 e3_cascade mc 0.0400 4 40 -0.005924243423621473 1; E3 e3_cascade mc 0.0400 8 40 -0.005924243423621473 1; E3 e3_cascade mc 0.0400 16 30 -0.008418787330615803 6; E3 e3_cascade mc 0.0400 4 40 -0.008418787330615803 1; E3 e3_cascade mc 0.0400 8 40 -0.008418787330615803 1; E3 e3_cascade mc 0.0500 4 40 -0.003235821120174858 1; E3 e3_cascade mc 0.0500 8 40 -0.003235821120174858 1; E3 e3_cascade mc 0.0500 4 40 -0.005981188245028582 1; E3 e3_cascade mc 0.0500 8 40 -0.005981188245028582 1; E3 e3_cascade mc 0.0600 16 30 -0.0057604573510825485 7; E3 e3_cascade mc 0.0600 4 40 -0.0057604573510825485 1; E3 e3_cascade mc 0.0600 8 40 -0.0057604573510825485 1; E3 e3_cascade mc 0.0600 16 30 -0.008528011466406357 7; E3 e3_cascade mc 0.0600 4 40 -0.008528011466406357 1; E3 e3_cascade mc 0.0600 8 40 -0.008528011466406357 1; E3 e3_cascade mc 0.0700 16 30 -0.0057602336562802715 8; E3 e3_cascade mc 0.0700 32 8 -0.0057602336562802715 15; E3 e3_cascade mc 0.0700 4 40 -0.0057602336562802715 1; E3 e3_cascade mc 0.0700 8 40 -0.0057602336562802715 1; E3 e3_cascade mc 0.0700 16 30 -0.008568722782556883 7; E3 e3_cascade mc 0.0700 4 40 -0.008568722782556883 1; E3 e3_cascade mc 0.0700 8 40 -0.008568722782556883 1; E3 e3_cascade mc 0.0800 16 30 -0.005760378947350056 7; E3 e3_cascade mc 0.0800 4 40 -0.005760378947350056 1; E3 e3_cascade mc 0.0800 8 40 -0.005760378947350056 1; E3 e3_cascade mc 0.0800 16 30 -0.008603623735217083 7; E3 e3_cascade mc 0.0800 4 40 -0.008603623735217083 1; E3 e3_cascade mc 0.0800 8 40 -0.008603623735217083 1; E3 e3_cascade mc 0.0900 16 30 -0.005760355417075766 8; E3 e3_cascade mc 0.0900 4 40 -0.005760355417075766 1; E3 e3_cascade mc 0.0900 8 40 -0.005760355417075766 1; E3 e3_cascade mc 0.0900 16 30 -0.008634125935940765 8; E3 e3_cascade mc 0.0900 4 40 -0.008634125935940765 1; E3 e3_cascade mc 0.0900 8 40 -0.008634125935940765 1; E3 e3_cascade mc 0.1000 16 30 -0.005760337616988132 9; E3 e3_cascade mc 0.1000 4 40 -0.005760337616988132 1; E3 e3_cascade mc 0.1000 8 40 -0.005760337616988132 1; E3 e3_cascade mc 0.1000 16 30 -0.008661168725376844 9; E3 e3_cascade mc 0.1000 4 40 -0.008661168725376844 1; E3 e3_cascade mc 0.1000 8 40 -0.008661168725376844 1; E3 e3_cascade mc 0.1100 4 40 -0.008052197909582582 1; E3 e3_cascade mc 0.1100 8 40 -0.008052197909582582 2; E3 e3_cascade mc 0.1100 4 40 -0.010976423438430211 1; E3 e3_cascade mc 0.1100 8 40 -0.010976423438430211 2; E3 e3_cascade mc 0.1200 4 40 -0.008052179440070613 1; E3 e3_cascade mc 0.1200 8 40 -0.008052179440070613 2; E3 e3_cascade mc 0.1200 4 40 -0.010999407053773207 1; E3 e3_cascade mc 0.1200 8 40 -0.010999407053773207 2; E3 e3_cascade mc 0.1300 4 40 -0.008052164452264829 1; E3 e3_cascade mc 0.1300 8 40 -0.008052164452264829 2; E3 e3_cascade mc 0.1300 4 40 -0.011020413974984045 1; E3 e3_cascade mc 0.1300 8 40 -0.011020413974984045 2; E3 e3_joint run 172.20 best 0.03 0.04 0.05 1/6 35; E3 e3_joint run 172.60 best 0.04 0.06 0.07 0.08 0.09 0.1 1/6 61; E3 e3_joint run 172.60 best65 0.07 0.08 1/6 20; E3 e3_joint run 172.60 bestmad 0.07 0.08 1/6 1; E3 e3_joint run 172.60 mad 0.02 0.04 0.06 0.07 0.08 0.09 0.1 0.12 0.14 1/6 2; E3 e3_joint run 172.60 main 0.02 0.04 0.06 0.07 0.08 0.09 0.1 0.12 0.14 1/6 83; E3 e3_joint run 172.60 sw65 0.06 0.07 0.08 0.09 1/6 26; E3 e3_joint run 172.60 um76 0.07 0.08 1/6 21; E3 e3_joint run 172.60 um90 0.07 0.08 1/6 37; E3 e3_joint run 172.96 best 0.11 0.12 0.13 1/6 31; E3 e3_joint shells 172.60 0.0700 0.10 6; E3 e3_joint shells 172.60 0.0700 1.50 6; E3 e3_langevin 0.07 4 6 0.15 full 1; E3 e3_langevin 0.07 4 6 0.15 lin 1; E3 e3_langevin 0.07 4 6 0.3 full 1; E3 e3_langevin 0.07 4 6 0.3 lin 1; E3 e3_langevin 0.07 4 6 0.3 nlconst 1; E3 e3_joint post 172.20 0; E3 e3_joint post 172.60 0; E3 e3_joint post 172.96 0; E3 e3_tables  1; E3 e3_rgcheck  13; E3 e3_summary  1; E3 derived numbers 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/E3_joint_modes/` (work tree `output/higgs/<mode>/`; archived copies below `expected/`).

| Paper location | number | output : key | check |
|---|---|---|---|
| PRD Sec. V C (ξ_H condition) | the lowest non-zero modes leave the Hubble radius 7.3 e-folds after the turn (7.27) | `E3_results.json` : `N_1` | `N_1` |
| PRD Sec. V C | mass squared −24ξ_H h² at the top of the barrier (κ/ξ = 24.00 at ξ = 0.07) | `E3_dP_table.csv` : `kappa`; `derived_E3.json` : `kappa_over_xi` | `mass2` |
| PRD Sec. V C | a further (5–8)×10⁻⁴ of the probability at ξ_H = 0.07 (4.68×10⁻⁴ with λ at 1/L, 7.89×10⁻⁴ with λ at the field) | `E3_dP_table.csv` : `dP_nonlinear_light_cone`; `derived_E3.json` : `dP_1L`, `dP_rg` | `dP_*` |
| PRD Sec. V C (0.0017(2); threshold 0.075); report Sec. 12.7 (0.0737(25), 0.0754(25)) | ξ_c rises by 0.0017(2), from 0.0737(25) to 0.0754(25) (midpoint and half difference of the two prescriptions: 0.07125/0.07624 → 0.07289/0.07795); threshold 0.075 | `E3_xic.csv`; `derived_E3.json` : `xi_c_*`, `shift` | `shift`, `xic_*` |
| — | ΔP at other ξ and top masses, other variants, cascade, Langevin, rg check | `joint_mt*_*.json`, `E3_results.json` | `joint_*`, `post_*`, `results` |

The uncertainty (2) of the shift is the error budget of REPORT Sec. 6.6, not an output. Archived source:
`04_calculations/results/20261201_restructure/E3_joint_modes_fable/` (all files except `wigner/`, 19 MB of Wigner cells
that `e3_quantum.py` rebuilds; `expected/MANIFEST.json`). `check_full_ensemble_xi0.07_1L.json` was written outside the
scripts and is an archived record only. The archived `E3_results.json` lists one Langevin run (`xi0.0700_K4_eps0.30`)
whose file is no longer in the archive; the comparison ignores it.
