# 04_size — what fixes the present size of the torus

**Question.** The size of the turning point is fixed, but the present size of the torus depends on the inflaton value
φ_b at the turn. Does a wave function, a selection by the Casimir energy or a stationarity rule fix φ_b, and with which
probability would the shape fossil be readable (shortest cycle within the window of `cmb/02`)?

**Method.** Nine scripts that print their results (no file output). `s1_background.py`: the family of turning points
along the Starobinsky plateau, barrier action S_E(φ_b) and its local slope α = −d(2S_E)/dN, size priors and
P(readable | no circles). `s2_barrier_filter.py`: the Casimir barrier filters the inflaton momentum (mode equation,
two-dimensional factorisation). `casimir_massive.py`, `s4_trap.py`, `s6_wdw_trap.py`: a trap of the inflaton at an
enhanced-symmetry point and its two-dimensional Wheeler–DeWitt localisation. `s5_stationary.py`, `s5b_threshold.py`:
the stationarity rule (minimal energy variance extended to the inflaton centre) with an anomaly-coupled scalaron, heavy
thresholds and a Z₂ hilltop. `s7_summary_numbers.py`: window probabilities. `s8_shape_regular.py`: side check of the
shape sector. `run.py` assembles the standard outputs into a log in the format of the archived one;
`log_numbers.py` turns a log into JSON (every number of every line, and the quoted numbers by name). An independent
second route to the same question is in `validation/size_independent/`. Status: computed; the anomaly coupling
D′/D = 1.1×10⁻³ is an estimate.

**Run.**
```
python run.py --quick   # about 75 s: s1, s2, casimir_massive, s5, s7, s8 (every quoted number)
python run.py --full    # about 5.5 min: all ten commands of the archived log
```

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T00:43:44Z | 12/12 | 0 | python s1_background.py 25; python s2_barrier_filter.py 13; python casimir_massive.py 4; python s5_stationary.py 12; python s7_summary_numbers.py 3; python s8_shape_regular.py 30 13; numbers of the fresh log 0; numbers of the archived log 0 |
| full | 2026-12-02T00:32:57Z | 16/16 | 0 | python s1_background.py 25; python s2_barrier_filter.py 13; python casimir_massive.py 5; python s4_trap.py 126; python s5_stationary.py 13; python s5b_threshold.py 54; python s6_wdw_trap.py 200 30 38; python s6_wdw_trap.py 30 20 20; python s7_summary_numbers.py 4; python s8_shape_regular.py 30 13; numbers of the fresh log 0; numbers of the archived log 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Results → paper
Outputs below `v13/SIZE_problem/fable/` (work tree `output/casimir/<mode>/`): `run_log.txt`, `run_log_numbers.json`, and
`archived_run_log_numbers.json` (the same for the archived log `expected/v13/SIZE_problem/fable/run_log.txt`).

| Paper location | number | log line : JSON key | check |
|---|---|---|---|
| PRD Sec. VI B (`sec:c-size`) | barrier action S_E ≃ 1.2×10⁴ (11 963.6) | s1: `X = ... S_E = ...` : `named/S_E` | `S_E` |
| PRD Sec. VI B | near the window a prior ∝ L₀^(−1.8) (local slope 1.79) | s1 table row φ_b = 5.5794 : `named/alpha_HH` | `slope` |
| PRD Sec. VI B | P_cond ≈ 7 % (0.0720; 0.0729 by the second route) | s7: `u_max = 1.027: P_cond = ...` : `named/P_cond` | `P_cond` |
| PRD Sec. VI B | Jordan frame of R + R²: stationary point about 10³ e-folds before the end of inflation (1095 ± 58; range 408–2452 for D′/D = 3×10⁻³ … 5×10⁻⁴) | s5: `rD=0.00112: ... N_s=` : `named/N_s`, `named/sigma_N` | `N_jordan` |
| PRD Sec. VI B | on a hilltop the observed tilt requires more than 250 (368 ± 64) | s7 item (5) : `named/N_hilltop`, `named/N_hilltop_gt_250` | `N_hilltop` |
| — | every number of every section against the archived log (quick: six sections; full: ten) | `sections/<command>` | `log *` |

Archived source: `04_calculations/code|results/20261201_restructure/SIZE_problem/fable/` (scripts; `run_log.txt` and
`REPORT.md` in `expected/`, `expected/MANIFEST.json`). A full run reproduces the archived log byte for byte (after
line-ending normalisation).
