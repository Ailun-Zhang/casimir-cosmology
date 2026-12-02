# size_independent — second route to the size of the torus

**Question.** As `casimir/04_size`: does anything fix the inflaton value at the turn, and hence the present size of
the torus, and with which probability is the shape fossil readable? This folder holds a second calculation of the same
question, made separately from the first with its own code: the barrier action and its two-dimensional
Wheeler–DeWitt check, the Euclidean cap, the Jordan-frame scalaron (minimum of S_E and force-free point), hilltops,
monomial and α-attractor potentials.

**Contents.** `code/` — the seven scripts, byte-identical to the archive (SHA-256 in `../SOURCES.json`); they print their
results and use no file paths. `results/RESULT.md` — the written result of this route (archived document, unchanged;
it contains links to files of the research machine). `run.py` runs the seven scripts (about 25 s), assembles their
output into `v13/SIZE_problem/independent/run_log.txt` (work tree `output/validation/<mode>/`) and `log_numbers.py`
turns it into JSON. `expected/` holds the log of the first package run (2026-12-01); the research archive keeps no
standard output of these scripts. `calc_route5_highr_and_bounds.py` stops with an IndexError in its last section
(its final shooting finds no turning point); the earlier sections are complete and compared like the others.

**Run.** `python run.py --quick` (= `--full`); also called by `validation/run.py`.

## Verification
<!-- VERIFY-BLOCK-START -->
| mode | date (UTC) | checks passed | skipped | timings (s) |
|---|---|---|---|---|
| quick | 2026-12-02T00:44:10Z | 13/13 | 0 | python calc_baseline_and_2dwdw.py 3; python calc_cigar_cap.py 1; python calc_final_checks.py 7; python calc_higgs_shift_check.py 1; python calc_route3_jordan_rg.py 2; python calc_route4_hilltop.py 6; python calc_route5_highr_and_bounds.py 4; numbers of the fresh log 0 |
| full | 2026-12-02T00:49:09Z | 13/13 | 0 | python calc_baseline_and_2dwdw.py 3; python calc_cigar_cap.py 1; python calc_final_checks.py 8; python calc_higgs_shift_check.py 1; python calc_route3_jordan_rg.py 2; python calc_route4_hilltop.py 6; python calc_route5_highr_and_bounds.py 3; numbers of the fresh log 0 |

Machine of record: Intel64 Family 6 Model 204 Stepping 2, GenuineIntel, 16 CPUs, Python 3.12.13, numpy 2.5.1, scipy 1.17.1.
<!-- VERIFY-BLOCK-END -->

## Comparison with the first route and the paper
| quantity | this route | first route (`casimir/04_size`) | PRD Sec. VI B | check |
|---|---|---|---|---|
| barrier action S_E at φ_b = 5.5794 | 11 963.6285 | 11 963.6263 | ≃ 1.2×10⁴ | `S_E_vs_first_route`, `S_E_paper` |
| P(readable \| no circles) for the barrier prior | 7.29 % (slope 1.793 as input) | 7.20 % (slope 1.79) | ≈ 7 % | `P_cond_vs_first_route`, `P_cond_paper` |
| Jordan frame of R + R²: point without net force at the turn | N_post = 1203 | stationary point 1095 ± 58 | about 10³ | `N_force_free_paper` |
| Z₂ hilltop with the observed tilt | N_post ≳ 250 (analytic bound in `RESULT.md`) | 368 ± 64 | more than 250 | (first route only) |
| every number of the seven outputs | regression against the first package run | — | — | `log *`, `return_codes` |

The slope 1.78 that `RESULT.md` quotes for this route is not printed by its scripts (they take 1.793 as input); the
paper's 1.8 is the slope of the first route (1.7907).
