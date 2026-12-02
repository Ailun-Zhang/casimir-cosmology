# E3_crosscheck — the non-zero Higgs modes after the Hubble exit, single-patch calculation

**Question.** As `higgs/14_joint_modes`: once the lowest non-zero modes of the torus have left the Hubble radius
(7.3 e-folds after the turn), how much additional probability is lost when the coarse-grained Higgs field of a region
crosses the curvature barrier although the zero mode does not, and how much does this raise the threshold ξ_c of the
curvature coupling? This folder holds a second calculation of that question, made separately from the production
line with its own code and a different survival criterion. Report version 1.2 quotes it in Sec. 12.7 ("A second
calculation").

**Method.** For each zero-mode trajectory of the production Wigner ensemble at m_t = 172.6 GeV (run05 model, classical
stage from u = 6, both prescriptions of the late running: λ at 1/L and λ at the field), the radial and Goldstone-like
non-zero modes are linearized about that trajectory and their superhorizon variance in one Hubble patch is computed
along the trajectory's own history (`e3_modes.py`, `e3_variance.py`). A bisection finds the kick of the patch field
that makes the trajectory run away (`e3_escape.py`, with the unchanged production equation and fate rule); the
Gaussian probability of that kick, summed with the Wigner weights, is the extra loss, with an estimate and a
conservative bound (`e3_post.py`). `e3_rerun.py` first reruns the production real-time chain for the five values
ξ_H = 0.04, 0.074, 0.08, 0.12, 1/6 and stores the ensembles (`results/samples/`). Details, equations, approximations
and caveats: `results/README.md` (the calculation's own README, archived unchanged; its paths are those of the
research machine).

**Results** (`results/results.json`; λ at 1/L / λ at the field):

| quantity | value | output : key |
|---|---|---|
| extra loss at ξ_H = 0.074, estimate | 2.5×10⁻⁵ / 3.4×10⁻⁵ (2.547×10⁻⁵, 3.399×10⁻⁵) | `per_presc/{L,phi}/dP_est/0.0740` |
| extra loss at ξ_H = 0.074, conservative bound | 8.5×10⁻⁵ / 2.2×10⁻⁴ (8.518×10⁻⁵, 2.156×10⁻⁴) | `per_presc/{L,phi}/dP_bound/0.0740` |
| shift of ξ_c, merged (midpoint of the prescriptions) | +1.5×10⁻⁴ (0.0735394 − 0.0733887) | `merged_est/mid` − `merged_noKick/mid` |
| shift of ξ_c, conservative bound | +5.5×10⁻⁴ (0.0739397 − 0.0733887; +5.8×10⁻⁴ / +5.2×10⁻⁴ per prescription) | `merged_bound/mid` − `merged_noKick/mid`; `per_presc/*/shift_bound` |
| rerun of the production chain | archived P_surv reproduced to 1.2×10⁻¹³ (ξ_H = 0.04, 0.08, 0.12, 1/6) | `results/rerun_summary.json` |

All five numbers quoted in report Sec. 12.7 (2.5×10⁻⁵, 3.4×10⁻⁵, 8.5×10⁻⁵, 2.2×10⁻⁴, +1.5×10⁻⁴ and the bound
+5.5×10⁻⁴) are these outputs rounded. The calculation agrees with `higgs/14_joint_modes` on the sign and the mechanism
and differs in the criterion: it follows a single Hubble patch, whereas the production line asks whether any region of
the torus in the observer's past light cone runs away (the maximum over the torus is 4.4 times the single-patch rms),
which gives +0.0017(2); the papers quote that value, and the single-patch value is the lower end of the effect
(report Sec. 12.7).

**Contents.** `code/` — the six scripts and `run_all.sh` of the calculation, each with a PROVENANCE line; `e3_common.py`
and `run_all.sh` have their paths rewired to this package (`PACKAGE_PATCHES.json`): the production modules of
`higgs/zmlib/` and `higgs/07_realtime_xi/`, the archived ξ curve of `higgs/07_realtime_xi/expected/`, and the run05
potential table at 172.60 GeV of `higgs/14_joint_modes/inputs/tables/` (the same file as in the research archive).
`results/` — all outputs of the calculation, byte-identical to the research archive (`../SOURCES.json`): `results.json`,
`variance.json`, `rerun_summary.json`, `escape/` (critical kicks, 5 ξ × 2 prescriptions), `part2/` (rerun of the
production chain), `samples/` (the Wigner ensembles that `e3_rerun.py` writes and the later steps read, 2.5 MB),
`logs/` and the run logs.

**Run (optional; not called by `validation/run.py` or `run_all.py`).** Outputs go to `output/validation/E3_crosscheck/`
(or `E3X_OUT`):
```
python -B validation/E3_crosscheck/code/e3_rerun.py          # production chain at the five xi values, writes samples/ and part2/
bash validation/E3_crosscheck/code/run_all.sh                # escape runs (5 xi x 2 prescriptions), variance, post-processing
```
On the machine of record (Intel Core Ultra X9 378H) the rerun of the production chain took about 15 s per ξ value and
the ten escape runs 8–33 min each (2.7 CPU hours in total; `run_all.sh` runs two at a time). To skip the rerun, copy
`results/samples/` and `results/rerun_summary.json` into the output folder first (`e3_escape.py` reads the ensembles,
`e3_post.py` the rerun summary).
