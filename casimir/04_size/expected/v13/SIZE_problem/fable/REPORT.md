<!-- Saved by the main session on 2026-12-01 from the final message of the Fable subagent (task aa6b186d485b63a1d), which could not write the file itself. Text unchanged; the agent's summary is appended at the end. -->

# What fixes the present size of the torus? Independent attempt (Fable)

2026-12-01. Units: reduced Planck mass M = 1; h = 6.116e-6; D = C_eff = 29.92; a = sqrt(2/3); y = ln(L_0/d_LSS) = N_post − 68.3913 (the paper's anchor, instant reheating, f_zm = 0.30). Status labels: **proved** (analytic), **computed** (numerical, this folder), **estimated**, **conjectured**.

## 0. Result in brief

1. On the benchmark no principle can fix φ_b; this follows from a theorem about the Casimir barrier (sec. 3). Regular states give P(readable | no circles) = 7.2%, which is a ceiling.
2. The paper already fixes the centre of every other homogeneous mode by stationarity of the finite-volume energy (cube for AAA, tetragonal shape for PPA/PAA, trivial holonomy, origin of the Higgs zero mode). The inflaton on the plateau is the one mode not at a stationary point. A8 extended to the centre gives the condition d/dφ[V − D_eff(φ)/L_b⁴] = 0 (sec. 5); the benchmark has no solution.
3. Predictions by inflaton sector (computed):

| Inflaton sector | Stationary point | N_post | P(readable and no circles) |
|---|---|---|---|
| Benchmark (D independent of φ) | none | not fixed; rule drives φ_b → ∞ | 0 under the rule; 7% conditional for a regular state |
| Scalaron coupled through the trace anomaly (matter in the Jordan frame), no new parameter | unstable, V′/V = D′/D = +1.1e-3 | 1095 ± 58 (408–2452 for D′/D = 3e-3 to 5e-4) | 0 |
| Z2 hilltop | unstable maximum | ≥ 368 ± 64 given the observed tilt | 0 |
| Enhanced-symmetry point φ_0 on the plateau | stable Casimir trap | N(φ_0) + 2.0 to 3.6, spread 0.04–0.085 | 0.17–0.26 if φ_0 is right to ±0.002; otherwise 0 |

4. The only mechanism found that fixes φ_b sharply is a Casimir trap (sec. 4). Nothing places it in the window.
5. No early-universe principle can aim at the window (sec. 6).

## 1. Baseline reproduced (computed, `s1_background.py`)

H = −p_L²/(12L) + P²/(2L³) + L³V(φ) − D/L, with P = L³ dφ/dt. Turning points: V(φ_b)L_b⁴ = D, P_b = 0.

| φ_b | 4.9 | 5.3 | 5.5794 | 5.7 | 6.3 | 8.0 |
|---|---|---|---|---|---|---|
| N_post | 38.10 | 53.79 | 68.25 | 75.60 | 125.18 | 511.1 |
| L_b | 725.25 | 723.37 | 722.39 | 722.03 | 720.69 | 719.11 |
| S_E | 12011.0 | 11979.9 | 11963.6 | 11957.7 | 11935.5 | 11909.3 |
| α = −d(2S_E)/dN | 5.52 | 2.84 | 1.79 | 1.47 | 0.55 | 0.03 |

- X = L_b³H_eff = 2281.3; S_E = 3.02769 D^(3/4) V^(−1/4); fit 2S_E = 23803.7 + 8402/N.
- Linear response at the reference point: A = 58.04, B = 0.015123, floor sqrt(AB) = 0.937 (paper: 0.935–0.938).
- Shape ensemble: shortest cycle u = L_0 e^(−s), s = A_R σ_E sqrt(2/3) cos θ, A_R Rayleigh, θ uniform on (−π/3, π/3); mean s = 0.088. With one readout edge u_max = 1.027: ∫P_joint dlnL_0 = 0.0418, peak 0.347 at L_0 = 1.073 d_LSS (paper: 0.042, 0.344 at 1.075).
- Ceiling for any size prediction: a delta function in L_0 gives P(readable and no circles) ≤ 0.347 and P(readable | no circles) ≤ 0.64, because the fossil amplitude moves the shortest cycle.
- Reference values with this ensemble: flat dφ_b, 1.6e-3 (N ≤ 100) to 6e-5 (N ≤ 1e6); Gaussian of width 0.935 placed optimally, 1.8% (4.5% given no circles); prior e^(−αy), P_cond = 1 − e^(−0.0418α), one half at α = 16.6.

## 2. Routes considered

1. Wave function on (L, φ) regular at L→0: pursued (sec. 3).
2. Symmetry or stationarity argument for the centre: pursued (sec. 5).
3. Inflaton sectors with a distinguished point (hilltop, trap, anomaly-coupled scalaron): pursued (secs. 4, 5).
4. Dependence of D on φ: pursued (sec. 4.1); it controls the size distribution.
5. Link to the Higgs: with matter in the Jordan frame the matching scale is μ_b e^(φ_b/√6) (9.8 μ_b at the reference point), so λ at the turn depends on φ_b. Estimated: λ runs too slowly near its minimum to cut the plateau below N ~ 1e5–1e6.
6. Emptiness gate on the inflaton zero mode: |P_b| < sqrt(2D) L_b = 5585; no constraint on φ_b.
7. Two branches and nonsingularity: a bounce exists for |P_b| < P_max = 3467 at every φ_b; no selection. Sec. 3 makes P_b = 0 a result.
8. Canonical measures: flat in φ_b, p ≈ 1.17/N, cutoff dependent (confirmed).
9. Volume weighting: adds e^(3N); 2S_E + 3N has its minimum at N = 52 and grows beyond.
10. Anthropic lower bound on the size: none near the horizon, since a flat torus smaller than the horizon changes no local physics and observers scale as L_0³.
11. Many trapping points: a dense set has the same envelope e^(2S_E) (still 7%); sparse random points give at most 0.15%.
12. Thresholds of heavy species with monotonic mass: computed (sec. 5.3); no stable trap.
13. Swampland: trans-Planckian censorship gives N_post < 12–14 at this scale and excludes the model's inflation; a distance-conjecture tower enters through route 4.
14. A link between torus size and dark energy (infrared-cutoff bounds): the only kind of idea that could tie L_0 to today's horizon; outside the model, not pursued.

## 3. Route A: the wave function on (L, φ)

### 3.1 Equation
With x = ln L and the ordering L²p_L² → −∂_x², the constraint times 12L³ is

ψ_xx − 6ψ_φφ + 12[e^(6x)V(φ) − D e^(2x)]ψ = 0.

The minisuperspace metric is flat with light cone dφ/dx = ±√6. As x → −∞ the equation is free. A mode e^(iPφ) obeys u″ + [6P² + 12Ve^(6x) − 12De^(2x)]u = 0. For P ≠ 0 the inner region L < L_1 = |P|/sqrt(2D) is allowed, the barrier lies between L_1 and the bounce, and above P_max = 3467 there is no barrier.

### 3.2 Barrier filter (proved)
S_E(P) = ∫ sqrt(12DL² − 12VL⁶ − 6P²) dL/L. Near the inner turning point only the Casimir term matters; with w = sqrt(12D)e^x and ν = √6|P| the solutions are I_(±iν)(w) (growing) and K_(iν)(w) (decaying). A unit inner wave is Γ(1+iν)I_(iν)(w) up to a phase, and I_(iν) → e^w/sqrt(2πw). The growing solution therefore carries, relative to P = 0,

|Γ(1+i√6P)| = sqrt(πν/sinh πν) → sqrt(2πν) e^(−(π√6/2)|P|),

i.e. S_E(P) = S_E(0) − 3.848|P| + O(P²/X). The coefficient depends only on the minisuperspace metric and on ρ_C ∝ L⁻⁴.

### 3.3 Checks (computed, `s2_barrier_filter.py`)
- Quadrature at physical parameters: [S_E(P) − S_E(0)]/(−3.8476|P|) = 1.00000, 0.99997, 0.9983, 0.990, 0.966 at P = 0.1, 1, 51, 300, 1000.
- Mode equation, ln[A(P)/A(0)] against ln|Γ(1+i√6P)| at X = 60: −2.4758 vs −2.4808 (P = 1), −5.9619 vs −5.9818 (P = 2). The residual at P = 2 is 0.150, 0.060, 0.020 for X = 8, 20, 60, i.e. ∝ P²/X.
- 2D equation at X = 30, same random inner data, V(φ) modulated by 4%: the ratio of outer envelopes equals e^(S_E(φ)−S_E0) with rms deviation 0.016 on a swing of ±1.6.

### 3.4 Consequences
- **(a) Time symmetry of the inflaton is derived.** For inner data not exponentially tuned the outer state is the standing wave that decays into the barrier. Its momentum distribution is |c(P)|² πν/sinh πν, with half maximum at |P| = 0.283, so dφ/dt = 1.2e-4 h at the turn and the shift is 0.004 e-fold. The paper's minimal-variance packet (σ_P = 51) is not of this type; it is a state prepared at the turn.
- **(b) No localization.** A(φ) = e^(S_E(φ)) ∫dP c(P)|Γ(1+i√6P)|e^(iPφ), analytic for |Im φ| < 3.85. The kernel in the probability is (π/2)sech²(φ/2√6), full width 8.6 M. A feature of width δ costs e^(−3.85/δ): e^(−5500) for the window.
- **(c) Universal weight.** p(φ_b) ∝ e^(2S_E(φ_b)) f(φ_b) with f smooth, so p(N) ∝ N⁻¹e^(8402/N), α = 1.79, and P(readable | no circles) = 1 − e^(−αΔ) = 7.2% (6.2% and 9.1% for edges 1.021 and 1.039; 7.5% with the full weight). Given no circles, ln L_0 is exponential above the circle bound with scale 0.56.
- **(d) What the number is not.** Between N = 58.2 (one galaxy fits) and the circle bound the weight falls by e^(−21.4), so the state predicts circles. With e^(3N) the exponent rises by +9.4 over that range and keeps rising, so the far plateau wins. Neither reading supports an observable fossil.
- **(e) What would make it large.** α = 2S_E[(1/4)dlnV/dN − (3/4)dlnD/dN]. One half needs dlnD/dφ = −0.048 per M (for instance 1/g² ∝ e^(−0.34φ)) or D larger by 21. Then P(no circles) ~ e^(−170), so this explains nothing.

### 3.5 Objections
- **Sign.** The decaying sign needs one tuned condition per momentum (outgoing waves only), has one branch, and makes singular kinetic histories dominate bouncing ones by e^(2S_E). The theorem holds for either sign.
- **Planck-scale input.** The filter at |P| < 8 is set below the Planck length. What survives is the difference: between |P| ≈ 80 (L_1 = 10/M) and 1400 the suppression is e^(−5000), computed where the model is controlled. Structure finer than about 0.01 M (0.7 e-fold) is excluded robustly, and the slope of S_E(φ) accumulates near L_b. A ceiling near 10% follows without assumptions about L < 10/M.
- **Shape sector (serious).** In `s8_shape_regular.py` (volume plus one aspect mode, X = 30, κ_E = 19.32, coefficient capped at β = 0.6), inner data regular at L→0, including Gaussians of rms 0.05 and 0.01 on the cube, reach the turn with weight 1e-30 inside |β| < 0.1. A state read from L→0 contradicts A8, in line with the paper's remarks on capped fillings. The theorem is therefore a bound, not the model's state.

## 4. Route B: Casimir selection and the trap

### 4.1 Sensitivity (proved)
Under the barrier φ enters only through V and D: d(2S_E) = 2S_E[(3/4)dD/D − (1/4)dV/V] = 17945 dD/D − 104 dφ on the plateau. A relative change of D by 5.6e-5 changes the weight by e. Any dependence of the Casimir coefficient on the inflaton at the 1e-4 level reshapes the size distribution, and a sharp maximum of D selects φ_b.

### 4.2 Trap at an enhanced-symmetry point (computed, `casimir_massive.py`, `s4_trap.py`, `s6_wdw_trap.py`)
Model: n_F Weyl fermions, antiperiodic, mass m = g|φ − φ_0|. One-loop finite-volume functions with z = mL:
- AAA Weyl: F_F(z) = −(1/π²)Σ′(−1)^(n1+n2+n3) z²K_2(z|n|)/(2n²) = 0.39142 − 0.0638z² + …
- Periodic real scalar: F_B(z) = (1/2π²)Σ′z²K_2(z|n|)/(2n²) = 0.83754 − z/2 + 0.1129z² + …

V_eff = V − [D + n_F F_F(g|φ−φ_0|L)]/L⁴. A trap exists at the turn when n_F g > 0.0069.

**Selection by the wave function.** S_E(φ_0) = 12432 against 11966 (n_F = 4): the adiabatic enhancement is 2ΔS_E = 933 (3666 for n_F = 16), minus about 65 for the zero-point energy of the inflaton in the trap. It outweighs the plain plateau down to N = 9. The peak of e^(2S_E) is narrower than the trap ground state, so the state is that ground state. 2D Wheeler–DeWitt test (X = 200, coupling 30, δD/D = 0.05, two random inner data): identical outer profiles, centre offset 0.0000, variance 1.4e-4 against 1.2e-4 (harmonic ground state), ln enhancement 67.6 against 63.0 (harmonic estimate), weight within 5σ 0.99995. In a shallow trap (X = 30, zero-point/depth 0.86) the enhancement is 7.2 against 11.7 and the state is not confined. Rule A8 selects the same state (zero energy variance), so both readings agree here.

**Release** (time-symmetric start at the trap minimum; φ_0 chosen for y = 0.087):

| g | n_F | φ_0 | L_b | ω/h at turn | σ_φ | release ln(L/L_b) | σ_y |
|---|---|---|---|---|---|---|---|
| 0.1 | 4 | 5.5493 | 731.8 | 16 | 3.6e-3 | 2.02 | 0.068 |
| 0.3 | 4 | 5.5410 | 731.8 | 48 | 2.1e-3 | 2.10 | 0.068 |
| 1.0 | 4 | 5.5340 | 731.8 | 158 | 1.15e-3 | 2.33 | 0.085 |
| 0.3 | 16 | 5.5327 | 757.7 | 91 | 1.4e-3 | 2.47 | 0.042 |
| 1.0 | 16 | 5.5260 | 757.7 | 304 | 7.9e-4 | 2.72 | 0.055 |
| 3.0 | 16 | 5.5200 | 757.7 | 912 | 4.5e-4 | 3.01 | 0.075 |

σ_y² = A²σ_φ² + B²σ_P² for the trap ground state. A and B individually rotate with the oscillation phase (hundreds of radians), but the combination agrees to 1% between step sizes. The spread is small because the phase-space cell is mapped to the size at release, where the floor is 0.70(L_b/L_rel)^1.5; the values sit 2–10 times above that because release from a stiff trap is not adiabatic.

**Window.** σ_y = 0.042, 0.055, 0.068, 0.085 give P(readable and no circles) = 0.259, 0.226, 0.198, 0.169 (given no circles: 0.448, 0.390, 0.343, 0.296). Half of the maximum is kept for centres within a band of width 0.15–0.23 in y, i.e. φ_0 within ±1.3e-3 to ±2e-3.

### 4.3 Effect on the rest of the model
- D rises by 0.391 n_F: L_b +1.3% (n_F = 4) or +4.9% (16); N_C^eff +0.9 or +3.7; μ_b lower by the same fraction. This is the size of items already in the budgets (right-handed neutrinos +0.70).
- The species are heavy after inflation (m = gφ_0); the gate requires them in vacuum at the turn.
- Release comes 2–3 e-folds after the turn, before any torus mode leaves the Hubble radius (7.3), so the spectra are unchanged.

### 4.4 Objections
- φ_0 is a free Lagrangian parameter; the chance that it lies in the band is of order 1e-3. Fatal for explaining the window, not for fixing φ_b.
- For g above about 1e-3 the flat-space loop lifts the plateau unless it cancels (supersymmetric multiplet; on the AAA torus the Casimir part does not cancel). The bosonic partners add a cusp −z/2, rounded by their quartic term. Not computed; same order expected.
- Under volume weighting a plateau longer than N_0 + 290 (n_F = 4) or N_0 + 1150 (16) beats the trap.

## 5. Route C: the stationarity rule

### 5.1 Statement (proved)
For H_φ = P²/2m + mV_eff(φ), m = L_b³, and a real Gaussian of variance s about φ_b:

Var H = 1/(32m²s²) + F²s + k²s²/2 + k/(4m), with F = mV_eff′(φ_b), k = m|V_eff″|.

It increases with F² at every s, so the minimum over the centre is at F = 0, up to a negligible shift from the slow variation of k. On the benchmark F = mV′ > 0 everywhere: the minimum falls monotonically (1445 at φ = 5.58 to 0.16 at φ = 14, in the units of the table below) and the rule has no solution.

### 5.2 Scalaron with anomaly coupling (computed, `s5_stationary.py`; D′/D estimated)
If matter is minimally coupled in the Jordan frame of R + R², couplings at the turn are those at μ = e^(φ/√6)/L. The gauge zero-mode energy gives dQ/dlnμ = (2/3)[8.35(−0.01293) + 2.70(−0.00563)] = −0.082, so dlnD/dφ = +1.12e-3. The two-loop Casimir running is of the same order and not included; I take a range 0.5–3e-3.
- V_eff has a maximum where V′/V = D′/D: φ_s = 8.93, N_s = 1095.
- The energy variance has an interior minimum there: relative values 1323, 110, 12.5, 1, 10.5, 37 at φ = 5.58, 7.5, 8.5, 8.93, 9.5, 14.
- Natural state (width 0.065): σ_N = 58 (floor 14.5). N_s = 2452, 766, 408 for D′/D = 5e-4, 1.6e-3, 3e-3.
- Consequence for the rest: the matching scale at the turn becomes 38 μ_b = 1.3e17 GeV and the Higgs criterion must be re-evaluated there (not computed).

### 5.3 Heavy thresholds (computed, `s5b_threshold.py`)
A species of Jordan-frame mass m_J has z = m_J L e^(−φ/√6). The Casimir force toward lighter mass falls no faster than the plateau slope, so there is no stable minimum (none found), only one unstable stationary point at the lower edge of the step.
- 6 scalars + 6 Weyl: m_J = 0.0699 M = 1.70e17 GeV gives y = 0.087, natural spread 1.58 (floor 0.94).
- 24 + 24: m_J = 0.101 M = 2.46e17 GeV, spread 1.45.
- dy/dln m_J = 77–98. The barrier action rises above the step (12583 to 13390 at +3 M), so a regular state prefers the far side.

### 5.4 Z2 hilltop (computed)
Transfer of the growing mode on L = L_b sqrt(cosh 2ht): m_11 = 0.998, m_12 = 0.592; natural width 0.0308; growing amplitude 0.031.

N_post = (1/λ)[ln(φ_e/0.031) + 0.635 ± 1.111].

The observed tilt requires |η_top| ≤ 0.0175, i.e. λ ≤ 0.0174, so N_post ≥ 368 ± 64 (φ_e = 10). A spread of 0.05 would need λ ≥ 21.

## 6. Why no early-universe principle can aim at the window
- **Shift symmetry.** Every turning-point datum depends on φ_b only through e^(−aφ_b) = 0.0105, smoothly.
- **The barrier erases position information** (sec. 3).
- **The window is defined late.** Its location in N_post depends on d_LSS today and on reheating. Instant versus weak-decay reheating moves it by 5.4 e-folds (130 window widths), and 0.042 in ln L_0 corresponds to a factor 1.66 in the reheating energy density.
- **No anthropic edge near the horizon** exists for a flat torus.

A principle can at best make N_post a sharp function of Lagrangian parameters; landing in the window is then a coincidence of measure about 0.042 times the density.

## 7. Verdict and next calculations
- **For the paper.** "Nothing selects φ_b" can be sharpened to: regular states cannot localize φ_b (theorem), their conditional readability is 7%, and the plateau is the one zero mode without a stationary point.
- **N1.** D′/D for the anomaly-coupled scalaron: dQ/dlnμ from two DMC runs of the zero-mode energy at shifted couplings, plus the O(g²) correction to the AAA Casimir energy. Fixes N_s to about 20%.
- **N2.** Time-dependent Schrödinger equation for the inflaton zero mode in the opening trap (1D, to ln(L/L_b) = 4), with fermionic and bosonic species, matched to the classical transfer afterwards. Replaces the linear-response σ_y.
- **N3.** λ(μ) and the Higgs threshold at 1.3e17 GeV if 5.2 is adopted.

## 8. Files
Folder: `D:/0PhD/Perimeter/Research/2026/Directional_Null_Energy_Cosmology/00_HANDOFF/20261201_Claude_Restructure/research/SIZE_problem/fable/`
- `s1_background.py`: family, S_E, shape ensemble, priors
- `s2_barrier_filter.py`: S_E(P), mode equation, 2D factorization
- `casimir_massive.py`: F_B, F_F
- `s4_trap.py`: trap, release, response, barrier action
- `s5_stationary.py`: anomaly coupling, variance rule, hilltop
- `s5b_threshold.py`: heavy thresholds
- `s6_wdw_trap.py`: 2D Wheeler–DeWitt localization (arguments: X, coupling)
- `s7_summary_numbers.py`: window probabilities
- `s8_shape_regular.py`: shape-sector side check
- `run_log.txt`: all outputs

## Appendix: the agent's own summary

**Routes tried.** (1) Wave function on (L, φ), regular at L→0. (2) A rule for the centre: assumption A8 extended to the centre, which turns out to be stationarity of the finite-volume potential. (3) Inflaton sectors with a distinguished point: Z2 hilltop, anomaly-coupled scalaron, heavy thresholds, enhanced-symmetry point with a Casimir trap. (4) Dependence of the Casimir coefficient D on φ. Measures, volume weighting, anthropic bounds, Higgs link, emptiness gate and swampland bounds were checked and dismissed with numbers.

**Best results.**
- **Theorem (proved; computed in 1D and 2D).** The Casimir barrier filters the inflaton momentum by |Γ(1+i√6P)| ≈ exp(−3.85|P|). Regular states are therefore time symmetric at the turn (|P_b| < 0.3, 0.004 e-fold) and cannot localize φ_b below about 0.01 M; the window needs 7e-4 M, at a cost of e^(−5500). They carry the universal weight exp[2S_E(φ_b)], i.e. p(N) ∝ N⁻¹e^(8402/N), slope 1.79 per e-fold, giving P(readable | no circles) = 7.2% (6.2–9.1%). This is a ceiling: unconditionally the weight predicts circles (e^(−21)), and with volume weighting the far plateau wins. In a toy computation the same construction does not give a cube-centred shape, so it conflicts with A8.
- **Principle (proved).** Minimal energy variance extended to the centre requires d/dφ[V − D(φ)/L_b⁴] = 0, the rule the paper already uses for every other zero mode. The benchmark has no stationary point (φ_b → ∞). Computed predictions: anomaly-coupled scalaron N_post = 1095 ± 58 (D′/D = +1.1e-3 is estimated); Z2 hilltop N_post ≥ 368 ± 64 once the observed tilt is imposed. Both are unobservable.
- **Mechanism (computed).** The barrier weight is exp[2C·D^(3/4)V^(−1/4)], so δD/D = 5.6e-5 changes it by a factor e. A species massless at φ_0 (4–16 antiperiodic Weyl fermions, g = 0.1–3) traps the inflaton. The 2D Wheeler–DeWitt solution emerges in the trap ground state for any inner data, with an enhancement of e^(800–3500). The trap releases 2–3 e-folds after the turn with σ_N = 0.04–0.085 (0.935 without a trap). Then P(readable and no circles) = 0.17–0.26 (0.30–0.45 given no circles; the ceiling is 0.35), provided φ_0 sits within ±0.002 of a value between 5.52 and 5.55.

**Strongest objection.** The trap moves the free number from the initial condition to the Lagrangian. Nothing places φ_0 in the window, which is defined by today's horizon and the reheating history (instant versus weak decay shifts it by 130 window widths). It also needs a protected plateau, and under volume weighting a long plateau beats it. This is fatal as an explanation of the window, not as a mechanism that fixes φ_b.

**Bet.** Stationarity. The natural completions give a torus far beyond the horizon, and the benchmark statement should become a theorem with 7% as the ceiling.

**Next calculation.** (a) The scale dependence of D_eff: dQ/dlnμ of the zero-mode energy from two DMC runs, plus the O(g²) Casimir correction on the AAA torus; this fixes D′/D and hence N_s. (b) A 1D time-dependent Schrödinger solution of the release from the trap, with bosonic partners, to replace the linear-response σ_N.
