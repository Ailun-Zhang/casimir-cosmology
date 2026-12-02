<!-- Saved by the main session on 2026-12-01 from the final message of the Fable subagent (task ad29e085cc26c5af0), which could not write the file itself. Text unchanged except that XML escapes were decoded; the agent's summary is appended. -->

# E3 (independent derivation): the non-zero Higgs modes across the Hubble exit of the torus, and their effect on ξ_c

2026-12-01. Code: `04_calculations/code/20261201_restructure/E3_joint_modes_fable/` (Sec. 10). Results: this folder. Inputs used read-only: the production zero-mode chain `08_release/casimir-cosmology/higgs/zmlib/`, the run05 potential tables `04_calculations/results/20261015_claude_v12_writing/claims_run05/run01/xi_run05/tables/`, and the archived real-time runs `higgs/07_realtime_xi/expected/`. `E3_joint_modes/` was not read.
Units: field y = φ/h, time τ = ht, h = asymptotic Hubble rate of the turning solution, ħ = 1; ξ ≡ ξ_H(μ_b); α_s = 0.1180, M_h = 125.13 GeV; m_t = 172.6 GeV unless stated. "1L" is the prescription λ at 1/L frozen for τ > 7; "rg" is λ at μ = (φ² + h² + μ_L²)^{1/2}, i.e. λ(φ).

## 0. Result

1. **Criterion.** Once non-zero modes are outside the Hubble radius, the vacuum is lost when the coarse-grained field of any Hubble-size region leaves the basin of the origin of the homogeneous equation, not only when the mean field of the torus does. The zero-mode calculation is this criterion restricted to n = 0. The two agree until the lowest shell leaves the Hubble radius at τ_1 = 7.617 (7.27 e-folds after the turn; the torus edge equals the Hubble radius at τ_T = 5.779, 5.43 e-folds). The light-cone count of Hawking–Moss bubbles is its late-time limit. The only piece in neither calculation is the loss of zero-mode trajectories that linger at the top of the curvature barrier during the first e-folds after τ_1.
2. **Mechanism.** At the top of the barrier the mass squared of the radial non-zero modes is −24ξh². A mode that leaves the Hubble radius there is amplified at the rate s_+ = −3/2 + (9/4 + 24ξ)^{1/2} (0.48 at ξ = 0.07), the same rate at which the displacement of the zero mode from the top grows. The growing amplitudes form a Gaussian field C(x) on the torus with ⟨|C_n|²⟩ = F_ν²/(16π³|n|^{3+2s_+}). A zero-mode trajectory with margin c > 0 (bounded as a zero mode) loses a region iff max_x C(x) > c.
3. **Numbers at m_t = 172.6 GeV, ξ = 0.07.** The rms of C is 0.290h and E[max_x C] = 4.40 × 0.290h = 1.27h (all shells; Monte Carlo, extrapolated with the derived octave law). The zero-mode probability per unit unstable coordinate at the separatrix is 3.2×10⁻⁴ (1L) and 7.9×10⁻⁴ (rg). The additional loss is ΔP = 4.7×10⁻⁴ (1L) and 7.9×10⁻⁴ (rg; 8–10×10⁻⁴ over the ensembles), that is 0.06% and 0.09% of P_surv. The zero-mode loss at this ξ is 1.0% and 1.2%.
4. **Threshold.** ξ_c rises by **+0.0017(2)**: 0.0713 → 0.0729 (1L), 0.0762 → 0.0780 (rg); midpoint and half difference **0.0737(25) → 0.0754(25)**. The linear theory with every conservative choice gives the upper bound Δξ_c < 0.0022. The largest production variant, 0.0772, becomes 0.0790 on adding the shift, so **ξ_H ≳ 0.08 stands** with a margin of 0.001. At the P_1 = 1/2 point (m_t = 172.96 GeV) the shift is +0.0003, 0.1206(7) → 0.1209(7). At m_t = 172.2 GeV it is +0.006, 0.0346(40) → 0.0403(44), larger than the prescription band.
5. **"It can only raise ξ_c" is correct** (Sec. 3.3). The stated reason is not. For the trajectories that matter the modes grow for many e-folds at the slow rate s_+; 0.5% of the probability is in the concave region at τ_1, and 0.06–0.09% is lost.
6. **Status.** Formulation and escape criterion: derived (separate universes for a spectator, linear theory at the saddle). Spectrum: derived, checked against numerically integrated mode functions (3×10⁻⁵) and along actual near-critical trajectories (1–2%). Maximum of the field and zero-mode density: computed. Nonlinear and light-cone corrections: computed (−3% each, included). A lattice simulation is not needed at the precision of the papers; it is specified in Sec. 9.
7. **Side finding (Sec. 8).** The production classification of slow trajectories in the rg prescription uses the barrier of the 1L potential. It counts 9×10⁻⁵ (m_t = 172.6, ξ = 0.07) to 5×10⁻³ (m_t = 172.2, ξ = 0.03) of runaway probability as surviving. Effect on ξ_c^{rg}: +0.0001 at 172.6 GeV, +0.0017 at 172.2 GeV.

**Sentence recommended for both papers** (replacing "The joint evolution … is not simulated; … so it can only raise ξ_c"):

> Non-zero modes that leave the Hubble radius while the zero mode lingers at the top of the curvature barrier grow at the same rate as its displacement from the top, and a region of the torus is lost when its local field, not only the mean, crosses the barrier. This removes a further (5–9)×10⁻⁴ of the probability at ξ_H = 0.07 and raises ξ_c by 0.002, from 0.074 to 0.075; the condition ξ_H ≳ 0.08, which includes all prescription variants, is unchanged.

## 1. Baseline reproduced

`e3_quantum.py` repeats the production quantum stage (`hr_part2.run_one` with the `rt_quick` seed rule) and stores what the production run only sums over: the p-cell Wigner weights and the Madelung ensemble at τ_sw = 6.0 and 6.5. Eighteen runs were made:

- m_t = 172.6: ξ = 0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 1/6
- m_t = 172.2: ξ = 0.03, 0.04, 0.05, 1/6
- m_t = 172.96: ξ = 0.11, 0.12, 0.13, 1/6

P_surv, P_surv_rg and P_surv_mad agree with the archived `p2_main_*.json` to ≤ 2.4×10⁻¹³ (`log_quantum_[A-D].txt`). The zero-mode thresholds recomputed from them (1L / rg) are the archived ones: 0.07125 / 0.07624 (172.6), 0.03062 / 0.03865 (172.2), 0.11990 / 0.12128 (172.96).

## 2. Formulation

### 2.1 Background, modes, exit times

The torus has comoving coordinates x ∈ [0, L_b)³, L = L_b(cosh 2τ)^{1/2}, hL_b = 0.00437243, H = h tanh 2τ, and R = 12h² at all times. The radial Higgs field (Φ†Φ = φ²/2, unitary gauge) is periodic:

    φ(x, t) = φ_0(t) + Σ_{n≠0} φ_n(t) exp(2πi n·x/L_b),   φ_{−n} = φ_n*

The physical momentum is 2π|n|/L; in units of h, q_n(τ) = 2π|n|/(hL). The shells |n|² = 1, 2, 3, 4, 5, 6, 8, 9 hold 6, 12, 8, 6, 24, 24, 12, 30 modes.

| event | condition | τ | e-folds after the turn |
|---|---|---|---|
| torus edge = Hubble radius | hL = 1 | τ_T = 5.779 | 5.43 |
| quantum–classical switch of the production chain | — | 6.0 | 5.65 |
| lowest shell leaves the Hubble radius | q_1 = 1 | τ_1 = 7.617 | 7.27 |
| shell \|n\| leaves | q_n = 1 | τ_1 + ln\|n\| | 7.963, 8.166, 8.310 for \|n\|² = 2, 3, 4; 9.003 for \|n\| = 4 |

For τ ≥ 5 the scale factor is exponential to 10⁻⁹, so the geometry is de Sitter with Hubble rate h. Between τ_T and τ_1 (ln 2π = 1.84 e-folds) the torus is larger than the Hubble radius but carries no fluctuation outside it.

### 2.2 Equations of the non-zero modes and their effective mass

With χ = aφ and conformal time in units of L_b, the action of the report [Eq. (rb-Lchi)] gives for mode n in the background r_0 = Lφ_0 = hL y_0

    χ_n'' + [ (2πn)² − 2(1 − 6ξ)(hL)² + 3λ r_0² + δ_g ] χ_n = 0

or, for y_n = φ_n/h in cosmic time (the form used below),

    y_n'' + 3 tanh(2τ) y_n' + [ q_n(τ)² + m²(τ) ] y_n = 0
    m² = V''(y_0)/h² = 12ξ + 3λ y_0² + (running terms) + δ_g/(hL)²

- **Curvature term.** R = 12h² along the whole turning solution, so the mass term is 12ξh², not 12ξH².
- **Quartic term.** 3λy_0² < 0. The mode is tachyonic for y_0 > y_b/√3, where y_b = (12ξ/|λ|)^{1/2} is the top of the curvature barrier; at the top m² = −24ξ ≡ −κ. In the rg prescription V'' is evaluated numerically: at ξ = 0.07, y_b = 9.90 and κ = 1.733, against 12.08 and 1.680 for 1L.
- **Gauge-induced confinement.** The linear term σ_0 r of the zero-mode potential is the zero-point energy of the constant gauge modes, whose frequencies are g/2 times the root of the volume average of φ². For a non-uniform field ⟨φ²⟩ = φ_0² + Σ_n|φ_n|². The same energy therefore gives every non-zero mode the mass squared δ_g = σ_0/r_0 in conformal units, that is δm² = σ_0h²/(M y_0) with M = (hL)³. It never exceeds 3% of the gradient term [σ_0/(r_0(2π)²) = 0.033/r_0]. At the exit of the lowest shell (M = (2π)³ = 248, y_0 = 12) it is 4×10⁻⁴h², against κh² = 1.7h². The constant gauge modes also shift the momenta of the non-zero modes (holonomy) by 0.013/r_0 in k², which averages to a second-order effect. So the confinement that holds the zero mode does act on the non-zero modes, but only as a sub-percent correction that redshifts away as (hL)⁻³. After τ ≈ 6 they feel the curvature term and the quartic only.
- **Other components.** In unitary gauge the remaining three components are the longitudinal W and Z, with mass ≈ 3h at the top of the barrier (m² ≈ 7–10h² > 9h²/4). They are not amplified outside the Hubble radius. Their vacuum fluctuations, like those of the top quark, enter through λ(μ).

Vacuum normalisation. The Lagrangian of the modes is M Σ_n[|y_n'|²/2 − (q_n² + m²)|y_n|²/2] with the same M = (hL)³ as the zero mode, so ⟨|y_n|²⟩ = |u_n|² with M(u u'* − u* u') = i. For constant m² in de Sitter:

    u_n = (√π/2) q^{3/2} H_ν^{(1)}(q) / (2π|n|)^{3/2},   ν² = 9/4 − m²
    |u_n|² → F_ν² q^{3−2ν} / (16π³|n|³)  (q → 0),   F_ν = 2^{ν−3/2} Γ(ν)/Γ(3/2)          (1)

The numerical integrator (`e3_modes.integrate_mode`, WKB start at q = 30) reproduces (1) to 3×10⁻⁵.

### 2.3 Initial state

At the turn the conformal-frame frequency of mode n differs from 2π|n| by (hL_b)²/(2π)² ~ 10⁻⁶. The vacuum of the empty turning point is therefore the conformal vacuum, and the modes follow it adiabatically until q_n ~ 1. They arrive at horizon exit in the Bunch–Davies state of the de Sitter stage (corrections ≤ 10⁻⁴). Before exit they are the "non-zero modes in their ground state" of the finite-volume matching, which is how the zero-mode calculation already contains them.

## 3. What "the vacuum is lost" means, and how the two descriptions join

### 3.1 Separate universes

The Higgs is a spectator: at the top of the barrier its energy density is 36ξ²h⁴/|λ| ≈ 31h⁴, which is 4×10⁻¹⁰ of 3M_P²h². In a fixed de Sitter background the field coarse-grained over a region larger than the Hubble radius obeys the homogeneous equation up to gradient terms of relative order q²:

    Y'' + 3Y' + V'(Y) = 0,   Y = Y(x, τ)                                              (2)

Every such region carries its own pair (Y, Y') and evolves like a zero mode with different initial data. Let 𝔅(τ) be the basin of the origin of (2) in the (y, y') plane.

- A region is lost iff (Y, Y')(x) leaves 𝔅. This is the criterion of the inflationary analyses (a region that runs away becomes a crunching domain whose wall later sweeps the rest), applied before the field has relaxed.
- The zero-mode calculation asks whether the spatial mean (y_0, y_0') is in 𝔅. Until τ_1 there is no fluctuation outside the Hubble radius and Y(x) ≡ y_0, so the two criteria are the same statement.
- After τ_1, Y(x) = y_0 + δ(x) with δ the sum of the modes that have left the Hubble radius, and the loss is P[∃x: Y(x) ∉ 𝔅].

### 3.2 Three contributions, none counted twice

    P_loss = P[(y_0, y_0') ∉ 𝔅]                           zero-mode calculation (n = 0, all times)
           + P[(y_0, y_0') ∈ 𝔅 near ∂𝔅, ∃x: Y(x) ∉ 𝔅]      this note: ΔP
           + P[(y_0, y_0') deep in 𝔅, ∃x: Y(x) ∉ 𝔅]        Hawking–Moss light-cone count

The zero mode is the mode n = 0. A non-zero mode is counted in the matching (and in λ(μ)) while it is inside the Hubble radius, and in δ(x) once it is outside.

The third term needs a fluctuation of many standard deviations. At ξ = 0.07 the modes outside the Hubble radius have rms 0.13–0.19h (Sec. 5.1), and at τ_1 the barrier is 6h away from the 99% quantile of the zero-mode distribution. The rate is e^{−B} with B = 96π²ξ²/|λ| ≈ 800. This is the count of D127, dominated by the last e-folds of inflation, when the displacement of the zero mode has decayed as a^{−(3/2−ν)} (ν² = 9/4 − 12ξ; a factor e^{−0.31N} at ξ = 0.07) and the field is in de Sitter equilibrium.

The second term is not exponentially small. It is the product of the zero-mode density at the separatrix and the width over which the non-zero modes smear the separatrix. It is the only term that neither calculation contains. The estimate of D111 (kicks of h/2π per e-fold against the width of the zero mode) compared the fluctuations with the bulk of the distribution; the relevant comparison is at the separatrix.

### 3.3 The sign of the effect

Near ∂𝔅 membership is decided by the sign of a linear functional ℓ (the unstable coordinate, Sec. 4.1): ℓ(Y(x)) = ℓ(y_0) + ℓ(δ(x)). Because δ has zero spatial mean, max_x ℓ(δ) ≥ 0. Hence ℓ(y_0) > 0 implies that some region has ℓ(Y) > 0. Every zero-mode trajectory that runs away loses a region, and a bounded one may. With the criterion "any lost region is fatal", the joint survival is never larger than the zero-mode survival, and ξ_c can only rise.

Two corrections do not change this.

- The mean of the nonlinear force differs from the force at the mean by −3|λ|y_b⟨δ²⟩. This moves the mean outward by about 0.01h (3×10⁻⁶ in probability).
- With the light-cone criterion a lost region is fatal only for the observers who see it (Sec. 6.4). This reduces ΔP by 3% and cannot turn it negative, because a zero mode beyond the separatrix loses more than half of the torus.

### 3.4 Stochastic form and its two limits

The coarse-grained field with window q < ε obeys the phase-space Langevin equations

    dY  = Y' dτ + Σ_{n: q_n = ε} [u_n(τ) α_n e^{2πi n·x} + c.c.]
    dY' = [−3Y' − V'(Y)] dτ + Σ_{n: q_n = ε} [u_n'(τ) α_n e^{2πi n·x} + c.c.]          (3)

with α_n unit complex Gaussians and u_n the mode function on the local background. On the torus the kicks are discrete: none before τ_1 + ln(1/ε), six modes then, twelve after another 0.35 e-folds, and so on.

- **Early limit.** Before the first kick, (3) is the zero-mode equation with the Wigner function as initial distribution.
- **Late limit.** When the shells are dense the kicks become white noise with ⟨dY²⟩ = 4π|n|³|u_n|² dN → F_ν²ε^{3−2ν} dN/4π², which is (h/2π)² dN for a light field. In the overdamped limit the Fokker–Planck equation of (3) is ∂_N P = ∂_y(V'P/3) + ∂_y²P/8π², with stationary solution exp(−8π²V/3h⁴) and escape rate e^{−B}, B = 8π²ΔV/3h⁴. This is the Hawking–Moss rate of the papers.

Equation (3) is solved here in two ways: exactly in the linear regime at the saddle, where the field of kicks is Gaussian (Secs. 4–5), and with nonlinear drift and background-dependent kicks (Sec. 6.2).

## 4. Linear theory at the saddle

### 4.1 Saddle, unstable coordinate, margin

For τ ≥ 7 (1L) or 8 (rg) the homogeneous flow is autonomous. Its saddle is the top of the barrier, (y_b, 0), with κ = −V''(y_b) and exponents s_± = −3/2 ± (9/4 + κ)^{1/2}. With D = y − y_b,

    c = [(s_+ + 3) D + y'] / (2s_+ + 3)                                               (4)

is the unstable coordinate: c e^{−s_+τ} is conserved by the linearised flow, c < 0 returns to the well, and c > 0 runs away. The stable direction contracts as e^{−3.48τ} (ξ = 0.07), so every trajectory that is near the separatrix at τ = 6 sits at the saddle by τ ≈ 7.5 and then leaves it slowly along the unstable manifold.

The margin of a zero-mode trajectory is c_i ≡ −c(τ_m) e^{−s_+(τ_m − τ_1)}, referred to τ_1. A bisection in the shift along (1, s_+) with the full nonlinear classification gives the same margins (rms difference 4×10⁻⁴ at τ_m = 8, 1.5×10⁻³ at 7.6).

### 4.2 The field of growing amplitudes

A near-critical zero mode sits at the top from τ ≈ 7 on, so the modes cross the Hubble radius with m² = −κ. By (1) with ν = s_+ + 3/2, a mode outside the Hubble radius is y_n → C_n e^{s_+(τ − τ_1)} in the direction (1, s_+), with

    ⟨|C_n|²⟩ = F_ν² / (16π³ |n|^{3+2s_+})
    σ_ref² = Σ_{n≠0} ⟨|C_n|²⟩ = F_ν² Z_3(3 + 2s_+) / 16π³                             (5)

where Z_3(p) = Σ'_{n∈ℤ³}|n|^{−p} (Z_3(4) = 16.532). The amplitude is |n|^{−3/2} at exit and loses a further |n|^{−s_+} because shell |n| starts to grow ln|n| e-folds after the first. C(x) = Σ C_n e^{2πi n·x} is a Gaussian field whose increments scale as |x − x'|^{s_+}; it is as rough as a random walk when s_+ ≈ 1/2.

| ξ | 12ξ | ν bulk | 3/2−ν | F bulk | κ | s_+ | F_ν top | Z_3(3+2s_+) | σ_ref/h |
|---|---|---|---|---|---|---|---|---|---|
| 0.02 | 0.24 | 1.418 | 0.082 | 0.945 | 0.48 | 0.152 | 1.129 | 45.13 | 0.341 |
| 0.04 | 0.48 | 1.330 | 0.170 | 0.896 | 0.96 | 0.292 | 1.283 | 25.45 | 0.291 |
| 0.06 | 0.72 | 1.237 | 0.263 | 0.855 | 1.44 | 0.421 | 1.464 | 18.87 | 0.286 |
| 0.07 | 0.84 | 1.187 | 0.313 | 0.837 | 1.68 | 0.482 | 1.565 | 16.99 | 0.290 |
| 0.074 | 0.888 | 1.167 | 0.333 | 0.831 | 1.776 | 0.507 | 1.607 | 16.37 | 0.292 |
| 0.08 | 0.96 | 1.136 | 0.364 | 0.822 | 1.92 | 0.542 | 1.673 | 15.57 | 0.296 |
| 0.10 | 1.20 | 1.025 | 0.475 | 0.801 | 2.40 | 0.656 | 1.915 | 13.58 | 0.317 |
| 0.12 | 1.44 | 0.900 | 0.600 | 0.796 | 2.88 | 0.765 | 2.191 | 12.25 | 0.344 |
| 1/6 | 2.00 | 0.500 | 1.000 | 1.000 | 4.00 | 1.000 | 3.000 | 10.38 | 0.434 |

"Bulk" is a zero mode near the origin (m² = 12ξ): there the modes are not amplified (F < 1) and decay as a^{−(3/2−ν)} after exit; for ξ = 1/6 they stay in the conformal vacuum. "Top" is a zero mode at the top of the barrier (pure-quartic values; `modes_tables.json`).

### 4.3 Escape criterion and the formula for ΔP

The region at x has unstable coordinate [−c_i + C(x)] e^{s_+(τ − τ_1)}. Its fate is the sign of −c_i + C(x), for two reasons.

- Once the local displacement is a few h, the shells still to come add only 0.25h rms in total [F_ν/(2π(2s_+)^{1/2})] and cannot reverse it.
- Because the instability is slow (s_+ < 1), a region with a small positive excess is far larger than the Hubble radius by the time it becomes nonlinear, so gradients cannot pull it back.

The flow near the top is order-preserving (V'' < 0), so the region that escapes first is the one at the maximum of C. Hence

    ΔP = Σ_i w_i Prob[ max_x C(x) > c_i ],   sum over zero-mode trajectories with c_i > 0     (6)
       ≈ ρ_sep E[max_x C]   when the density ρ_sep of weight per unit c is uniform over the band

All shells count. A region that is 0.9h below the top when shell |n| leaves the Hubble radius is still in the linear regime, and at every later octave the best sub-region is again about that far from the top (the problem is self-similar). The series of gains converges geometrically but is not cut off physically.

### 4.4 The maximum of the field

`e3_maxfield.py` synthesises C(x) by FFT with the shells |n| ≤ K on grids of 4K points per edge. The same random numbers are used for K = 8, 16, 32 (250 realisations) and for 16, 32, 64 (16 realisations). In units of σ_ref:

| p = 3+2s_+ | s_+ | E[max] K=8 | K=16 | K=32 | gain 8→16 | gain 16→32 | ratio | 2^{−s_+} | K→∞ | std |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.30 | 0.150 | 2.561 | 3.111 | 3.602(20) | 0.550 | 0.492 | 0.895 | 0.901 | 8.09 | 0.32 |
| 3.65 | 0.325 | 3.064 | 3.532 | 3.904(26) | 0.468 | 0.372 | 0.795 | 0.798 | 5.38 | 0.41 |
| 4.00 | 0.500 | 3.155 | 3.498 | 3.741(29) | 0.343 | 0.243 | 0.710 | 0.707 | 4.33 | 0.45 |
| 4.50 | 0.750 | 3.076 | 3.272 | 3.391(31) | 0.196 | 0.119 | 0.606 | 0.595 | 3.57 | 0.49 |
| 5.00 | 1.000 | 2.935 | 3.043 | 3.099(33) | 0.108 | 0.056 | 0.520 | 0.500 | 3.16 | 0.51 |

Each octave of shells adds an independent field of rms ∝ K^{−s_+} whose correlation length matches the size of the region where the previous field is within that rms of its maximum. The gain per octave therefore falls by 2^{−s_+}. The measured ratios confirm this at all five exponents. The two-octave gains 16→64 of the second run, 0.925(37), 0.421(22), 0.188(14) for p = 3.3, 4.0, 4.5, agree with the predicted 0.935, 0.415, 0.190.

The limit is E[max_∞] = E[max_32] + gain(16→32) r/(1 − r), with r = 2^{−s_+}. This extrapolation also removes the bias of taking the maximum on a grid. At ξ = 0.07: M_∞ = 4.40 (1L) and 4.35 (rg), so E[max_x C] = 1.27h. The first shell alone would give 0.37h, and the shells with |n| ≤ 8 give 0.91h.

## 5. Numbers

### 5.1 The zero mode against the barrier and against the fluctuations

Madelung ensemble (positive weights) of the trajectories that are bounded as zero modes, 1L prescription (`e3_tables.py`, `tables_zero_vs_modes.json`). "rms" is the rms of the modes with q < 1, computed with the exact mode functions, for a bulk background and for a background at the top. "Concave" is the weight with y > y_top/√3 (V'' < 0).

| ξ | τ | y_50 | y_99 | y_99.9 | barrier top | modes out | rms bulk | rms at top | weight concave | (top − y_99.9)/rms bulk |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.04 | 6.0 | 2.93 | 8.05 | 8.87 | 8.48 | 0 | — | — | 1.1×10⁻¹ | — |
| | 7.617 | 2.13 | 7.62 | 8.89 | 9.11 | 6 | 0.142 | 0.190 | 4.4×10⁻² | 2 |
| | 9.0 | 1.71 | 7.10 | 8.79 | 9.13 | 250 | 0.188 | 0.369 | 2.6×10⁻² | 2 |
| | 11.0 | 1.23 | 6.13 | 8.54 | 9.13 | 1.1×10⁵ | 0.230 | 0.747 | 1.4×10⁻² | 3 |
| 0.07 | 6.0 | 2.43 | 7.59 | 10.77 | 10.88 | 0 | — | — | 1.9×10⁻² | — |
| | 7.617 | 1.36 | 5.52 | 10.12 | 12.06 | 6 | 0.133 | 0.224 | 4.1×10⁻³ | 15 |
| | 9.0 | 0.88 | 3.93 | 8.85 | 12.08 | 250 | 0.162 | 0.531 | 1.8×10⁻³ | 20 |
| | 11.0 | 0.47 | 2.23 | 6.41 | 12.08 | 1.1×10⁵ | 0.184 | 1.471 | 6.7×10⁻⁴ | 31 |
| 0.08 | 7.617 | 1.16 | 4.48 | 9.43 | 12.90 | 6 | 0.130 | 0.237 | 1.9×10⁻³ | 27 |
| | 9.0 | 0.70 | 2.89 | 7.41 | 12.91 | 250 | 0.154 | 0.601 | 8.3×10⁻⁴ | 36 |
| 0.10 | 7.617 | 0.84 | 2.78 | 6.70 | 14.43 | 6 | 0.125 | 0.266 | 4.8×10⁻⁴ | 62 |
| 1/6 | 7.617 | 0.25 | 0.56 | 0.74 | 18.63 | 6 | 0.110 | 0.397 | 9.1×10⁻⁶ | 163 |

For the bulk of the distribution the fluctuations are irrelevant at every time: the rms is ≤ 0.19h, against a distance of 15 rms or more from the 99.9% quantile to the barrier for ξ ≥ 0.07, and it saturates at the de Sitter value. In a background that stays at the top the fluctuations grow without bound; only the weight that actually stays there matters. At ξ = 0.07 and τ_1, 0.5% of the surviving probability is in the concave region, and it drains into the well within a few e-folds.

### 5.2 Additional loss at m_t = 172.6 GeV

`e3_joint.py`, variant `best`: the Wigner cells of τ_sw = 6, each spread uniformly over its rectangle, are evolved with the production equation to τ_m = 7.6. Margins come from (4) and ΔP from (6) with the distribution of the maximum ("ΔP linear"); the nonlinear and light-cone corrections of Sec. 6 are then applied ("ΔP best"). ρ_sep is the weight per unit c within |c| < 0.5 of the separatrix. Loss = 1 − P/P(1/6).

| ξ | presc. | y_b | s_+ | σ_ref | E[max] | ρ_sep | P_surv zero mode | loss zero | ΔP linear | ΔP best | loss joint |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.04 | 1L | 9.13 | 0.292 | 0.291 | 1.645 | 3.9×10⁻³ | 0.813080 | 3.54% | 9.37×10⁻³ | 8.62×10⁻³ | 4.57% |
| 0.06 | 1L | 11.18 | 0.421 | 0.286 | 1.348 | 7.0×10⁻⁴ | 0.830529 | 1.47% | 1.18×10⁻³ | 1.10×10⁻³ | 1.61% |
| 0.07 | 1L | 12.08 | 0.482 | 0.290 | 1.275 | 3.2×10⁻⁴ | 0.834229 | 1.04% | 4.99×10⁻⁴ | 4.68×10⁻⁴ | 1.09% |
| 0.08 | 1L | 12.91 | 0.542 | 0.296 | 1.235 | 1.5×10⁻⁴ | 0.836616 | 0.75% | 2.16×10⁻⁴ | 2.04×10⁻⁴ | 0.78% |
| 0.09 | 1L | 13.69 | 0.600 | 0.306 | 1.212 | 8.0×10⁻⁵ | 0.838221 | 0.56% | 1.04×10⁻⁴ | 9.5×10⁻⁵ | 0.57% |
| 0.10 | 1L | 14.43 | 0.656 | 0.317 | 1.203 | 3.8×10⁻⁵ | 0.839368 | 0.43% | 5.3×10⁻⁵ | 5.0×10⁻⁵ | 0.43% |
| 1/6 | 1L | 18.63 | 1.000 | 0.434 | 1.369 | 5×10⁻⁷ | 0.842957 | 0 | 1.0×10⁻⁶ | 1.0×10⁻⁶ | 0 |
| 0.04 | rg | 7.55 | 0.301 | 0.290 | 1.616 | 8.1×10⁻³ | 0.800457 | 5.04% | 2.06×10⁻² | 1.88×10⁻² | 7.27% |
| 0.06 | rg | 9.19 | 0.433 | 0.286 | 1.331 | 1.3×10⁻³ | 0.827460 | 1.84% | 2.75×10⁻³ | 2.62×10⁻³ | 2.15% |
| 0.07 | rg | 9.90 | 0.496 | 0.291 | 1.264 | 7.9×10⁻⁴ | 0.832568 | 1.23% | 8.72×10⁻⁴ | 7.89×10⁻⁴ | 1.33% |
| 0.08 | rg | 10.56 | 0.557 | 0.299 | 1.228 | 2.4×10⁻⁴ | 0.835691 | 0.86% | 4.90×10⁻⁴ | 4.69×10⁻⁴ | 0.92% |
| 0.09 | rg | 11.18 | 0.616 | 0.309 | 1.208 | 1.0×10⁻⁴ | 0.837685 | 0.62% | 2.17×10⁻⁴ | 1.98×10⁻⁴ | 0.65% |
| 0.10 | rg | 11.77 | 0.673 | 0.321 | 1.202 | 5.6×10⁻⁵ | 0.839072 | 0.46% | 1.04×10⁻⁴ | 9.8×10⁻⁵ | 0.47% |
| 1/6 | rg | 15.09 | 1.023 | 0.445 | 1.392 | 1×10⁻⁶ | 0.842948 | 0 | 1.4×10⁻⁶ | 1.4×10⁻⁶ | 0 |

The band of lost trajectories is 1.2–1.3h wide for 0.06 ≤ ξ ≤ 0.12, because the rise of σ_ref with ξ offsets the fall of M_∞. ΔP follows the density at the separatrix, which falls by a factor of two per 0.01 in ξ. The conformal reference P(1/6) does not change.

With τ_m = 8.0 and the linear theory for all ten ξ (`joint_mt172.60_main.json`, `E3_dP_table.csv`), ΔP (1L / rg) is 0.21 / 0.35 at ξ = 0.02, 1.5×10⁻⁵ / 2.3×10⁻⁵ at 0.12, and 4.7×10⁻⁶ / 8.2×10⁻⁶ at 0.14. At ξ = 0.02 the band (2.7h) is 40–50% of the distance to the barrier and outside the linear regime. That number shows only that there the non-zero modes at least double the loss, which is the regime of the inflationary bound.

### 5.3 Threshold

Production recipe: linear interpolation of P(ξ)/P(1/6) to 0.99 on the production ξ grid. m_t = 172.6 GeV.

| variant | ξ_c zero mode 1L / rg | ξ_c joint 1L / rg | shift 1L / rg |
|---|---|---|---|
| **best: Wigner τ_sw = 6, τ_m = 7.6, nonlinear + light cone** | 0.07125 / 0.07624 | **0.07289 / 0.07795** | **+0.00164 / +0.00171** |
| same, Madelung ensemble | 0.07120 / 0.07636 | 0.07285 / 0.07801 | +0.00165 / +0.00165 |
| same, Wigner τ_sw = 6.5 | 0.07128 / 0.07567 | 0.07298 / 0.07744 | +0.00170 / +0.00177 |
| linear, any region, τ_m = 7.6 | 0.07125 / 0.07624 | 0.07298 / 0.07805 | +0.00173 / +0.00180 |
| linear, any region, τ_m = 8.0 | 0.07125 / 0.07624 | 0.07304 / 0.07811 | +0.00179 / +0.00187 |
| linear, any region, τ_m = 8.0, τ_sw = 6.5 | 0.07128 / 0.07567 | 0.07315 / 0.07763 | +0.00186 / +0.00197 |
| linear, any region, τ_m = 8.0, Madelung | 0.07120 / 0.07636 | 0.07301 / 0.07819 | +0.00181 / +0.00183 |
| linear, any region, τ_m = 9.0 | 0.07125 / 0.07624 | 0.07325 / 0.07840 | +0.00200 / +0.00215 |

Midpoint and half difference of the two prescriptions: 0.0737(25) → **0.0754(25)**, a shift of +0.0017. The rise with τ_m in the linear rows is the quadratic nonlinearity at the saddle (Sec. 6.2): extrapolating the zero-mode margin linearly back from a later time underestimates it. The production spread over all variants, 0.0711–0.0772, becomes 0.0728–0.0790 on adding the shift; the τ_sw = 5.5 variants were not rerun.

### 5.4 Other top masses (variant `best`)

| m_t [GeV] | P_1 | ξ_c zero mode (mid ± half) [1L / rg] | ξ_c joint [1L / rg] | shift | linear, any region |
|---|---|---|---|---|---|
| 172.20 | 0.985 | 0.0346(40) [0.03062 / 0.03865] | 0.0403(44) [0.03595 / 0.04466] | +0.0057 | +0.0061 |
| 172.60 | 0.843 | 0.0737(25) [0.07125 / 0.07624] | 0.0754(25) [0.07289 / 0.07795] | +0.0017 | +0.0018 |
| 172.96 | 0.500 | 0.1206(7) [0.11990 / 0.12128] | 0.1209(7) [0.12024 / 0.12162] | +0.0003 | +0.0004 |

The shift grows toward small ξ for two reasons. The instability at the top is slower (s_+ = 0.22–0.37 for ξ = 0.03–0.05), so more shells contribute (M_∞ = 5.0–6.4). And the 1% tolerance is reached where the density at the separatrix is high.

At m_t = 172.2 GeV the result is less precise: the band is 1.4–2.0h against y_b = 7.8–13.6, the nonlinear and light-cone corrections together are −6% to −17%, and the cascade ratio was extrapolated from K = 4 and 8 only. The shift there is +0.006(1). With the corrected rg baseline of Sec. 8 the joint value at 172.2 GeV is 0.0409(50).

## 6. Corrections and checks

### 6.1 History of the lowest shells

The spectrum (5) assumes m² = −κ from deep inside the Hubble radius. `e3_joint.py shells` integrates the mode equation along actual zero-mode trajectories (m²(τ) from the production force for τ = 6 to 8, then the top). For trajectories within |c| < 0.1 of the separatrix, the growing amplitudes of the shells |n|² = 1…6 relative to (5) are:

- 1L: 0.984, 0.987, 0.986, 0.997, 0.996, 0.995
- rg: 0.977, 1.002, 0.997, 0.995, 1.000, 1.001

This is −0.9% in σ_ref² and is not applied. Along trajectories up to |c| = 1.5 the factors are 0.75–0.89, because those recede from the top while the shells cross. That belongs to the nonlinear treatment below.

### 6.2 Nonlinear treatment

Away from the saddle the drift is D' = s_+D + a_2D² + …, with a_2 = |λ|y_b/(s_+ + 1) (0.047 at ξ = 0.07, 1L): a region below the top recedes more slowly than linearly. After the fast contraction every near-critical region moves on the unstable manifold, one trajectory D_u(t) up to a shift in time. Define Ψ by Ψ(D_u(t)) = ∓e^{s_+t}. Then Ψ e^{−s_+(τ−τ_1)} is conserved by the nonlinear flow, and Ψ = D + O(D²).

A mode that leaves the Hubble radius when the local background is at D_exit changes the local Ψ by E(D_exit) times its linear value, with

    E = s_+ |Ψ(D_exit)| |u_n / D_bg'|_{late} 4π^{3/2}|n|^{3/2}/F_ν

where u_n is integrated through horizon exit on the moving background. (Late superhorizon perturbations of a trajectory on the unstable manifold are time shifts, so u_n/D_bg' is constant.) From `e3_cascade.py table`, ξ = 0.07, 1L:

| D | −0.25 | −0.5 | −0.75 | −1.0 | −1.25 | −1.5 | −2.0 | +0.5 | +1.0 |
|---|---|---|---|---|---|---|---|---|---|
| Ψ(D) | −0.256 | −0.526 | −0.809 | −1.107 | −1.422 | −1.755 | −2.479 | 0.477 | 0.911 |

| D_exit | −0.34 | −0.48 | −0.66 | −0.83 | −0.99 | −1.15 | −1.39 | +0.53 | +0.99 |
|---|---|---|---|---|---|---|---|---|---|
| E | 1.035 | 1.050 | 1.071 | 1.092 | 1.114 | 1.136 | 1.169 | 0.952 | 0.915 |

Two effects on the noise nearly cancel: weaker amplification below the top, and a larger effect of a kick on Ψ. E exceeds 1 by about as much as Ψ exceeds D.

The escape problem is then a cascade in Ψ. Shells are taken in order of |n|: Ψ(x) → Ψ(x) + E(D_exit(x)) C_shell(x), with D_exit from Ψ(x)|n|^{s_+}. A region is lost iff max_x Ψ > 0 at the end. For each noise realisation the threshold |Ψ_0*| of the zero mode is compared with the linear max_x C of the same random numbers (`e3_cascade.py mc`):

| ⟨\|Ψ_0*\|/max C⟩ | K = 4 | K = 8 | K = 16 | K = 32 | K → ∞ |
|---|---|---|---|---|---|
| ξ = 0.07, 1L | 1.0610(16) | 1.0751(13) | 1.0845(13) | 1.093(4) | 1.103 |
| ξ = 0.07, quartic with the rg barrier | 1.0758(20) | 1.0938(17) | 1.1057(17) | — | 1.129 |
| ξ = 0.08, 1L / rg | 1.051 / 1.063 | 1.061 / 1.077 | 1.069 / 1.086 | — | 1.084 / 1.105 |

So regions are lost for |Ψ_0| < R M_∞σ_ref with R = 1.10, while a zero mode with unstable coordinate −c at τ_1 has |Ψ_0| = |Ψ(−c)| ≈ c(1 + 0.11c). The band in c shrinks from 1.275h to 1.22h. ΔP changes by −3.4% (1L) and −6.4% (rg) at ξ = 0.07, and by −3.1% and −2.3% at 0.08. The shift of ξ_c changes by −0.00005.

### 6.3 Stochastic separate-universe lattice (control)

`e3_langevin.py` evolves grid points with the nonlinear equation (2) and injects each shell at q = ε with the amplitude and velocity of its mode function (K = 4, six realisations, ξ = 0.07). Thresholds are in units of the linear one.

- Linearised dynamics, saddle-mass kicks: 1.012 (ε = 0.3) and 1.0025 (ε = 0.15). This validates the injection and the neglect of gradients after q = ε.
- Nonlinear dynamics, kicks with the saddle mass: 1.12. This is too large for receding regions.
- Nonlinear dynamics, kicks with the local mass at injection: 0.88 (ε = 0.3) and 0.80 (ε = 0.15). This is too small and ε-dependent, because the mode crossed the Hubble radius earlier, when the region was closer to the top.

The cascade, which integrates each mode on the moving background, gives 0.977 in the same units, between the two.

### 6.4 Light-cone criterion

The papers count a bubble only inside the past light cone, of radius 3.21/H_0, on a torus of edge 6/H_0 today. A point of the torus is seen by 62.9% of the observers. For the excursion set {C > max − tσ_ref}, the fraction of observers whose light cone meets it is the volume of its dilation by a ball of radius 0.535 (`e3_obsfrac.py`, K = 16, 60 realisations):

| depth t | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| coverage | 0.629 | 0.726 | 0.807 | 0.865 | 0.915 | 0.972 | 0.991 | 0.999 |

∫(1 − f) dt = 0.12σ_ref out of M_∞ = 4.4σ_ref: only trajectories within about 0.3σ_ref of the edge of the band lose a region that some observers do not see. ΔP falls by 3.1% (1L) and 3.9% (rg) at ξ = 0.07. "Any region of the torus" is conservative by that amount.

### 6.5 Further checks

- **Pre-selection of cells.** With the full ensemble ΔP = 4.982×10⁻⁴, against 4.990×10⁻⁴ (ξ = 0.07, 1L).
- **Cell centres instead of spread cells.** 4.88×10⁻⁴ against 4.99×10⁻⁴. With cell centres the histogram of margins oscillates with the p-cell spacing in the rg case; the spreading removes this.
- **Ensembles.** Wigner against Madelung, and τ_sw = 6 against 6.5: ΔP agrees within 1–4% (1L) and 15–25% (rg) at a given ξ. The rg differences have opposite signs at ξ = 0.07 and 0.08, so Δξ_c agrees within 0.0001.
- **Classification.** The side-and-direction rule (`fates2`) and the production rule give the same P_surv for the unshifted ensemble to 10⁻⁶ in the 1L prescription.
- **Maximum and cascade at larger K.** The two-octave gains of the deeper run agree with prediction (Sec. 4.4). The cascade ratio at K = 32 is 1.093(4), against the extrapolated 1.091.

### 6.6 Error budget and upper bound for Δξ_c at m_t = 172.6 GeV

| item | size |
|---|---|
| maximum of the field: statistics (0.7%), extrapolation to all shells (2%) | ±0.00004 |
| nonlinear correction (−3%, applied); scale separation in the cascade | ±0.00005 |
| light-cone criterion (−3%, applied); geometry of the full field near its maximum | ±0.00005 |
| ensemble (Wigner / Madelung, τ_sw) | ±0.00006 |
| history of the lowest shells (−0.5%) and mean-field shift (+0.5%), not applied | ±0.00002 |
| total | +0.0017 ± 0.0001, quoted as **+0.0017(2)** |

Upper bound. The linear theory with all shells, any region of the torus, no gradient suppression, the margin extrapolated linearly from τ_m = 8 or 9 (which overestimates), and the largest of the ensembles gives Δξ_c ≤ 0.0020 (τ_m = 8) and ≤ 0.0022 (τ_m = 9). Every correction computed here lowers it.

## 7. For the papers

- **"It can only raise ξ_c": keep** (Sec. 3.3).
- **Central value.** ξ_c(μ_b) = 0.0754(25) at m_t = 172.6 GeV, to be quoted as 0.075 (was 0.074). The image at the electroweak scale moves from 0.0862 to 0.0876 [1/6 − (1/6 − 0.0754)/1.155].
- **ξ_H ≳ 0.08: unchanged.** All variants now span 0.0728–0.0790 (0.0791 with the corrected rg baseline), with the upper end obtained by adding the shift.
- **P_1 = 1/2 point.** 0.1205(7) → 0.1209(7); unchanged at the quoted precision.
- **Report table (rb-xic), if updated.** 172.2: 0.0346(40) → 0.0403(44). 172.6: 0.0737(25) → 0.0754(25). 172.96: 0.1206(7) → 0.1209(7). The rows 172.95 and 173.0 were not recomputed (expected +0.0003).

Statements that change if the non-zero modes are included:

1. "Falls by 3.5–5% at ξ_H = 0.04" becomes 4.6–7.3%. "13–19% at ξ_H = 0.02" at least doubles (outside the linear regime, Sec. 5.2).
2. The universal curve ξ_c(P_1) moves up by an amount that depends on P_1: +0.006, +0.0017, +0.0003 at P_1 = 0.985, 0.84, 0.50. Its universality across the variants of the Standard Model mapping was not retested.
3. The mass at which ξ_c and ξ_inf coincide (172.1 GeV) moves down, since at 172.2 GeV ξ_c = 0.040 against ξ_inf = 0.030. "Above this mass the zero-mode condition is the stronger one" stays true. Nothing was computed below 172.2 GeV.
4. The sentence of report Sec. 12 that the transition contributes at most O(10)e^{−B} to ⟨N⟩ holds for a field in equilibrium around the origin. With the zero mode displaced, the transition contributes ΔP of Sec. 5.2.

Longer form of the sentence, for the report:

> After the lowest non-zero modes leave the Hubble radius, 7.3 e-folds after the turn, a region of the torus is lost when its coarse-grained field leaves the basin of the origin, even if the mean does not. Only zero-mode trajectories that linger at the top of the curvature barrier are affected. There the non-zero modes have mass squared −24ξ_H h² and grow at the rate s_+ = −3/2 + (9/4 + 24ξ_H)^{1/2} of the displacement of the zero mode itself, and their amplitudes form a Gaussian field whose maximum over the torus is 1.3h on average at ξ_H = 0.07. Trajectories closer than this to the separatrix lose a region, which removes a further 4.7×10⁻⁴ (λ at 1/L) to 7.9×10⁻⁴ (λ at the field) of the probability and raises ξ_c by 0.0017(2); the effect is 0.0003 at P_1 = 1/2 and 0.006 at m_t = 172.2 GeV.

## 8. Side finding: classification of slow trajectories in the λ(φ) prescription

`hr_core.classical_fates` declares a trajectory bounded when, for τ > max(τ_sw + 2, 7.5), y < y_b and E < 0.9V_b. It takes y_b, V_b and E from the frozen 1L potential also when the force is that of the rg prescription (`rg=True`), whose barrier top lies further in (9.90 against 12.08 at ξ = 0.07). A trajectory at rest between the rg top and 0.827 y_b^{1L} is then counted as bounded although the force on it points outward.

`e3_rgcheck.py` takes the cells on which the production rule and the side-and-direction rule disagree, and integrates them to τ = 60 with the production acceleration and no energy rule. All of them run away.

| m_t | ξ | y_b rg / 1L | y(τ = 8) of the cells | weight counted as surviving | P_surv_rg production → corrected |
|---|---|---|---|---|---|
| 172.2 | 0.03 | 7.85 / 10.55 | 7.84–8.69 | 5.4×10⁻³ | 0.965177 → 0.959761 |
| 172.2 | 0.04 | 9.00 / 12.18 | 9.00–10.03 | 1.9×10⁻³ | 0.976746 → 0.974890 |
| 172.6 | 0.06 | 9.19 / 11.18 | 9.18–9.24 | 9.6×10⁻⁵ | 0.827460 → 0.827364 |
| 172.6 | 0.07 | 9.90 / 12.08 | 9.90–9.98 | 9.4×10⁻⁵ | 0.832568 → 0.832474 |

Zero-mode ξ_c in the rg prescription: 0.07624 → 0.07638 (172.6 GeV), 0.03865 → 0.0403 (172.2 GeV), unchanged at 172.96 GeV. The midpoints move by +0.0001 and +0.0008. This is independent of the non-zero modes. `E3_xic.csv` lists the joint thresholds with both baselines. The production files were not changed.

## 9. What a lattice simulation would add, and its specification

It is not needed for the statement in the papers: the residual uncertainty of the shift (0.0002) is a tenth of the prescription band (0.0025). It would test the two approximations that the cascade makes beyond linear theory: separation of scales between a mode and its background, and the neglect of gradients between regions after exit. Both act at the level of a few percent of ΔP, that is ≲ 10⁻⁴ in ξ_c. Specification (not run):

- **Fields.** Real scalar y(x, τ) (radial Higgs, unitary gauge) on the comoving torus in the fixed background hL = hL_b(cosh 2τ)^{1/2}: y'' + 3 tanh(2τ) y' − (hL)⁻²∇_x²y + 12ξy + λ_eff y³ = 0, x ∈ [0,1)³. λ_eff = −0.00576 (1L), or λ(μ) + (β/4)φ²/μ² with μ² = φ² + h² + μ_L² (rg). Optional second model: SU(2)×U(1) gauge–Higgs in temporal gauge with the same potential, to confirm that W and Z (mass ≈ 3h at the top) do not matter; about 20 times the cost.
- **Lattice.** N³ sites, periodic, box = torus; N = 256 for production and 512 for convergence. Shells up to K = N/8 are put on the lattice. τ runs from 6.0 to τ_end = τ_1 + ln K + 1.2 (12.3 for N = 256, 13.0 for 512). Leapfrog in τ with dτ = min(0.01, 0.2 hL/N): about 1300 steps for N = 256 and 2250 for 512.
- **Zero-mode initial conditions.** At τ = 6, sixteen margins c between 0 and 2h on the unstable manifold of the saddle for the threshold runs (the weights come from the production Wigner cells), plus a sample of actual cells with |c| < 2.5h for a direct check.
- **Non-zero-mode initial conditions.** The modes are not placed in vacuum at the start. Mode n is evolved linearly with its Bunch–Davies mode function on the zero-mode background and added to the lattice when q_n = 4, as δy = u_nα_n e^{2πi n·x} + c.c. and δy' = u_n'α_n e^{2πi n·x} + c.c., with unit complex Gaussian α_n. Modes with |n| > K are never added. This keeps the zero-point noise of modes inside the Hubble radius off the lattice. With all modes of an N = 128 lattice in vacuum, the classical field would carry ⟨δy²⟩ ≈ 50h² at τ_1 and a spurious mass shift 3λ⟨δy²⟩ ≈ −0.9h², comparable to 12ξh².
- **Observables.**
  1. Per run: does any site reach y > 2y_b, after continuing every site with Eq. (2) from τ_end to τ = 40.
  2. Per noise realisation: the threshold margin c* by bisection (8 runs), compared with max_x C and with the cascade for the same random numbers.
  3. The maximum and the histogram of the unstable coordinate (4) in time.
  4. Mode spectra against Eq. (1).
  5. Dependence on the injection momentum (q = 3, 4, 6), N, and dτ.
- **Runs and cost.** Production: ξ = 0.06, 0.07, 0.08 × two prescriptions × 40 noise realisations × 8 bisection steps = 1920 runs at N = 256. Each is 1.7×10⁷ sites × 1300 steps × about 60 operations ≈ 1.3×10¹² operations, 6–13 minutes on one core, about 0.2 core-hours; the set is about 380 core-hours. Convergence: one ξ, one prescription, 10 realisations × 8 at N = 512, about 14 times the cost per run, about 220 core-hours. Total about 600 core-hours. Memory is 0.4 GB (256³) or 3.2 GB (512³) per run.
- **Parallelisation.** One run per core, no domain decomposition. On one 56-core node the N = 256 set takes about 7 hours of wall time. The N = 512 set (56 concurrent runs, 180 GB) fits a large-memory node and takes about 4 hours.

## 10. Scripts and files

Run from the code folder with `python -B`. Set `E3_SCRATCH` to a scratch folder; the path shim of zmlib writes only there. Total cost of everything here: about 23 CPU-minutes, at most two processes. Nothing was written outside the two E3_joint_modes_fable folders.

| script | purpose | output | time |
|---|---|---|---|
| `e3_common.py` | paths; points the zmlib work tree to scratch | — | — |
| `e3_quantum.py <mt> <xi…>` | production quantum stage; keeps the Wigner cells and the Madelung ensemble at τ_sw = 6.0, 6.5; regression against the archive | `wigner/wig_mt*_xi*.npz`, `log_quantum_*.txt` | 25–30 s per run |
| `e3_modes.py` | exit times, Hankel mode functions, growth factors, Epstein sums, mode integrator | `modes_tables.json` | 5 s |
| `e3_maxfield.py main 250`, `deep 16` | maximum of the growing-mode field, K = 8…64 | `maxfield_main.npz`, `maxfield_deep.npz` | 56 s, 19 s |
| `e3_classical.py` | library: production acceleration, saddle, unstable coordinate, classification, margins by bisection | — | — |
| `e3_joint.py run <mt> <variant> <xi…>` | margins, Eq. (6), nonlinear and light-cone versions; variants main, um76, um90, sw65, mad, best, bestmad, best65 | `joint_mt*_*.json` | 3–10 s per (ξ, prescription) |
| `e3_joint.py shells <mt> <xi> <cwin>` | lowest shells along actual trajectories | `shell_factors_*.json` | 12 s |
| `e3_joint.py post <mt>` | thresholds with the production recipe | `joint_mt*_post.json` | 1 s |
| `e3_cascade.py table` / `mc` | Ψ(D), E(D), nonlinear cascade | `cascade_table_*.json`, `cascade_mc_*.json` | 1.5 s; 1–18 s |
| `e3_langevin.py <xi> <K> <n> <eps> <mode>` | stochastic separate-universe lattice (control) | `langevin_*.json` | 0.5 s |
| `e3_obsfrac.py` | light-cone coverage | `obsfrac.json` | 7 s |
| `e3_rgcheck.py` | Sec. 8 | `rgcheck.json` | 25 s |
| `e3_tables.py` | Sec. 5.1 | `tables_zero_vs_modes.json` | 5 s |
| `e3_summary.py` | collects everything | `E3_results.json`, `E3_dP_table.csv`, `E3_xic.csv` | 2 s |

Order: `e3_quantum` → `e3_modes` → `e3_maxfield` → `e3_obsfrac` → `e3_joint run` (main, then best; the best variant builds the cascade tables it needs) → `e3_joint post` → `e3_tables`, `e3_rgcheck`, `e3_summary`.

## 11. Scope

- Computed at α_s = 0.1180 and three top masses. The other rows of the report table, the α_s and Standard-Model-mapping variants, and m_t < 172.2 GeV were not computed.
- The potential after τ = 6 is the one of the production chain in its two prescriptions. The curved-space one-loop terms used for ξ_inf are in neither calculation of ξ_c.
- Criterion: a region that runs away during inflation is fatal for the observers who see it, as in the inflationary bound.
- Each mode is treated classically after it leaves the Hubble radius; corrections are of relative order λ.

## Appendix: the agent's own summary

**Formulation.** Once the lowest shell (|n| = 1) leaves the Hubble radius at τ₁ = 7.617 (7.27 e-folds after the turn; LH = 1 at 5.43), the vacuum is lost when *any* Hubble-size region leaves the basin of the origin of the homogeneous equation. The zero-mode calculation is this criterion for n = 0 and is complete until τ₁; the Hawking–Moss light-cone count is its late-time limit. The one piece in neither is zero-mode trajectories that linger at the top of the curvature barrier. There the radial modes have m² = −24ξh² (the gauge-induced confinement adds only σ₀h²/(My₀) ≈ 4×10⁻⁴h²) and grow at s₊ = −3/2 + √(9/4 + 24ξ), the same rate as the zero mode's displacement from the top. Their growing amplitudes form a Gaussian field C(x) with ⟨|C_n|²⟩ = F_ν²/(16π³|n|^{3+2s₊}). A trajectory with margin c loses a region iff max_x C > c, so ΔP = Σ wᵢ P[max C > cᵢ].

**Key numbers (m_t = 172.6 GeV, ξ = 0.07).**
- s₊ = 0.48, rms of C = 0.290h, E[max] = 4.40σ = 1.27h over all shells.
- Zero-mode density at the separatrix: 3.2×10⁻⁴ per h for λ(1/L), 7.9×10⁻⁴ for λ(φ).
- ΔP = 4.7×10⁻⁴ and 7.9×10⁻⁴ (0.06% and 0.09% of P_surv), after nonlinear (−3%) and light-cone (−3%) corrections.
- The production baseline is reproduced to 10⁻¹³ in 18 runs.

**Result.**
- ξ_c rises by **+0.0017(2)**: 0.0737(25) → **0.0754(25)**; upper bound +0.0022.
- All variants stay ≤ 0.079, so **ξ_H ≳ 0.08 stands**, with a margin of 0.001. The 0.079 is estimated by adding the shift to the production maximum; the τ_sw = 5.5 variant was not rerun.
- At P₁ = 1/2 the shift is +0.0003 (0.1206 → 0.1209). At m_t = 172.2 GeV it is +0.006 (0.0346(40) → 0.0403(44)), larger than the prescription band.

**Status.** Criterion and spectrum are derived; the maximum, densities and corrections are computed. "It can only raise ξ_c" is correct, but the stated reason is not: the modes grow for many e-folds, and 0.06–0.09% of the probability is lost, not a few percent. No lattice simulation is needed; one is specified (about 600 core-hours).

**Side finding.** The production λ(φ) classification uses the λ(1/L) barrier and counts runaway probability as surviving: 9×10⁻⁵ at (172.6, ξ = 0.07), 5×10⁻³ at (172.2, ξ = 0.03). This moves ξ_c^{λ(φ)} by +0.0001 and +0.0017. Production files were not changed.

**Recommended sentence.**
> Non-zero modes that leave the Hubble radius while the zero mode lingers at the top of the curvature barrier grow at the same rate as its displacement from the top, and a region of the torus is lost when its local field, not only the mean, crosses the barrier. This removes a further (5–9)×10⁻⁴ of the probability at ξ_H = 0.07 and raises ξ_c by 0.002, from 0.074 to 0.075; the condition ξ_H ≳ 0.08, which includes all prescription variants, is unchanged.

**Files.** Code is in `D:/0PhD/Perimeter/Research/2026/Directional_Null_Energy_Cosmology/04_calculations/code/20261201_restructure/E3_joint_modes_fable/` (12 scripts). Results are in `D:/0PhD/Perimeter/Research/2026/Directional_Null_Energy_Cosmology/04_calculations/results/20261201_restructure/E3_joint_modes_fable/`; open `E3_results.json`, `E3_xic.csv` and `E3_dP_table.csv` first. About 23 CPU-minutes were used, at most two processes, and nothing was written outside these two folders.
