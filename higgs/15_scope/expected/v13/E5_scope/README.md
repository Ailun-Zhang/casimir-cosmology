# E5 — scope of assumptions S3 (SM up to 2π μ_b) and S4 (no inflaton–Higgs coupling)

Date 2026-12-01. Code: `04_calculations/code/20261201_restructure/E5_scope/` (`E5_portal_nodes.py`, `E5_bsm_running.py`,
`E5_summary.py`). All numbers: `results.json`. Work tree (staged archive inputs, 22 node shards): scratch, not kept.

Reference point: m_c = 172.96 GeV (P₁ = 1/2), α_s = 0.1180, M_h = 125.13 GeV; dλ(μ_b)/dm_t = −0.0066 GeV⁻¹;
d ln I/dm_t = 3.42 GeV⁻¹ (run05 node widths). Δm_c > 0 means that the criterion becomes weaker (higher critical mass).

## 1. Inflaton couplings (S4)

**Mapping.** Normalization V ⊃ (λ_hφ/2) φ² Φ†Φ, Φ†Φ = r²/2, so the Higgs radius gets m² = λ_hφ φ²/2. Along the
turning solution R = 12h² exactly (a ∝ √cosh 2ht), so any extra Higgs mass² at the turn is equivalent to a shift
of the curvature coupling, ξ_eff = 1/6 + δ with δ = m²/(12h²). In the conformal frame (L = 1 at each node) this adds
½ M²(u) r² with M²(u) = 12 δ (hL_b)² cosh 2u = 2.29×10⁻⁴ δ cosh 2u. With h = hL_b μ_b = 1.475×10¹³ GeV, φ_b = 5.58 M̄_P:
- portal: δ = λ_hφ φ_b²/(24h²) = **3.54×10¹⁰ λ_hφ**
- mixed non-minimal ζ (φ²/M̄_P²) R Φ†Φ: δ = ζ φ_b²/M̄_P² = **31.1 ζ**

φ changes by ≈ 0.02 M̄_P per e-fold on the plateau, i.e. by ≲ 4% in φ² over the turn; we neglect this change.

**Method, δ > 0** (stabilising): we add the term to the production run05 model (2D_ex + NNLO + full one-loop cross
terms, unchanged package code) at all 11 nodes, for m_t = 172.6–173.6 GeV, and solve for the Siegert roots by
continuation in M² from the run05 root. At M² = 0 the solver reproduces the run05 widths to 4×10⁻¹¹. At late nodes,
once M² ≳ 0.1–0.8, the resonance becomes deeply bound and continuation stops. For those nodes we bound γ by its last
solved value (upper bound) or drop it (lower bound). The two bounds agree within 0.01 GeV for δ ≤ 40.
**Method, δ < 0** (tachyonic): the late turn is decided by real-time evolution. We take Δm_c from the archived run05
real-time survival P_surv(ξ_H, m_t) (07_realtime_xi; m_t = 172.2–173.0, u_sw = 6). We quote the midpoint of the
λ(1/L) and λ(φ) prescriptions, and both prescriptions give the same windows to within 0.004 in δ. A node-hazard-only
estimate (early turn) gives |Δm_c| ≤ 0.03 GeV up to δ = −1/6. The run-away at the end of the turn dominates.

| δ = Δξ_eff | λ_hφ | ζ | Δm_c (P₁=0.9 / 0.5 / 0.1) [GeV] |
|---|---|---|---|
| −0.167 (ξ_eff = 0) | −4.7×10⁻¹² | −0.0054 | m_c < 172.2 (≈ −1.3, extrapolated) |
| −0.147 | −4.1×10⁻¹² | −0.0047 | — / −0.14 / — |
| −0.127 | −3.6×10⁻¹² | −0.0041 | — / −0.047 / — |
| −0.087 | −2.4×10⁻¹² | −0.0028 | — / −0.013 / — |
| +1 | 2.8×10⁻¹¹ | 0.032 | +0.020 / +0.028 / +0.042 |
| +2 | 5.7×10⁻¹¹ | 0.064 | +0.032 / +0.045 / +0.065 |
| +4 | 1.1×10⁻¹⁰ | 0.13 | +0.050 / +0.070 / +0.098 |
| +10 | 2.8×10⁻¹⁰ | 0.32 | +0.094 / +0.128 / +0.171 |
| +20 | 5.7×10⁻¹⁰ | 0.64 | +0.157 / +0.214 / +0.275 |
| +40 | 1.1×10⁻⁹ | 1.3 | +0.233 / +0.328 / +0.375 |
| +80 | 2.3×10⁻⁹ | 2.6 | +0.42 / +0.59 / +0.57 |
| +160 | 4.5×10⁻⁹ | 5.1 | +0.88 / +0.97 / +0.85 |

**Windows (P₁ = 1/2):**
- |Δm_c| < 0.05 GeV: **−3.6×10⁻¹² < λ_hφ < 6.8×10⁻¹¹**; −0.0041 < ζ < 0.077 (−0.127 < δ < 2.4).
- |Δm_c| < 0.35 GeV: **−4.2×10⁻¹² < λ_hφ < 1.3×10⁻⁹**; −0.0048 < ζ < 1.44 (−0.150 < δ < 45).
- For comparison, the 1% condition ξ_H ≥ ξ_c = 0.074 corresponds to δ ≥ −0.093, i.e. λ_hφ ≥ −2.6×10⁻¹² and
  ζ ≥ −0.0030.

**Reviewers' estimate.** For λ_hφ = +5×10⁻¹⁰ (δ = 17.7) we find Δm_c = +0.20 GeV, so the estimate is confirmed and
somewhat conservative: an effect at the 0.05 GeV level already appears at 7×10⁻¹¹. For λ_hφ = −5×10⁻¹⁰ we get
ξ_eff = −17.5, and the zero mode runs away (ξ_eff = 0 alone gives m_c < 172.2 GeV). The window is strongly
asymmetric, because a negative portal acts as ξ_H < 1/6, whose inverted-oscillator term grows like cosh 2u at the end
of the turn.

## 2. Heavy states below 2π μ_b (S3)

Method: SM couplings at the threshold come from the production provider (NNLO + 3-loop). Two one-loop runs are made
from the threshold, with and without the new state, up to μ_b and to the 11 node scales μ(u). The Δλ at the nodes is
weighted with the run05 hazard weights and d ln γ/dλ. The y_t shift enters through |λ_c| ∝ y_t^0.63. A uniform
Δλ = 10⁻³ gives 0.1517 GeV, against 0.1515 from −0.0066 GeV⁻¹.

**(a) Type-I seesaw** (Y = y·1 on n_N flavours; m_ν = y² v²/(2M_N)). One loop above M_N: 16π²β_λ += 4λ n y² − 2 n y⁴,
16π²β_yt += yt n y². The MS-bar threshold at μ = M_N is λ_full = λ_SM + n y⁴/(16π²) (heavy eigenvalue of the (ν,N)
mass matrix; checked numerically). Δλ(μ_b) ≈ −(n y⁴/16π²)[2 ln(μ_b/M_N) − 1] < 0, so m_c decreases.

| case | |Δm_c| < 0.05 GeV | |Δm_c| < 0.35 GeV |
|---|---|---|
| one N, m_ν = 0.05 eV | M_N < 4.8×10¹³ GeV (y < 0.28) | M_N < 1.8×10¹⁴ GeV (y < 0.55) |
| one N, m_ν = 0.0087 eV | M_N < 6.3×10¹⁴ GeV (y < 0.43) | all M_N ≲ 1.6×10¹⁵ GeV |
| three degenerate N, m_ν = 0.04 eV | M_N < 2.8×10¹³ GeV (y < 0.19) | M_N < 1.1×10¹⁴ GeV (y < 0.38) |
| any M_N ≤ 10¹⁴ GeV, free y (n=1) | y < 0.18 (M_N=10¹⁰) … 0.30 (10¹⁴) | y < 0.33 … 0.51 |
| same, n = 3 | y < 0.12 … 0.22 | y < 0.24 … 0.38 |

Benchmarks (one N, m_ν = 0.05 eV): M_N = 10¹³ GeV gives Δm_c = −0.007; 10¹⁴ GeV gives −0.15; 2.5×10¹⁴ GeV gives −0.55.
For M_N ≳ 3×10¹⁴ GeV the seesaw Yukawa exceeds 1. For M_N within a factor of a few of μ_b, finite-volume thresholds
of order y⁴/16π² are not computed, so the non-monotonic Δm_c there is not quantitative.

**(b) Real singlet** S, V ⊃ (λ_HS/2) S² Φ†Φ + (λ_S/4) S⁴ (+ A S Φ†Φ). One loop (checked with the general
quartic-tensor formula): 16π²β_λ += λ_HS²/2; 16π²β_λHS = λ_HS(12λ + 6y_t² − 9g²/2 − 3g′²/2 + 6λ_S) + 4λ_HS²;
16π²β_λS = 18λ_S² + 2λ_HS².
- Running: Δλ(μ_b) ≃ (λ_HS²/32π²) ln(μ_b/m_S) > 0 (raises m_c). For λ_HS = 0.1: +0.20 / +0.07 / +0.025 GeV at
  m_S = 10³ / 10⁹ / 10¹³ GeV. For λ_HS = 0.03: +0.017 / +0.006 / +0.002 GeV. |Δm_c| < 0.05 GeV requires λ_HS ≲ 0.05
  (TeV singlet) to ≲ 0.15 (m_S = 10¹³). With λ_HS = 1 and λ_S(m_S) = 0.1, λ_HS and λ_S reach a Landau pole below μ_b
  (the rows in results.json are not physical).
- Tree threshold (cubic A or vev, m_S < μ_b): Δλ(μ_b) = A²/(2m_S²) [= λ_HS²/(4λ_S) with a vev]. Δm_c = Δλ/0.0066 GeV,
  so |Δm_c| < 0.05 (0.35) GeV requires A²/(2m_S²) < 3.3×10⁻⁴ (2.3×10⁻³).
- Zero-mode estimate (m_S ≪ μ_b): the constant S mode is an oscillator with frequency (λ_HS/2)^{1/2} r. It adds
  Δσ = (λ_HS/8)^{1/2} to σ₀ = 1.31, the same mechanism as the gauge zero modes. With |λ_c| ∝ σ (the g_Y exponent,
  0.16, equals ∂ ln σ₀/∂ ln g_Y), Δm_c ≈ +0.049, +0.16 GeV for λ_HS = 0.01, 0.1. This is an estimate, uncertain by
  about a factor of 2: the non-zero modes of S are not included.

## 3. Sentences for the paper

- *Portal.* A portal coupling (λ_hφ/2)φ²Φ†Φ acts on the zero mode as a shift Δξ_H = λ_hφφ_b²/(24h²) ≈ 3.5×10¹⁰λ_hφ of
  the curvature coupling; the critical mass moves by less than 0.05 GeV for −3.6×10⁻¹² < λ_hφ < 6.8×10⁻¹¹, and by
  less than its α_s uncertainty for −4.2×10⁻¹² < λ_hφ < 1.3×10⁻⁹.
- *Mixed non-minimal term.* A term ζ(φ²/M̄_P²)RΦ†Φ shifts ξ_H by 31ζ at the turn, so the criterion holds to 0.05 GeV
  for −0.004 < ζ < 0.08.
- *Seesaw.* Right-handed neutrinos lower λ(μ_b) through the running above their mass; for one neutrino with
  m_ν = 0.05 eV the critical mass changes by less than 0.05 GeV for M_N < 5×10¹³ GeV (y_ν < 0.28), and for any
  M_N ≤ 10¹⁴ GeV if y_ν < 0.18.
- *Singlet.* A light real singlet raises the criterion: through the running, by (λ_HS²/32π²) ln(μ_b/m_S)/0.0066 GeV
  (0.07 GeV for λ_HS = 0.1, m_S = 10⁹ GeV); through a tree-level threshold, by A²/(2m_S²)/0.0066 GeV; and through its
  constant mode, which adds (λ_HS/8)^{1/2} to the confining slope, by about 0.16 GeV for λ_HS = 0.1.

## Caveats
- The portal and mixed terms are taken at fixed φ = φ_b over the turn. Post-inflationary effects are outside this
  calculation: parametric Higgs production for λ_hφ > 0, and tachyonic resonance from large ζ.
- δ < 0 relies on the archived real-time run05 table at u_sw = 6. For ξ_eff = 0 the critical mass lies below the tabulated
  range and its value is extrapolated.
- Seesaw and singlet: one-loop new-physics terms, with node weighting. Light N or S also change the Casimir coefficient
  (μ_b, duration); this is not included here (see Sec. II of the PRD, ±0.70 to N_C for three N lighter than 2π/L_b).
