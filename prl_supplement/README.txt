Supplemental Material

A. Zhang, "Gauge Field Fluctuations Protect the Higgs Vacuum When a Small Universe Begins" (Letter, 2026)
Department of Physics and Astronomy, McMaster University; Perimeter Institute for Theoretical Physics

Description: Code and data of the static-box calculation (Fig. 1, the paragraphs "Zero-point barrier" and "Lifetime
of the vacuum", End Matter A), of the abelian Higgs model (End Matter A), and of the lifetime calculation (Fig. 2,
the half-lives and the effective duration in "Lifetime of the vacuum" and "A universe that begins small", the later
start and the bound without the barrier). All other numbers of the Letter are reproduced by the code and data release
of the companion papers (Zenodo, https://doi.org/10.5281/zenodo.23434067, which resolves to the latest version),
whose production modules and archived node widths these scripts use unchanged.


START HERE

  results/C170/README_C170.md    static box: physics, method, the 30 checks, results and limitations
  results/C171/README_C171.md    abelian Higgs model: method, the 13 checks and results
  results/E4/README_E4.md        lifetime: half-lives against m_t and box size, effective duration, later start
  numbers/make_numbers_c170.py   computes the static-box and abelian-model numbers of the Letter from the files below
                                 and writes the macro file numbers_c170.tex, which is part of the Letter's TeX source


WHERE THE NUMBERS OF THE LETTER COME FROM   (paths under results/; "#" points to a key; Gamma in units of 1/L,
                                             half-lives N* and durations in light-crossing times; mu_b = 3.4e15 GeV)

  Abstract, Introduction
    Half-life N* = 970 for m_t = 172.60 GeV in the box of edge 1/mu_b ("near 10^3")
        C170/S1/C170_S1_lambdaSM_Nstar.csv (box A, m_t 172.6, Nstar)
    N* = 1.0e4 and 219 for m_t = 172.2 and 173.0 GeV
        E4/E4_identity_vs_mt.csv (Nstar_A); E4/E4_Nstar_boxes.csv (box A, Nstar_C170)
    m_t < 171.1 GeV without the zero-point barrier (lambda(mu_b) = 0 at 171.092 GeV)
        E4/E4_results.json#task4.m0_mine (equal to the release value)

  Fig. 1
    Radial potential at lambda = -0.012 with the gauge zero-mode couplings scaled by kappa = 1, 0.5 and 0; level eps
    and width Gamma for kappa = 1
        C170/S2/C170_S2_potential_lam-0.012.csv (U_with_k1.00, U_with_k0.50, U_with_k0.00);
        C170/S2/C170_S2_summary.json#S2_2D_Gdmcs_k1.0000.at.-0.012 (eps, Gamma)

  Fig. 2
    N* of the five boxes for m_t = 172.2, 172.6, 173.0 GeV; effective duration of the small phase from the turning
    point and from starts at 1.06, 1.24, 1.94 L_b
        E4/E4_Nstar_boxes.csv; E4/E4_race_panel.csv (series branch); E4/E4_later_start.csv (tau0 = 0.25, 0.5, 1)

  Zero-point barrier
    Abelian Higgs model: the exponent approaches the WKB value 2 pi sqrt2 sigma/3 with sigma = 3e/2 from below
        C171/C171_results.json#table (b_exact)

  Lifetime of the vacuum
    Level (0.3-0.9)/L below the barrier top; WKB exponents 2-8 (for the comparison with the bounce)
        C170/S1/C170_S1_summary.json#boxes.A.table (eps_minus_Utop, S_wkb; points with -0.018 <= lam <= -0.007)
    ln Gamma = a - b|lambda|^(-1/2) for -0.018 <= lambda <= -0.007: a = 5.915, b = 1.306; effective slope
    sigma = b/(2 pi sqrt2/3) = 0.44
        C170/S1/C170_S1_summary.json#boxes.A.fits.window_lam_m0p018_m0p007.two_param (a, b)
    lambda_c = -0.0144, -0.0118, -0.0072 at N = 100, 300, 10^4 (P = 1/2); the closed form of lambda_c(N) agrees
    within 1.1% for N = 10^2-10^4
        C170/S1/C170_S1_lambda_c_N.csv (box A, P 0.5)
    N* = 970 at 3.4e15 GeV, 590 at 3.4e16 GeV, 1.8e5 at 3.4e12 GeV (m_t = 172.60 GeV)
        C170/S1/C170_S1_lambdaSM_Nstar.csv (boxes A, D, E; Nstar)
    Gauge zero-mode strength kappa: threshold for N = 300 vanishes at kappa = 0.48; at kappa = 0 the radial potential
    falls monotonically
        C170/C170_results.json#S2.boundaries.2D_Gdmcs.kappa_thr_N300_P05; C170/S2/C170_S2_lambda_c_kappa.csv;
        C170/S2/C170_S2_potential_lam-0.012.csv (U_with_k0.00)

  A universe that begins small
    N_eff = 240 for m_t = 172.60 GeV
        E4/E4_identity_vs_mt.csv (m_t 172.6, Neff_A(m_t)=I/Gamma_A = 239.6); E4/E4_race_panel.csv (branch, tau0 0)
    N_eff = 248 at the critical mass
        C170/S1/C170_S1_summary.json#boxes.A.N_eff.P=0.5.N_eff (247.85)
    P1 = 0.84 for m_t = 172.60 GeV (release value, reproduced from the node widths)
        E4/E4_identity_vs_mt.csv (P1 = 0.8426)
    A start at 1.94 L_b raises the critical mass by 0.41 GeV
        E4/E4_later_start.csv (tau0 = 1; L0_over_Lb, m_c_tau0 = 173.373 against 172.959 at tau0 = 0; the starts at
        1.06 and 1.24 L_b of Fig. 2 give 173.040 and 173.137); E4/E4_results.json#task3

  Top-quark criterion
    The barrier raises the critical mass by 1.87 GeV above the bound lambda(mu_b) >= 0
        E4/E4_results.json#task4.diff (1.867; equal to the release value)

  Conclusion
    Half-life about 10^3 at 10^15 GeV and N_eff about 250: as above

  End Matter A
    Narrow resonance for lambda >= -0.028 at mu_b
        C170/S1/C170_S1_summary.json#boxes.A.narrow_range.lam
    Zero-point slope 0.7-1.2 near the barrier top (r = 1-5, lambda = -0.012); Delta V lowers it by 12-32%
        C170/S2/C170_S2_curves.json#slopes.1.00 (dzp_dr, ddV_dr)
    kappa: threshold for N = 300 vanishes at kappa = 0.48; no narrow resonance below kappa = 0.43
        C170/C170_results.json#S2.boundaries.2D_Gdmcs (kappa_thr_N300_P05, kappa_min_bracket, lambda0_status)
    g2, gY, y_t scaled by 0.7-1.3: |lambda_c| moves by at most 22%, 6%, 18%
        C170/S3/C170_S3_coupling_scan.csv (P=0.5)
    Abelian Higgs model: complex absorbing potential agrees with exterior complex scaling to 10^-6; local exponent
    1.8 -> 4.0 for lambda/e^2 = -1 ... -0.0065 (WKB value 4.44); plain Born-Oppenheimer widths within 30%,
    diagonal Born-Oppenheimer term too large by factors of 2.5 to more than 200; lambda_c(300) = -0.071 at
    sigma_0 = 1.31 (e = 0.873)
        C171/C171_results.json (#cap, #table: Lam, b_exact, ratio_exact_BO, ratio_exact_BOD; #thresholds_general_e)

  Numbers of the Letter not listed here (SM couplings and the mapping m_t -> lambda(mu_b), sigma_0, the matching
  potential, the cosmological background, the critical masses, P1 levels and their uncertainties, the cross terms,
  the full-dimensional DMC and blind checks, the marginalized probabilities, FCC-ee thresholds and Bayes factors) are
  reproduced by the code and data release, https://doi.org/10.5281/zenodo.23434067.


CONTENTS

  c170/        scripts of the static-box calculation. setup_from_release.py copies the unchanged production modules
               they import (higgs/zmlib, higgs/04_cross_terms, dnec_common of the code release; identical in versions
               1.0.0 to 1.3.0) into c170_modules/ and verifies their SHA-256.
  c171/        self-contained solver of the abelian Higgs model (NumPy, SciPy).
  e4/          lifetime calculation: e4_lifetime.py (post-processing of archived widths, about 10 s), e4_sm.py (wrapper
               of the release's SM mapping, imported from c170_modules/), setup_from_release.py (copies the 24 archived
               input files of the release into e4_release_data/ and verifies their SHA-256).
  figures/     scripts of Figs. 1 and 2: fig_prl_v13_singles.py, which takes the data access and the half-life panel
               from fig_prl_fig1_story.py; prepare_data_fig1.py (copies their input tables from results/ into data/);
               the style module of the release; and the figures as built (out/prl_v13_fig1_mechanism.pdf,
               out/prl_v13_fig2_race.pdf).
  numbers/     make_numbers_c170.py (see above).
  results/     archived outputs of C170 (static box), C171 (abelian Higgs model) and E4 (lifetime): summaries, tables
               and check records. The point-by-point records (the resumable chains of C170; the per-task records and
               run logs of C171) are bundled in results/C170/C170_point_records.jsonl and
               results/C171/C171_point_records.jsonl.
  unbundle_records.py   restores the bundled records into results/ and verifies their SHA-256.


REPRODUCE   (Python 3.12 with NumPy, SciPy, SymPy with mpmath, Matplotlib and PyMuPDF; versions as in
            environment.yml of the release)

  Setup
    set DNEC_RELEASE=<folder of the code release>     (bash: export DNEC_RELEASE=...; version 1.0.0 or later)
    python -B unbundle_records.py                     restores the point records into results/
    python -B c170/setup_from_release.py              copies and verifies the production modules
    python -B e4/setup_from_release.py                copies and verifies the archived inputs of e4/

  A. From the archived point records (minutes). Copy results/C170/S1, S2 and S3 into rerun/C170/ and
     results/C171/raw into rerun/C171/raw, then
       cd c170 ; python -B c170_s0.py                 regression against the archived widths, about 1 min
       python -B c170_s2.py curves ; python -B c170_s2.py kzero ; python -B c170_s2.py scalecheck
       python -B c170_s2.py reg2dex
       python -B c170_post.py s1 ; python -B c170_post.py lamsm ; python -B c170_post.py s2 ; python -B c170_post.py s3
       python -B c170_final.py                        must report 30 of 30 checks passed
       cd ../c171 ; python -B c171_analyze.py

  B. Full recomputation (several CPU hours). As A, without copying the records, and with these steps before
     c170_post.py and c171_analyze.py:
       python -B c170_s1.py run 10 ; python -B c170_s1.py conv 6       static boxes and convergence test
       python -B c170_s2.py run 4                                      kappa = 0.25 ... 1.5
       python -B c170_s2.py refine 4 0.3,0.35,0.4,0.45,0.6
       python -B c170_s2.py refine2 4 0.425,0.475
       python -B c170_s3.py run 8                                      coupling scans
       cd ../c171 ; python -B c171_scan.py 4 ; python -B c171_cap.py 4  (about 7 min)
     The chain root at kappa = 0.45, lambda = 0 is a spurious narrow state. The archived value comes from a re-seed at
     eps_1D + 0.004 (results/C170/S2/extra_k0.45_lam0_reseed.json; README_C170.md, Sec. 2).

  C. Lifetime (seconds; from the top folder)
       cd e4 ; python -B e4_lifetime.py               writes the six files of results/E4/ into rerun/E4/
     The outputs are byte-identical to results/E4/.

  D. Figs. 1 and 2 and the number macros (from the top folder)
       cd figures ; python -B prepare_data_fig1.py ; python -B fig_prl_v13_singles.py
       cd ../numbers ; python -B make_numbers_c170.py   (reads Table I of the release through DNEC_RELEASE)
     The figures are written to figures/out/ and are byte-identical to Figs. 1 and 2 of the Letter. The macro values
     are those of numbers_c170.tex in the Letter's source.

  New outputs go to ./rerun/C170, ./rerun/C171 and ./rerun/E4 (or set C170_OUT, C171_OUT, E4_OUT) and are compared with
  results/ (results/C170/checks.json lists the tolerances). The chains resume from their JSON files, so a long run can
  be interrupted and restarted.


INTEGRITY AND LICENSES

  SHA256SUMS.txt lists every file. Code: MIT. Data, figures and text: CC BY 4.0. The production modules and archived
  inputs copied by c170/setup_from_release.py and e4/setup_from_release.py keep the licenses of the release (MIT and
  CC BY 4.0, except higgs/zmlib/_smdr_betas.py, GPL-2.0-or-later, derived from SMDR 1.3); see LICENSE.txt.
