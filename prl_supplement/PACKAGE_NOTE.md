# The Letter's Supplemental Material inside this package

This folder is the Supplemental Material of the Letter *Gauge Field Fluctuations Protect the Higgs Vacuum When a Small
Universe Begins* ([arXiv:2610.28704](https://arxiv.org/abs/2610.28704)) in its December 2026 version
(arXiv:2610.28704v2), as published with it in the arXiv ancillary files: the code and data of the static-box
calculation (C170: Fig. 1, the paragraphs "Zero-point barrier" and "Lifetime of the vacuum", End Matter A), of the
abelian Higgs model (C171: End Matter A) and of the lifetime calculation (E4: Fig. 2, the half-lives and the effective
duration in "Lifetime of the vacuum" and "A universe that begins small", the later start and the bound without the
barrier), and the scripts of the Letter's Figs. 1 and 2 (`figures/fig_prl_v13_singles.py`, which takes the data access
and the half-life panel from `figures/fig_prl_fig1_story.py`). `figures/out/prl_v13_fig1_mechanism.pdf` and
`prl_v13_fig2_race.pdf` are byte-identical to the figures of the Letter and to the same files in `figures/out/` of this
package. The 66 files other than this note are byte-identical to the ancillary files; `SHA256SUMS.txt` lists them
(`sha256sum -c SHA256SUMS.txt` passes). The technical report, version 1.2 (`docs/technical_report/`), describes these
calculations in Secs. 7, 9 (9.10 for the lifetime), 18, 19 and 20.

Version 1.3.0 of this package replaced the October 2026 Supplemental Material (55 files, version 1.2.0 of this
package): it added `e4/` (`e4_lifetime.py`, `e4_sm.py`, `setup_from_release.py`), `results/E4/` (six outputs and
`README_E4.md`), `figures/fig_prl_v13_singles.py`, `figures/fig_prl_fig1_story.py`, `figures/prepare_data_fig1.py` and
the two figures in `figures/out/`, and removed `figures/fig_prl_fig1_mechanism.py`, `figures/_helpers_higgs.py`,
`figures/prepare_data_c170.py` and `figures/out/prl_fig1_mechanism.pdf` (the October Fig. 1, which the report keeps as
Fig. 12; the removed files remain in version 1.2.0 of this package). `c170/setup_from_release.py` now checks only
the 28 Python modules it copies (no longer two documentation files of `higgs/zmlib/`) and cites the concept DOI;
`README.txt`, `LICENSE.txt` and `SHA256SUMS.txt` were rewritten. The rest of `c170/`, `c171/`, `results/C170/`,
`results/C171/`, `numbers/`, `unbundle_records.py` and `figures/style_v12.py` are unchanged. The same E4 calculation,
with its checks, is `higgs/13_lifetime/` of this package, and the figure scripts are also in `figures/`.

Start with `README.txt`. Inside this package the production modules that the static-box and lifetime scripts import
are those of the package itself (`c170/setup_from_release.py` and `e4/setup_from_release.py` verify their SHA-256;
they are identical in versions 1.0.0 to 1.3.0, and `validation/supplement_interface/check.py`, part of the package's
self-test, keeps them so in later versions), so set `DNEC_RELEASE` to the package root:

```
cd prl_supplement
set DNEC_RELEASE=..                 (bash: export DNEC_RELEASE=..)
python -B unbundle_records.py
python -B c170/setup_from_release.py
python -B e4/setup_from_release.py
```

and continue with the routes of `README.txt`. Work in a copy of this folder if you want to keep the package
unchanged: the setup steps write `c170_modules/` and `e4_release_data/`, and the runs write `rerun/` and restore the
point records into `results/`.
