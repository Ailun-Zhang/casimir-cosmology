# supplement_interface — the Letter's Supplemental Material must keep working with every release

The Letter and its arXiv record cite the concept DOI of this package (10.5281/zenodo.23434067), so a reader of the
Letter downloads the latest release. The Letter's Supplemental Material (`prl_supplement/`, frozen as the arXiv
ancillary files of arXiv:2610.28704v2) takes three things from the release:

- the 28 production modules that `c170/setup_from_release.py` copies and checks by SHA-256 (`dnec_common/`,
  `higgs/04_cross_terms/C149_*.py`, `higgs/zmlib/*.py`);
- the 24 archived inputs of the lifetime calculation that `e4/setup_from_release.py` copies and checks (the run05
  node widths `X_main_u*.json` and `X_als_u*.json`, `C149_run05_summary.json`, `C154_summary.json`);
- `higgs/09_claims/expected/w/claims_run05/run01/table1_rebuild.json`, which `numbers/make_numbers_c170.py` reads for
  the model error of the static threshold.

`check.py` copies `prl_supplement/` into a temporary folder, sets `DNEC_RELEASE` to this package, runs both setup
scripts (each must exit 0) and `numbers/make_numbers_c170.py --out <tmp>`, and compares the macro file it writes with
`expected/numbers_c170.tex`, a byte-identical copy of the Letter's `numbers_c170.tex` (SHA-256 in `../SOURCES.json`).
`validation/run.py` (and hence `run_all.py`) runs it; it takes a few seconds and changes nothing in the package.

```
python -B validation/supplement_interface/check.py
```

A release that changes any of these files, or the results that `make_numbers_c170.py` reads, fails this check; see
the versioning policy in the top-level `README.md`.
