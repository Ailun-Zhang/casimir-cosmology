# PROVENANCE: new script written 2026-12-02 for package version 1.3.0 (check of the Letter supplement interface).
"""Letter supplement interface: the frozen arXiv copy of the Letter's Supplemental Material must work with this release.

The Letter and its arXiv record cite the concept DOI of this package, so a reader of the Letter gets the latest release.
The Supplemental Material (`prl_supplement/`, frozen as the Letter's arXiv ancillary files) takes from the release
(1) the 28 production modules that `c170/setup_from_release.py` copies and checks by SHA-256, (2) the 24 archived
inputs of the lifetime calculation that `e4/setup_from_release.py` copies and checks, and (3)
`higgs/09_claims/expected/w/claims_run05/run01/table1_rebuild.json`, which `numbers/make_numbers_c170.py` reads.
This check runs the three on a fresh copy of `prl_supplement/` with DNEC_RELEASE set to this package: both setup
scripts must exit 0, and the macro file written by make_numbers_c170.py must be byte-identical to `expected/
numbers_c170.tex` (a copy of the Letter's numbers_c170.tex; SHA-256 in ../SOURCES.json).  Exit 0 only if all pass.

    python -B validation/supplement_interface/check.py
"""
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
SUPP = os.path.join(PKG, "prl_supplement")
REF = os.path.join(HERE, "expected", "numbers_c170.tex")


def run(script, work, env, *args):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", script, *args], cwd=work, env=env, capture_output=True)
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    return p.returncode, out, err, time.time() - t0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tmp = tempfile.mkdtemp(prefix="dnec_supplement_interface_")
    ok = True
    try:
        work = os.path.join(tmp, "prl_supplement")
        shutil.copytree(SUPP, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "c170_modules",
                                                                  "e4_release_data", "rerun"))
        env = dict(os.environ, DNEC_RELEASE=PKG, PYTHONIOENCODING="utf-8")
        for script in ("c170/setup_from_release.py", "e4/setup_from_release.py"):
            rc, out, err, dt = run(script, work, env)
            n_ok = sum(1 for ln in out.splitlines() if ln.startswith("ok "))
            bad = [ln[4:] for ln in out.splitlines() if ln.startswith("BAD ")]
            good = rc == 0 and not bad
            ok &= good
            print("%-4s %-30s rc=%d, %d files verified%s (%.1f s)" % ("PASS" if good else "FAIL", script, rc, n_ok,
                                                                       ", mismatched: %s" % bad[:5] if bad else "", dt))
            if rc and not bad:
                print("     " + (err.strip() or out.strip())[-300:])
        nout = os.path.join(tmp, "numbers_out")
        os.makedirs(nout)
        rc, out, err, dt = run("numbers/make_numbers_c170.py", work, env, "--out", nout)
        made = os.path.join(nout, "numbers_c170.tex")
        same = rc == 0 and os.path.exists(made) and filecmp.cmp(made, REF, shallow=False)
        ok &= same
        print("%-4s %-30s rc=%d, numbers_c170.tex %s (%.1f s)" % (
            "PASS" if same else "FAIL", "numbers/make_numbers_c170.py", rc,
            "byte-identical to the Letter's" if same else "DIFFERS from expected/numbers_c170.tex", dt))
        if rc:
            print("     " + err.strip()[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("supplement interface: %s" % ("all passed" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
