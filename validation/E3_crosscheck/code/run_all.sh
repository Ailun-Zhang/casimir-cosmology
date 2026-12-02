#!/bin/bash
# PROVENANCE: 04_calculations/code/20261201_restructure/E3_joint_modes/run_all.sh (copied 2026-12-02 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# E3 driver: escape runs for all xi and both prescriptions, 2 processes at a time
C="$(cd "$(dirname "$0")" && pwd)"  # package: this folder
O="${E3X_OUT:-$C/../../../output/validation/E3_crosscheck}"; mkdir -p "$O/logs"  # package: work tree (as e3_common.py)
cd "$O"
for xi in 0.074 0.08 0.04 0.12 0.16666666666666666; do
  python -I "$C/e3_escape.py" $xi L > logs/esc_${xi:0:5}_L.txt 2>&1 &
  python -I "$C/e3_escape.py" $xi phi > logs/esc_${xi:0:5}_phi.txt 2>&1 &
  wait
done
python -I "$C/e3_variance.py" > variance_log.txt 2>&1
python -I "$C/e3_post.py" > post_log.txt 2>&1
echo ALLDONE
