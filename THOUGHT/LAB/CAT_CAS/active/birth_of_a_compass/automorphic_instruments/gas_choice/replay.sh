#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256
# diagnose checks that the frozen phase predictor still fails.
for f in diagnose independent challenge mirror certify plot; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$f.py" --check
done
