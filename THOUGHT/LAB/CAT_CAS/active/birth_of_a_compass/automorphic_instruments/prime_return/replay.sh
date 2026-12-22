#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256
run_stage() {
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
for r in 6 8 10; do
    run_stage source.py "$r"
    run_stage read.py "$r"
done
for f in predict trace unfold grade odd_source odd_read odd_trace odd_grade addition rejoin certify plot; do
    run_stage "$f.py"
done
