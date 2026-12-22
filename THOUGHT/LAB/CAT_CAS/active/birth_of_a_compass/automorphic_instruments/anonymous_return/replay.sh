#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256
run() {
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
run emit.py
run learn.py
run emit.py new
for f in predict interpret grade obstruction picard certify plot; do
    run "$f.py"
done
