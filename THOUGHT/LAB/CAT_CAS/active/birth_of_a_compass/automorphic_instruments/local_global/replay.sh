#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
for manifest in *.sha256; do sha256sum -c --quiet "$manifest"; done
stage() {
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
stage source.py initial
stage ask.py
stage source.py reply
stage predict.py
stage validate.py
stage heat.py
stage certify.py
stage plot.py
