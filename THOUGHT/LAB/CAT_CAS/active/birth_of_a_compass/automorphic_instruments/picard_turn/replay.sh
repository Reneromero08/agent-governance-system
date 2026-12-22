#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256
for stage in gas single spatial grade winding read cross collision rational certify plot verify; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check
done
