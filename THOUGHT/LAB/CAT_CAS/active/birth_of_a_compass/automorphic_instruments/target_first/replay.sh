#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in opening play control; do
    taskset -c 8-11 nice -n 14 python -B -O -W error flow.py "$stage" --check
done
for stage in check interpolate planes figure; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check
done
