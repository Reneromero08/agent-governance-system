#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c --quiet *.sha256
for script in spatial_run.py score.py disk_check.py; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$script" --check
done
