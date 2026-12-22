#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c inclusion.sha256
sha256sum -c return.sha256
taskset -c 8-11 nice -n 14 python -B -O -W error occupy.py --check
bash run.sh --check
for script in grade samples forecast second spatial_grade certify chart; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$script.py" --check
done
