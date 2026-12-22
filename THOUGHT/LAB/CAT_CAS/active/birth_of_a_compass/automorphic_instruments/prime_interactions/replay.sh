#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 8-11 nice -n 14 python -B -O -W error metadata.py
bash run.sh --check
bash joint.sh --check
for stage in check corners_check fricke gaussian certify; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check
done
