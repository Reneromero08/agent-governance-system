#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c spin.sha256
bash run.sh --check
for stage in check centers spin_source spin spin_check guards fixed_rank figure; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check
done
