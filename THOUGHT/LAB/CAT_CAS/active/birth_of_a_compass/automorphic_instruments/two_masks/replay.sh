#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
check_mask_stage() {
    taskset -c 8-11 nice -n 14 python -B -W error "$@" --check
}
check_mask_stage source.py
check_mask_stage negative.py
for mode in 3 5 join; do check_mask_stage observe.py "$mode"; done
for stage in factor audit binding plot certify; do check_mask_stage "$stage.py"; done
