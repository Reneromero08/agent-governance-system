#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash replay.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
taskset -c 8-11 nice -n 14 python -B -O -W error spacing.py --check
