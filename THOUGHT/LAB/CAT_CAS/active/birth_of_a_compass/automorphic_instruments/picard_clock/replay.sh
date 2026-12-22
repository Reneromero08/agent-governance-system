#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c window.sha256
taskset -c 8-11 nice -n 14 python -B -O -W error occupy.py --check
taskset -c 8-11 nice -n 14 python -B -O -W error fourth.py --check
bash run.sh --check
sha256sum -c left.sha256
for script in spatial ceiling cross certify audit chart; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$script.py" --check
done
