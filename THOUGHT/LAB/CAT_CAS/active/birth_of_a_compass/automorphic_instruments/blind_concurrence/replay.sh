#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c freeze.sha256
# Frozen run.sh compares JSON lists with Python tuples on --check.
# Replay the same solver with exact serialized byte comparisons instead.
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py opening --check
taskset -c 8-11 nice -n 14 python -B -O -W error compare.py requests
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py reply --check
taskset -c 8-11 nice -n 14 python -B -O -W error compare.py answers
for stage in check fixed obstruction certify figure; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check
done
