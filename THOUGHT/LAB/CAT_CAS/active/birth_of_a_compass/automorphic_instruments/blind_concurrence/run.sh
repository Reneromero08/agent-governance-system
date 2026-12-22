#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "${1:-}" == --check ]]; then
    sha256sum -c freeze.sha256
else
    ( set -C; sha256sum PLAN.md compass.py emit.py run.sh ../two_masks/observe.py > freeze.sha256 )
fi
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py opening "$@"
taskset -c 8-11 nice -n 14 python -B -O -W error compass.py ask "$@"
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py reply "$@"
taskset -c 8-11 nice -n 14 python -B -O -W error compass.py predict "$@"
sha256sum answers.json
