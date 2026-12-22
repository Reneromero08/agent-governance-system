#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c frozen.sha256
seal(){
    local name=$1
    shift
    if [[ -e "$name.sha256" ]]; then sha256sum -c "$name.sha256"
    else (set -C; sha256sum "$@" > "$name.sha256")
    fi
}
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py "$@"
seal data opening.json key.json
taskset -c 8-11 nice -n 14 python -B -O -W error reader.py "$@"
seal inferred phase.json
taskset -c 8-11 nice -n 14 python -B -O -W error transfer.py "$@"
seal predicted forecast.json
taskset -c 8-11 nice -n 14 python -B -O -W error grade.py "$@"
