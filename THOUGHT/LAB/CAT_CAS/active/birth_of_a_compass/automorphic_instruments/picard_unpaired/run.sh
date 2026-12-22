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
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py open "$@"
seal data keys.json access.json packet.json
taskset -c 8-11 nice -n 14 python -B -O -W error reader.py "$@"
seal ask requests.json
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py answer "$@"
seal replies answers.json
taskset -c 8-11 nice -n 14 python -B -O -W error answer.py "$@"
seal grade forecasts.json
taskset -c 8-11 nice -n 14 python -B -O -W error score.py "$@"
