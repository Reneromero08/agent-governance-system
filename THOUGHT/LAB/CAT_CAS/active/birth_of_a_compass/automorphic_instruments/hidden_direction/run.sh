#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == --check ]]; then
    sha256sum -c freeze.sha256
else
    ( set -C; sha256sum PLAN.md source.py solver.py run.sh ../blind_concurrence/{compass,emit}.py ../two_masks/observe.py > freeze.sha256 )
fi
for stage in open phase extra space; do
    taskset -c 8-11 nice -n 14 python -B -O -W error source.py "$stage" "$@"
    case "$stage" in
        open) output=ask_phase ;;
        phase) output=ask_extra ;;
        extra) output=ask_space ;;
        space) output=prediction ;;
    esac
    taskset -c 8-11 nice -n 14 python -B -O -W error solver.py "$output" "$@"
    sha256sum "$output.json"
done
