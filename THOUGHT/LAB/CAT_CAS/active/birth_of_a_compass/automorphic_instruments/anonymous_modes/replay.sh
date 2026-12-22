#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
for file in *.sha256; do
    if [[ "$file" == grade.sha256 ]]; then
        sed 's/  grade.py$/  grade_initial.py/' "$file" | sha256sum -c -
    else
        sha256sum -c "$file"
    fi
done
run_stage() {
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
run_stage source.py build
run_stage source.py ranks
run_stage reader.py learn
run_stage source.py initial
run_stage reader.py ask
run_stage source.py extra
run_stage reader.py finish
run_stage challenge.py
run_stage grade.py
run_stage phase_source.py label
run_stage phase.py ask
run_stage phase_source.py answer
run_stage phase.py finish
run_stage verify.py
run_stage certify.py
run_stage plot.py
