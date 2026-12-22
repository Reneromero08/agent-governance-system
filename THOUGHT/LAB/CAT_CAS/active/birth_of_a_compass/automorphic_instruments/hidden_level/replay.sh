#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c *.sha256
# Reproduce the invalid source as a negative control only.
verify emit.py gas
verify scale.py
verify emit.py tape
verify design.py
verify emit.py reply
# Independently corrected data and primitive inverse
verify correct.py
verify solve.py
verify controls.py
verify reader.py
verify verify.py
verify certify.py
verify chart.py
