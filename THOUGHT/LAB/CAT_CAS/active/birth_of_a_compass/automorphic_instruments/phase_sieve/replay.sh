#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c *.sha256
verify emit.py base
verify sieve.py
verify challenge.py
verify emit.py ask
verify grade.py
verify uniform.py
verify certify.py
verify plot.py
