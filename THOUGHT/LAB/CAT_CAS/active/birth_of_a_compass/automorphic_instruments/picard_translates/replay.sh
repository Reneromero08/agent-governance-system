#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c *.sha256
for i in {0..6}; do verify spatial.py "$i"; done
for file in integral emit reader direct compare grade action matrix audit certify plot; do
    verify "$file.py"
done
