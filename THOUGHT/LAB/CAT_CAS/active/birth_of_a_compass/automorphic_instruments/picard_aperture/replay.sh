#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 acquisition.sha256 design.sha256
verify field.py
verify budget.py
verify templates.py
verify emit.py
sha256sum -c packets.sha256
verify reader.py call
sha256sum -c calls.sha256
verify reader.py challenge
sha256sum -c decisions.sha256 evidence.sha256
verify proof.py
verify audit.py
verify certify.py
verify chart.py
