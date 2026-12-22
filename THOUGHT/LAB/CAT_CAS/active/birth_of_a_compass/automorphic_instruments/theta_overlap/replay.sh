#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 design.sha256
verify emit.py start
sha256sum -c initial.sha256 rule.sha256
verify learn.py ask
sha256sum -c ask.sha256
verify ask.py
sha256sum -c responses.sha256
verify learn.py decide
sha256sum -c calls.sha256
verify learn.py pair
sha256sum -c relations.sha256
verify emit.py test
sha256sum -c fresh.sha256 auditcode.sha256
verify audit.py
sha256sum -c scores.sha256
verify symmetry.py
verify certify.py
verify chart.py
sha256sum -c radial_plan.sha256
verify radial.py
sha256sum -c radial.sha256
