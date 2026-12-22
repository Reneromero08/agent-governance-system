#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 source.sha256 rule.sha256
verify lattice.py send
verify recover.py
sha256sum -c frozen.sha256 policy.sha256
verify classes.py ask
sha256sum -c questions.sha256
verify lattice.py answer
sha256sum -c replies.sha256
verify classes.py call
sha256sum -c choices.sha256 method.sha256
verify forecast.py
sha256sum -c predictions.sha256
verify lattice.py hold
sha256sum -c fresh.sha256 evidence.sha256
verify bounds.py
verify audit.py
verify nine.py
verify shortcut.py
verify certify.py
verify chart.py
