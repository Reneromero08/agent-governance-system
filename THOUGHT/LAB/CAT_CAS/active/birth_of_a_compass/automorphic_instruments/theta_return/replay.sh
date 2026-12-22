#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 design.sha256
verify source_theta.py panels
sha256sum -c observations.sha256
verify geometry.py learn
sha256sum -c fitted.sha256
verify source_theta.py spatial
sha256sum -c challenge.sha256
verify geometry.py predict
sha256sum -c answers.sha256
verify source_theta.py tips
sha256sum -c tips.sha256 final.sha256
verify decode.py
sha256sum -c decoded.sha256
verify dual.py physics
sha256sum -c roots.sha256
verify judge.py probe
sha256sum -c offer.sha256
verify dual.py gas
sha256sum -c gas.sha256
verify judge.py score
sha256sum -c scores.sha256
verify proof.py
verify certify.py
verify audit.py
verify chart.py
verify angles.py
