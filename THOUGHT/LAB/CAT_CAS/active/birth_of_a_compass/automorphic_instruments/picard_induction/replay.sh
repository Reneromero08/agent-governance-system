#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 ingress.sha256 solver.sha256 analysis.sha256
verify input.py
verify recover.py
sha256sum -c spatial.sha256
for m in train test; do
    for n in 2 5 9 13 17; do verify branch.py "$n" "$m"; done
    verify infer.py "$m"
    if [[ "$m" == train ]]; then sha256sum -c model.sha256; fi
done
sha256sum -c scores.sha256 judge.sha256 proof.sha256
verify audit.py
verify finite.py
verify certify.py
verify chart.py
