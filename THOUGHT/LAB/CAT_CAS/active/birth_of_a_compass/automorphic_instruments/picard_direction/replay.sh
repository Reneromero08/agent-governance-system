#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c plan.sha256 ingress.sha256 kernel.sha256
verify filter.py
for j in {0..7}; do verify spatial.py "$j"; done
sha256sum -c measured.sha256 continuation.sha256
for j in {0..7}; do verify continue_wave.py "$j"; done
sha256sum -c moments.sha256 corrected.sha256
cmp key.json order.json
verify emit.py values
verify emit.py head
sha256sum -c packets.sha256
for m in response positive control; do verify reader.py "$m"; done
sha256sum -c decision.sha256 verification.sha256
verify bounds.py
verify reference.py
sha256sum -c reference.sha256
sha256sum -c findings.sha256
verify geometry.py
verify audit.py
verify certify.py
verify chart.py
