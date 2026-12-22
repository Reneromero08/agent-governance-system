#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256
for f in pilot scale pairs infer algebra right guess direct cross left audit branch orbit certify economy anchors plot; do
    args=()
    if [[ "$f" == left ]]; then f=direct; args+=(--left); fi
    taskset -c 8-11 nice -n 14 python -B -O -W error "$f.py" --check "${args[@]}"
done
