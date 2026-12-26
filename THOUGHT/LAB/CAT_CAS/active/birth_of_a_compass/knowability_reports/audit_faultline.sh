#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-verify}" != witness ]]; then
    "$root/.venv-linux/bin/python" -B audit_faultline.py "${1:-verify}"
fi
exec "$root/.venv-linux/bin/python" -B faultline_witness.py
