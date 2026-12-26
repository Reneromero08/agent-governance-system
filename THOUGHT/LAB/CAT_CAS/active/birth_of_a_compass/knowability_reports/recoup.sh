#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
# Keep reduction order consistent in small double-precision matrix products.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$root/.venv-linux/bin/python" -B recoup_run.py "${1:-replay}"
