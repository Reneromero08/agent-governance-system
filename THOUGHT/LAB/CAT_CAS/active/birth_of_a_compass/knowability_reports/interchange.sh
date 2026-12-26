#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
# Keep the FP64 reduction order reproducible for 4-wide products.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$root/.venv-linux/bin/python" -B interchange_run.py "${1:-replay}"
