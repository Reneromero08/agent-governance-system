#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/.venv-linux/bin/python" -B audit_resound.py "${1:-verify}"
exec "$root/.venv-linux/bin/python" -B resound_limits.py
