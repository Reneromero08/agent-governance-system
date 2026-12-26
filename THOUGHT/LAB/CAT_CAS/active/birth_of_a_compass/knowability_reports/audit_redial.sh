#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/.venv-linux/bin/python" -B audit_redial.py
exec "$root/.venv-linux/bin/python" -B redial_conflicts.py check
