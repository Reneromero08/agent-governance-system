#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
repo="$(git rev-parse --show-toplevel)"
export PYTHONPATH="$repo/THOUGHT/LAB"
nice -n 14 python3 -B instrument.py --check
nice -n 14 timeout 600s "$repo/.venv-linux/bin/python" -B verify.py --check
nice -n 14 "$repo/.venv-linux/bin/python" -B certify.py --check
nice -n 14 python3 -B figure.py
printf '%s\n' 'Forecast, exact packets, proof receipt and figure match.'
