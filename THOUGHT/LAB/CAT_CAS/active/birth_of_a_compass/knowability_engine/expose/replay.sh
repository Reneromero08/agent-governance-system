#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
repo="$(git rev-parse --show-toplevel)"
export PYTHONPATH="$repo/THOUGHT/LAB"
py="$repo/.venv-linux/bin/python"
nice -n 14 timeout 600s "$py" -B access.py --check
nice -n 14 timeout 600s "$py" -B audit.py --check
nice -n 14 "$py" -B structure.py --check
nice -n 14 "$py" -B ranks.py --check
nice -n 14 "$py" -B certify.py --check
nice -n 14 python3 -B figure.py
printf '%s\n' 'Forecast, spectra, witnesses, physical readings, proof receipt and plot matched.'
