#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
export PYTHONPATH="$(git rev-parse --show-toplevel)/THOUGHT/LAB"
nice -n 14 python3 -B freeze.py --check
nice -n 14 "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B audit.py --check
nice -n 14 python3 -B capacity.py --check
nice -n 14 python3 -B certify.py --check
