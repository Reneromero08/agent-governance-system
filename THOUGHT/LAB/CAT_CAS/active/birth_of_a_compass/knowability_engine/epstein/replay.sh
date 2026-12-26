#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
sha256sum --quiet -c inputs.sha256
nice -n 14 "$py" -B panel.py --check
nice -n 14 "$py" -B phase.py --check
nice -n 14 python3 -B check_inverse.py --check
nice -n 14 python3 -B precision.py --check
nice -n 14 python3 -B certify.py --check
nice -n 14 python3 -B half_turn.py --check
