#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
repo="$(git rev-parse --show-toplevel)"
py="${MIRROR_PYTHON:-$repo/.venv-linux/bin/python}"
export PYTHONPATH="$repo/THOUGHT/LAB${PYTHONPATH:+:$PYTHONPATH}"
# The local Lab environment has a disk-cached cp314 wheel of python-flint 0.9.
# On another machine install it in MIRROR_PYTHON instead.
if ! "$py" -B -c 'import flint' 2>/dev/null; then
    wheel="$HOME/.cache/uv/archive-v0/ORBzVsAQLCErqZjx"
    test -f "$wheel/python_flint-0.9.0.dist-info/WHEEL"
    export PYTHONPATH="$wheel:$PYTHONPATH"
fi
for script in compile_bank source reader; do
    nice -n 14 timeout 600s "$py" -B "$script.py" --check
done
nice -n 14 timeout 600s python3 -B independent.py --check
nice -n 14 timeout 600s "$py" -B audit.py --check
nice -n 14 timeout 120s "$py" -B certify.py --check
nice -n 14 timeout 60s python3 -B figure.py
printf '%s\n' 'E13 bank, two audits, blind decisions, Lean checks and chart replayed.'
