#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
repo="$(git rev-parse --show-toplevel)"
py="${RECORD_PYTHON:-$repo/.venv-linux/bin/python}"
export PYTHONPATH="$repo/THOUGHT/LAB${PYTHONPATH:+:$PYTHONPATH}"
# The local Lab environment has a disk-cached cp314 wheel of python-flint 0.9.
# On another machine install it in RECORD_PYTHON instead.
if ! "$py" -B -c 'import flint' 2>/dev/null; then
    wheel="$HOME/.cache/uv/archive-v0/ORBzVsAQLCErqZjx"
    test -f "$wheel/python_flint-0.9.0.dist-info/WHEEL"
    export PYTHONPATH="$wheel:$PYTHONPATH"
fi
run() {
    nice -n 14 timeout 1800s "$py" -B "$@"
}
run geometry27.py --check
run design27.py --check
run source27.py --check
run reader27.py --check
run verify27.py --check
run certify27.py --check
nice -n 14 timeout 120s python3 -B figure27.py --check
printf '%s\n' 'E27 geometry, frozen filters, anonymous forecasts, rivals, shell and wave controls, kernel and figure verified.'
