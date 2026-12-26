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
    nice -n 14 timeout 1200s "$py" -B "$@"
}
run waves25.py --check
run phase25.py --check
run forecast25.py --check
run templates25.py --check
run audit25.py --check
run certify25.py --check
nice -n 14 timeout 120s python3 -B figure25.py --check
printf '%s\n' 'E25 supports, limitations, full comparator, independent arithmetic, kernel and figure verified.'
