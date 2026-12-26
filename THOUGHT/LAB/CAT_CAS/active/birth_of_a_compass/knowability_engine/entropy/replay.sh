#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAN_NUM_THREADS=1
repo="$(git rev-parse --show-toplevel)"
py="${ENTROPY_PYTHON:-$repo/.venv-linux/bin/python}"
export PYTHONPATH="$repo/THOUGHT/LAB${PYTHONPATH:+:$PYTHONPATH}"
# The local Lab environment has a disk-cached cp314 wheel of python-flint 0.9.
# On another machine install it in ENTROPY_PYTHON instead.
if ! "$py" -B -c 'import flint' 2>/dev/null; then
    wheel="$HOME/.cache/uv/archive-v0/ORBzVsAQLCErqZjx"
    test -f "$wheel/python_flint-0.9.0.dist-info/WHEEL"
    export PYTHONPATH="$wheel:$PYTHONPATH"
fi
verify_e20_step() {
    nice -n 12 timeout 1800s "$py" -B "$@" --check
}
verify_e20_step calibrate20.py learn
verify_e20_step group20.py
verify_e20_step calibrate20.py menu
for script in instrument release20 reader20 verify20 certify20; do
    verify_e20_step "$script.py"
done
nice -n 12 timeout 120s python3 -B figure20.py --check
printf '%s\n' 'E20 grouping, calibrations, instruments, rivals, packets, bounds, Lean and chart verified.'
