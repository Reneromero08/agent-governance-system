#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
export PYTHONDONTWRITEBYTECODE=1
exec "$root/.venv-linux/bin/python" -B overtone_run.py "${1:-replay}"
