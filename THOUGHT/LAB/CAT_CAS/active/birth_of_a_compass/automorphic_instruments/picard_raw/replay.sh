#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh --check
sha256sum -c split.sha256
for script in split inspect_split residual euler certify; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$script.py" --check
done
