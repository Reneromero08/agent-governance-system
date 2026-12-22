#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c *.sha256 pre_switch.pin
for f in ../picard_turn/cross.py joint.py exact.py scalar.py disks.py audit.py switch.py certify.py plot.py verify.py; do
    if [[ "$f" == ../* ]]; then
        ( cd ../picard_turn && taskset -c 8-11 nice -n 14 python -B -O -W error cross.py --check )
    else
        taskset -c 8-11 nice -n 14 python -B -O -W error "$f" --check
    fi
done
