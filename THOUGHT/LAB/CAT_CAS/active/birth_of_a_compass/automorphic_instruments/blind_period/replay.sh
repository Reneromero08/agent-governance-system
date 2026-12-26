#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
for file in *.sha256; do
    case "$file" in
        generator.sha256|scoring.sha256) continue ;;
        contour.sha256) tail -n +2 "$file" | sha256sum -c --quiet - ;;
        *) sha256sum -c --quiet "$file" ;;
    esac
done
stage() {
    if command -v taskset >/dev/null && taskset -c 8-11 true 2>/dev/null; then
        taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
    else
        python -B -O -W error "$@" --check
    fi
}
stage records.py
stage sensor.py initial
stage learn.py
stage sensor.py link
stage forecast.py commit
stage sensor.py extra
stage forecast.py test
stage grade.py
stage cube_sensor.py
stage faces.py
stage cube_grade.py
stage uniform.py
stage picard.py
stage site.py
stage certify.py
stage plot.py
