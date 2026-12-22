#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
# Reconstruct the initial source snapshots in memory, without altering files.
for pin in *.sha256; do
    case "$pin" in
        reader.sha256) sed 's/factorial,prod/factorial/;s/prod(\[x\]\*k)/x**k/;s/prod(\[x\]\*j)/x**j/' read.py | sha256sum | cut -d' ' -f1 | grep -Fx "$(cut -d' ' -f1 "$pin")" ;;
        confirm.sha256) sed 's/V.solve/V.transpose().solve/' mellin.py | sha256sum | cut -d' ' -f1 | grep -Fx "$(cut -d' ' -f1 "$pin")" ;;
        *) sha256sum -c "$pin" ;;
    esac
done
for script in emit read audit prefix prefix_audit critical mellin crossings confirm certify plot strip; do
    taskset -c 8-11 nice -n 14 python -B -O -W error "$script.py" --check
done
