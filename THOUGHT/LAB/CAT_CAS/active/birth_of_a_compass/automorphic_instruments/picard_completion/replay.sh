#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c window.sha256
(cd ../picard_clock && sha256sum -c window.sha256)
verify fifth.py
verify cosine.py
sha256sum -c field.sha256
verify field.py
sha256sum -c frozen.sha256
verify meter.py opening
sha256sum -c opening.sha256
verify infer.py fit
sha256sum -c inferred.sha256
verify meter.py transfer
sha256sum -c transfer.sha256
verify infer.py predict
sha256sum -c predicted.sha256
# The original grader compared a list with a tuple. Confirm that exact edit.
test "$(sed 's/need((s,t)==/need([s,t]==/' grade.py | sha256sum | cut -d' ' -f1)" = "$(head -1 grading.sha256 | cut -d' ' -f1)"
tail -n +2 grading.sha256 | sha256sum -c -
sha256sum -c corrected.sha256
verify meter.py sealed
sha256sum -c sealed.sha256
verify grade.py
verify absolute.py
verify audit.py
verify certify.py
