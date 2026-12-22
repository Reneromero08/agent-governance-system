#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c window.sha256
(cd ../picard_clock && sha256sum -c window.sha256)
verify sixth.py
verify cosine.py
sha256sum -c spatial.sha256
sha256sum -c protocol.sha256
verify space.py
sha256sum -c opening.sha256
verify reader.py ask
sha256sum -c questions.sha256
verify sign.py
sha256sum -c reply.sha256
verify reader.py decide
sha256sum -c decisions.sha256
verify forecast.py
sha256sum -c forecast.sha256
# Tuples round-trip through JSON arrays in the saved grade.
test "$(sed 's/record("grade",json.loads(json.dumps(ans)))/record("grade",ans)/' grade.py | sha256sum | cut -d' ' -f1)" = "$(head -1 grading.sha256 | cut -d' ' -f1)"
tail -n +2 grading.sha256 | sha256sum -c -
sha256sum -c serial.sha256
verify grade.py
sha256sum -c angular.sha256
# Pin the sole change after a nonfinite ball in a sphere inversion.
test "$(sed 's/w.real\*w.real+w.imag\*w.imag/w.real**2+w.imag**2/' ring.py|sha256sum|cut -d' ' -f1)" = "$(grep ' ring.py$' ring.sha256|cut -d' ' -f1)"
grep -v ' ring.py$' ring.sha256 | sha256sum -c -
sha256sum -c repaired.sha256
verify ring.py
sha256sum -c curves.sha256
verify bearing.py
sha256sum -c bearing.sha256
sha256sum -c check_phase.sha256
verify compare.py
verify certify.py
verify chart.py
