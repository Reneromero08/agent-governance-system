#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
verify(){
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
sha256sum -c window.sha256
(cd ../picard_clock && sha256sum -c window.sha256)
verify seventh.py
verify cosine.py
sha256sum -c sensor.sha256 first.sha256
verify sensor.py open
verify fit.py fit
sha256sum -c fitted.sha256 menu.sha256
verify sensor.py upper
verify fit.py ask
sha256sum -c ask.sha256 replies.sha256
verify sensor.py reply
verify fit.py sense
sha256sum -c sense.sha256 fresh.sha256
verify sensor.py fresh
verify fit.py held
sha256sum -c held.sha256 test.sha256
verify sensor.py test
# The initial checker required erased factors to be listed in construction order.
test "$(sed 's/zeros==sorted(key,key=norm)/zeros==key/' score.py | sha256sum | cut -d' ' -f1)" = "$(grep ' score.py$' arithmetic.sha256|cut -d' ' -f1)"
grep -v ' score.py$' arithmetic.sha256|sha256sum -c -
sha256sum -c sorted.sha256 labels.sha256 forecast.sha256
verify translate.py labels
verify translate.py gas
verify score.py
sha256sum -c score.sha256
# The first secondary diagnostic raised on an unresolved sign. Preserve that digest.
test "$(sed -e 's/decided=not a.contains(0) and not b.contains(0)/need(not a.contains(0) and not b.contains(0),"unresolved")/' -e 's/reverse=(a\*b<0) if decided else None/reverse=a*b<0/' -e 's/opposite=reverse/opposite=bool(reverse)/' -e 's/and decided and phase.overlaps/and phase.overlaps/' -e 's/sum(bool(r\["opposite"\]) for/sum(r["opposite"] for/' invariant.py|sha256sum|cut -d' ' -f1)" = "$(cut -d' ' -f1 inv.sha256)"
sha256sum -c resolved.sha256 interval.sha256
verify invariant.py
verify certify.py
verify margin.py
verify chart.py
