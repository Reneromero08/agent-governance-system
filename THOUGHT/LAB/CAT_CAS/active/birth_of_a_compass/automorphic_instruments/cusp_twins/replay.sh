#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
# The gate requires a diagnostic prefix. Recover the sealed pre-gate text in memory.
for manifest in *.sha256; do
    case "$manifest" in
        relative_plan.sha256|second.sha256)
            while read -r digest name; do
                if [[ "$name" == PROJECTIVE.md || "$name" == TWO_ENDS.md ]]; then
                    sed 's/^Research-Gate: diagnostic /Research-Gate: /' "$name" | sha256sum | grep -q "^$digest "
                else
                    printf '%s  %s\n' "$digest" "$name" | sha256sum -c --quiet -
                fi
            done < "$manifest"
            ;;
        *) sha256sum -c --quiet "$manifest" ;;
    esac
done
run_stage() {
    if command -v taskset >/dev/null && taskset -c 8-11 true 2>/dev/null; then
        taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
    else
        python -B -O -W error "$@" --check
    fi
}
run_stage source.py logs
run_stage read.py scale
run_stage source.py arc
run_stage read.py decode
run_stage identify.py
run_stage verify.py
run_stage project_source.py slopes
run_stage blind.py ask
run_stage project_source.py arc
run_stage blind.py solve
run_stage audit.py
run_stage extension.py
run_stage high.py
run_stage ends.py
run_stage score.py
run_stage certify.py
run_stage plot.py
