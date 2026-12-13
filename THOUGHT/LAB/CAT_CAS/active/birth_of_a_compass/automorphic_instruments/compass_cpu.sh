#!/usr/bin/env bash
# Run one Compass Python job. All invocations share the same four logical CPUs.
# FRAME: calibration
# CARRIER: catalytic_tape
# REPRO: bash compass_cpu.sh -c 'import os; print(os.sched_getaffinity(0), os.nice(0))'
# MOONSHOT_BRANCH: birth_of_a_compass
# CORE_TARGET: Q34 reproduce prime and wave measurements on a shared workstation
# BRANCH_STATUS: OPEN
# OFF_MOONSHOT: local process limits for numerical replay
# OFF-FRAME: launch only, no measurement
set -euo pipefail

if (( $# == 0 )); then
    printf 'Usage: bash compass_cpu.sh SCRIPT [ARGS...]\n' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# Matplotlib can silently fall back to /tmp if a sandbox hides the cache.
# Check directories in order, before giving a library the chance to do that.
scratch=$(realpath -e -- "${TMPDIR:?Set TMPDIR to the managed Lab Scratch payload}")
check_disk() {
    local kind
    kind=$(findmnt -n -T "$1" -o FSTYPE)
    case "$kind" in
        ext4|xfs|btrfs|zfs) ;;
        *) printf 'Expected disk-backed Scratch at %s, got %s\n' "$1" "$kind" >&2; exit 2 ;;
    esac
    if [[ ! -d $1 || ! -w $1 || ! -x $1 ]]; then
        printf 'Scratch is not writable here: %s\n' "$1" >&2
        exit 2
    fi
}
check_disk "$scratch"
export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
export XDG_CACHE_HOME="$scratch/cache" PYTHONPYCACHEPREFIX="$scratch/bytecode"
export COVERAGE_FILE="$scratch/.coverage" MPLCONFIGDIR="$scratch/cache/matplotlib"
for directory in "$XDG_CACHE_HOME" "$MPLCONFIGDIR"; do
    if [[ -L $directory ]]; then
        printf 'Unexpected cache link at %s\n' "$directory" >&2
        exit 2
    fi
    mkdir -p -- "$directory"
    check_disk "$directory"
done

# Only the Python process and its descendants inherit these settings.
exec taskset -c 8-11 nice -n 14 python3 -B "$@"
