#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
case "${1:-}" in
  score|replay) ;;
  *) echo 'Use score once, or replay.' >&2; exit 2 ;;
esac
: "${AGS_LAB_SCRATCH:?Set AGS_LAB_SCRATCH to a managed disk payload}"
test -d "$AGS_LAB_SCRATCH"
case "$(stat -f -c %T "$AGS_LAB_SCRATCH")" in tmpfs|ramfs) exit 2 ;; esac
export TMPDIR="$AGS_LAB_SCRATCH" TEMP="$AGS_LAB_SCRATCH" TMP="$AGS_LAB_SCRATCH"
export PYTHONDONTWRITEBYTECODE=1
exec "$root/.venv-linux/bin/python" -B scientist_run.py "$1" "$AGS_LAB_SCRATCH/scientist-085-$1-$$"
