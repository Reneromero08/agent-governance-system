#!/usr/bin/env bash
# Read three original proof records with their pinned FormalGen imports.
set -euo pipefail
lab=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$lab"
python=$(command -v python3)
lean --version | grep -F 'version 4.35.0,'
scratch=$("$python" -B - <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
from CAPABILITY.TOOLS.utilities.ags_lab import resolve_scratch
print(resolve_scratch(Path(os.environ["AGS_LAB_SCRATCH"])))
PY
)
work=$(mktemp -d "$scratch/compass-proofs.XXXXXXXX")
modules=$("$python" -B -m _refactor.compass_auditors --proof-modules)
mounts=()
while read -r file blob; do
    test -f "$lab/$file"
    git cat-file blob "$blob" > "$work/$blob"
    test "$(git hash-object "$work/$blob")" = "$blob"
    mounts+=(--ro-bind "$work/$blob" "$lab/$file")
done <<< "$modules"
export OPENBLAS_NUM_THREADS=1 TMPDIR="$work"
for script in asking_for_help/run_consult.py anonymous_memory/run_memory.py steering_inquiry/run_steering.py; do
    echo "Checking $script with FormalGen from the verified proof snapshot"
    cd "$lab/CAT_CAS/active/birth_of_a_compass/${script%/*}"
    bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net --bind "$work" "$work" \
        "${mounts[@]}" -- "$python" -B "${script##*/}" check
done
