#!/usr/bin/env bash
# Read three original proof records with their pinned FormalGen imports.
set -euo pipefail
lab=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$lab"
python=$(command -v python3)
for script in asking_for_help/run_consult.py anonymous_memory/run_memory.py steering_inquiry/run_steering.py; do
    echo "Checking $script with FormalGen from the verified proof snapshot"
    "$python" -B -m _tools.compass_run --archived-formalgen "${script%/*}" "${script##*/}" check
done
