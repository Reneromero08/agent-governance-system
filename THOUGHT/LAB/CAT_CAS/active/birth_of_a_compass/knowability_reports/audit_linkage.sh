#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${AGS_LAB_SCRATCH:?Use a fresh managed disk payload}"
bash linkage.sh replay &
child=$!
wait "$child"
python3 -B audit_linkage.py "$AGS_LAB_SCRATCH/linkage-087-replay-$child"
