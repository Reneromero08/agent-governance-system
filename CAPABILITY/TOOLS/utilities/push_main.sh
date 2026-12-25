#!/usr/bin/env bash
set -euo pipefail

# One-command safe push for local `main`.
# Automatically pins origin/main..HEAD, checks Lab/Main scope, runs the
# isolated verification gate when needed (without touching staged files or
# live Lab WIP), and pushes through .githooks/pre-push.
#
# Usage:
#   ./CAPABILITY/TOOLS/utilities/push_main.sh              # verify + push
#   ./CAPABILITY/TOOLS/utilities/push_main.sh --dry-run    # inspect only
#   ./CAPABILITY/TOOLS/utilities/push_main.sh --check-only # verify + mint receipt only

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

if ! git rev-parse --git-dir >/dev/null 2>&1; then
  echo "ERROR: Not a git repository: $repo_root" >&2
  exit 2
fi

PYTHON_CMD=""
for candidate in .venv-linux/bin/python .venv/bin/python .venv/Scripts/python.exe python3 python; do
  if "$candidate" --version >/dev/null 2>&1; then
    PYTHON_CMD="$candidate"
    break
  fi
done
if [[ -z "$PYTHON_CMD" ]]; then
  echo "ERROR: No Python interpreter found." >&2
  exit 2
fi

if [[ -x "CAPABILITY/TOOLS/utilities/ensure_https_remote.sh" ]]; then
  "CAPABILITY/TOOLS/utilities/ensure_https_remote.sh" >/dev/null
fi

exec "$PYTHON_CMD" -B -m CAPABILITY.TOOLS.utilities.snapshot_gate "$@"
