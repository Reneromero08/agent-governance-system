#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c joint.sha256
taskset -c 8-11 nice -n 14 python -B -O -W error corners_source.py "$@"
if [[ $# -gt 0 ]]; then sha256sum -c tape.sha256; else (set -C; sha256sum forms.json visible.json > tape.sha256); fi
taskset -c 8-11 nice -n 14 python -B -O -W error corners.py "$@"
if [[ $# -gt 0 ]]; then sha256sum -c guesses.sha256; else (set -C; sha256sum guesses.json > guesses.sha256); fi
