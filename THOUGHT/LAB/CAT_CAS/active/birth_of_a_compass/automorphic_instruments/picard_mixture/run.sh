#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c repaired.sha256
taskset -c 8-11 nice -n 14 python -B -O -W error emit.py "$@"
if [[ $# -gt 0 ]]; then sha256sum -c data.sha256; else (set -C; sha256sum keys.json packet.json sensor.json > data.sha256); fi
taskset -c 8-11 nice -n 14 python -B -O -W error reader.py "$@"
if [[ $# -gt 0 ]]; then sha256sum -c predicted.sha256; else (set -C; sha256sum predictions.json > predicted.sha256); fi
