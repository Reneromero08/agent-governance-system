#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
seal() {
    if [[ "$1" == "--check" ]]; then
        sha256sum -c "$2.sha256"
    else
        local file=$2
        shift 2
        (set -C; sha256sum "$@" > "$file.sha256")
    fi
}
sha256sum -c freeze.sha256
py() { taskset -c 8-11 nice -n 14 python -B -O -W error "$@"; }
py source.py commit "$@"
seal "${1:-run}" commitment keys.json
py source.py open "$@"
py reader.py choose "$@"
seal "${1:-run}" chosen gas.json requests.json
py source.py reply "$@"
py reader.py predict "$@"
seal "${1:-run}" sealed reply.json predictions.json
