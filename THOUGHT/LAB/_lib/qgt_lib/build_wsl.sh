#!/bin/bash
set -e
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SCRATCH="${AGS_LAB_SCRATCH:-${THOUGHT_SCRATCH_DIR:?Set AGS_LAB_SCRATCH or THOUGHT_SCRATCH_DIR to managed disk Scratch}}"
BUILD="$(mktemp -d "$SCRATCH/qgt_build.XXXXXXXX")"
cd "$BUILD"
cmake "$SRC" -DCMAKE_BUILD_TYPE=Release
make -j4 2>&1 | tail -10
echo "=== Library files ==="
find "$BUILD/lib" -name "*.so*" -type f
echo "=== Copying to source build dir ==="
mkdir -p "$SRC/build/lib"
cp "$BUILD"/lib/libquantum_geometric.so* "$SRC/build/lib/"
echo "DONE"
