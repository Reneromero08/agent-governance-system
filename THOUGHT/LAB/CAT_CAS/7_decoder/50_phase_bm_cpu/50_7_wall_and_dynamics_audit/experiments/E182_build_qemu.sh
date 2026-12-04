#!/bin/bash
# E182_build_qemu.sh - build QEMU 10.2.4 with the qemu_phase_tape device.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${QEMU_WORK:-/tmp/opencode}
SRC="$WORK/qemu-10.2.4"
if [ ! -d "$SRC" ]; then
  cd "$WORK"
  [ -f qemu-10.2.4.tar.xz ] || curl -L --fail -o qemu-10.2.4.tar.xz \
    https://download.qemu.org/qemu-10.2.4.tar.xz
  echo "821b545b92f165e57dddccac5077d76d4d436a226595b8813ad59306bbfd0746  qemu-10.2.4.tar.xz" \
    | sha256sum -c -
  tar xf qemu-10.2.4.tar.xz
fi
DEVICE_C=${DEVICE_C:-$HERE/E182_qemu_phase_tape.c}
cp "$DEVICE_C" "$SRC/hw/misc/qemu-phase-tape.c"
python3 - "$SRC" <<'PY'
import sys
from pathlib import Path
src=Path(sys.argv[1])
k=src/'hw/misc/Kconfig'; text=k.read_text()
anchor="config EDU\n    bool\n    default y if TEST_DEVICES\n    depends on PCI && MSI_NONBROKEN\n"
block="\nconfig QEMU_PHASE_TAPE\n    bool\n    default y if PCI\n    depends on PCI\n"
if 'config QEMU_PHASE_TAPE' not in text:
    assert anchor in text
    k.write_text(text.replace(anchor, anchor+block, 1))
m=src/'hw/misc/meson.build'; text=m.read_text()
anchor="system_ss.add(when: 'CONFIG_EDU', if_true: files('edu.c'))\n"
line="system_ss.add(when: 'CONFIG_QEMU_PHASE_TAPE', if_true: files('qemu-phase-tape.c'))\n"
if 'qemu-phase-tape.c' not in text:
    assert anchor in text
    m.write_text(text.replace(anchor, anchor+line, 1))
print('device installed')
PY
mkdir -p "$SRC/build"
cd "$SRC/build"
../configure --target-list=x86_64-softmmu --disable-docs --disable-werror
ninja -j"$(nproc)"
ls -lh qemu-system-x86_64
