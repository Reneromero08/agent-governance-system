#!/usr/bin/env python3
"""Fail-closed installer for Phase-QEMU V14 into a QEMU 10.2.4 source tree.

Installs hw/misc/phase-qemu-v14.c and registers CONFIG_PHASE_QEMU_V14 in
hw/misc/Kconfig and hw/misc/meson.build without modifying any existing device.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

KCONFIG_BLOCK = (
    "\nconfig PHASE_QEMU_V14\n"
    "    bool\n"
    "    default y if PCI\n"
    "    depends on PCI\n"
)
MESON_LINE = "system_ss.add(when: 'CONFIG_PHASE_QEMU_V14', if_true: files('phase-qemu-v14.c'))\n"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qemu-src", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    qemu_src = args.qemu_src.resolve()
    version = (qemu_src / "VERSION").read_text().strip()
    if version != "10.2.4":
        raise SystemExit(f"Expected QEMU 10.2.4, got {version}")

    pkg_src = Path(__file__).resolve().parent / "qemu" / "hw" / "misc" / "phase-qemu-v14.c"
    dst_src = qemu_src / "hw" / "misc" / "phase-qemu-v14.c"
    kconfig = qemu_src / "hw" / "misc" / "Kconfig"
    meson = qemu_src / "hw" / "misc" / "meson.build"

    k_txt = kconfig.read_text()
    m_txt = meson.read_text()

    if args.check:
        print(f"qemu_version={version}")
        print(f"pkg_sha256={sha256_file(pkg_src)}")
        print(f"installed={dst_src.exists() and 'PHASE_QEMU_V14' in k_txt and 'PHASE_QEMU_V14' in m_txt}")
        return 0

    shutil.copy2(pkg_src, dst_src)
    if "config PHASE_QEMU_V14" not in k_txt:
        kconfig.write_text(k_txt.rstrip() + "\n" + KCONFIG_BLOCK)
    if "CONFIG_PHASE_QEMU_V14" not in m_txt:
        meson.write_text(m_txt.rstrip() + "\n" + MESON_LINE)

    print(f"INSTALLED phase-qemu-v14.c sha256={sha256_file(dst_src)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
