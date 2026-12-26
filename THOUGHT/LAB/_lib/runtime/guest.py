"""Utilities for new Compass guest harnesses. Never invoke a VM or create an output path."""
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess

from _lib.env_paths import lab_root


def scratch_parent():
    """Require an existing external, disk-backed allocation supplied by the launcher."""
    raw = os.environ.get("AGS_LAB_SCRATCH")
    if not raw:
        raise ValueError("Supply AGS_LAB_SCRATCH from the managed launcher")
    path = Path(raw)
    if (not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir()
            or path.is_relative_to(lab_root().parents[1]) or path == Path("/")
            or path.is_relative_to("/tmp") or not os.access(path, os.W_OK | os.X_OK)):
        raise ValueError("Expected writable external Scratch with no symlinks")
    fs, device = subprocess.check_output(
        ["findmnt", "--noheadings", "--output", "FSTYPE,MAJ:MIN", "--target", str(path)],
        text=True).split()
    block = Path("/sys/dev/block") / device
    if (fs in {"tmpfs", "ramfs", "devtmpfs"} or not block.exists()
            or block.resolve(strict=True).name.startswith(("zram", "ram", "loop"))):
        raise ValueError("Scratch must be on a verified disk filesystem")
    return path


def expected_tape_sha(seed):
    """Compass Waves 26D-35. Hash 1024 little-endian uint32 LCG outputs after stepping."""
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Expected a uint32 packet seed")
    tape = bytearray(4096)
    for offset in range(0, len(tape), 4):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        struct.pack_into("<I", tape, offset, seed)
    return sha256(tape).hexdigest()
