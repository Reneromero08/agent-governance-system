"""Output path resolution for Q51 experiments.

Q51 code is standalone: it may be launched from any working directory, including
a linked worktree whose ``.git`` is a file. Generated artifacts must never be
written back into the source tree or the retired ``MODEL_TESTS`` layout.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _lab_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "_lib" / "env_paths.py").is_file():
            return parent
    raise RuntimeError("THOUGHT/LAB root not found")


def _env_paths() -> Any:
    lab = _lab_root()
    if str(lab) not in sys.path:
        sys.path.insert(0, str(lab))
    from _lib import env_paths

    return env_paths


def outputs_root() -> Path:
    """Return the Q51 generated-output root (managed disk, never source)."""
    return _env_paths().outputs_dir("q51")


def output_dir(*parts: str) -> Path:
    """Return a named directory below the Q51 output root."""
    return outputs_root().joinpath(*parts)
