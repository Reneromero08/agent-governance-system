#!/usr/bin/env python3
"""Shared evidence paths for Exp 51 deterministic runs."""

from __future__ import annotations

import os
from pathlib import Path


FRONTIER_ROOT = Path(__file__).resolve().parents[1]


def artifact_root() -> Path:
    override = os.environ.get("EXP51_ARTIFACT_ROOT")
    root = Path(override).expanduser().resolve() if override else FRONTIER_ROOT / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def artifact_output_path(run_id: str) -> Path:
    if not run_id or any(character in run_id for character in ("/", "\\", "\x00")):
        raise ValueError("run_id must be a non-empty filename-safe identifier")
    return artifact_root() / f"{run_id}.json"
