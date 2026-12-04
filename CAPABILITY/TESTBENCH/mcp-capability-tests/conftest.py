"""Cross-worker OS lock for tests sharing the pinned phase65_registry directory."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / ".phase65_registry.lock"
SHARED_REGISTRY_MODULES = {
    "test_capability_pins",
    "test_capability_revokes",
    "test_capability_registry",
}


@pytest.fixture(autouse=True)
def _phase65_registry_file_lock(request: pytest.FixtureRequest) -> Generator[None, None, None]:
    """Serialize tests that mutate the canonical CAPABILITIES.json phase65_registry path."""
    mod_name = request.module.__name__.rsplit(".", 1)[-1]
    if mod_name not in SHARED_REGISTRY_MODULES:
        yield
        return

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+", encoding="utf-8") as lock_file:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
