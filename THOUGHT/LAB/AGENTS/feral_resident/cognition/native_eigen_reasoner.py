"""Compatibility shim: delegates NativeEigenReasoner to canonical EIGEN_HOLO copy.

Canonical implementation lives at:
  THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/feral/reasoner.py

Keeping a single implementation prevents silent drift between AGENTS/feral_resident
and EIGEN_HOLO/eigen_buddy while preserving existing `from native_eigen_reasoner
import NativeEigenReasoner` callers (e.g., cognition/vector_brain.py).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    for p in start.resolve().parents:
        if (p / ".git").exists():
            return p
    raise RuntimeError("Repository root (.git) not found")


REPO_ROOT = _find_repo_root(Path(__file__))
CANONICAL_REASONER_PATH = (
    REPO_ROOT / "THOUGHT" / "LAB" / "EIGEN_HOLO" / "eigen_buddy" / "feral" / "reasoner.py"
)


def _load_canonical():
    mod_name = "eigen_buddy_feral_reasoner"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(CANONICAL_REASONER_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load canonical reasoner from {CANONICAL_REASONER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def __getattr__(name: str):
    if name == "NativeEigenReasoner":
        return getattr(_load_canonical(), "NativeEigenReasoner")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["NativeEigenReasoner", "CANONICAL_REASONER_PATH"]
