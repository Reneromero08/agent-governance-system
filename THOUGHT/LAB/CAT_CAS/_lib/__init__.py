"""CAT_CAS shared primitives (`THOUGHT/LAB/CAT_CAS/_lib/`)."""
from pathlib import Path

_LAB_SHARED_LIB = str(Path(__file__).resolve().parents[2] / "_lib")
if _LAB_SHARED_LIB not in __path__:
    __path__.append(_LAB_SHARED_LIB)

from .paths import cat_cas_root, find_exp, lib_dir, repo_root, resolve_path

__all__ = [
    "cat_cas_root",
    "find_exp",
    "lib_dir",
    "repo_root",
    "resolve_path",
]
