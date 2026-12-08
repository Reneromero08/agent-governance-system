"""Cross-lab shared primitives for THOUGHT/LAB (`THOUGHT/LAB/_lib/`)."""
from pathlib import Path

_CAT_CAS_LIB = str(Path(__file__).resolve().parent.parent / "CAT_CAS" / "_lib")
if _CAT_CAS_LIB not in __path__:
    __path__.append(_CAT_CAS_LIB)

from .env_paths import lab_root, llm_api_url, models_dir, python_exe, repo_root, resolve_path

__all__ = [
    "lab_root",
    "llm_api_url",
    "models_dir",
    "python_exe",
    "repo_root",
    "resolve_path",
]
