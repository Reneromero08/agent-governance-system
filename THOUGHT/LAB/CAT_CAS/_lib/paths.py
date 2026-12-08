import json
from pathlib import Path
from typing import Dict, Optional

_ALIAS_CACHE: Optional[Dict[str, str]] = None


def _load_aliases() -> Dict[str, str]:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        alias_file = cat_cas_root() / "control" / "path_aliases.json"
        if alias_file.is_file():
            _ALIAS_CACHE = json.loads(alias_file.read_text(encoding="utf-8"))
        else:
            _ALIAS_CACHE = {}
    return _ALIAS_CACHE


def resolve_path(rel_path: str | Path, base: Optional[Path] = None) -> Path:
    """Resolve a CAT_CAS-relative or repo-relative path via control/path_aliases.json."""
    root = base if base is not None else repo_root()
    raw = str(rel_path).replace("\\", "/")
    direct = root / raw
    if direct.exists():
        return direct
    for old_prefix, new_prefix in _load_aliases().items():
        if old_prefix in raw:
            cand = root / raw.replace(old_prefix, new_prefix, 1)
            if cand.exists():
                return cand
    return direct


def repo_root() -> Path:
    for a in Path(__file__).resolve().parents:
        if (a / ".git").exists():
            return a
    raise RuntimeError("repo root (.git) not found")


def cat_cas_root() -> Path:
    for a in Path(__file__).resolve().parents:
        if a.name == "CAT_CAS":
            return a
    raise RuntimeError("CAT_CAS root not found")


def lib_dir() -> Path:
    return cat_cas_root() / "_lib"


def eigen_buddy_rust() -> Path:
    return repo_root() / "THOUGHT" / "LAB" / "EIGEN_BUDDY" / "core" / "rust_ffi" / "target" / "release"


def find_exp(prefix: str) -> Path:
    # locate an experiment dir by its NN_ or NNx_ prefix anywhere under CAT_CAS (flat or in a track)
    hits = [p for p in cat_cas_root().rglob(f"{prefix}*") if p.is_dir() and p.name.startswith(prefix)]
    if not hits:
        raise FileNotFoundError(prefix)
    return sorted(hits, key=lambda p: len(str(p)))[0]
