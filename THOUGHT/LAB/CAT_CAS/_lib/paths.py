"""Path resolution helpers for CAT_CAS (`_lib/paths.py`).

Resolves pre-refactor legacy paths (e.g. `7_decoder/...`) and moved bulk data
paths (e.g. `dormant_gold/d07_pmu_carrier_tomography/.../*.tsv` ->
`data/family10h_dumps/...`) using longest-prefix boundary matching over
`control/path_aliases.json`.
"""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
from typing import Optional

# Both Lab entry points share the same module, including its class identity.
# Fully qualified checkout imports have their own enclosing package.
if __package__ in ("_lib", "CAT_CAS._lib"):
    from _lib.env_paths import PathAliases
else:
    from .env_paths import PathAliases

_ALIAS_CACHE: Optional[PathAliases] = None


def repo_root() -> Path:
    # A Lab session can leave an empty .git mount point under THOUGHT/LAB.
    # A checkout has a Git directory with HEAD or a linked checkout's gitfile.
    for a in Path(__file__).resolve().parents:
        marker = a / ".git"
        if marker.is_file() or (marker / "HEAD").is_file():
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
    return repo_root() / "THOUGHT" / "LAB" / "EIGEN_HOLO" / "eigen_buddy" / "core" / "rust_ffi" / "target" / "release"


def _load_aliases() -> PathAliases:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        tables = []
        # Shared schedule redirects are for readers only. Keep them out of
        # the Lab resolver that also computes experiment output paths.
        for file in (cat_cas_root() / "control/path_aliases.json",
                     lib_dir() / "family10h_schedule_aliases.json"):
            if file.is_file():
                data = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    tables.append(data["aliases"] if isinstance(data.get("aliases"), dict) else data)
        _ALIAS_CACHE = PathAliases(*tables)
    return _ALIAS_CACHE


_LEGACY_MARKER = ("THOUGHT", "LAB", "CAT_CAS")


def _legacy_tail(parts):
    parts = tuple(parts)
    if any(not part or part in (".", "..") or ":" in part or "\x00" in part
           or "\\" in part or "/" in part for part in parts):
        return None
    for index in range(len(parts) - len(_LEGACY_MARKER)):
        if parts[index:index + len(_LEGACY_MARKER)] == _LEGACY_MARKER:
            tail = parts[index + len(_LEGACY_MARKER):]
            return Path(*tail) if tail else None
    return None


def _legacy_input(parts, cc):
    tail = _legacy_tail(parts)
    if tail is None:
        return None
    candidate = resolve_path(tail, base=cc)
    return candidate if candidate.exists() else None


def resolve_path(rel_path: str | Path, base: Optional[Path] = None) -> Path:
    """Resolve a CAT_CAS-, Lab- or repo-relative input, or an absolute legacy path.

    Uses true path-prefix boundary matching (never substring replacement) and supports
    multi-hop alias chains (e.g. Layer-0A -> Wave-2 -> Tier-A).
    """
    p = Path(rel_path)
    if p.is_absolute():
        if p.exists():
            return p
        # Try normalizing relative to CAT_CAS or repo root
        cc = cat_cas_root()
        rr = repo_root()
        for anchor in (cc, rr):
            try:
                rel = p.relative_to(anchor).as_posix()
                cand = resolve_path(rel, base=anchor)
                if cand.exists():
                    return cand
            except ValueError:
                pass
        # Handle legacy depth-mismatched paths with exact THOUGHT/LAB/CAT_CAS components.
        cand = _legacy_input(p.parts[1:], cc)
        if cand is not None:
            return cand
        return p

    root = Path(base) if base is not None else repo_root()
    raw = Path(str(rel_path).replace("\\", "/"))
    direct = root / raw
    if direct.exists() or ".." in raw.parts:
        return direct

    # On POSIX a Windows drive or UNC path is not Path.is_absolute().
    win = PureWindowsPath(str(rel_path))
    if win.is_absolute() and win.drive and win.parts:
        cand = _legacy_input(win.parts[1:], cat_cas_root())
        if cand is not None:
            return cand

    if raw.is_absolute():
        return direct

    cc = cat_cas_root()
    for prefix in (Path("THOUGHT/LAB/CAT_CAS"), Path("CAT_CAS")):
        if raw.is_relative_to(prefix):
            local = raw.relative_to(prefix)
            break
    else:
        prefix, local = Path(), raw

    # Keep an explicit base's live paths ahead of redirects. An existing
    # CAT_CAS input wins over an archived destination with the same name.
    if prefix.parts or root == repo_root():
        if (cc / local).exists():
            return cc / local

    def present(path: Path) -> bool:
        if path == local:
            return False  # The original spelling was checked above.
        return (cc / path).exists() or (root / prefix / path).exists()

    moved = _load_aliases().resolve(local, present)
    if moved is None:
        return direct
    return cc / moved if (cc / moved).exists() else root / prefix / moved


def find_exp(prefix: str) -> Path:
    """Locate an experiment dir by its NN_ or NNx_ prefix deterministically."""
    hits = [p for p in cat_cas_root().rglob(f"{prefix}*") if p.is_dir() and p.name.startswith(prefix)]
    if not hits:
        raise FileNotFoundError(prefix)
    return sorted(hits, key=lambda p: (len(p.as_posix()), p.as_posix()))[0]
