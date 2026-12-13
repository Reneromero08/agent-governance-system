"""Path resolution helpers for CAT_CAS (`_lib/paths.py`).

Resolves pre-refactor legacy paths (e.g. `7_decoder/...`) and moved bulk data
paths (e.g. `dormant_gold/d07_pmu_carrier_tomography/.../*.tsv` ->
`data/family10h_dumps/...`) using longest-prefix boundary matching over
`control/path_aliases.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ALIAS_CACHE: Optional[List[Tuple[str, str]]] = None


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


def _load_aliases() -> List[Tuple[str, str]]:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        alias_file = cat_cas_root() / "control" / "path_aliases.json"
        raw_map: Dict[str, str] = {}
        if alias_file.is_file():
            data = json.loads(alias_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw_map = data.get("aliases", data) if isinstance(data.get("aliases"), dict) else data
        # Read aliases for the six shared family10h inputs are independent of
        # the historical move ledger. Writers must use package-local paths.
        schedules = lib_dir() / "family10h_schedule_aliases.json"
        if schedules.is_file():
            raw_map.update(json.loads(schedules.read_text(encoding="utf-8")))
        # Normalize slashes and sort longest old_prefix first for exact boundary matching
        items = [
            (str(k).replace("\\", "/").strip("/"), str(v).replace("\\", "/").strip("/"))
            for k, v in raw_map.items()
        ]
        _ALIAS_CACHE = sorted(items, key=lambda kv: (-len(kv[0]), kv[0]))
    return _ALIAS_CACHE


def _rewrite_once(cc_rel: str) -> Optional[str]:
    norm = cc_rel.strip("/")
    for old_prefix, new_prefix in _load_aliases():
        if norm == old_prefix:
            return new_prefix
        if norm.startswith(old_prefix + "/"):
            return new_prefix + norm[len(old_prefix):]
    return None


def resolve_path(rel_path: str | Path, base: Optional[Path] = None) -> Path:
    """Resolve a CAT_CAS-relative, repo-relative, or absolute legacy path via path_aliases.json.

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
        # Handle legacy depth-mismatched paths containing THOUGHT/LAB/CAT_CAS/
        raw_abs = p.as_posix()
        marker = "THOUGHT/LAB/CAT_CAS/"
        if marker in raw_abs:
            tail = raw_abs.split(marker, 1)[1]
            cand = resolve_path(tail, base=cc)
            if cand.exists():
                return cand
        return p

    root = base if base is not None else repo_root()
    raw = str(rel_path).replace("\\", "/").lstrip("./")
    direct = root / raw
    if direct.exists():
        return direct

    cc = cat_cas_root()
    prefix = ""
    cc_rel = raw
    if raw.startswith("THOUGHT/LAB/CAT_CAS/"):
        prefix = "THOUGHT/LAB/CAT_CAS/"
        cc_rel = raw[len(prefix):]
    elif root == repo_root() and (cc / raw).exists():
        return cc / raw

    # Follow up to 4 alias hops cleanly
    cur = cc_rel
    seen = {cur}
    for _ in range(4):
        nxt = _rewrite_once(cur)
        if nxt is None or nxt in seen:
            break
        seen.add(nxt)
        cand_cc = cc / nxt
        if cand_cc.exists():
            return cand_cc
        cand_root = root / (prefix + nxt)
        if cand_root.exists():
            return cand_root
        cur = nxt

    return direct


def find_exp(prefix: str) -> Path:
    """Locate an experiment dir by its NN_ or NNx_ prefix deterministically."""
    hits = [p for p in cat_cas_root().rglob(f"{prefix}*") if p.is_dir() and p.name.startswith(prefix)]
    if not hits:
        raise FileNotFoundError(prefix)
    return sorted(hits, key=lambda p: (len(p.as_posix()), p.as_posix()))[0]
