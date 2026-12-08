#!/usr/bin/env python3
"""THOUGHT/LAB/_lib/env_paths.py - Unified cross-lab path, alias, and runtime environment resolver.

Replaces scattered hardcoded Windows drive paths (D:/, E:/, F:/), hardcoded
localhost/LAN LLM URLs, and Windows `.venv/Scripts/python.exe` launchers across
ORACLE, EIGEN_HOLO, AGENTS, and FORMULA.

Usage:
  python3 THOUGHT/LAB/_lib/env_paths.py --self-test
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ALIAS_CACHE: Optional[List[Tuple[str, str]]] = None
_ENV_CFG_CACHE: Optional[Dict[str, str]] = None


def lab_root() -> Path:
    return Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / ".git").exists():
            return p
    raise RuntimeError("Repository root (.git) not found")


def _load_env_cfg() -> Dict[str, str]:
    global _ENV_CFG_CACHE
    if _ENV_CFG_CACHE is None:
        cfg_file = lab_root() / ".env.paths.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            _ENV_CFG_CACHE = {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        else:
            _ENV_CFG_CACHE = {}
    return _ENV_CFG_CACHE


def python_exe() -> str:
    """Return the active cross-platform Python interpreter (never hardcoded Windows venv)."""
    override = os.environ.get("THOUGHT_PYTHON") or _load_env_cfg().get("python_exe")
    return override if override else sys.executable


def models_dir() -> Path:
    """Return external model weights root (env THOUGHT_MODELS_DIR or optional .env.paths.json)."""
    val = os.environ.get("THOUGHT_MODELS_DIR") or _load_env_cfg().get("models_dir")
    if val:
        return Path(val)
    return lab_root() / "_models"


def llm_api_url(default: str = "http://127.0.0.1:1234/v1") -> str:
    """Return local OpenAI-compatible LLM endpoint without hardcoding LAN IPs."""
    return os.environ.get("THOUGHT_LLM_API_URL") or _load_env_cfg().get("llm_api_url") or default


def _load_aliases() -> List[Tuple[str, str]]:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        alias_file = lab_root() / "_refactor" / "path_aliases.json"
        raw: Dict[str, str] = {}
        if alias_file.is_file():
            data = json.loads(alias_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw = data.get("aliases", data) if isinstance(data.get("aliases"), dict) else data
        items = [
            (str(k).replace("\\", "/").strip("/"), str(v).replace("\\", "/").strip("/"))
            for k, v in raw.items()
        ]
        _ALIAS_CACHE = sorted(items, key=lambda kv: (-len(kv[0]), kv[0]))
    return _ALIAS_CACHE


def resolve_path(rel_path: str | Path, base: Optional[Path] = None, must_exist: bool = False) -> Path:
    """Resolve a repo-relative or THOUGHT/LAB-relative legacy path via _refactor/path_aliases.json.

    When `must_exist` is False (default), returns the last rewritten alias target
    even if the file or directory has not been created yet (safe for writers).
    Absolute paths are returned as-is without stripping their leading separator.
    """
    p_in = Path(rel_path)
    if p_in.is_absolute() or str(rel_path).startswith("/"):
        return p_in

    root = base if base is not None else repo_root()
    raw = str(rel_path).replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    direct = root / raw
    if direct.exists():
        return direct

    cur = raw
    seen = {cur}
    last_rewritten: Optional[Path] = None
    for _ in range(4):
        rewritten = None
        for old_p, new_p in _load_aliases():
            if cur == old_p:
                rewritten = new_p
                break
            if cur.startswith(old_p + "/"):
                rewritten = new_p + cur[len(old_p):]
                break
        if rewritten is None or rewritten in seen:
            break
        seen.add(rewritten)
        cand = root / rewritten
        last_rewritten = cand
        if cand.exists():
            return cand
        cur = rewritten
    if not must_exist and last_rewritten is not None:
        return last_rewritten
    return direct


def self_test() -> int:
    assert lab_root().name == "LAB"
    assert (repo_root() / ".git").exists()
    assert Path(python_exe()).exists()
    assert llm_api_url().startswith("http")
    print("ENV_PATHS_SELF_TEST_PASS")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print(f"lab_root={lab_root()} python={python_exe()} llm_api_url={llm_api_url()}")
