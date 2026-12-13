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
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ALIAS_CACHE: Optional[List[Tuple[str, str]]] = None
_ENV_CFG_CACHE: Optional[Dict[str, str]] = None


def lab_root() -> Path:
    return Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    # An isolated Lab session may expose an empty .git mount inside THOUGHT/LAB.
    # Only the parent of THOUGHT owns this checkout, including linked checkouts.
    lab = lab_root()
    if lab.name == "LAB" and lab.parent.name == "THOUGHT":
        root = lab.parents[1]
        if (root / ".git").exists():
            return root
    raise RuntimeError(f"Expected the AGS checkout above THOUGHT/LAB, got {lab}")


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


def _configured_models_dir() -> Optional[Path]:
    val = os.environ.get("THOUGHT_MODELS_DIR") or _load_env_cfg().get("models_dir")
    return Path(val) if val else None


def models_dir() -> Path:
    """Return external model weights root (env THOUGHT_MODELS_DIR or optional .env.paths.json)."""
    return _configured_models_dir() or lab_root() / "_models"


def qwen_27b_dir() -> Path:
    """Resolve Qwen3.6 shards, including older flat local model stores."""
    override = os.environ.get("THOUGHT_QWEN_27B_DIR")
    if override:
        return Path(override).expanduser().absolute()
    root = models_dir().expanduser().absolute()
    flat = root / "Qwen3.6-27B"
    nested = root / "Qwen" / flat.name
    return flat if flat.is_dir() and not nested.is_dir() else nested


def qwen_27b_gguf() -> Path:
    """Resolve the MTP file used by both the distiller and patcher."""
    override = os.environ.get("THOUGHT_GGUF_PATH")
    if override:
        return Path(override).expanduser().absolute()
    name = "Qwen3.6-27B-F16-mtp.gguf"
    candidate = qwen_27b_dir() / name
    flat = models_dir().expanduser().absolute() / name
    return flat if not candidate.exists() and flat.is_file() else candidate


def qwen_05b_dir() -> Path:
    """Locate the local Qwen2.5-0.5B student without fetching or moving it."""
    override = os.environ.get("THOUGHT_QWEN_05B_DIR")
    if override:
        return Path(override).expanduser().absolute()
    root = _configured_models_dir()
    if root:
        student = root.expanduser() / "Qwen/Qwen2.5-0.5B"
        if student.is_dir():
            return student.absolute()
    # A flat Holo directory alone must not redirect the pinned student.
    return lab_root() / "CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b"


def qwen_05b_holo() -> Path:
    """Prefer an existing flat cassette, then the organized external store."""
    filename = "qwen_0_5b_k128.holo"
    root = _configured_models_dir()
    if root is None:
        return lab_root() / "EIGEN_HOLO/eigen_buddy/cybernetic_truth" / filename
    root = root.expanduser()
    flat = root / filename
    nested = root / ".holo/qwen-0.5b" / filename
    if not flat.exists() and nested.is_file():
        return nested.absolute()
    return flat.absolute()


def outputs_dir(namespace: str = "") -> Path:
    """Return a disk-backed root for generated experiment artifacts.

    Precedence: ``THOUGHT_OUTPUT_DIR``, optional ``outputs_dir`` entry in
    ``.env.paths.json``, launcher-provided disk Scratch (``AGS_LAB_SCRATCH``
    or ``THOUGHT_SCRATCH_DIR``), then ``XDG_CACHE_HOME/ags`` (or
    ``~/.cache/ags``). The directory is not created here; callers create only
    what they emit.
    """
    val = os.environ.get("THOUGHT_OUTPUT_DIR") or _load_env_cfg().get("outputs_dir")
    if val:
        root = Path(val)
    else:
        scratch = os.environ.get("AGS_LAB_SCRATCH") or os.environ.get("THOUGHT_SCRATCH_DIR")
        if scratch:
            root = Path(scratch) / "outputs"
        else:
            cache_home = os.environ.get("XDG_CACHE_HOME")
            root = (Path(cache_home) if cache_home else Path.home() / ".cache") / "ags"
    return root / namespace if namespace else root


def output_file(relative: str) -> Path:
    """Prepare a generated result under the configured experiment output root."""
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Expected a path relative to the experiment output root")
    path = outputs_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def llm_api_url(default: str = "http://127.0.0.1:1234/v1") -> str:
    """Return local OpenAI-compatible LLM endpoint without hardcoding LAN IPs."""
    return os.environ.get("THOUGHT_LLM_API_URL") or _load_env_cfg().get("llm_api_url") or default


def llm_chat_url() -> str:
    """Resolve the chat endpoint for OpenAI-compatible model tests."""
    return llm_api_url().rstrip("/") + "/chat/completions"


def llm_model(default: str) -> str:
    """Keep each runner's default unless the user explicitly selects a model."""
    return os.environ.get("THOUGHT_LLM_MODEL", default)


def qgt_diffgeo_library() -> Path:
    """Find a user-selected bridge or the local build under the output root."""
    override = os.environ.get("THOUGHT_QGT_DIFFGEO")
    if override:
        return Path(override).expanduser().resolve()
    return (outputs_dir("qgt") / "libdiffgeo.so").resolve()


def _preferred_lean_toolchain_slug() -> Optional[str]:
    tc_file = lab_root() / "CAT_CAS" / "_lib" / "lean" / "lean-toolchain"
    if tc_file.is_file():
        raw = tc_file.read_text(encoding="utf-8").strip()
        if raw:
            # elan stores "leanprover/lean4:v4.35.0" as "leanprover--lean4---v4.35.0"
            return raw.replace("/", "--").replace(":", "---")
    return None


def _resolve_elan_tool(tool_name: str, env_keys: Tuple[str, ...]) -> Optional[str]:
    for key in env_keys:
        override = os.environ.get(key)
        if override and Path(override).is_file():
            return override
    cfg_val = _load_env_cfg().get(f"{tool_name}_exe")
    if cfg_val and Path(cfg_val).is_file():
        return cfg_val
    on_path = shutil.which(tool_name)
    if on_path:
        return on_path

    elan_home = Path(os.environ.get("ELAN_HOME") or (Path.home() / ".elan"))
    exe_suffix = ".exe" if os.name == "nt" else ""
    direct = elan_home / "bin" / f"{tool_name}{exe_suffix}"
    if direct.is_file():
        return str(direct)

    toolchains_dir = elan_home / "toolchains"
    if toolchains_dir.is_dir():
        preferred = _preferred_lean_toolchain_slug()
        if preferred:
            cand = toolchains_dir / preferred / "bin" / f"{tool_name}{exe_suffix}"
            if cand.is_file():
                return str(cand)
        for tc in sorted(toolchains_dir.iterdir(), reverse=True):
            cand = tc / "bin" / f"{tool_name}{exe_suffix}"
            if cand.is_file():
                return str(cand)
    return None


def lean_exe() -> Optional[str]:
    """Locate the Lean 4 binary across PATH, ELAN_HOME/bin, and ELAN_HOME/toolchains."""
    return _resolve_elan_tool("lean", ("THOUGHT_LEAN_BIN", "LEAN_BIN"))


def lake_exe() -> Optional[str]:
    """Locate the Lake build tool across PATH, ELAN_HOME/bin, and ELAN_HOME/toolchains."""
    return _resolve_elan_tool("lake", ("THOUGHT_LAKE_BIN", "LAKE_BIN"))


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
