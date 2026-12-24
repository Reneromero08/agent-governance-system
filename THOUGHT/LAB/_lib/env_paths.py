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
import re
import subprocess
import shutil
import sys
from pathlib import Path, PureWindowsPath
from typing import Callable, Dict, Optional, Tuple

_ALIAS_CACHE: Optional[PathAliases] = None
_ENV_CFG_CACHE: Optional[Dict[str, str]] = None


def lab_root() -> Path:
    return Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    # An isolated Lab session may expose an empty .git mount inside THOUGHT/LAB.
    # Only the parent of THOUGHT owns this checkout, including linked checkouts.
    lab = lab_root()
    if lab.name == "LAB" and lab.parent.name == "THOUGHT":
        root = lab.parents[1]
        marker = root / ".git"
        if marker.is_file() or (marker / "HEAD").is_file():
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


def _resolve_elan_tool(tool_name: str, env_keys: Tuple[str, ...]) -> Optional[str]:
    """Accept only binaries reporting the stable release used by both Lab projects."""
    try:
        pin = (lab_root() / "CAT_CAS/_lib/lean/lean-toolchain").read_text(encoding="utf-8").strip()
        other = (lab_root() / "FORMALGEN/lean-toolchain").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    match = re.fullmatch(r"leanprover/lean4:v(\d+\.\d+\.\d+)", pin)
    if not match or pin != other:
        return None
    version = re.escape(match.group(1))
    pattern = (rf"^Lean \(version {version}," if tool_name == "lean"
               else rf"^Lake version .*\(Lean version {version}\)")

    def verified(candidate):
        if not candidate or not Path(candidate).is_file():
            return None
        try:
            proc = subprocess.run([candidate, "--version"], text=True, capture_output=True, timeout=10)
        except (OSError, UnicodeError, subprocess.SubprocessError):
            return None
        return str(candidate) if proc.returncode == 0 and re.match(pattern, proc.stdout) else None

    for key in env_keys:
        if os.environ.get(key):
            return verified(os.environ[key])
    configured = _load_env_cfg().get(f"{tool_name}_exe")
    if configured:
        return verified(configured)
    home = Path(os.environ.get("ELAN_HOME") or (Path.home() / ".elan"))
    exe = tool_name + (".exe" if os.name == "nt" else "")
    slug = pin.replace("/", "--").replace(":", "---")
    return (verified(home / "toolchains" / slug / "bin" / exe)
            or verified(shutil.which(tool_name)) or verified(home / "bin" / exe))


def lean_exe() -> Optional[str]:
    """Locate the Lean 4 binary across PATH, ELAN_HOME/bin, and ELAN_HOME/toolchains."""
    return _resolve_elan_tool("lean", ("THOUGHT_LEAN_BIN", "LEAN_BIN"))


def lake_exe() -> Optional[str]:
    """Locate the Lake build tool across PATH, ELAN_HOME/bin, and ELAN_HOME/toolchains."""
    return _resolve_elan_tool("lake", ("THOUGHT_LAKE_BIN", "LAKE_BIN"))


def lab_relative(path: Path) -> Path:
    """The move ledger records the same names under three different spellings."""
    if path.parts[:2] in (("THOUGHT", "LAB"), ("THOUGHT", "DEPRECATED")):
        return Path(*path.parts[2:])
    return path


class PathAliases:
    """Match whole path components, with caller-supplied checks for live paths."""

    def __init__(self, *tables: dict, ignore_case: bool = False):
        self._key = str.casefold if ignore_case else str
        self._moves = {}
        for table in tables:
            for old, new in table.items():
                if not isinstance(old, str) or not isinstance(new, str):
                    continue
                src, dst = (lab_relative(Path(s.replace("\\", "/"))) for s in (old, new))
                if any(not p.parts or ".." in p.parts or p.is_absolute() or PureWindowsPath(p).drive
                       or "\x00" in str(p) for p in (src, dst)):
                    continue
                self._moves.setdefault(self._key(src.as_posix()), set()).add((src, dst))

    def resolve(self, local: Path, present: Callable[[Path], bool], *, allow_missing=False) -> Optional[Path]:
        """Stop at the first existing path, including any live replacement at the old name."""
        if not local.parts or local.is_absolute() or ".." in local.parts:
            return None
        seen = set()
        current = local
        while True:
            if present(current):
                return current
            for prefix in (current, *current.parents):
                key = self._key(prefix.as_posix())
                matches = self._moves.get(key)
                if matches:
                    if len(matches) != 1 or key in seen:
                        return None
                    seen.add(key)
                    source, destination = next(iter(matches))
                    tail = current.relative_to(prefix)
                    # A case-insensitive search must try the ledger's original
                    # spelling before falling through to an archived copy.
                    if source != prefix and present(source / tail):
                        return source / tail
                    current = destination / tail
                    break
            else:
                return current if seen and allow_missing else None


def _load_aliases() -> PathAliases:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        alias_file = lab_root() / "_refactor" / "path_aliases.json"
        raw: Dict[str, str] = {}
        if alias_file.is_file():
            data = json.loads(alias_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw = data.get("aliases", data) if isinstance(data.get("aliases"), dict) else data
        _ALIAS_CACHE = PathAliases(raw)
    return _ALIAS_CACHE


def resolve_path(rel_path: str | Path, base: Optional[Path] = None, must_exist: bool = False) -> Path:
    """Resolve a repo-relative or THOUGHT/LAB-relative legacy path via _refactor/path_aliases.json.

    Current files win over historical redirects. With `must_exist=False`,
    a missing leaf under a moved directory resolves to its new location.
    Absolute paths pass through. CAT_CAS shared input redirects are read-only
    and deliberately stay out of this writer-capable API.
    """
    p_in = Path(rel_path)
    if p_in.is_absolute() or str(rel_path).startswith("/"):
        return p_in

    root = Path(base) if base is not None else repo_root()
    raw = Path(str(rel_path).replace("\\", "/"))
    direct = root / raw
    if direct.exists() or ".." in raw.parts or raw.is_absolute():
        return direct

    local = lab_relative(raw)
    lab = lab_root()
    # A custom base owns its relative outputs. Only a repository base needs
    # the THOUGHT/LAB prefix added for short names.
    anchor = root
    if root.absolute() == lab.parents[1] or (root.absolute() != lab and local != raw):
        anchor /= "THOUGHT/LAB"
    target = _load_aliases().resolve(local, lambda p: (anchor / p).exists(), allow_missing=not must_exist)
    if target is not None:
        return anchor / target
    if local.parts and (anchor / local.parts[0]).is_dir():
        return anchor / local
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
