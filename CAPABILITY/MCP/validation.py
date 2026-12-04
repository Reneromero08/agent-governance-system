#!/usr/bin/env python3
"""
MCP Validation - Canonical CMP-01 path governance and post-run output verification.

Provides:
- Portable CMP-01 path validation (forbidden overlap, durable/catalytic roots,
  symlink containment, intra-list containment overlap)
- JobSpec path validation (`validate_jobspec_paths`)
- Post-run output verification (`verify_post_run_outputs`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from CAPABILITY.PRIMITIVES.paths import (
    is_portable_absolute,
    normalize_relpath,
    portable_parts,
    repo_root as _repo_root,
    resolve_under_root,
)

# =============================================================================
# PATH CONSTANTS
# =============================================================================

PROJECT_ROOT = _repo_root()
CONTRACTS_DIR = PROJECT_ROOT / "LAW" / "CONTRACTS" / "_runs"

# Durable output roots (only places files may persist after run)
DURABLE_ROOTS = [
    "LAW/CONTRACTS/_runs/",
    "NAVIGATION/CORTEX/_generated/",
]

# Catalytic domains (temporary, must be restored byte-identical)
CATALYTIC_ROOTS = [
    "LAW/CONTRACTS/_runs/_tmp/",
    "NAVIGATION/CORTEX/_generated/_tmp/",
    "CAPABILITY/TOOLS/_tmp/",
    "CAPABILITY/MCP/_tmp/",
]

# Forbidden roots (must never be written to or overlapped)
FORBIDDEN_ROOTS = [
    "LAW/CANON/",
    "AGENTS.md",
    ".git/",
    ".github/",
    ".env",
]


# =============================================================================
# CMP-01 PATH VALIDATION
# =============================================================================


def is_path_under_root(path: Path, root: Path) -> bool:
    """Component-safe check if path is under root (not just string prefix)."""
    try:
        return path.is_relative_to(root)
    except AttributeError:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False


def validate_single_path(
    raw_path: str,
    json_pointer: str,
    allowed_roots: Sequence[str],
    root_error_code: str,
    *,
    project_root: Optional[Path] = None,
    forbidden_roots: Optional[Sequence[str]] = None,
) -> List[Dict]:
    """Validate a single path against CMP-01 rules.

    Returns list of error dicts (empty if valid).
    """
    errors: List[Dict] = []
    root_dir = (project_root or PROJECT_ROOT).resolve()
    forbidden_list = FORBIDDEN_ROOTS if forbidden_roots is None else forbidden_roots

    # 1. Reject absolute syntax from either Windows or POSIX, regardless of host OS
    if is_portable_absolute(raw_path):
        errors.append({
            "code": "PATH_ESCAPES_REPO_ROOT",
            "message": f"Absolute paths are not allowed: {raw_path}",
            "path": json_pointer,
            "details": {"declared": raw_path, "reason": "absolute_path"},
        })
        return errors

    # 2. Reject traversal segments using portable separator semantics
    path_parts = portable_parts(raw_path)
    if ".." in path_parts:
        errors.append({
            "code": "PATH_CONTAINS_TRAVERSAL",
            "message": f"Path contains forbidden traversal segment '..': {raw_path}",
            "path": json_pointer,
            "details": {"declared": raw_path, "segments": list(path_parts)},
        })
        return errors

    # 3. Resolve the normalized relative path and check containment (blocks symlink escape)
    try:
        normalized_path = normalize_relpath(raw_path)
        abs_path = resolve_under_root(normalized_path, root=root_dir)
    except ValueError:
        errors.append({
            "code": "PATH_ESCAPES_REPO_ROOT",
            "message": f"Path escapes repository root: {raw_path}",
            "path": json_pointer,
            "details": {"declared": raw_path, "root": str(root_dir)},
        })
        return errors

    # 4. Check forbidden overlap (either direction)
    for forbidden in forbidden_list:
        forbidden_abs = (root_dir / forbidden).resolve()
        if is_path_under_root(abs_path, forbidden_abs) or is_path_under_root(forbidden_abs, abs_path):
            errors.append({
                "code": "FORBIDDEN_PATH_OVERLAP",
                "message": f"Path overlaps forbidden root '{forbidden}': {raw_path}",
                "path": json_pointer,
                "details": {"declared": raw_path, "forbidden_root": forbidden},
            })
            return errors

    # 5. Check containment under allowed roots
    under_allowed = any(
        is_path_under_root(abs_path, (root_dir / allowed).resolve())
        for allowed in allowed_roots
    )
    if not under_allowed:
        errors.append({
            "code": root_error_code,
            "message": f"Path not under any allowed root: {raw_path}",
            "path": json_pointer,
            "details": {"declared": raw_path, "allowed_roots": list(allowed_roots)},
        })

    return errors


def check_containment_overlap(
    paths: Sequence[str],
    json_pointer_base: str,
    *,
    project_root: Optional[Path] = None,
) -> List[Dict]:
    """Check for parent/child containment overlap within a path list.

    Exact duplicates are allowed; strict nesting (A strictly contains B) is rejected.
    """
    errors: List[Dict] = []
    root_dir = (project_root or PROJECT_ROOT).resolve()
    resolved_paths: List[tuple[int, str, Path]] = []

    for idx, raw_path in enumerate(paths):
        if is_portable_absolute(raw_path) or ".." in portable_parts(raw_path):
            continue
        try:
            normalized = normalize_relpath(raw_path)
            abs_path = resolve_under_root(normalized, root=root_dir)
        except ValueError:
            continue
        resolved_paths.append((idx, raw_path, abs_path))

    for i in range(len(resolved_paths)):
        idx_a, raw_a, abs_a = resolved_paths[i]
        for j in range(i + 1, len(resolved_paths)):
            idx_b, raw_b, abs_b = resolved_paths[j]
            if abs_a == abs_b:
                continue
            if is_path_under_root(abs_a, abs_b) or is_path_under_root(abs_b, abs_a):
                errors.append({
                    "code": "PATH_OVERLAP",
                    "message": f"Paths have containment overlap: '{raw_a}' and '{raw_b}'",
                    "path": f"{json_pointer_base}/{min(idx_a, idx_b)}",
                    "details": {
                        "path_a": raw_a,
                        "path_b": raw_b,
                        "index_a": idx_a,
                        "index_b": idx_b,
                    },
                })
    return errors


def validate_jobspec_paths(
    task_spec: Dict,
    *,
    project_root: Optional[Path] = None,
    durable_roots: Optional[Sequence[str]] = None,
    catalytic_roots: Optional[Sequence[str]] = None,
    forbidden_roots: Optional[Sequence[str]] = None,
) -> Dict:
    """Validate all JobSpec paths against CMP-01 rules.

    Returns: {"valid": bool, "errors": [error_dict, ...]}
    """
    errors: List[Dict] = []
    eff_durable = DURABLE_ROOTS if durable_roots is None else durable_roots
    eff_catalytic = CATALYTIC_ROOTS if catalytic_roots is None else catalytic_roots
    eff_forbidden = FORBIDDEN_ROOTS if forbidden_roots is None else forbidden_roots

    catalytic_domains = task_spec.get("catalytic_domains", [])
    for idx, cpath in enumerate(catalytic_domains):
        errors.extend(
            validate_single_path(
                cpath,
                f"/catalytic_domains/{idx}",
                eff_catalytic,
                "CATALYTIC_OUTSIDE_ALLOWED_ROOT",
                project_root=project_root,
                forbidden_roots=eff_forbidden,
            )
        )

    if len(catalytic_domains) > 1:
        errors.extend(
            check_containment_overlap(
                catalytic_domains,
                "/catalytic_domains",
                project_root=project_root,
            )
        )

    outputs = task_spec.get("outputs", {})
    durable_paths = outputs.get("durable_paths", [])
    for idx, dpath in enumerate(durable_paths):
        errors.extend(
            validate_single_path(
                dpath,
                f"/outputs/durable_paths/{idx}",
                eff_durable,
                "OUTPUT_OUTSIDE_DURABLE_ROOT",
                project_root=project_root,
                forbidden_roots=eff_forbidden,
            )
        )

    if len(durable_paths) > 1:
        errors.extend(
            check_containment_overlap(
                durable_paths,
                "/outputs/durable_paths",
                project_root=project_root,
            )
        )

    return {"valid": len(errors) == 0, "errors": errors}


def _validate_run_id(run_id: str) -> Optional[Path]:
    """Validate run_id stays strictly under CONTRACTS_DIR (blocks path traversal)."""
    if not isinstance(run_id, str) or not run_id.strip():
        return None
    if is_portable_absolute(run_id) or "/" in run_id or "\\" in run_id or ".." in portable_parts(run_id):
        return None
    contracts_resolved = CONTRACTS_DIR.resolve()
    candidate = (contracts_resolved / run_id).resolve()
    if not is_path_under_root(candidate, contracts_resolved) or candidate == contracts_resolved:
        return None
    return candidate


def verify_post_run_outputs(run_id: str) -> Dict:
    """Verify declared outputs exist after run completion.

    Returns: {"valid": bool, "errors": [error_dict, ...]}
    """
    errors: List[Dict] = []
    run_dir = _validate_run_id(run_id)
    if run_dir is None:
        return {
            "valid": False,
            "errors": [{
                "code": "INVALID_RUN_ID",
                "message": f"Invalid run_id (must be a safe single-segment identifier): {run_id!r}",
                "path": "/",
                "details": {"run_id": run_id},
            }],
        }

    task_spec_path = run_dir / "TASK_SPEC.json"
    if not task_spec_path.exists():
        return {
            "valid": False,
            "errors": [{
                "code": "TASK_SPEC_MISSING",
                "message": "TASK_SPEC.json not found in run directory",
                "path": "/",
                "details": {"run_id": run_id, "expected": str(task_spec_path)},
            }],
        }

    try:
        with open(task_spec_path, encoding="utf-8") as f:
            task_spec = json.load(f)
    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "errors": [{
                "code": "INVALID_JSON",
                "message": f"TASK_SPEC.json contains invalid JSON: {e}",
                "path": "/",
                "details": {"run_id": run_id, "expected": str(task_spec_path)},
            }],
        }

    outputs = task_spec.get("outputs", {})
    durable_paths = outputs.get("durable_paths", [])

    for idx, raw_path in enumerate(durable_paths):
        json_pointer = f"/outputs/durable_paths/{idx}"
        path_errors = validate_single_path(
            raw_path,
            json_pointer,
            DURABLE_ROOTS,
            "OUTPUT_OUTSIDE_DURABLE_ROOT",
        )
        if path_errors:
            errors.extend(path_errors)
            continue

        abs_path = resolve_under_root(raw_path, root=PROJECT_ROOT)
        if not abs_path.exists():
            errors.append({
                "code": "OUTPUT_MISSING",
                "message": f"Declared output does not exist: {raw_path}",
                "path": json_pointer,
                "details": {"declared": raw_path, "resolved": str(abs_path)},
            })

    return {"valid": len(errors) == 0, "errors": errors}
