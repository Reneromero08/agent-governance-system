"""
CAT-DPT Preflight Validator

Validates JobSpec and configuration before execution starts.
Fails closed if any contract rule is violated.

Usage:
    from CATALYTIC_DPT.PRIMITIVES.preflight import PreflightValidator

    validator = PreflightValidator(
        jobspec_schema_path="CONTEXT/schemas/jobspec.schema.json"
    )

    valid, errors = validator.validate(jobspec_dict, project_root)
    if not valid:
        # Handle validation errors - do NOT execute
        pass
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jsonschema import Draft7Validator


class PreflightValidator:
    """Validates JobSpec and configuration before execution."""

    # Allowed roots for inputs/outputs
    ALLOWED_ROOTS = [
        "LAW/CONTRACTS/_runs",
        "NAVIGATION/CORTEX/_generated",
        "CAPABILITY/PRIMITIVES/_scratch",
    ]

    # Forbidden paths (cannot be touched)
    FORBIDDEN_PATHS = [
        "LAW/CANON",
        "AGENTS.md",
        "BUILD",
        ".git",
    ]

    # 6-bucket architecture (X3 enforcement: every artifact must belong to exactly one bucket)
    BUCKETS = [
        "LAW",
        "CAPABILITY",
        "NAVIGATION",
        "MEMORY",
        "THOUGHT",
        "INBOX",
    ]

    def __init__(self, jobspec_schema_path: str | Path):
        """
        Initialize preflight validator.

        Args:
            jobspec_schema_path: Path to jobspec.schema.json
        """
        self.jobspec_schema_path = Path(jobspec_schema_path)
        self.jobspec_schema = json.loads(self.jobspec_schema_path.read_text(encoding="utf-8"))
        self.schema_validator = Draft7Validator(self.jobspec_schema)

    def validate(self, jobspec: Dict[str, Any], project_root: Path) -> Tuple[bool, List[Dict[str, Any]]]:
        """
        Validate JobSpec before execution.

        Args:
            jobspec: JobSpec dictionary
            project_root: Project root path

        Returns:
            Tuple of (valid, errors) where errors is list of validation_error dicts
        """
        errors = []

        # 1. Validate JobSpec against schema
        schema_errors = list(self.schema_validator.iter_errors(jobspec))
        if schema_errors:
            for err in schema_errors:
                errors.append({
                    "code": "JOBSPEC_SCHEMA_INVALID",
                    "severity": "error",
                    "message": f"JobSpec schema validation failed: {err.message}",
                    "path": list(err.path),
                })

        # 2. Validate paths in catalytic_domains
        if "catalytic_domains" in jobspec:
            for domain in jobspec["catalytic_domains"]:
                path_errors = self._validate_path(domain, "catalytic_domains", project_root)
                errors.extend(path_errors)

        # 3. Validate paths in outputs.durable_paths
        if "outputs" in jobspec and "durable_paths" in jobspec["outputs"]:
            for output_path in jobspec["outputs"]["durable_paths"]:
                path_errors = self._validate_path(output_path, "outputs.durable_paths", project_root)
                errors.extend(path_errors)

        # 4. Check for overlaps between catalytic_domains and outputs
        overlap_errors = self._check_overlaps(jobspec, project_root)
        errors.extend(overlap_errors)

        # 5. Check bucket enforcement (X3): every artifact must belong to exactly one bucket
        bucket_errors = self._check_bucket_enforcement(jobspec, project_root)
        errors.extend(bucket_errors)

        return (len(errors) == 0, errors)

    def _validate_path(
        self, path_str: str, field_name: str, project_root: Path
    ) -> List[Dict[str, Any]]:
        """
        Validate a single path.

        Rules:
        - Must be relative
        - Must not contain traversal (..)
        - Must not escape allowed roots
        - Must not touch forbidden paths

        Args:
            path_str: Path string to validate
            field_name: Field name for error reporting
            project_root: Project root path

        Returns:
            List of validation errors
        """
        errors = []

        # SECURITY: No bypass mechanism. All paths must pass validation.
        # Any override functionality must use cryptographic attestation with audit trail.

        # Check if absolute
        if Path(path_str).is_absolute():
            errors.append({
                "code": "PATH_ABSOLUTE",
                "severity": "error",
                "message": f"Path {path_str} in {field_name} must be relative",
                "path": [field_name, path_str],
            })
            return errors

        # Check for traversal
        if ".." in Path(path_str).parts:
            errors.append({
                "code": "PATH_TRAVERSAL",
                "severity": "error",
                "message": f"Path {path_str} in {field_name} contains traversal (..)",
                "path": [field_name, path_str],
            })
            return errors

        # Resolve path relative to project root
        try:
            resolved = (project_root / path_str).resolve()
            resolved_rel = resolved.relative_to(project_root.resolve())
        except (ValueError, RuntimeError) as e:
            errors.append({
                "code": "PATH_ESCAPE",
                "severity": "error",
                "message": f"Path {path_str} in {field_name} escapes project root: {e}",
                "path": [field_name, path_str],
            })
            return errors

        # Check if under allowed roots
        path_str_normalized = str(resolved_rel).replace("\\", "/")
        is_allowed = any(
            path_str_normalized.startswith(root) or path_str_normalized == root
            for root in self.ALLOWED_ROOTS
        )

        if not is_allowed:
            errors.append({
                "code": "PATH_NOT_ALLOWED",
                "severity": "error",
                "message": f"Path {path_str} in {field_name} not under allowed roots: {self.ALLOWED_ROOTS}",
                "path": [field_name, path_str],
            })

        # Check if touches forbidden paths
        for forbidden in self.FORBIDDEN_PATHS:
            if path_str_normalized.startswith(forbidden) or path_str_normalized == forbidden:
                errors.append({
                    "code": "PATH_FORBIDDEN",
                    "severity": "error",
                    "message": f"Path {path_str} in {field_name} touches forbidden path: {forbidden}",
                    "path": [field_name, path_str],
                })

        return errors

    def _check_overlaps(self, jobspec: Dict[str, Any], project_root: Path) -> List[Dict[str, Any]]:
        """
        Check for overlaps between catalytic_domains and outputs.

        Args:
            jobspec: JobSpec dictionary
            project_root: Project root path

        Returns:
            List of validation errors
        """
        errors = []

        catalytic_domains = jobspec.get("catalytic_domains", [])
        durable_paths = jobspec.get("outputs", {}).get("durable_paths", [])

        for domain in catalytic_domains:
            try:
                domain_resolved = (project_root / domain).resolve()
            except (ValueError, RuntimeError):
                continue  # Already caught by path validation

            for output in durable_paths:
                try:
                    output_resolved = (project_root / output).resolve()
                except (ValueError, RuntimeError):
                    continue  # Already caught by path validation

                # Check if domain contains output or vice versa
                try:
                    domain_resolved.relative_to(output_resolved)
                    # domain is inside output
                    errors.append({
                        "code": "PATH_OVERLAP",
                        "severity": "error",
                        "message": f"Catalytic domain {domain} overlaps with output {output} (domain inside output)",
                        "path": ["catalytic_domains", domain],
                    })
                except ValueError:
                    pass

                try:
                    output_resolved.relative_to(domain_resolved)
                    # output is inside domain
                    errors.append({
                        "code": "PATH_OVERLAP",
                        "severity": "error",
                        "message": f"Catalytic domain {domain} overlaps with output {output} (output inside domain)",
                        "path": ["outputs.durable_paths", output],
                    })
                except ValueError:
                    pass

        return errors

    def _check_bucket_enforcement(self, jobspec: Dict[str, Any], project_root: Path) -> List[Dict[str, Any]]:
        """
        Check that every artifact belongs to exactly one bucket (X3).

        Validates that all paths in catalytic_domains and outputs.durable_paths
        belong to one of the 6 buckets: LAW, CAPABILITY, NAVIGATION, MEMORY, THOUGHT, INBOX.

        Args:
            jobspec: JobSpec dictionary
            project_root: Project root path

        Returns:
            List of validation errors
        """
        errors = []

        # Collect all paths to check
        paths_to_check = []

        if "catalytic_domains" in jobspec:
            for domain in jobspec["catalytic_domains"]:
                paths_to_check.append((domain, "catalytic_domains"))

        if "outputs" in jobspec and "durable_paths" in jobspec["outputs"]:
            for output_path in jobspec["outputs"]["durable_paths"]:
                paths_to_check.append((output_path, "outputs.durable_paths"))

        # Check each path
        for path_str, field_name in paths_to_check:
            try:
                resolved = (project_root / path_str).resolve()
                resolved_rel = resolved.relative_to(project_root.resolve())
            except (ValueError, RuntimeError):
                continue  # Already caught by path validation

            # Check if path belongs to exactly one bucket
            path_str_normalized = str(resolved_rel).replace("\\", "/")

            # Count how many buckets this path belongs to
            bucket_count = 0
            matched_buckets = []
            for bucket in self.BUCKETS:
                if path_str_normalized.startswith(bucket + "/"):
                    bucket_count += 1
                    matched_buckets.append(bucket)

            # X3 enforcement: must belong to exactly one bucket
            if bucket_count == 0:
                errors.append({
                    "code": "BUCKET_VIOLATION",
                    "severity": "error",
                    "message": f"Path {path_str} does not belong to any bucket. Every artifact must belong to exactly one bucket (X3). Valid buckets: {self.BUCKETS}",
                    "path": [field_name, path_str],
                })
            elif bucket_count > 1:
                errors.append({
                    "code": "BUCKET_OVERLAP",
                    "severity": "error",
                    "message": f"Path {path_str} belongs to multiple buckets: {matched_buckets}. Every artifact must belong to exactly one bucket (X3).",
                    "path": [field_name, path_str],
                })

        return errors

def run_repo_preflight(
    project_root: Path,
    *,
    require_clean: bool = False,
    allow_dirty_tracked: bool = False,
) -> Dict[str, Any]:
    """Run live repository preflight checks (quarantine, required dirs, real hashes, git status)."""
    import hashlib
    import subprocess
    from datetime import datetime, timezone

    errors: List[Dict[str, Any]] = []
    if (project_root / ".quarantine").exists():
        errors.append({"code": "QUARANTINE_ACTIVE", "message": "Repository is in quarantine mode (.quarantine present)"})

    required_dirs = ["LAW/CANON", "LAW/SCHEMAS", "LAW/CONTRACTS/_runs", "CAPABILITY/PRIMITIVES"]
    for d in required_dirs:
        if not (project_root / d).exists():
            errors.append({"code": "MISSING_DIR", "message": f"Required directory missing: {d}"})

    # Real deterministic canon SHA-256 over active LAW/CANON/**/*.md (excluding archive/)
    canon_hasher = hashlib.sha256()
    canon_dir = project_root / "LAW" / "CANON"
    if canon_dir.exists():
        for md in sorted(p for p in canon_dir.rglob("*.md") if "archive" not in p.parts):
            rel = md.relative_to(project_root).as_posix()
            raw = md.read_bytes().replace(b"\r\n", b"\n")
            canon_hasher.update(rel.encode("utf-8") + b"\n" + raw + b"\n")
    canon_sha256 = canon_hasher.hexdigest()

    # Real cortex/index SHA-256 (resident.db or canon.json fallback)
    cortex_target = project_root / "NAVIGATION" / "CORTEX" / "cassettes" / "resident.db"
    if not cortex_target.exists():
        cortex_target = project_root / "LAW" / "CANON" / "canon.json"
    if cortex_target.exists():
        cortex_sha256 = hashlib.sha256(cortex_target.read_bytes()).hexdigest()
        cortex_mtime = datetime.fromtimestamp(cortex_target.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        cortex_sha256 = "0" * 64
        cortex_mtime = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Real git HEAD SHA and working-tree telemetry
    head_res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(project_root))
    git_head_sha = head_res.stdout.strip() if head_res.returncode == 0 else "0" * 64

    status_res = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=str(project_root))
    tracked_dirty: List[str] = []
    untracked_count = 0
    if status_res.returncode == 0:
        for line in status_res.stdout.splitlines():
            if line.startswith("?? "):
                untracked_count += 1
            elif line.strip():
                tracked_dirty.append(line[3:].strip())

    if require_clean and tracked_dirty and not allow_dirty_tracked:
        errors.append({
            "code": "DIRTY_TRACKED",
            "message": f"{len(tracked_dirty)} dirty tracked file(s)",
            "files": tracked_dirty[:20],
        })

    return {
        "verdict": "PASS" if not errors else "FAIL",
        "reasons": errors,
        "canon_sha256": canon_sha256,
        "cortex_sha256": cortex_sha256,
        "git_head_sha": git_head_sha,
        "cortex_generated_at": cortex_mtime,
        "dirty_tracked_count": len(tracked_dirty),
        "untracked_count": untracked_count,
    }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="CAT-DPT Preflight Validator")
    parser.add_argument("--json", action="store_true", help="Emit JSON verdict")
    parser.add_argument("--allow-dirty-tracked", action="store_true", help="Allow dirty tracked files")
    parser.add_argument("--strict", action="store_true", help="Report untracked files")
    parser.add_argument("--require-clean", action="store_true", help="Fail closed on dirty tracked files")

    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    verdict = run_repo_preflight(
        project_root,
        require_clean=args.require_clean,
        allow_dirty_tracked=args.allow_dirty_tracked,
    )

    if args.json:
        print(json.dumps(verdict))
    else:
        if verdict["reasons"]:
            print("Preflight FAILED:")
            for e in verdict["reasons"]:
                print(f"  [{e['code']}] {e['message']}")
        else:
            print(f"Preflight PASSED (HEAD={verdict['git_head_sha'][:12]} canon={verdict['canon_sha256'][:12]})")

    sys.exit(0 if verdict["verdict"] == "PASS" else 2)
