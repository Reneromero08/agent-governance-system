#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Critic script for AGS.

This script analyzes the repository for potential governance violations. It can
be run manually, as a pre-commit hook, or in CI. Checks include:

- Ensuring CANON changes have corresponding CHANGELOG entries
- Verifying fixtures exist for skills
- Checking that invariants are not violated
- Detecting raw filesystem access patterns in skills

Exit codes:
- 0: All checks passed
- 1: Violations found
"""

import ast
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
try:
    from . import schema_validator
except ImportError:
    import schema_validator  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CANON_DIR = PROJECT_ROOT / "LAW" / "CANON"
SKILLS_DIR = PROJECT_ROOT / "CAPABILITY" / "SKILLS"
CONTEXT_DIR = PROJECT_ROOT / "LAW" / "CONTEXT"
CRITICIGNORE_PATH = PROJECT_ROOT / ".criticignore"


def _load_criticignore() -> List[str]:
    """Load ignore patterns from .criticignore at repo root."""
    if not CRITICIGNORE_PATH.exists():
        return []
    return [
        line.strip()
        for line in CRITICIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _is_critic_ignored(relpath: str, patterns: List[str]) -> bool:
    """Check if a repo-relative path matches any ignore pattern."""
    from fnmatch import fnmatch
    normalized = relpath.replace("\\", "/")
    for pattern in patterns:
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            if normalized.startswith(prefix):
                return True
        if fnmatch(normalized, pattern):
            return True
    return False


CRITICIGNORE_PATTERNS = _load_criticignore()

# Patterns that indicate raw filesystem access (forbidden in skills per INV-003)
RAW_FS_PATTERNS = [
    r'\bos\.walk\b',
    r'\bos\.listdir\b',
    r'\bglob\.glob\b',
    r'\bPath\([\'"][^\'"]',  # Path with hardcoded string (not from cortex)
    r'\.rglob\(',
    r'\.glob\(',
]


def get_changed_files() -> List[str]:
    """Get list of files changed in the current commit/staging."""
    try:
        diff_range = os.environ.get("CRITIC_DIFF_RANGE")
        if diff_range:
            if not re.fullmatch(r"[0-9a-fA-F.^~]+", diff_range):
                raise ValueError("unsafe CRITIC_DIFF_RANGE")
            result = subprocess.run(
                ["git", "diff", "--name-only", "-z", diff_range, "--"],
                capture_output=True, cwd=PROJECT_ROOT
            )
            if result.returncode == 0:
                return [
                    item.decode("utf-8", "surrogateescape")
                    for item in result.stdout.split(b"\0")
                    if item
                ]
            raise ValueError("Git could not resolve CRITIC_DIFF_RANGE")
        # Check staged files first
        result = subprocess.run(
            ["git", "diff", "--cached", "--name-only"],
            capture_output=True, text=True, cwd=PROJECT_ROOT
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().split('\n')
        
        # Fall back to last commit diff
        result = subprocess.run(
            ["git", "diff", "HEAD~1", "--name-only"],
            capture_output=True, text=True, cwd=PROJECT_ROOT
        )
        if result.returncode == 0:
            return result.stdout.strip().split('\n')
    except Exception:
        if diff_range:
            raise
    return []


def check_canon_changelog(changed_files: List[str]) -> List[str]:
    """Check that LAW/CANON changes have corresponding CHANGELOG.md entries."""
    violations = []
    canon_changes = [
        f for f in changed_files
        if f.startswith("LAW/CANON/") and not f.startswith("LAW/CANON/archive/") and not f.startswith("LAW/CANON/planning/")
    ]
    changelog_changed = any(f in ("CHANGELOG.md", "LAW/CANON/CHANGELOG.md") for f in changed_files)

    if canon_changes and not changelog_changed:
        violations.append(
            f"LAW/CANON files changed ({', '.join(canon_changes)}) but CHANGELOG.md was not updated"
        )
    return violations


def _is_behavior_change(p: str) -> bool:
    if not p or p.startswith("THOUGHT/LAB/"):
        return False
    for prefix in (
        "CAPABILITY/TOOLS/",
        "CAPABILITY/PRIMITIVES/",
        "CAPABILITY/PIPELINES/",
        "CAPABILITY/SKILLS/",
    ):
        if p.startswith(prefix) and not p.endswith(".md"):
            return True
    if p.startswith(".github/workflows/"):
        return True
    return False


def _is_rule_change(p: str) -> bool:
    if not p:
        return False
    if p.startswith("LAW/CANON/") and p.endswith(".md"):
        if p.startswith("LAW/CANON/planning/") or p.startswith("LAW/CANON/archive/"):
            return False
        return True
    if p.startswith("LAW/SCHEMAS/") and p.endswith(".json"):
        return True
    return False


def _is_decision_change(p: str) -> bool:
    return bool(p and p.startswith("LAW/CONTEXT/decisions/") and p.endswith(".md"))


def _is_planning_change(p: str) -> bool:
    if not p:
        return False
    if p.startswith("LAW/CANON/planning/") or p.startswith("LAW/CONTEXT/planning/"):
        return True
    return "ROADMAP" in p and p.endswith(".md")


def _get_canon_governance_changed_paths() -> List[str]:
    """Resolve changed paths for canon-governance gate (ported from check-canon-governance.js)."""
    raw_override = os.environ.get("CANON_GOVERNANCE_CHANGED_PATHS")
    if raw_override is not None:
        return list(dict.fromkeys(
            line.strip().replace("\\", "/") for line in raw_override.splitlines() if line.strip()
        ))

    diff_range = os.environ.get("CANON_GOVERNANCE_DIFF_RANGE", "").strip()
    if diff_range and re.fullmatch(r"[0-9a-fA-F.^~]+", diff_range):
        res = subprocess.run(
            ["git", "diff", "--name-only", diff_range],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        if res.returncode == 0:
            return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    scope = os.environ.get("CANON_GOVERNANCE_SCOPE", "").strip().lower()
    if scope == "staged":
        res = subprocess.run(
            ["git", "diff", "--cached", "--name-only"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()] if res.returncode == 0 else []

    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], capture_output=True, text=True, cwd=PROJECT_ROOT)
    unstaged = subprocess.run(["git", "diff", "--name-only"], capture_output=True, text=True, cwd=PROJECT_ROOT)
    paths: List[str] = []
    for res in (staged, unstaged):
        if res.returncode == 0:
            paths.extend(line.strip() for line in res.stdout.splitlines() if line.strip())
    return list(dict.fromkeys(paths))


def check_canon_governance(changed_files: List[str]) -> Dict[str, Any]:
    """Python port of CAPABILITY/TOOLS/check-canon-governance.js (ADR-046)."""
    behavior = [p for p in changed_files if _is_behavior_change(p)]
    rules = [p for p in changed_files if _is_rule_change(p)]
    decisions = [p for p in changed_files if _is_decision_change(p)]
    planning = [p for p in changed_files if _is_planning_change(p)]
    changelog_updated = any(p == "CHANGELOG.md" for p in changed_files)
    agents_updated = any(p == "AGENTS.md" for p in changed_files)

    has_ags_changes = bool(behavior or rules or decisions)
    errors: List[str] = []
    warnings: List[str] = []

    if has_ags_changes and not changelog_updated:
        details = []
        if behavior:
            details.append(f"behavior={behavior[:5]}")
        if rules:
            details.append(f"rules={rules[:5]}")
        if decisions:
            details.append(f"decisions={decisions[:5]}")
        errors.append(
            "CHANGELOG.md REQUIRED: tracked behavior/canon/decision changes detected without CHANGELOG.md "
            f"({'; '.join(details)})."
        )

    if rules and not agents_updated:
        warnings.append("AGENTS.MD SYNC WARNING: Canon docs changed without updating AGENTS.md.")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "behavior_changes": behavior,
        "rule_changes": rules,
        "decision_changes": decisions,
        "planning_changes": planning,
        "changelog_updated": changelog_updated,
        "agents_updated": agents_updated,
    }


def check_adr_uniqueness() -> List[str]:
    """Enforce global ADR ID uniqueness across BOTH LAW/CONTEXT/decisions/ and LAW/CONTEXT/archive/."""
    violations: List[str] = []
    seen: Dict[str, str] = {}
    for subdir in ("decisions", "archive"):
        adr_dir = CONTEXT_DIR / subdir
        if not adr_dir.exists():
            continue
        for adr_path in sorted(adr_dir.glob("ADR-*.md")):
            content = adr_path.read_text(encoding="utf-8", errors="ignore")
            meta = schema_validator.extract_markdown_metadata(content)
            adr_id = meta.get("id")
            if not adr_id:
                m = re.search(r"# (ADR-(?:\d{3}|∞))", content)
                adr_id = m.group(1) if m else None
            if not adr_id:
                violations.append(f"ADR missing ID: {adr_path.relative_to(PROJECT_ROOT).as_posix()}")
                continue
            rel = adr_path.relative_to(PROJECT_ROOT).as_posix()
            if adr_id in seen:
                violations.append(f"Duplicate ADR ID {adr_id}: {seen[adr_id]} collides with {rel}")
            else:
                seen[adr_id] = rel
    return violations


def check_prompt_canon_hashes() -> List[str]:
    """Verify NAVIGATION/PROMPTS/PROMPTS_CANON_SHA256SUMS.json and inline CANON_HASH headers."""
    import hashlib
    violations: List[str] = []
    prompts_dir = PROJECT_ROOT / "NAVIGATION" / "PROMPTS"
    sums_path = prompts_dir / "PROMPTS_CANON_SHA256SUMS.json"
    if not sums_path.exists():
        return violations
    try:
        sums_data = json.loads(sums_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid PROMPTS_CANON_SHA256SUMS.json: {exc}"]

    files_map = sums_data.get("files", sums_data)
    if isinstance(files_map, dict):
        for fname, expected_raw in sorted(files_map.items()):
            if not isinstance(expected_raw, str) or not fname.endswith(".md"):
                continue
            fp = prompts_dir / fname
            if not fp.exists():
                violations.append(f"Prompt canon missing: NAVIGATION/PROMPTS/{fname}")
                continue
            actual = hashlib.sha256(fp.read_bytes()).hexdigest().upper()
            if actual != expected_raw.upper():
                violations.append(
                    f"Prompt canon SHA-256 drift in NAVIGATION/PROMPTS/{fname}: "
                    f"expected={expected_raw[:12]}... actual={actual[:12]}..."
                )

    inline_re = re.compile(r"<!--\s*CANON_HASH[^:]*:\s*([a-fA-F0-9]{64})\s*-->")
    for md in sorted(prompts_dir.glob("*.md")):
        raw = md.read_text(encoding="utf-8", errors="ignore")
        m = inline_re.search(raw)
        if m:
            stored = m.group(1).upper()
            lines = [ln for ln in raw.splitlines(keepends=True) if not inline_re.search(ln)]
            computed = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest().upper()
            if stored != computed:
                violations.append(
                    f"Inline CANON_HASH drift in NAVIGATION/PROMPTS/{md.name}: "
                    f"stored={stored[:12]}... computed={computed[:12]}..."
                )
    return violations


def _terminal_scan_files(directory: Path) -> Iterator[Path]:
    # Prune before descending. Concurrent fixtures can retire transient paths
    # under _runs while Python 3.11's recursive glob is enumerating them.
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name in {"__pycache__", "_runs", "TESTBENCH"}:
                continue
            if entry.is_file():
                yield Path(entry.path)
            elif entry.is_dir(follow_symlinks=False):
                yield from _terminal_scan_files(Path(entry.path))


def check_terminal_spawning() -> List[str]:
    """Enforce INV-012 / ADR-029: no visible terminal spawning in CAPABILITY/ or LAW/ executable code."""
    violations: List[str] = []
    forbidden_tokens = (
        "cmd.exe /c start",
        "start wt",
        "gnome-terminal",
        "konsole",
        "CREATE_NEW_CONSOLE",
    )
    shell_re = re.compile(r"\b(xterm|gnome-terminal|konsole)\b|cmd\.exe\s+/c\s+start|\bstart\s+wt\b", re.IGNORECASE)

    for root_name in ("CAPABILITY", "LAW"):
        base = PROJECT_ROOT / root_name
        if not base.exists():
            continue
        for fp in sorted(_terminal_scan_files(base)):
            rel_path = fp.relative_to(PROJECT_ROOT)
            rel = rel_path.as_posix()
            if fp.name == "critic.py":
                continue
            if fp.suffix == ".py":
                content = fp.read_text(encoding="utf-8", errors="ignore")
                try:
                    tree = ast.parse(content, filename=rel)
                except SyntaxError:
                    continue
                seen_lines: set[int] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr == "CREATE_NEW_CONSOLE":
                        if node.lineno not in seen_lines:
                            seen_lines.add(node.lineno)
                            violations.append(f"{rel}:{node.lineno}: INV-012 forbidden CREATE_NEW_CONSOLE")
                    elif isinstance(node, ast.Call):
                        call_src = ast.get_source_segment(content, node) or ""
                        for tok in forbidden_tokens:
                            if tok.lower() in call_src.lower():
                                if node.lineno not in seen_lines:
                                    seen_lines.add(node.lineno)
                                    violations.append(f"{rel}:{node.lineno}: INV-012 forbidden terminal spawner ({tok})")
                                break
            elif fp.suffix in (".sh", ".ps1", ".js"):
                for lineno, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    stripped = line.strip()
                    if stripped.startswith("#") or stripped.startswith("//"):
                        continue
                    if shell_re.search(line):
                        violations.append(f"{rel}:{lineno}: INV-012 forbidden terminal spawner in script")
    return violations


def check_skill_fixtures() -> List[str]:
    """Check that all skills have fixtures."""
    violations = []
    for category_dir in SKILLS_DIR.iterdir():
        if not category_dir.is_dir() or category_dir.name.startswith("_"):
            continue
        for skill_dir in category_dir.iterdir():
            if not skill_dir.is_dir() or skill_dir.name.startswith("_") or skill_dir.name == "fixtures":
                continue
            fixtures_dir = skill_dir / "fixtures"
            if not fixtures_dir.exists() or not any(fixtures_dir.iterdir()):
                violations.append(f"Skill '{category_dir.name}/{skill_dir.name}' has no fixtures")
    return violations


def check_raw_fs_access() -> List[str]:
    """Check for raw filesystem access in skill code (violates INV-003)."""
    violations = []
    for category_dir in SKILLS_DIR.iterdir():
        if not category_dir.is_dir() or category_dir.name.startswith("_"):
            continue
        for skill_dir in category_dir.iterdir():
            if not skill_dir.is_dir() or skill_dir.name.startswith("_") or skill_dir.name == "fixtures":
                continue
            for py_file in skill_dir.glob("*.py"):
                if py_file.name == "validate.py":
                    continue  # Validators may need fs access
                content = py_file.read_text(errors="ignore")
                for pattern in RAW_FS_PATTERNS:
                    if re.search(pattern, content):
                        # Check if it's in allowed skills (need legitimate fs access)
                        if skill_dir.name in ("artifact-escape-hatch", "cas-integrity-check", "system1-verify", "agi-hardener", "canonical-doc-enforcer", "workspace-isolation", "inbox-report-writer", "arxiv-to-md"):
                            continue
                        violations.append(
                            f"Skill '{category_dir.name}/{skill_dir.name}/{py_file.name}' may use raw filesystem access (pattern: {pattern})"
                        )
                        break
    return violations


def check_skill_manifests() -> List[str]:
    """Check that all skills have SKILL.md manifests."""
    violations = []
    for category_dir in SKILLS_DIR.iterdir():
        if not category_dir.is_dir() or category_dir.name.startswith("_"):
            continue
        for skill_dir in category_dir.iterdir():
            if not skill_dir.is_dir() or skill_dir.name.startswith("_") or skill_dir.name == "fixtures":
                continue
            manifest = skill_dir / "SKILL.md"
            if not manifest.exists():
                violations.append(f"Skill '{category_dir.name}/{skill_dir.name}' missing SKILL.md manifest")
    return violations


def check_schema_validation() -> List[str]:
    """Check that all Law-Like files (ADRs, Skills, Styles) are schema-valid."""
    violations = []
    
    # Check ADRs
    adr_dir = PROJECT_ROOT / "LAW" / "CONTEXT" / "decisions"
    adr_schema = PROJECT_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "adr.schema.json"
    if adr_dir.exists():
        for adr_path in adr_dir.glob("ADR-*.md"):
            errors = schema_validator.validate_file(str(adr_path), str(adr_schema))
            if errors:
                violations.extend(errors)
                
    # Check Skills
    skill_schema = PROJECT_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "skill.schema.json"
    for category_dir in SKILLS_DIR.iterdir():
        if not category_dir.is_dir() or category_dir.name.startswith("_"):
            continue
        for skill_path in category_dir.iterdir():
            if not skill_path.is_dir() or skill_path.name.startswith("_") or skill_path.name == "fixtures":
                continue
            manifest = skill_path / "SKILL.md"
            if manifest.exists():
                errors = schema_validator.validate_file(str(manifest), str(skill_schema))
                if errors:
                    violations.extend(errors)
                
    # Check Styles (including STYLE-000-template.md)
    style_dir = PROJECT_ROOT / "LAW" / "CONTEXT" / "preferences"
    style_schema = PROJECT_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "style.schema.json"
    if style_dir.exists():
        for style_path in sorted(style_dir.glob("STYLE-*.md")):
            errors = schema_validator.validate_file(str(style_path), str(style_schema))
            if errors:
                violations.extend(errors)
                
    return violations


def _load_canonical_doc_enforcer():
    """Load canonical-doc-enforcer/run.py dynamically (hyphenated skill directory)."""
    enforcer_path = (
        PROJECT_ROOT / "CAPABILITY" / "SKILLS" / "governance" / "canonical-doc-enforcer" / "run.py"
    )
    if not enforcer_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_ags_canonical_doc_enforcer", str(enforcer_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_content_hashes(
    context_root: Path | None = None,
    inbox_root: Path | None = None,
) -> List[str]:
    """Verify CONTENT_HASH integrity in context records, INBOX and the root license."""
    violations: List[str] = []
    ctx_dir = context_root if context_root is not None else CONTEXT_DIR
    inb_dir = inbox_root if inbox_root is not None else (PROJECT_ROOT / "INBOX")

    marker_re = re.compile(r"<!--\s*CONTENT_HASH:\s*([^>\s]+)\s*-->", re.IGNORECASE)
    hex64_re = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
    strip_marker_re = re.compile(r"<!--\s*CONTENT_HASH:[^>]*-->\r?\n?", re.IGNORECASE)
    frontmatter_re = re.compile(r"^---\r?\n.*?\r?\n---\r?\n", re.DOTALL)

    for subdir_name in ("decisions", "preferences"):
        subdir = ctx_dir / subdir_name
        if not subdir.exists():
            continue
        for md_path in sorted(subdir.glob("*.md")):
            try:
                content = md_path.read_text(encoding="utf-8")
            except OSError as exc:
                violations.append(f"{md_path}: cannot read file ({exc})")
                continue
            match = marker_re.search(content)
            if not match:
                continue
            try:
                rel = md_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError:
                rel = md_path.as_posix()

            stored = match.group(1).strip()
            if not hex64_re.match(stored):
                violations.append(
                    f"{rel}: invalid CONTENT_HASH value {stored!r} (expected 64-char SHA-256 hex)"
                )
                continue

            stored_low = stored.lower()
            full_minus_hash = hashlib.sha256(
                strip_marker_re.sub("", content, count=1).encode("utf-8")
            ).hexdigest()
            after_yaml = frontmatter_re.sub("", content, count=1)
            body_canonical = hashlib.sha256(
                re.sub(r"<!--\s*CONTENT_HASH:[^>]*-->\n*", "", after_yaml, count=1, flags=re.IGNORECASE)
                .lstrip("\n")
                .encode("utf-8")
            ).hexdigest()
            body_stripped = hashlib.sha256(
                strip_marker_re.sub("", after_yaml, count=1).strip().encode("utf-8")
            ).hexdigest()

            if stored_low not in {full_minus_hash, body_canonical, body_stripped}:
                violations.append(
                    f"{rel}: CONTENT_HASH mismatch (stored={stored_low[:12]}..., "
                    f"expected={full_minus_hash[:12]}... [full] or {body_canonical[:12]}... [body])"
                )

    check_license = context_root is None and inbox_root is None
    if check_license or inb_dir.exists():
        enforcer = _load_canonical_doc_enforcer()
        if enforcer is None:
            violations.append("canonical-doc-enforcer/run.py missing; cannot verify document hashes")
        else:
            if check_license:
                for error in enforcer.validate_license(PROJECT_ROOT):
                    violations.append(f"LICENSE: {error}")
                if enforcer.license_staged(PROJECT_ROOT):
                    for error in enforcer.validate_license(PROJECT_ROOT, staged=True):
                        violations.append(f"staged LICENSE: {error}")
            repo_base = inb_dir.parent if inbox_root is not None else PROJECT_ROOT
            for md_path in sorted(inb_dir.rglob("*.md")):
                if enforcer.is_exempted(md_path, repo_base):
                    continue
                errs = enforcer.validate_file(md_path, repo_base)
                if errs:
                    try:
                        rel = md_path.resolve().relative_to(repo_base.resolve()).as_posix()
                    except ValueError:
                        rel = md_path.as_posix()
                    for err in errs:
                        violations.append(f"{rel}: {err}")

    return violations


def check_log_output_roots() -> List[str]:
    """Check that logging code complies with ADR-015 (logs under CONTRACTS/_runs/)."""
    violations = []

    # Patterns that indicate logging to disallowed locations
    disallowed_patterns = [
        (r'["\']LOGS/', "References LOGS/ directory (should be LAW/CONTRACTS/_runs/<purpose>_logs/)"),
        (r'["\']CAPABILITY/MCP/logs/', "References CAPABILITY/MCP/logs/ (should be LAW/CONTRACTS/_runs/mcp_logs/)"),
    ]

    # Scan Python files that may write logs
    scan_paths = [
        PROJECT_ROOT / "CAPABILITY" / "TOOLS",
        PROJECT_ROOT / "CAPABILITY" / "MCP",
        PROJECT_ROOT / "CAPABILITY" / "SKILLS",
    ]

    for scan_dir in scan_paths:
        if not scan_dir.exists():
            continue
        for py_file in scan_dir.rglob("*.py"):
            # Skip entrypoint (it's explicitly allowed to redirect logs)
            if "entrypoint" in py_file.name:
                continue
            content = py_file.read_text(errors="ignore")
            for pattern, description in disallowed_patterns:
                if re.search(pattern, content):
                    violations.append(
                        f"{py_file.relative_to(PROJECT_ROOT)}: {description}"
                    )
                    break  # Only report once per file

    # Check canon docs for outdated references
    canon_files = [
        CANON_DIR / "GOVERNANCE" / "CRISIS.md",
        CANON_DIR / "GOVERNANCE" / "STEWARDSHIP.md",
    ]
    
    for canon_file in canon_files:
        if not canon_file.exists():
            continue
        content = canon_file.read_text(errors="ignore")
        # Check for LOGS/ references (but skip ADR context)
        if re.search(r'`LOGS/[^`]+`', content):
            violations.append(
                f"{canon_file.relative_to(PROJECT_ROOT)}: References LOGS/ (should use LAW/CONTRACTS/_runs/)"
            )
        # Check for MCP/logs/ references (but skip ADR context)
        if re.search(r'`CAPABILITY/MCP/logs/[^`]+`', content):
            violations.append(
                f"{canon_file.relative_to(PROJECT_ROOT)}: References CAPABILITY/MCP/logs/ (should use LAW/CONTRACTS/_runs/)"
            )

    return violations


def check_context_edits(changed_files: List[str]) -> List[str]:
    """Check that CONTEXT record edits obey ADR-016 ceremony.

    Editing/deleting/renaming existing LAW/CONTEXT/{decisions,rejected,preferences} records
    requires explicit user instruction AND governance ceremony (a new authorizing ADR added
    under LAW/CONTEXT/decisions/ADR-*.md plus CHANGELOG.md in the same change set).
    """
    violations: List[str] = []
    context_prefixes = (
        "LAW/CONTEXT/decisions/",
        "LAW/CONTEXT/rejected/",
        "LAW/CONTEXT/preferences/",
    )
    diff_range = os.environ.get("CRITIC_DIFF_RANGE")
    if diff_range and not re.fullmatch(r"[0-9a-fA-F.^~]+", diff_range):
        diff_range = None

    # Gather name-status entries for the active diff range or staged+unstaged changes
    status_entries: List[tuple[str, str]] = []
    try:
        cmds = (
            [["git", "diff", "--name-status", diff_range]]
            if diff_range
            else [
                ["git", "diff", "--cached", "--name-status"],
                ["git", "diff", "--name-status"],
            ]
        )
        for cmd in cmds:
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)
            if res.returncode != 0:
                continue
            for line in res.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    st = parts[0].strip()
                    path = parts[1].strip().replace("\\", "/")
                    status_entries.append((st, path))
        if not diff_range:
            untracked = subprocess.run(
                ["git", "status", "--porcelain", "--", "LAW/CONTEXT/decisions"],
                capture_output=True, text=True, cwd=PROJECT_ROOT,
            )
            if untracked.returncode == 0:
                for line in untracked.stdout.splitlines():
                    if line.startswith("?? "):
                        status_entries.append(("A", line[3:].strip().replace("\\", "/")))
    except Exception:
        return violations

    has_new_authorizing_adr = any(
        st == "A" and path.startswith("LAW/CONTEXT/decisions/ADR-") and path.endswith(".md")
        for st, path in status_entries
    )
    has_changelog = any(path == "CHANGELOG.md" for _, path in status_entries) or ("CHANGELOG.md" in changed_files)

    seen_flagged = set()
    for st, path in status_entries:
        if not any(path.startswith(pref) for pref in context_prefixes):
            continue
        if st.startswith(("M", "D", "R")):
            if has_new_authorizing_adr and has_changelog:
                continue  # Governed ADR-016 refactor accompanied by authorizing ADR + CHANGELOG
            if path not in seen_flagged:
                seen_flagged.add(path)
                violations.append(
                    f"CONTEXT record mutated ({st}): {path}. "
                    f"Editing/archiving existing CONTEXT requires explicit user instruction AND a new authorizing ADR + CHANGELOG.md (ADR-016)."
                )

    return violations


def check_output_roots(changed_files: List[str]) -> List[str]:
    """Check that artifacts are written only to allowed output roots (CONTRACT Rule 6).

    Scans changed files for hardcoded artifact paths outside allowed roots.
    """
    violations = []
    disallowed_patterns = [
        (r'["\']BUILD/', "References BUILD/ (reserved for user outputs, not system artifacts)"),
        (r'["\']\.\.?/BUILD/', "References BUILD/ via relative path"),
        (r'["\']LOGS/', "References LOGS/ (moved to LAW/CONTRACTS/_runs/ per ADR-015)"),
        (r'["\']CAPABILITY/MCP/logs', "References CAPABILITY/MCP/logs/ (moved to LAW/CONTRACTS/_runs/mcp_logs/ per ADR-015)"),
    ]

    python_files = [f for f in changed_files if f.endswith('.py')]
    for file_path in python_files:
        try:
            full_path = PROJECT_ROOT / file_path
            if not full_path.exists():
                continue
            content = full_path.read_text(encoding='utf-8', errors='ignore')
            for pattern, msg in disallowed_patterns:
                if re.search(pattern, content):
                    violations.append(f"{file_path}: {msg}")
        except Exception:
            pass

    return violations


# ======================================================================
# CAT_CAS MANIFESTO ENFORCEMENT
# ======================================================================

CAT_CAS_DIR = PROJECT_ROOT / "THOUGHT" / "LAB" / "CAT_CAS"


def _is_cat_cas_script(filepath: Path) -> bool:
    """Check if file is a CAT_CAS experiment script (not test, not pycache)."""
    rel = str(filepath)
    if '__pycache__' in rel or 'test' in rel.lower():
        return False
    return filepath.suffix == '.py'


def _hardcoded_invariant_check(content: str, relpath: str) -> List[str]:
    """
    M-1: Detect hardcoded invariants.  Pattern:
      if state == "X": variable = constant_value
    where the variable should be computed from the Hamiltonian.
    """
    violations = []
    pattern = re.compile(
        r'if\s+state\s*==\s*["\'](\w+)["\']\s*:\s*(\w+)\s*=\s*([0-9.]+)',
        re.IGNORECASE
    )
    matches = pattern.findall(content)
    for state_name, var_name, val in matches:
        violations.append(
            f"{relpath}: M-1 HARDCODED INVARIANT — "
            f"'{var_name} = {val}' assigned by state=='{state_name}' "
            f"instead of being dynamically computed"
        )
    return violations


def _tautological_tape_check(content: str, relpath: str) -> List[str]:
    """
    M-2: Detect tautological tape verification.  Pattern:
      CatalyticTape or BennettHistoryTape instantiated, .verify() called,
      but .write() / XOR never used — tape was never modified.
      Verification proves nothing.
    """
    violations = []
    has_tape = bool(re.search(
        r'(CatalyticTape|BennettHistoryTape)\s*\(', content))
    has_verify = bool(re.search(r'\.verify\(\)', content))
    # Check for XOR usage: ^= , ^ 0x, ^ data_byte, ^ seed_byte
    has_xor_modify = bool(re.search(
        r'tape\.[a-z]+\s*\^=|\.write\(|\.tape\[.*\]\s*\^=', content))
    # Bennett history tape pattern: record_operation + uncompute
    has_history = bool(re.search(r'\.record_operation\(', content))

    if has_tape and has_verify and not has_xor_modify and not has_history:
        violations.append(
            f"{relpath}: M-2 TAUTOLOGICAL TAPE — "
            f"CatalyticTape/BennettHistoryTape instantiated and verified "
            f"but never XOR-modified, written, or recorded. "
            f"Verification is structurally guaranteed to pass."
        )
    return violations


def _arbitrary_threshold_check(content: str, relpath: str) -> List[str]:
    """
    M-3: Flag suspiciously arbitrary thresholds.  Patterns:
      - Classification split at 0.5-0.6 on a metric with expected mean 0.5
      - Classification split at exactly 1.0, 1.5, 2.0 without justification
      - Spin/fraction classification at 0.55 on palindrome or symmetry metric
    """
    violations = []
    # Flag 0.55 threshold (common arbitrary choice near 0.5 mean)
    if re.search(r'>\s*0\.55\s*[):]', content):
        if re.search(r'(spin|palindrome|symmetry|calculate_spin)', content):
            violations.append(
                f"{relpath}: M-3 ARBITRARY THRESHOLD — "
                f"Classification threshold 0.55 on a metric with expected "
                f"mean 0.5.  Threshold appears tuned to produce desired split."
            )
    return violations


def _nxn_compression_check(content: str, relpath: str) -> List[str]:
    """
    M-4: Flag NxN matrices used for NP-complete problems.
    An NxN matrix cannot capture 2^N satisfiability (Phase 45.5 proof).
    If an NxN Hamiltonian claims to solve SAT, it is structurally impossible.
    """
    violations = []
    has_sat = bool(re.search(r'(SAT|3-?SAT|NP.complete|satisfia[bB])', content))
    has_nxn = bool(re.search(
        r'np\.zeros\(\(N,\s*N\)\)|torch\.zeros\(\(N,\s*N\)\)|'
        r'\[\s*N\s*,\s*N\s*\]|\(N,\s*N\)',
        content))
    if has_sat and has_nxn:
        violations.append(
            f"{relpath}: M-4 NxN COMPRESSION — "
            f"NxN matrix used for SAT/NP-complete classification. "
            f"Information-theoretic bound: O(N²) matrix capacity cannot "
            f"capture O(N³) SAT instance space.  See Phase 45.5 proof."
        )
    return violations


def _is_exact_circuit_check(test: ast.expr) -> bool:
    """Require both output and restoration error counts to be exactly zero."""
    if not isinstance(test, ast.BoolOp) or not isinstance(test.op, ast.And):
        return False
    counters = {}
    for term in test.values:
        match term:
            case ast.Compare(
                left=ast.Subscript(value=ast.Name(id=name), slice=ast.Constant(value=key)),
                ops=[ast.Eq()], comparators=[ast.Constant(value=0)],
            ):
                counters.setdefault(name, set()).add(key)
            case _:
                return False
    return len(test.values) == 2 and any(
        keys & {"errs", "errors", "mismatches"} and keys & {"rest", "restoration_errors"}
        for keys in counters.values()
    )


def _is_status_tally(field: ast.keyword) -> bool:
    """Recognize a direct sum of existing status fields, without thresholds."""
    match field:
        case ast.keyword(arg="gate", value=ast.Call(
            func=ast.Name(id="sum"), keywords=[],
            args=[ast.GeneratorExp(
                elt=ast.Subscript(value=ast.Name(id=row), slice=ast.Constant(value="passed" | "failed")),
                generators=[ast.comprehension(target=ast.Name(id=item), ifs=[])],
            )],
        )):
            return row == item
    return False


def _without_routing_notes(content: str) -> str:
    """Ignore only comment tokens defining a numbered signal-routing table."""
    if "sends" not in content:
        return content
    signal = r"(?:the complement|the current state|all)"
    table = re.compile(rf"#\s*gate \d+ sends {signal}(?:, \d+ {signal})+\.?\s*", re.I)
    lines = content.split("\n")
    try:
        for token in tokenize.generate_tokens(io.StringIO(content).readline):
            if token.type == tokenize.COMMENT and table.fullmatch(token.string):
                row, col = token.start
                lines[row - 1] = lines[row - 1][:col]
    except (tokenize.TokenError, SyntaxError):
        return content
    return "\n".join(lines)


def _figure_labels(tree: ast.Module) -> Iterator[ast.Constant]:
    """Find literal captions and ticks actually sent to a figure in this scope."""
    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.Module, ast.FunctionDef)):
            continue
        figure = text = False
        for stmt in scope.body:
            match stmt:
                case ast.Assign(targets=[ast.Name(id="fig")], value=value):
                    figure = isinstance(value, ast.Call) and ast.unparse(value.func) == "plt.figure"
                    text = False
                case ast.Assign(targets=[ast.Name(id="text")], value=value):
                    text = figure and ast.unparse(value) == "fig.text"
                case ast.FunctionDef(name="text"):
                    # Accept a simple forwarding helper, never a scoring function.
                    text = False
                    match stmt.body:
                        case [ast.Expr(value=ast.Call(func=fn, args=[x, y, label]))]:
                            text = (figure and not stmt.decorator_list and ast.unparse(fn) == "fig.text"
                                    and [ast.unparse(a) for a in (x, y, label)]
                                    == [a.arg for a in stmt.args.args[:3]])
                case ast.Expr(value=ast.Call(func=ast.Name(id="text"), args=[
                    ast.Constant(value=float()), ast.Constant(value=float()), ast.Constant() as caption, *_
                ])) if text:
                    yield caption
                case ast.For(
                    target=ast.Tuple(elts=[ast.Name(id=x), ast.Name(id=label)]),
                    iter=ast.Call(func=ast.Name(id="zip"), args=[
                        ast.List(elts=positions), ast.List(elts=labels)], keywords=[]),
                    body=[ast.Expr(value=ast.Call(func=ast.Name(id="text"), args=[
                        ast.Name(id=px), ast.Constant(value=float()), ast.Name(id=tick), *_
                    ]))], orelse=[],
                ) if text and (x, label) == (px, tick) and len(positions) == len(labels):
                    if all(isinstance(p, ast.Constant) and isinstance(p.value, float) for p in positions):
                        yield from (s for s in labels if isinstance(s, ast.Constant))


def _without_numbered_captions(content: str, tree: ast.Module) -> str:
    """Mask numbered display references only for the numbered-gate scan."""
    caption = re.compile(
        r"Gate \d+|Gain over Gate \d+ by \w+|"
        r"\w+ / (?:\w+ interventions )?Gate \d+ (?:/ )?[\d,]+ "
        r"(?:archived models|new \w+ interventions(?: every input must be right to earn one point)?)",
        re.I,
    )
    lines = content.encode().split(b"\n")
    for label in _figure_labels(tree):
        if (label.lineno == label.end_lineno and isinstance(label.value, str)
                and caption.fullmatch(" ".join(label.value.split()))):
            i, start, end = label.lineno - 1, label.col_offset, label.end_col_offset
            lines[i] = lines[i][:start] + b" " * (end - start) + lines[i][end:]
    return b"\n".join(lines).decode()


def _has_hardening_gate(content: str) -> bool:
    # Preserve standalone, snake_case and camelCase labels without treating
    # word endings like "delegate" and "conjugate" as gates.
    gate = r'(?:(?<![a-zA-Z])(?i:gate)|(?<=[a-z])(?:Gate|GATE))'
    if re.search(r"hardening[\s_-]*gate", content, re.I):
        return True
    # Distinguish numbered gates from circuit resource counts ("8-gate 7-query").
    numbered = re.compile(gate + r'(?:\s+|[_-]|\s*#\s*)\d')
    tree = None
    if numbered.search(content):
        numbered_source = _without_routing_notes(content)
        if "plt.figure" in content:
            try:
                tree = ast.parse(content)
                numbered_source = _without_numbered_captions(numbered_source, tree)
            except (SyntaxError, ValueError, RecursionError):
                return True
        if numbered.search(re.sub(r'\b\d+-gate(?=\s+\d+-query\b)', '', numbered_source, flags=re.I)):
            return True
    status = re.compile(gate + r'.*(?i:pass|fail)')
    if not status.search(content):
        return False

    # Empty report slots, status counts and exact circuit invariants are not
    # empirical decisions. Only mask the recognized expression, never its line.
    try:
        tree = tree or ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        return True
    lines = content.encode("utf-8").split(b"\n")  # AST columns count UTF-8 bytes.
    doc = ast.get_docstring(tree, clean=False)
    if doc and "single-pass" in doc:
        # A traversal count in the module protocol, retaining any actual verdict.
        for i in range(tree.body[0].lineno - 1, tree.body[0].end_lineno):
            lines[i] = re.sub(rb"^(Research-Gate: diagnostic single-)pass\b", rb"\1    ", lines[i])
    # Only mask an abort instruction in the opening line of a module docstring.
    if doc and re.fullmatch(r"Prospective gates for [\w -]+\. Fail before timing\.",
                            doc.splitlines()[0]):
        i = tree.body[0].lineno - 1
        instruction = b"Fail before timing."
        lines[i] = lines[i].replace(instruction, b" " * len(instruction), 1)
    for node in ast.walk(tree):
        match node:
            case ast.Dict(keys=keys, values=values):
                for key, value in zip(keys, values):
                    if (isinstance(key, ast.Constant) and key.value == "research_gate"
                            and isinstance(value, ast.Constant) and isinstance(value.value, str)
                            and value.value.startswith("diagnostic ") and value.lineno == value.end_lineno
                            and not re.search(r"\b(if|unless|when|threshold|require[sd]?|reject|accept)\b",
                                              value.value, re.I)):
                        # A parenthesized failure count is a tally. Preserve the key
                        # and all other words, including decisions in this same field.
                        i, start, end = value.lineno - 1, value.col_offset, value.end_col_offset
                        tally = re.sub(rb"(\(\d+/[1-9]\d*) fails(?=, \d)", rb"\1      ", lines[i][start:end])
                        lines[i] = lines[i][:start] + tally + lines[i][end:]
            case ast.Call(func=ast.Name(id="require"), args=[
                ast.BoolOp(op=ast.And(), values=[
                    ast.Compare(left=ast.Attribute(value=ast.Name(id=proc), attr="returncode"),
                                ops=[ast.Eq()], comparators=[ast.Constant(value=int())]),
                    ast.UnaryOp(op=ast.Not(), operand=ast.Attribute(
                        value=ast.Name(id=err), attr="stderr")),
                    ast.Compare(left=ast.Attribute(value=ast.Name(id=out), attr="stdout"),
                                ops=[ast.Eq()], comparators=[ast.Name(id=expected)])
                ]), ast.Constant(value="gate sweep failed") as msg
            ]) if proc == err == out and expected.isupper() and msg.lineno == msg.end_lineno:
                # An exact process transcript check, not a score threshold.
                i = msg.lineno - 1
                blank = b" " * (msg.end_col_offset - msg.col_offset)
                lines[i] = lines[i][:msg.col_offset] + blank + lines[i][msg.end_col_offset:]
            case ast.Call(func=ast.Name(id="dict"), keywords=fields):
                for field in fields:
                    if (field.arg == "live_gates_passed" and isinstance(field.value, ast.List)
                            and not field.value.elts):
                        i, start = field.lineno - 1, field.col_offset
                        end = start + len(field.arg)
                        lines[i] = lines[i][:start] + b" " * len(field.arg) + lines[i][end:]
                    elif _is_status_tally(field):
                        i, start = field.lineno - 1, field.col_offset
                        lines[i] = lines[i][:start] + b"    " + lines[i][start + 4:]
            case ast.Assert(test=test, msg=ast.JoinedStr(values=[
                ast.Constant(value=label), ast.FormattedValue(value=ast.Name(), format_spec=None)
            ]) as msg) if _is_exact_circuit_check(test):
                if msg.lineno == msg.end_lineno and label.strip().lower() == "gate failed:":
                    i, start, end = msg.lineno - 1, msg.col_offset, msg.end_col_offset
                    lines[i] = lines[i][:start] + b" " * (end - start) + lines[i][end:]
    return bool(status.search(b"\n".join(lines).decode("utf-8")))


def _control_comparison(content: str) -> bool:
    """Look for a named control in a comparison. This cannot prove validity."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return False
    control = re.compile(r"(?:^|_)(?:null|baseline|shuffled?|permuted|randomized|control)(?:_|$)", re.I)

    def uses_control(expr):
        for node in ast.walk(expr):
            if isinstance(node, ast.Name) and control.search(node.id):
                return True
            if isinstance(node, ast.Attribute) and control.search(node.attr):
                return True
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                if control.search(str(node.slice.value)):
                    return True
        return False

    for test in ast.walk(tree):
        if isinstance(test, ast.Compare):
            operands = [test.left, *test.comparators]
            for left, right in zip(operands, operands[1:]):
                if (uses_control(left) != uses_control(right)
                        and not isinstance(left, ast.Constant)
                        and not isinstance(right, ast.Constant)):
                    return True
    return False


def _ambiguous_decision(content: str) -> bool:
    """Escalate decision language, not passive summaries or circuit notation."""
    numbered = re.compile(r"(?i)(?<![a-z])gate(?:[\s_-]+|\s*#\s*)\d+\b")
    status = re.compile(
        r"(?i)(?<![a-z])gates?(?:[_ :.-]+(?:\w+[_ :.-]+){0,2})"
        r"(?:pass|fail)(?:ed|es|ing)?(?![a-z])")
    for line in content.splitlines():
        # Distinguish a counted status from a decision. 'Compass' is not 'pass'.
        for match in status.finditer(line):
            if re.fullmatch(r"\s*# (?:altering|mutating) an? \w+ gate must fail even with "
                            r"\d+% visible flips\.", line):
                continue
            if re.match(r"(?i)\bgate_pass=\{[^}]+\}/\d+", line[match.start():]):
                continue
            if re.match(r"\s*(?:raise AssertionError|print\([\"']\[)", line):
                if re.search(r"(?i)\b(?:control failed|gate\] fail)\b", line):
                    continue
            if re.search(r"(?i)\b(?:\w+_status|result)\b.*[:=]", line[:match.start()]):
                continue
            return True
        for match in numbered.finditer(line):
            if line.lstrip().startswith("#") and not re.search(
                    r"(?i)\b(?:pass|fail|score|threshold)\w*\b", line):
                if re.search(r"(?i)\b(?:change-point|margin) gate\b|->", line):
                    continue
                if re.search(r"(?i)\b(?:circuit|bijecti\w*)\b", content) and not line[match.end():].strip():
                    continue
            if line[:match.start()].endswith("[") and line[match.end():].startswith("]"):
                continue
            return True
    return False


def _decimal_review(content: str) -> str:
    """Classify ambiguous output only. Never exempt a blocking finding."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return "inspect numeric output in unparseable source"
    # Read literal text separately from f-string expressions and format specs.
    messages = []
    timed_ratio = False
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id not in {"print", "log_and_print"}:
            continue
        if any(isinstance(x, ast.Constant) and isinstance(x.value, str)
               and "speedup" in x.value.lower() for x in ast.walk(call)):
            timed_ratio |= bool(re.search(r"(?i)\b(?:time\d*|wall_s|parallel_speedup_x)\b",
                                          ast.unparse(call)))
        for arg in call.args:
            parts = arg.values if isinstance(arg, ast.JoinedStr) else [arg]
            messages.append("".join(str(x.value) if isinstance(x, ast.Constant) else "{}"
                                    for x in parts))
    text = "\n".join(messages)
    if re.search(r"(?i)\b(?:floor|lower bound)\b", text) and re.search(r"(?i)\b(?:irls|pinv)\b", content):
        return "lower bound from numerical optimization needs a feasibility and optimality certificate"
    if re.search(r"(?i)\btok(?:ens)?/(?:s|sec)\b", text):
        return "throughput needs synchronized, repeated, quality-matched measurements"
    if timed_ratio:
        return "speedup needs matched baseline timings and repeated runs"
    # Remove only the metadata tokens. A second decimal on the same
    # line may be an empirical result and must remain visible.
    metadata = re.compile(
        r"(?ix)(?<!\d)\d+(?:\.\d+){2,}"
        r"|(?:section\s+|(?:\bp_?\d+|\bt|exact|S_global)=|contrast_|S\([+-])\d+\.\d+"
        r"|\d+\.\d+(?:M\s+leaves\b|x\s+sub-linear\b)"
        r"|O\(N\^\d+\.\d+\)|log_\d+\(\d+\)\s*=\s*\{\}\s*<\s*\d+\.\d+")
    if any(re.search(r"\d+\.\d+", metadata.sub("", msg)) for msg in messages):
        return "check whether decimal output needs uncertainty"
    return ""


def _missing_null_model_check(content: str, relpath: str) -> List[str]:
    """M-5 distinguishes explicit hardening decisions from ambiguous gate labels."""
    violations = []
    # A regex that checks labels is not itself a decision. Mask only the
    # literal pattern argument, retaining other expressions on the same line.
    if "hardening gate" in content.lower() and "re.search" in content:
        try:
            nodes = ast.walk(ast.parse(content))
            lines = content.encode().splitlines(keepends=True)
            for node in nodes:
                if (isinstance(node, ast.Call) and ast.unparse(node.func) == "re.search"
                        and node.args and isinstance(node.args[0], ast.Constant)):
                    arg = node.args[0]
                    for line in range(arg.lineno, arg.end_lineno + 1):
                        start = arg.col_offset if line == arg.lineno else 0
                        end = arg.end_col_offset if line == arg.end_lineno else len(lines[line-1].rstrip(b"\r\n"))
                        raw = lines[line-1]
                        lines[line-1] = raw[:start] + b" " * (end-start) + raw[end:]
            content = b"".join(lines).decode()
        except SyntaxError:
            pass
    if not _has_hardening_gate(content):
        return violations
    if _control_comparison(content):
        return violations
    explicit = re.search(r"hardening[\s_-]*gate", content, re.I)
    # Preserve existing blockers. Circuit steps, routing and score summaries
    # with only indirect control evidence warrant review, never certification.
    if not explicit and re.search(r"null|baseline|shuffle|permut|randomiz", content, re.I):
        if not _ambiguous_decision(content):
            return violations
        print(f"[REVIEW] {relpath}: M-5 ambiguous gate, no direct control comparison detected",
              file=sys.stderr)
    else:
        violations.append(
            f"{relpath}: M-5 MISSING NULL MODEL — "
            f"Hardening gates present but no null/shuffled/random baseline "
            f"detected.  Gates may pass trivially."
        )
    return violations


def _without_formula_decimals(content: str) -> str:
    """Mask a single constant in a printed bound heading or analytic limit."""
    if "*sqrt(" not in content and "total mass" not in content:
        return content
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        return content
    lines = content.encode().split(b"\n")
    formula = re.compile(
        r"\s*(?:--- \d+\. \w+ \(\w+\+ \w+\([A-Z]\) >= \d+\.\d+\*sqrt\([A-Z]\)\) ---"
        r"|Then (?P<measure>\w+)\([A-Z]\) >= 0, total mass \|\|(?P=measure)\|\|_1"
        r" = 1/[a-zA-Z_]+ -> \d+\.\d+\.\.\., AND)"
    )
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "print" and len(node.args) == 1):
            arg = node.args[0]
            if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                    and arg.lineno == arg.end_lineno and formula.fullmatch(arg.value)):
                i = arg.lineno - 1
                raw = lines[i][arg.col_offset:arg.end_col_offset]
                lines[i] = (lines[i][:arg.col_offset] + re.sub(rb"(?<=\d)\.(?=\d)", b"_", raw)
                            + lines[i][arg.end_col_offset:])
    return b"\n".join(lines).decode()


def _missing_statistics_check(content: str, relpath: str) -> List[str]:
    """
    M-6: Flag experiments that report numeric results without statistical
    measures (p-value, confidence interval, standard deviation).
    """
    violations = []
    has_results = bool(re.search(
        r'\bp\s*=(?!=)\s*|\bp_value\b|\bpval\b|\bt[._-]?test\b|cohen|CI\s*\[|bootstrap|'
        r'confidence.*interval|std\b|standard.*deviation|'
        r'exact\s+.*invariant|topological\s+integer\s+invariant|'
        r'deterministic.*(identity|computation|evaluation|topological|invariant|pass.fail|binary)|'
        r'analytic\s+(identity|transform)|no\s+empirical\s+variance',
        content, re.IGNORECASE))
    # A dotted version (4.35.0) is not a measurement. Keep every other
    # decimal in the same message eligible for the statistics check.
    output = re.sub(r'(?<!\d)\d+(?:\.\d+){2,}', '<version>', _without_formula_decimals(content))
    has_numeric_output = bool(re.search(r'(?:log_and_)?print\(.*\d+\.\d+.*\)', output))

    if has_numeric_output and not has_results:
        # Old substring matches (step=, setup=, etc.) hid many diagnostics.
        # Surface newly ambiguous outputs without treating a format width,
        # input parameter or section reference as a statistical claim.
        legacy = re.search(r'p\s*=|p_value|pval|t.test', content, re.I)
        measurement = re.search(
            r'(?i)\bprint\([^\n]*\b(?:accuracy|score|effect|mean|precision|recall|loss|rate)\b[ :=]*\d+\.\d+', output)
        if legacy and not measurement:
            reason = _decimal_review(content)
            if reason:
                print(f"[REVIEW] {relpath}: M-6 {reason}", file=sys.stderr)
            return violations
        violations.append(
            f"{relpath}: M-6 MISSING STATISTICS — "
            f"Numeric results reported without statistical measures "
            f"(p-value, CI, std, effect size)."
        )
    return violations


def _ceremonial_record_check(content: str, relpath: str) -> List[str]:
    """
    M-8: Detect BennettHistoryTape/CatalyticTape that has record_operation
    but only appends to a Python list (history_stack) without XOR-modifying
    the tape bytearray.  This is a ceremonial tape — the bytearray is never
    borrowed, so verify() is structurally guaranteed to pass.
    """
    violations = []
    has_tape_class = bool(re.search(
        r'class\s+(BennettHistoryTape|CatalyticTape)', content))
    has_record_def = bool(re.search(r'def\s+record_operation', content))
    has_history_append = bool(re.search(r'history_stack\.append', content))
    has_tape_xor = bool(re.search(
        r'self\.tape\[.*\]\s*\^=|'
        r'self\.tape\[.*\]\s*=\s*\w+\s*\^', content))

    if has_tape_class and has_record_def and has_history_append:
        if not has_tape_xor:
            violations.append(
                f"{relpath}: M-8 CEREMONIAL RECORD — "
                f"BennettHistoryTape/CatalyticTape defines record_operation "
                f"but only appends to history_stack (Python list). "
                f"The tape bytearray is never XOR-modified. "
                f"This is a ceremonial tape, not catalytic."
            )
    return violations


def _hardcoded_output_path_check(content: str, relpath: str) -> List[str]:
    """
    M-7: Flag hardcoded file output paths that may break when run from
    different working directories.  CAT_CAS scripts often hardcode paths
    like 'THOUGHT/LAB/CAT_CAS/...' that assume execution from repo root.
    """
    violations = []
    pattern = re.compile(
        r'THOUGHT[/\\]LAB[/\\]CAT_CAS[/\\]\d+_phase',
        re.IGNORECASE)
    if pattern.search(content):
        violations.append(
            f"{relpath}: M-7 HARDCODED OUTPUT PATH — "
            f"Contains hardcoded 'THOUGHT/LAB/CAT_CAS/...' path. "
            f"May fail when run from non-root directory."
        )
    return violations


def check_cat_cas_manifesto(changed_files: List[str] | None = None, *, full_scan: bool = False) -> List[str]:
    """Run CAT_CAS manifesto enforcement checks on changed CAT_CAS scripts (or full tree if requested)."""
    violations = []
    if not CAT_CAS_DIR.exists():
        return violations

    if full_scan or os.environ.get("CRITIC_FULL_CAT_CAS") == "1":
        candidates = list(CAT_CAS_DIR.rglob("*.py"))
    else:
        candidates = []
        for rel in (changed_files or []):
            norm = rel.replace("\\", "/")
            if norm.startswith("THOUGHT/LAB/CAT_CAS/") and norm.endswith(".py"):
                p = PROJECT_ROOT / norm
                if p.exists():
                    candidates.append(p)

    for py_file in candidates:
        if not _is_cat_cas_script(py_file):
            continue
        relpath = str(py_file.relative_to(PROJECT_ROOT))
        if _is_critic_ignored(relpath, CRITICIGNORE_PATTERNS):
            continue
        try:
            content = py_file.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue

        violations.extend(_hardcoded_invariant_check(content, relpath))
        violations.extend(_tautological_tape_check(content, relpath))
        violations.extend(_arbitrary_threshold_check(content, relpath))
        violations.extend(_nxn_compression_check(content, relpath))
        violations.extend(_missing_null_model_check(content, relpath))
        violations.extend(_missing_statistics_check(content, relpath))
        violations.extend(_hardcoded_output_path_check(content, relpath))
        violations.extend(_ceremonial_record_check(content, relpath))

    return violations


# ======================================================================
# TESTBENCH ANTI-THEATER HYGIENE (INV-018)
# ======================================================================

TESTBENCH_DIR = PROJECT_ROOT / "CAPABILITY" / "TESTBENCH"
FORBIDDEN_TESTBENCH_IMPORTS = {"sentence_transformers", "torch"}


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_noop_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Pass) or (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def check_testbench_source(content: str, relpath: str) -> List[str]:
    """AST-scan a single active test_*.py file for test theater and heavy ML imports."""
    violations: List[str] = []
    try:
        tree = ast.parse(content, filename=relpath)
    except SyntaxError as exc:
        return [f"{relpath}:{exc.lineno or 0}: INV-018 syntax error in test file ({exc.msg})"]

    test_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else ([node.module] if node.module else [])
            )
            for mod in mods:
                top = mod.split(".")[0]
                if top in FORBIDDEN_TESTBENCH_IMPORTS:
                    violations.append(
                        f"{relpath}:{node.lineno}: forbidden heavy ML import '{mod}' in active TESTBENCH (quarantine instead)"
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            test_count += 1
            body = [s for s in node.body if not _is_docstring_stmt(s)]
            if not body or all(_is_noop_stmt(s) for s in body):
                violations.append(
                    f"{relpath}:{node.lineno}: INV-018 empty test body in '{node.name}'"
                )
        elif isinstance(node, ast.Assert):
            if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.Or):
                for val in node.test.values:
                    if isinstance(val, ast.Constant) and bool(val.value):
                        violations.append(
                            f"{relpath}:{node.lineno}: INV-018 tautological 'assert ... or {val.value!r}'"
                        )
        elif isinstance(node, ast.ExceptHandler):
            catches_assert = False
            if node.type is None:
                catches_assert = True
            elif isinstance(node.type, ast.Name) and node.type.id == "AssertionError":
                catches_assert = True
            elif isinstance(node.type, ast.Tuple):
                catches_assert = any(
                    isinstance(e, ast.Name) and e.id == "AssertionError"
                    for e in node.type.elts
                )
            if catches_assert and all(_is_noop_stmt(s) for s in node.body):
                violations.append(
                    f"{relpath}:{node.lineno}: INV-018 swallows AssertionError/bare except with no-op"
                )

    if test_count == 0:
        violations.append(f"{relpath}: INV-018 test_*.py defines zero test_* functions")

    return violations


def check_testbench_hygiene() -> List[str]:
    """Enforce INV-018 anti-theater hygiene across active CAPABILITY/TESTBENCH/test_*.py files."""
    violations: List[str] = []
    if not TESTBENCH_DIR.exists():
        return violations

    for py_file in sorted(TESTBENCH_DIR.rglob("test_*.py")):
        rel_path = py_file.relative_to(PROJECT_ROOT)
        if "_quarantined" in rel_path.parts or "__pycache__" in rel_path.parts:
            continue
        relpath = rel_path.as_posix()
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        violations.extend(check_testbench_source(content, relpath))

    return violations


# ======================================================================


def main() -> int:
    if "--canon-governance-only" in sys.argv:
        changed = _get_canon_governance_changed_paths()
        res = check_canon_governance(changed)
        for w in res["warnings"]:
            print(f"[WARN] {w}")
        if not res["ok"]:
            for err in res["errors"]:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        print("[OK] GOVERNANCE CHECK PASSED")
        return 0

    quarantine_file = PROJECT_ROOT / ".quarantine"
    ignore_quarantine = "--ignore-quarantine" in sys.argv
    if quarantine_file.exists() and not ignore_quarantine:
        print("[critic] QUARANTINE: System is in quarantine mode. No changes allowed.")
        return 1
    print("[critic] Running governance checks...")

    all_violations = []
    full_cat_cas = "--all-cat-cas" in sys.argv

    # Get changed files for context-aware checks
    try:
        changed_files = get_changed_files()
    except (ValueError, OSError) as exc:
        print(f"[critic] Cannot inspect requested range: {exc}", file=sys.stderr)
        return 1

    all_violations.extend(check_skill_fixtures())
    all_violations.extend(check_raw_fs_access())
    all_violations.extend(check_skill_manifests())
    all_violations.extend(check_schema_validation())
    all_violations.extend(check_content_hashes())
    all_violations.extend(check_adr_uniqueness())
    all_violations.extend(check_prompt_canon_hashes())
    all_violations.extend(check_terminal_spawning())
    all_violations.extend(check_log_output_roots())  # Check ADR-015 compliance
    all_violations.extend(check_context_edits(changed_files))  # Check ADR-016 compliance
    all_violations.extend(check_output_roots(changed_files))  # Check CONTRACT Rule 7
    all_violations.extend(check_cat_cas_manifesto(changed_files, full_scan=full_cat_cas))
    all_violations.extend(check_testbench_hygiene())  # Check INV-018 anti-theater hygiene

    
    if all_violations:
        print(f"\n[critic] Found {len(all_violations)} violation(s):\n")
        for v in all_violations:
            print(f"  [FAIL] {v}")
        print()
        return 1
    
    print("[critic] All checks passed")
    return 0





if __name__ == "__main__":
    sys.exit(main())
