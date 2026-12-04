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
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple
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
            return []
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
        pass
    return []


def check_canon_changelog(changed_files: List[str]) -> List[str]:
    """Check that LAW/CANON changes have corresponding CHANGELOG.md entries."""
    violations = []
    canon_changes = [f for f in changed_files if f.startswith("LAW/CANON/")]
    changelog_changed = any(f in ("CHANGELOG.md", "LAW/CANON/CHANGELOG.md") for f in changed_files)
    
    if canon_changes and not changelog_changed:
        violations.append(
            f"LAW/CANON files changed ({', '.join(canon_changes)}) but CHANGELOG.md was not updated"
        )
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
                
    # Check Styles
    style_dir = PROJECT_ROOT / "LAW" / "CONTEXT" / "preferences"
    style_schema = PROJECT_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "style.schema.json"
    if style_dir.exists():
        for style_path in style_dir.glob("STYLE-*.md"):
            if style_path.name.endswith("-template.md"):
                continue
            errors = schema_validator.validate_file(str(style_path), str(style_schema))
            if errors:
                violations.extend(errors)
                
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
    """Check that CONTEXT record edits are not made (ADR-016 enforcement).

    Editing existing CONTEXT records requires explicit user instruction AND task intent.
    New files (appends) are allowed. Modifications to existing files are flagged.
    """
    violations = []
    context_files = {
        str(CONTEXT_DIR / "decisions"),
        str(CONTEXT_DIR / "rejected"),
        str(CONTEXT_DIR / "preferences"),
    }
    diff_range = os.environ.get("CRITIC_DIFF_RANGE")
    if diff_range and not re.fullmatch(r"[0-9a-fA-F.^~]+", diff_range):
        diff_range = None

    for changed_file in changed_files:
        # Check if file is in CONTEXT subdirectories
        file_path = PROJECT_ROOT / changed_file
        for context_subdir in context_files:
            if str(file_path).startswith(context_subdir):
                # If it's a new file (.json or .md in CONTEXT), it's an append - OK
                if file_path.exists():
                    # Get git status to see if this is a modification (not new file)
                    try:
                        cmd = (
                            ["git", "diff", "--name-status", diff_range, "--", changed_file]
                            if diff_range
                            else ["git", "diff", "--cached", "--name-status", "--", changed_file]
                        )
                        result = subprocess.run(
                            cmd,
                            capture_output=True, text=True, cwd=PROJECT_ROOT
                        )
                        status = result.stdout.strip().split('\t')[0] if result.stdout.strip() else ""
                        # M = modified, A = added, D = deleted
                        if status == "M":
                            violations.append(
                                f"CONTEXT record edited: {changed_file}. "
                                f"Editing existing CONTEXT requires explicit user instruction AND task intent (ADR-016)."
                            )
                    except Exception:
                        pass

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


def _missing_null_model_check(content: str, relpath: str) -> List[str]:
    """
    M-5: Flag hardening gates without null model comparison.
    Every hardening gate should test something a shuffled/random/null
    baseline would fail.
    """
    violations = []
    has_gates = bool(re.search(
        r'GATE\s+\d|HARDENING\s+GATE|GATE.*PASS|GATE.*FAIL',
        content, re.IGNORECASE))
    has_null = bool(re.search(
        r'null|baseline|shuffle|permut|randomiz',
        content, re.IGNORECASE))
    # Exempt validation scripts (they are the null models)
    is_validation = 'validation' in relpath.lower()

    if has_gates and not has_null and not is_validation:
        violations.append(
            f"{relpath}: M-5 MISSING NULL MODEL — "
            f"Hardening gates present but no null/shuffled/random baseline "
            f"detected.  Gates may pass trivially."
        )
    return violations


def _missing_statistics_check(content: str, relpath: str) -> List[str]:
    """
    M-6: Flag experiments that report numeric results without statistical
    measures (p-value, confidence interval, standard deviation).
    """
    violations = []
    has_results = bool(re.search(
        r'p\s*=\s*|p_value|pval|t.test|cohen|CI\s*\[|bootstrap|'
        r'confidence.*interval|std\b|standard.*deviation|'
        r'exact\s+.*invariant|topological\s+integer\s+invariant|'
        r'deterministic.*(identity|computation|evaluation|topological|invariant|pass.fail|binary)|'
        r'analytic\s+(identity|transform)|no\s+empirical\s+variance',
        content, re.IGNORECASE))
    has_numeric_output = bool(re.search(
        r'print\(.*\d+\.\d+.*\)|log_and_print\(.*\d+\.\d+.*\)',
        content))

    if has_numeric_output and not has_results:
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
    if pattern.search(content) and 'open(' not in content:
        pass  # Only flag if it's in a file open/write call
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
        if "_quarantined" in py_file.parts or "__pycache__" in py_file.parts:
            continue
        relpath = py_file.relative_to(PROJECT_ROOT).as_posix()
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        violations.extend(check_testbench_source(content, relpath))

    return violations


# ======================================================================


def main() -> int:
    quarantine_file = PROJECT_ROOT / ".quarantine"
    if quarantine_file.exists():
        print("[critic] QUARANTINE: System is in quarantine mode. No changes allowed.")
        return 1
    print("[critic] Running governance checks...")
    
    all_violations = []
    full_cat_cas = "--all-cat-cas" in sys.argv
    
    # Get changed files for context-aware checks
    changed_files = get_changed_files()
    
    # Run all checks (canon changelog is enforced by check-canon-governance.js)
    all_violations.extend(check_skill_fixtures())
    all_violations.extend(check_raw_fs_access())
    all_violations.extend(check_skill_manifests())
    all_violations.extend(check_schema_validation())
    all_violations.extend(check_log_output_roots())  # Check ADR-015 compliance
    all_violations.extend(check_context_edits(changed_files))  # Check ADR-016 compliance
    all_violations.extend(check_output_roots(changed_files))  # Check CONTRACT Rule 6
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
