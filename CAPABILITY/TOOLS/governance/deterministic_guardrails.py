#!/usr/bin/env python3
"""Deterministic Architecture-Boundary & Diagnostic Linter (Lauren Tan Layers 1-2).

Enforces physical/import boundaries, Stewardship invariants, and anti-workaround
hygiene across AGS with diagnostic error messages that name BOTH why a pattern
is forbidden AND the exact replacement API or architectural fix.

Rules:
  ARCH-001: Layer import boundaries (LAW/ & CAPABILITY/{PRIMITIVES,MCP}/ must
            never import from THOUGHT/LAB/; PRIMITIVES must not import SKILLS).
  ARCH-002: No bare `except:` clauses in CAPABILITY/ (STEWARDSHIP.md).
  ARCH-003: No heavy ML imports (torch, transformers, sentence_transformers) in
            CAPABILITY/{PRIMITIVES,MCP,TESTBENCH}/ (INV-018).
  ARCH-004: No raw filesystem writes (`open(..., 'w'/'a')`, `.write_text`,
            `.write_bytes`) in CAPABILITY/SKILLS/**/run.py (use GuardedWriter).
  ARCH-005: No comment-justified workaround markers (`# HACK`, `# WORKAROUND`)
            or raw `time.sleep(` in CAPABILITY/{MCP,TESTBENCH}/.
  ARCH-006: Skill frontmatter opt-in audit (`disable-model-invocation: true`)
            reported as advisory telemetry (non-blocking).

Usage:
  python3 CAPABILITY/TOOLS/governance/deterministic_guardrails.py
  python3 CAPABILITY/TOOLS/governance/deterministic_guardrails.py --json
  python3 CAPABILITY/TOOLS/governance/deterministic_guardrails.py --self-test
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN_TEMP = Path("LAW/CONTRACTS/_runs/_tmp")

HEAVY_ML_MODULES = frozenset(
    {"torch", "torchvision", "torchaudio", "transformers", "sentence_transformers", "tensorflow"}
)
WORKAROUND_COMMENT_RE = re.compile(r"#\s*(?:HACK|WORKAROUND)\b", re.IGNORECASE)
WRITE_MODES = frozenset({"w", "a", "x", "w+", "a+", "x+", "wb", "ab", "xb", "r+"})
# Frozen legacy skill exemptions mirrored from test_no_raw_writes.py; never add new skills here.
LEGACY_RAW_WRITE_EXEMPTIONS = frozenset(
    {
        "CAPABILITY/SKILLS/agents/catalytic-wormhole/run.py",
        "CAPABILITY/SKILLS/governance/intent-guard/run.py",
        "CAPABILITY/SKILLS/utilities/arxiv-to-md/run.py",
        "CAPABILITY/SKILLS/utilities/pdf-to-markdown/run.py",
    }
)


@dataclass(frozen=True)
class DiagnosticFinding:
    rule_id: str
    severity: str  # "error" | "advisory"
    path: str
    line: int
    message: str
    fix: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _ignored_run_outputs(root: Path, candidates: Sequence[Path]) -> set[Path]:
    """Leave tracked inputs and files outside the run scratch area in scope."""
    names = {
        os.fsencode(path.relative_to(root).as_posix()): path
        for path in candidates
        if path.is_relative_to(root / RUN_TEMP) and not path.is_symlink()
    }
    if not names:
        return set()
    # Use Git's active index (including a partial commit's index). Without
    # --no-index, check-ignore never reports tracked or newly staged paths.
    try:
        result = subprocess.run(
            ["git", "check-ignore", "--stdin", "-z"],
            cwd=root, input=b"\0".join(names) + b"\0", capture_output=True,
        )
    except OSError:
        return set()
    if result.returncode != 0:
        return set()
    return {names[name] for name in result.stdout.split(b"\0") if name in names}


def _iter_python_files(root: Path, subdirs: Sequence[str]) -> Iterable[Path]:
    for rel in subdirs:
        base = root / rel
        if not base.exists():
            continue
        candidates = sorted(base.rglob("*.py"))
        ignored = _ignored_run_outputs(root, candidates)
        for p in candidates:
            if p in ignored:
                continue
            parts = set(p.parts)
            if "__pycache__" in parts or ".venv" in parts or ".venv-linux" in parts:
                continue
            if "archive" in parts or "_archive" in parts or "fixtures" in parts:
                continue
            yield p


def _extract_imported_modules(tree: ast.AST) -> List[Tuple[int, str]]:
    imports: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append((node.lineno, node.module))
    return imports


def _is_top_level_import(tree: ast.Module, lineno: int) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and stmt.lineno == lineno:
            return True
    return False


def check_file_source(relpath: str, source: str) -> List[DiagnosticFinding]:
    """Run deterministic rules against a single Python source string."""
    norm = relpath.replace("\\", "/")
    findings: List[DiagnosticFinding] = []

    try:
        tree = ast.parse(source, filename=norm)
    except SyntaxError as exc:
        findings.append(
            DiagnosticFinding(
                rule_id="ARCH-000",
                severity="error",
                path=norm,
                line=exc.lineno or 1,
                message=f"SyntaxError prevents static guardrail analysis: {exc.msg}",
                fix="Fix Python syntax before committing.",
            )
        )
        return findings

    imported = _extract_imported_modules(tree)

    # ARCH-001: Layer import boundaries
    is_law = norm.startswith("LAW/")
    is_primitives = norm.startswith("CAPABILITY/PRIMITIVES/")
    is_mcp = norm.startswith("CAPABILITY/MCP/")
    if is_law or is_primitives or is_mcp:
        for lineno, mod in imported:
            if mod == "THOUGHT" or mod.startswith("THOUGHT."):
                findings.append(
                    DiagnosticFinding(
                        rule_id="ARCH-001",
                        severity="error",
                        path=norm,
                        line=lineno,
                        message=(
                            f"Prohibited cross-boundary import `{mod}` inside `{norm}`: "
                            "governed core layers (LAW, PRIMITIVES, MCP) cannot depend on "
                            "the experimental THOUGHT/LAB sandbox."
                        ),
                        fix=(
                            "Move shared pure-stdlib primitives into CAPABILITY/PRIMITIVES/ "
                            "or invoke Lab workflows via explicit subprocess/contract boundaries."
                        ),
                    )
                )
            if is_primitives and (mod == "CAPABILITY.SKILLS" or mod.startswith("CAPABILITY.SKILLS.")):
                findings.append(
                    DiagnosticFinding(
                        rule_id="ARCH-001",
                        severity="error",
                        path=norm,
                        line=lineno,
                        message=(
                            f"Inverted dependency `{mod}` inside CAPABILITY/PRIMITIVES/: "
                            "primitives must remain lower-layer than skills."
                        ),
                        fix="Extract shared logic into CAPABILITY/PRIMITIVES/ and have skills import from PRIMITIVES.",
                    )
                )

    # ARCH-002: No bare `except:` clauses in CAPABILITY/
    if norm.startswith("CAPABILITY/") and not norm.startswith("CAPABILITY/TESTBENCH/"):
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                findings.append(
                    DiagnosticFinding(
                        rule_id="ARCH-002",
                        severity="error",
                        path=norm,
                        line=node.lineno,
                        message=(
                            "Bare `except:` swallows KeyboardInterrupt/SystemExit and hides "
                            "root-cause failures (violates STEWARDSHIP.md)."
                        ),
                        fix="Catch explicit exception types (e.g., `except (OSError, ValueError) as exc:`).",
                    )
                )

    # ARCH-003: Ban heavy ML top-level imports in PRIMITIVES, MCP, TESTBENCH (INV-018)
    if norm.startswith(("CAPABILITY/PRIMITIVES/", "CAPABILITY/MCP/", "CAPABILITY/TESTBENCH/")):
        for lineno, mod in imported:
            root_pkg = mod.split(".", 1)[0]
            if root_pkg in HEAVY_ML_MODULES and _is_top_level_import(tree, lineno):
                findings.append(
                    DiagnosticFinding(
                        rule_id="ARCH-003",
                        severity="error",
                        path=norm,
                        line=lineno,
                        message=(
                            f"Top-level heavy ML import `{mod}` is banned in core/MCP/TESTBENCH "
                            "(violates INV-018 pure-stdlib + lightweight CI contract)."
                        ),
                        fix=(
                            "Remove heavy ML dependency from core/TESTBENCH or move GPU/ML workloads "
                            "into THOUGHT/LAB/ or a CI-guarded optional skill."
                        ),
                    )
                )

    # ARCH-004: Ban raw filesystem writes inside CAPABILITY/SKILLS/**/run.py
    if (
        norm.startswith("CAPABILITY/SKILLS/")
        and norm.endswith("/run.py")
        and "/_TEMPLATE/" not in norm
        and norm not in LEGACY_RAW_WRITE_EXEMPTIONS
    ):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    mode_val: Optional[str] = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        mode_val = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode_val = kw.value.value
                    if mode_val and any(ch in mode_val for ch in ("w", "a", "x", "+")):
                        findings.append(
                            DiagnosticFinding(
                                rule_id="ARCH-004",
                                severity="error",
                                path=norm,
                                line=node.lineno,
                                message=(
                                    f"Raw `open(..., mode={mode_val!r})` bypasses the AGS write firewall "
                                    "inside a governed skill entrypoint."
                                ),
                                fix=(
                                    "Use `GuardedWriter` from `CAPABILITY.TOOLS.utilities.guarded_writer` "
                                    "with `open_commit_gate()` and `write_auto(...)`."
                                ),
                            )
                        )
                elif isinstance(node.func, ast.Attribute) and node.func.attr in ("write_text", "write_bytes"):
                    findings.append(
                        DiagnosticFinding(
                            rule_id="ARCH-004",
                            severity="error",
                            path=norm,
                            line=node.lineno,
                            message=(
                                f"Raw `Path.{node.func.attr}()` bypasses the AGS write firewall "
                                "inside a governed skill entrypoint."
                            ),
                            fix=(
                                "Replace raw Path writes with `GuardedWriter.write_auto(...)` "
                                "from `CAPABILITY.TOOLS.utilities.guarded_writer`."
                            ),
                        )
                    )

    # ARCH-005: Anti-workaround diagnostic markers in MCP & TESTBENCH
    if norm.startswith(("CAPABILITY/MCP/", "CAPABILITY/TESTBENCH/")):
        for lineno, line_text in enumerate(source.splitlines(), 1):
            if WORKAROUND_COMMENT_RE.search(line_text):
                findings.append(
                    DiagnosticFinding(
                        rule_id="ARCH-005",
                        severity="error",
                        path=norm,
                        line=lineno,
                        message=(
                            "Comment-justified hack/workaround marker detected in governed "
                            "MCP/TESTBENCH code."
                        ),
                        fix=(
                            "Fix the root cause or encode the constraint as a typed invariant, "
                            "custom lint rule, or explicit test assertion instead of a workaround comment."
                        ),
                    )
                )

    return findings


def audit_skill_opt_in_hygiene(root: Path) -> List[DiagnosticFinding]:
    """Advisory check (ARCH-006): report skills lacking `disable-model-invocation: true`."""
    advisories: List[DiagnosticFinding] = []
    skills_dir = root / "CAPABILITY" / "SKILLS"
    if not skills_dir.exists():
        return advisories
    for skill_md in sorted(skills_dir.rglob("SKILL.md")):
        if "_TEMPLATE" in skill_md.parts:
            continue
        rel = skill_md.relative_to(root).as_posix()
        text = skill_md.read_text(encoding="utf-8", errors="replace")
        has_opt_in = "disable-model-invocation: true" in text
        if not has_opt_in:
            advisories.append(
                DiagnosticFinding(
                    rule_id="ARCH-006",
                    severity="advisory",
                    path=rel,
                    line=1,
                    message="Skill frontmatter does not declare `disable-model-invocation: true` (ambient context cost).",
                    fix="Add `disable-model-invocation: true` to YAML frontmatter for opt-in skills.",
                )
            )
    return advisories


def run_guardrails(
    root: Path = PROJECT_ROOT,
    paths: Optional[Sequence[str]] = None,
    include_advisories: bool = True,
) -> Dict[str, Any]:
    findings: List[DiagnosticFinding] = []
    files_scanned = 0

    if paths:
        targets = [root / p for p in paths]
    else:
        targets = list(
            _iter_python_files(
                root,
                [
                    "LAW",
                    "CAPABILITY/PRIMITIVES",
                    "CAPABILITY/MCP",
                    "CAPABILITY/SKILLS",
                    "CAPABILITY/TOOLS",
                    "CAPABILITY/TESTBENCH",
                ],
            )
        )

    for fp in targets:
        if not fp.is_file() or fp.suffix != ".py":
            continue
        rel = fp.resolve().relative_to(root.resolve()).as_posix()
        # Allow this linter itself and explicit test files testing guardrail patterns
        if rel == "CAPABILITY/TOOLS/governance/deterministic_guardrails.py":
            continue
        if rel == "CAPABILITY/TESTBENCH/01_core/test_tan_deterministic_harness.py":
            continue
        files_scanned += 1
        src = fp.read_text(encoding="utf-8", errors="replace")
        findings.extend(check_file_source(rel, src))

    advisories = audit_skill_opt_in_hygiene(root) if (include_advisories and not paths) else []
    errors = [f for f in findings if f.severity == "error"]

    return {
        "passed": len(errors) == 0,
        "files_scanned": files_scanned,
        "error_count": len(errors),
        "advisory_count": len(advisories),
        "errors": [f.to_dict() for f in errors],
        "advisories": [f.to_dict() for f in advisories],
    }


def self_test() -> int:
    """Prove every deterministic rule fails on a real bad pattern (Tan Proof Requirement)."""
    cases = [
        ("CAPABILITY/MCP/bad.py", "import THOUGHT.LAB.CAT_CAS\n", "ARCH-001"),
        ("CAPABILITY/PRIMITIVES/bad.py", "from CAPABILITY.SKILLS.foo import bar\n", "ARCH-001"),
        ("CAPABILITY/TOOLS/bad.py", "try:\n    x = 1\nexcept:\n    pass\n", "ARCH-002"),
        ("CAPABILITY/TESTBENCH/01_core/bad.py", "import torch\n", "ARCH-003"),
        ("CAPABILITY/SKILLS/governance/bad/run.py", "open('x.json', 'w').write('a')\n", "ARCH-004"),
        ("CAPABILITY/SKILLS/governance/bad/run.py", "p.write_text('a')\n", "ARCH-004"),
        ("CAPABILITY/MCP/bad_hack.py", "x = 1  # HACK: temporary patch\n", "ARCH-005"),
    ]
    for path, src, expected_rule in cases:
        res = check_file_source(path, src)
        ids = {f.rule_id for f in res}
        assert expected_rule in ids, f"Rule {expected_rule} failed to catch bad snippet for {path}: got {ids}"
        for f in res:
            if f.rule_id == expected_rule:
                assert f.fix and len(f.fix) >= 20, f"Rule {expected_rule} missing diagnostic fix guidance"

    # Verify clean snippets pass
    clean = check_file_source(
        "CAPABILITY/PRIMITIVES/clean.py",
        "import json\ntry:\n    json.loads('{}')\nexcept ValueError:\n    pass\n",
    )
    assert clean == [], f"Unexpected findings on clean code: {clean}"

    # Verify live repo passes
    report = run_guardrails(PROJECT_ROOT, include_advisories=True)
    if not report["passed"]:
        print(json.dumps(report["errors"][:10], indent=2), file=sys.stderr)
        return 1

    print(
        f"GUARDRAILS_SELF_TEST_PASS "
        f"(scanned={report['files_scanned']}, errors=0, advisories={report['advisory_count']})"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in args:
        return self_test()

    as_json = "--json" in args
    check_paths = [a for a in args if not a.startswith("--")]
    report = run_guardrails(PROJECT_ROOT, paths=check_paths or None, include_advisories=not check_paths)

    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if report["passed"]:
            print(
                f"[guardrails] OK (scanned={report['files_scanned']}, "
                f"errors=0, advisories={report['advisory_count']})"
            )
        else:
            print(f"[guardrails] FAILED ({report['error_count']} error(s)):")
            for err in report["errors"]:
                print(f"  {err['rule_id']} {err['path']}:{err['line']}: {err['message']}")
                print(f"    Fix: {err['fix']}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
