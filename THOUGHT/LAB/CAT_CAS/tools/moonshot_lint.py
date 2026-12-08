#!/usr/bin/env python3
"""moonshot_lint.py - block hillclimbing drift and premature Lean concrete on Wall 2.

Poteto Pyramid Layer 2 + Layer 6 (Static Analysis & Self-Testing Gate):
Prose in AGENTS.md can be dropped across context resets; a deterministic file check
cannot be dropped. This linter mechanically protects the Wall-2 moonshot loop and
token budget across neon_catalytic_phase_frontier/ (grandfathers archived n15..n44).

Rules
  M1  Every new frontier .py/.md (outside archived n15..n44) declares
      MOONSHOT_BRANCH:, CORE_TARGET:, and BRANCH_STATUS: OPEN|PRUNED|CROSSED
      (or explicit OFF_MOONSHOT: <reason>).
  M2  New lean_proofs/ directories under the frontier (outside archived n15..n44)
      are BLOCKED unless a sibling report/file declares BRANCH_STATUS: CROSSED
      or LEAN_OVERRIDE: user_requested. (Verification happens AFTER a crossing.)
  M3  New frontier files naming Axis 16..99 (axis16..99) are BLOCKED unless
      OFF_MOONSHOT: is explicitly declared.
  M4  New frontier .py candidates pass AST check: pure stdlib only and zero
      memoization decorators (@lru_cache / @cache).
  M5  THOUGHT/LAB/CAT_CAS/AGENTS.md still carries section 0.4 (guards the guard).

Usage
  python3 tools/moonshot_lint.py              check all non-archived frontier files
  python3 tools/moonshot_lint.py --changed    check staged frontier files (hook)
  python3 tools/moonshot_lint.py --self-test  run negative-control eval suite
"""
from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Sequence

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parents[2]
FRONTIER = (
    LAB
    / "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate"
    / "14_noncollapse_frontier/phase6b6/live_small_wall"
    / "audio_frequency_wave_substrate/neon_catalytic_phase_frontier"
)

ARCHIVE_STAGE_RE = re.compile(r"^(?:n(?:[0-3]?[0-9]|4[0-4])[a-z]?(?:_|$)|phase_qemu_v14$)")
AXIS_INFLATION_RE = re.compile(r"\baxis[\s_-]*(?:1[6-9]|[2-9][0-9])\b", re.I)
FORBIDDEN_DECORATORS = {"lru_cache", "cache"}
FORBIDDEN_IMPORTS = {"numpy", "scipy", "torch", "jax", "sympy", "z3", "networkx", "pandas"}
VALID_STATUSES = {"OPEN", "PRUNED", "CROSSED"}


def is_archived_stage(path: Path, frontier_root: Path = FRONTIER) -> bool:
    """Grandfather completed baseline stages n0..n44 and non-stage top-level files."""
    try:
        rel = path.relative_to(frontier_root)
    except ValueError:
        return True
    if not rel.parts:
        return True
    top = rel.parts[0]
    if ARCHIVE_STAGE_RE.match(top):
        return True
    # Only enforce on subdirectories or new files inside moonshot_core / n45+ / new dirs
    if len(rel.parts) == 1:
        return True
    if top.startswith(("exp_", "probe", "stage", "archived")):
        return True
    return False


def _header_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".py":
        try:
            tree = ast.parse(text)
            doc = ast.get_docstring(tree) or ""
            return doc + "\n" + "\n".join(text.splitlines()[:40])
        except SyntaxError:
            return "\n".join(text.splitlines()[:40])
    return "\n".join(text.splitlines()[:50])


def _is_off_moonshot(text: str) -> bool:
    return bool(re.search(r"OFF_MOONSHOT\s*:", text))


def _check_python_ast(path: Path, rel_label: str) -> List[str]:
    errs: List[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return [f"M4 {rel_label}: syntax error: {exc}"]

    stdlib = getattr(sys, "stdlib_module_names", set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall2_harness"):
                    errs.append(f"M4 {rel_label}: non-stdlib import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall2_harness"):
                    errs.append(f"M4 {rel_label}: non-stdlib import 'from {node.module}'")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                name = ""
                if isinstance(dec, ast.Name):
                    name = dec.id
                elif isinstance(dec, ast.Attribute):
                    name = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        name = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        name = dec.func.attr
                if name in FORBIDDEN_DECORATORS:
                    errs.append(f"M4 {rel_label}: illegal memoization decorator '@{name}' on '{node.name}'")
    return errs


def _has_crossing_or_override(stage_dir: Path) -> bool:
    for p in stage_dir.glob("*"):
        if not p.is_file() or p.suffix not in (".md", ".py", ".txt"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"BRANCH_STATUS\s*:\s*CROSSED\b", txt):
            return True
        if re.search(r"LEAN_OVERRIDE\s*:\s*user_requested\b", txt):
            return True
    return False


def check_paths(
    paths: Iterable[Path],
    frontier_root: Path = FRONTIER,
    check_agents_guard: bool = True,
) -> List[str]:
    errs: List[str] = []
    seen_lean_stages = set()

    for p in sorted(set(paths)):
        if not p.exists() or not p.is_file():
            continue
        if is_archived_stage(p, frontier_root):
            continue
        rel = p.relative_to(frontier_root)
        rel_str = str(rel)
        parts = rel.parts

        # Skip build caches inside .lake
        if ".lake" in parts or "__pycache__" in parts:
            continue

        # M2: Block premature lean_proofs/ outside archived n15..n44
        if "lean_proofs" in parts:
            stage_dir = frontier_root / parts[0]
            if stage_dir not in seen_lean_stages:
                seen_lean_stages.add(stage_dir)
                if not _has_crossing_or_override(stage_dir):
                    errs.append(
                        f"M2 {parts[0]}/lean_proofs/: premature Lean concrete blocked "
                        f"(requires BRANCH_STATUS: CROSSED or LEAN_OVERRIDE: user_requested)"
                    )
            continue

        if p.suffix not in (".py", ".md"):
            continue

        full_text = p.read_text(encoding="utf-8", errors="replace")
        hdr = _header_text(p)
        off_moonshot = _is_off_moonshot(hdr)

        # M1: Required moonshot header metadata
        if not off_moonshot:
            missing = []
            for key in ("MOONSHOT_BRANCH", "CORE_TARGET", "BRANCH_STATUS"):
                if not re.search(rf"(?:\*\*)?{key}\s*:(?:\*\*)?", hdr):
                    missing.append(key)
            if missing:
                errs.append(f"M1 {rel_str}: missing required moonshot headers {missing}")
            else:
                m = re.search(r"(?:\*\*)?BRANCH_STATUS\s*:(?:\*\*)?\s*(?:`)?([A-Z_]+)", hdr)
                if not m or m.group(1) not in VALID_STATUSES:
                    errs.append(
                        f"M1 {rel_str}: BRANCH_STATUS must be one of {sorted(VALID_STATUSES)}"
                    )

        # M3: Anti-axis-inflation check (exempt harness & ledger infrastructure itself)
        is_infra = parts[0] == "moonshot_core" and len(parts) == 2 and parts[1] in (
            "core_wall2_harness.py",
            "TREE_LEDGER.md",
            "candidate_template.py",
        )
        if not off_moonshot and not is_infra:
            if AXIS_INFLATION_RE.search(full_text):
                errs.append(
                    f"M3 {rel_str}: mentions Axis 16+ special-case carving without explicit OFF_MOONSHOT:"
                )

        # M4: AST check on Python candidates (exempt core_wall2_harness.py self-test string)
        if p.suffix == ".py" and not is_infra:
            errs.extend(_check_python_ast(p, rel_str))

    # M5: Guards the guard
    if check_agents_guard:
        agents = LAB / "AGENTS.md"
        if not agents.exists():
            errs.append("M5 THOUGHT/LAB/CAT_CAS/AGENTS.md is missing")
        else:
            atext = agents.read_text(encoding="utf-8", errors="replace")
            for token in ("MOONSHOT_BRANCH", "TREE_LEDGER.md", "core_wall2_harness.py", "LEAN_OVERRIDE"):
                if token not in atext:
                    errs.append(
                        f"M5 THOUGHT/LAB/CAT_CAS/AGENTS.md missing section 0.4 token '{token}'"
                    )

    return errs


def staged_frontier_files() -> List[Path]:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except Exception:
        return []
    prefix = str(FRONTIER.relative_to(ROOT)) + "/"
    return [ROOT / line for line in out.splitlines() if line.startswith(prefix)]


def all_frontier_files() -> List[Path]:
    if not FRONTIER.exists():
        return []
    out: List[Path] = []
    for child in sorted(FRONTIER.iterdir()):
        if not child.is_dir():
            continue
        if ARCHIVE_STAGE_RE.match(child.name):
            continue
        for p in sorted(child.rglob("*")):
            if p.is_file() and ".lake" not in p.parts and "__pycache__" not in p.parts:
                out.append(p)
    return out


def run_self_test() -> int:
    """Negative-control eval suite: 4 bad PR patterns MUST fail, 1 valid candidate MUST pass."""
    tmp = Path(tempfile.mkdtemp(prefix="catcas_moonshot_selftest_"))
    try:
        # Case 1: Sneaky Axis 16 probe without OFF_MOONSHOT -> must trigger M3
        c1 = tmp / "moonshot_core" / "candidates" / "sneaky_axis16.py"
        c1.parent.mkdir(parents=True, exist_ok=True)
        c1.write_text(
            '"""Sneaky Axis 16 special-case carving.\n'
            "MOONSHOT_BRANCH: b_sneak\nCORE_TARGET: balanced_s5_pingpong\nBRANCH_STATUS: OPEN\n"
            '"""\ndef solve(): return "Axis 16 survivor"\n',
            encoding="utf-8",
        )
        e1 = check_paths([c1], frontier_root=tmp, check_agents_guard=False)
        assert any(e.startswith("M3 ") for e in e1), f"Case 1 failed to catch M3: {e1}"

        # Case 2: Premature n45 lean_proofs without CROSSED or LEAN_OVERRIDE -> must trigger M2
        c2 = tmp / "n45_premature_lean" / "lean_proofs" / "Premature.lean"
        c2.parent.mkdir(parents=True, exist_ok=True)
        c2.write_text("theorem t : True := trivial\n", encoding="utf-8")
        e2 = check_paths([c2], frontier_root=tmp, check_agents_guard=False)
        assert any(e.startswith("M2 ") for e in e2), f"Case 2 failed to catch M2: {e2}"

        # Case 3: Memoized candidate -> must trigger M4
        c3 = tmp / "moonshot_core" / "candidates" / "cheating_memo.py"
        c3.write_text(
            '"""Memo cheat.\n'
            "MOONSHOT_BRANCH: b1\nCORE_TARGET: tall_skinny_treeeval\nBRANCH_STATUS: OPEN\n"
            '"""\nfrom functools import lru_cache\n@lru_cache(maxsize=None)\ndef f(x): return x\n',
            encoding="utf-8",
        )
        e3 = check_paths([c3], frontier_root=tmp, check_agents_guard=False)
        assert any(e.startswith("M4 ") for e in e3), f"Case 3 failed to catch M4: {e3}"

        # Case 4: Missing headers -> must trigger M1
        c4 = tmp / "moonshot_core" / "candidates" / "missing_hdr.py"
        c4.write_text('"""No moonshot headers."""\ndef solve(): return 1\n', encoding="utf-8")
        e4 = check_paths([c4], frontier_root=tmp, check_agents_guard=False)
        assert any(e.startswith("M1 ") for e in e4), f"Case 4 failed to catch M1: {e4}"

        # Case 5: Valid clean candidate -> must PASS with 0 errors
        c5 = tmp / "moonshot_core" / "candidates" / "valid_branch1.py"
        c5.write_text(
            '"""Clean Branch 1 candidate.\n'
            "FRAME: exploration\nCARRIER: catalytic_tape\n"
            "MOONSHOT_BRANCH: branch_1_callstack\nCORE_TARGET: tall_skinny_treeeval\nBRANCH_STATUS: OPEN\n"
            '"""\ndef solve(x): return x\n',
            encoding="utf-8",
        )
        e5 = check_paths([c5], frontier_root=tmp, check_agents_guard=False)
        assert not e5, f"Case 5 valid candidate failed unexpectedly: {e5}"

        print("[moonshot_lint] self-test negative controls: OK (4/4 bad blocked, 1/1 valid passed)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Sequence[str]) -> int:
    if "--self-test" in argv:
        return run_self_test()
    if "--changed" in argv:
        paths = staged_frontier_files()
    else:
        paths = all_frontier_files()
    errs = check_paths(paths)
    if not errs:
        print("[moonshot_lint] OK: moonshot headers, zero premature Lean, zero Axis-16+ drift")
        return 0
    print("[moonshot_lint] MOONSHOT DRIFT BLOCKED")
    for e in errs:
        print(f"  {e}")
    print()
    print("  See THOUGHT/LAB/CAT_CAS/AGENTS.md section 0.4 and moonshot_core/TREE_LEDGER.md.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
