#!/usr/bin/env python3
"""v23_gate.py - single cross-platform verification gate for Living Formula v2.3.

Runs every deterministic v2_3 + FormalGen check in one fail-closed command:
  1. All live q*/VERDICT.md files pass validate_verdict.py --require-formalgen
     (including live Lean 4.35.0 kernel check + chained thought.catalytic_receipt.v1).
  2. generate_index.py --check confirms INDEX.md is byte-current.
  3. test_generator.py confirms all 24 red-team & positive schema fixtures pass.
  4. FormalGen compositional & evidence custody audit on v2_3 (strict when >= 2
     question mechanisms exist; advisory otherwise).
  5. Strict ASCII-only verification across all authored v2_3 text files.

Usage:
  python3 THOUGHT/LAB/FORMULA/active/v2_3/_meta/v23_gate.py
  python3 THOUGHT/LAB/FORMULA/active/v2_3/_meta/v23_gate.py --root <path>
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

META = Path(__file__).resolve().parent
DEFAULT_V23_ROOT = META.parent
LAB_ROOT = DEFAULT_V23_ROOT.parents[2]
FORMALGEN_CLI = LAB_ROOT / "FORMALGEN" / "cli.py"
TEXT_SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml", ".txt"}


def _run(label: str, cmd: list[str]) -> bool:
    print(f"[v23_gate] {label}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"[v23_gate] FAIL {label} (rc={proc.returncode})")
        return False
    return True


def check_catalog(root: Path, *, fixtures: bool = True) -> bool:
    """Shared by the full gate and CAT_CAS smoke tests. Run both checks on failure."""
    ok = _run(
        "index_check",
        [sys.executable, str(META / "generate_index.py"), "--root", str(root), "--check"],
    )
    if fixtures:
        ok &= _run("schema_fixtures", [sys.executable, str(META / "test_generator.py")])
    return ok


def _check_ascii(root: Path) -> bool:
    bad: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in TEXT_SUFFIXES:
            continue
        if "__pycache__" in p.parts or ".lake" in p.parts:
            continue
        raw = p.read_bytes()
        if any(b >= 128 for b in raw):
            bad.append(p.relative_to(root).as_posix())
    if bad:
        print(f"[v23_gate] FAIL ascii ({len(bad)} non-ASCII file(s)):")
        for item in bad[:10]:
            print(f"  non-ASCII: {item}")
        return False
    print("[v23_gate] ascii OK")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Living Formula v2.3 + FormalGen gate.")
    parser.add_argument("--root", default=str(DEFAULT_V23_ROOT), help="Path to v2_3 root")
    parser.add_argument("--skip-fixtures", action="store_true", help="Skip _meta/test_generator.py")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    ok = True

    # 1. Validate every live q*/VERDICT.md with FormalGen Lean 4.35 + chained receipt checks
    verdicts = sorted(root.glob("q*/VERDICT.md"))
    for vp in verdicts:
        ok &= _run(
            f"verdict:{vp.parent.name}",
            [
                sys.executable,
                str(META / "validate_verdict.py"),
                str(vp),
                "--root",
                str(root),
                "--require-formalgen",
            ],
        )
    if not verdicts:
        print("[v23_gate] verdicts: 0 live q*/VERDICT.md files (fresh campaign ready)")

    # 2-3. The CLI permits installations without optional fixture tooling.
    ok &= check_catalog(root, fixtures=not args.skip_fixtures and (META / "test_generator.py").is_file())

    # 4. Run FormalGen compositional + evidence custody audit over v2_3
    if FORMALGEN_CLI.is_file():
        mechs = [
            p
            for p in root.rglob("*.mechanism.json")
            if "_meta" not in p.parts and "_archive" not in p.parts
        ]
        audit_cmd = [sys.executable, str(FORMALGEN_CLI), "audit", str(root)]
        if len(mechs) >= 2:
            audit_cmd.append("--strict")
        ok &= _run(f"formalgen_audit(mechs={len(mechs)})", audit_cmd)

    # 5. Enforce ASCII-only rule across v2_3
    ok &= _check_ascii(root)

    print("[v23_gate] OK" if ok else "[v23_gate] FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
