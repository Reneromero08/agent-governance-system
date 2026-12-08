#!/usr/bin/env python3
"""lab_gate.py - the single lab-specific gate.

This is the light lab gate for this branch. It bundles the lab checks that catch
the two regressions the shared critic does not:

  frame_lint        the bridge/readout frame
  canon_lint        the carrier, repro, and tape-native contract
  moonshot_lint     the Wall-2 moonshot tree-search & anti-hillclimbing gate
  provenance_check  the solver/generator separation (self-test)
  ascii_check       the lab stays ASCII-clean

The strict `THOUGHT/LAB/LAB_CONTRACT.md` scope layer lives on `main` (commit
4be1eafce). This branch predates it; the gate is the equivalent local entry point.

The gate carries its own negative-control baseline: `--self-test` feeds the report
contract a deliberately incomplete next-step block and requires it to fail. A gate
that has never failed is not a gate.

Usage
  python tools/lab_gate.py --changed    check staged lab files (hook)
  python tools/lab_gate.py              run the lab checks without the ASCII diff
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parents[2]
TOOLS = LAB / "tools"
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".sh"}


def run(name: str, cmd: list[str]) -> bool:
    print(f"[lab_gate] {name}")
    result = subprocess.run(cmd)
    if result.returncode:
        print(f"[lab_gate] FAIL {name}")
        return False
    return True


def staged_lab_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--cached", "--name-status", "-M",
             "--diff-filter=ACMR"],
            capture_output=True, text=True, check=True,
        ).stdout
    except Exception:
        return []
    prefix = "THOUGHT/LAB/CAT_CAS/"
    paths: list[Path] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if not parts:
            continue
        status = parts[0]
        if status == "R100":
            continue
        rel = parts[-1]
        if rel.startswith(prefix) and (ROOT / rel).exists():
            paths.append(ROOT / rel)
    return paths


def ascii_check() -> bool:
    bad: list[str] = []
    for path in staged_lab_files():
        if path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(ord(ch) > 127 for ch in line):
                bad.append(f"{path.relative_to(ROOT)}:{lineno}")
                break
    if bad:
        print("[lab_gate] FAIL ascii")
        for item in bad:
            print(f"  non-ASCII: {item}")
        return False
    print("[lab_gate] ascii")
    return True


def self_test() -> int:
    """Negative-control baseline: a bad report must fail the contract."""
    import tempfile
    from canon_lint import check_report_contract
    tmpdir = Path("/tmp/opencode")
    tmpdir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".md", dir=tmpdir, delete=False) as fh:
        fh.write("## Next step\n\ncarrier: catalytic_tape\n")
        path = Path(fh.name)
    try:
        errs = check_report_contract(path)
    finally:
        path.unlink(missing_ok=True)
    ok = bool(errs)
    print(f"[lab_gate] self-test negative control: {'OK' if ok else 'FAIL'}")
    ok &= run("moonshot_self_test", [sys.executable, str(TOOLS / "moonshot_lint.py"), "--self-test"])
    for mod in ("no_smuggle_gate.py", "holo_schema.py", "evidence_custody.py", "lean/audit_generator.py"):
        mod_path = LAB / "_lib" / mod
        if mod_path.is_file():
            label = "lib_" + mod[:-3].replace("/", "_")
            ok &= run(label, [sys.executable, str(mod_path), "--self-test"])
    return 0 if ok else 1


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()
    changed = "--changed" in sys.argv
    ok = True
    ok &= run("frame", [sys.executable, str(TOOLS / "frame_lint.py")])
    canon = [sys.executable, str(TOOLS / "canon_lint.py")]
    if changed:
        canon.append("--changed")
    ok &= run("canon", canon)
    moonshot = [sys.executable, str(TOOLS / "moonshot_lint.py")]
    if changed:
        moonshot.append("--changed")
    ok &= run("moonshot", moonshot)
    ok &= run("provenance", [sys.executable, str(TOOLS / "provenance_check.py"),
                             "--self-test"])
    if (TOOLS / "build_lab_map.py").is_file():
        ok &= run("lab_map", [sys.executable, str(TOOLS / "build_lab_map.py"), "--check"])
    formalgen_cli = LAB.parent / "FORMALGEN" / "cli.py"
    if formalgen_cli.is_file():
        fg_cmd = [sys.executable, str(formalgen_cli), "check"]
        if changed:
            fg_cmd.append("--changed")
        ok &= run("formalgen", fg_cmd)
    if changed:
        ok &= ascii_check()
    print("[lab_gate] OK" if ok else "[lab_gate] FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
