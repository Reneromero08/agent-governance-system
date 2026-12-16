#!/usr/bin/env python3
"""lab_gate.py - the single lab-specific gate.

This is the light lab gate for this branch. It bundles the lab checks that catch
the two regressions the shared critic does not:

  frame_lint        the bridge/readout frame
  canon_lint        the carrier, repro, and tape-native contract
  moonshot_lint     the Wall-2 moonshot tree-search & anti-hillclimbing gate
  provenance_check  the solver/generator separation (self-test)
  root_check        new Python root searches across the Lab (staged only)
  compass_freeze    staged measurement inputs match the proposed Git tree
  frontier_board    staged handoff cards, routes and reply chains
  research_gate     Lab-wide tuning decisions, including board-only claims
  ascii_check       UTF-8 Markdown and ASCII source checks on staged blobs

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

import json
import os
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parents[2]
TOOLS = LAB / "tools"
ASCII_SUFFIXES = {".py", ".sh"}
UTF8_SUFFIXES = {".md", ".markdown", ".json", ".txt"}


def run(name: str, cmd: list[str], *, cwd: Path | None = None) -> bool:
    print(f"[lab_gate] {name}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode:
        print(f"[lab_gate] FAIL {name}")
        return False
    return True


def staged_lab_files() -> list[Path]:
    out = subprocess.check_output([
        "git", "-C", str(ROOT), "diff", "--cached", "--name-status", "-z",
        "-M", "--diff-filter=ACMR",
    ])
    fields = iter(out.split(b"\0")[:-1])
    paths: list[Path] = []
    for status in fields:
        if status.startswith((b"R", b"C")):
            next(fields)  # old name
        rel = os.fsdecode(next(fields))
        if status == b"R100":
            continue
        if rel.startswith("THOUGHT/LAB/CAT_CAS/"):
            paths.append(ROOT / rel)
    return paths


def staged_names():
    # No rename folding: both sides, including removals, affect routing.
    raw = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--cached",
                                   "--name-only", "--no-renames", "-z"])
    return {os.fsdecode(p) for p in raw.split(b"\0") if p}


def routes(names):
    """Only pure Markdown handoffs can finish at the board gate."""
    prefix = "THOUGHT/LAB/"
    if names and all(n == prefix + "HORMIGUA_MESSAGE_BOARD.md" or
                     (n.startswith(prefix + "_refactor/handoffs/") and n.endswith(".md"))
                     for n in names):
        return set()
    checks = {"formalgen", "root_check", "compass_freeze"}
    cat = {p.removeprefix(prefix + "CAT_CAS/") for p in names if p.startswith(prefix + "CAT_CAS/")}
    if cat or not names:
        checks.update(("encoding", "lab_map"))
        if not names or any(p.startswith("tools/") or p in {"AGENTS.md", "DIRECTION_LOCK.md"} for p in cat):
            checks.update(("frame", "canon", "moonshot", "provenance"))
        if any(p.startswith(("active/c_wall_0_dihedral/", "9_claim_audit/")) for p in cat):
            checks.update(("frame", "canon"))
        if any(p.startswith("active/c_wall_2_multitape/") for p in cat):
            checks.add("moonshot")
    return checks


def staged_touches_formalgen(staged):
    exact = {
        "THOUGHT/LAB/_lib/receipt.py",
        "THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/holo_receipt.py",
    }
    manifest = "THOUGHT/LAB/FORMALGEN/formalgen/compass_pins.json"
    if manifest in staged:
        return True
    if staged:
        pins = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", ":" + manifest]))
        base = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"
        for rel_lean, group in pins.items():
            lean_rel = rel_lean.replace("\\", "/")
            exact.add(base + lean_rel)
            parent = Path(lean_rel).parent.as_posix()
            for pin in group.get("models", {}).values():
                ev = pin.get("evidence")
                if ev:
                    exact.add(f"{base}{parent}/{ev}" if parent != "." else base + ev)
    return any(
        p.startswith("THOUGHT/LAB/FORMALGEN/") or p in exact
        for p in staged
    )


def frontier_check() -> bool:
    """Advise on overlapping edits. Enforce board structure independently."""
    advice = subprocess.run([sys.executable, "-B", "_refactor/board.py", "preflight"],
                            cwd=LAB.parent)
    if advice.returncode:
        print("[lab_gate] Board advisories unavailable. Staged validation still applies.")
    diff = subprocess.run([
        "git", "diff", "--cached", "--quiet", "--no-renames", "--",
        "HORMIGUA_MESSAGE_BOARD.md", "_refactor/handoffs/",
    ], cwd=LAB.parent)
    if diff.returncode == 0:
        return True
    if diff.returncode != 1:
        print("[lab_gate] FAIL unable to inspect staged board changes")
        return False
    return run("frontier_board", [sys.executable, "-B", "_refactor/board.py", "--check-staged"],
               cwd=LAB.parent)


def ascii_check() -> bool:
    bad: list[str] = []
    for path in staged_lab_files():
        suffix = path.suffix.lower()
        if suffix not in ASCII_SUFFIXES and suffix not in UTF8_SUFFIXES:
            continue
        # A concurrent edit or a partially staged file can differ from the index.
        rel = path.relative_to(ROOT).as_posix()
        content = subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob", ":" + rel])
        encoding = "utf-8" if suffix in UTF8_SUFFIXES else "ascii"
        try:
            content.decode(encoding)
        except UnicodeDecodeError as exc:
            lineno = content.count(b"\n", 0, exc.start) + 1
            bad.append(f"{rel}:{lineno} (expected {encoding.upper()})")
    if bad:
        print("[lab_gate] FAIL encoding")
        for item in bad:
            print(f"  {item}")
        return False
    print("[lab_gate] encoding")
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
    if changed and not frontier_check():
        return 1
    if not run("research_gate", [sys.executable, "-B", "-m", "_tools.research_gate",
                                 "--staged" if changed else "--status"], cwd=LAB.parent):
        return 1
    names = staged_names() if changed else set()
    checks = routes(names)
    if not checks:
        print("[lab_gate] Board-only Markdown validated")
        return 0
    ok = True
    for name in ("frame", "canon", "moonshot"):
        if name in checks:
            cmd = [sys.executable, str(TOOLS / f"{name}_lint.py")]
            ok &= run(name, cmd + (["--changed"] if changed else []))
    if "provenance" in checks:
        ok &= run("provenance", [sys.executable, str(TOOLS / "provenance_check.py"), "--self-test"])
    if "lab_map" in checks:
        map_cmd = [sys.executable, str(TOOLS / "build_lab_map.py"), "--check"]
        ok &= run("lab_map", map_cmd + (["--staged"] if changed else []))
    formalgen_cli = LAB.parent / "FORMALGEN" / "cli.py"
    if formalgen_cli.is_file():
        fg_cmd = [sys.executable, str(formalgen_cli), "check", "--require-equations"]
        if changed:
            fg_cmd.append("--changed")
        ok &= run("formalgen", fg_cmd)
        fast_gate = LAB.parent / "FORMALGEN" / "tests" / "test_formalgen_fast_gate.py"
        if fast_gate.is_file() and (not changed or staged_touches_formalgen(names)):
            ok &= run(
                "formalgen_fast_gate",
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    str(fast_gate),
                    "-q",
                    "--no-header",
                ],
                cwd=ROOT,
            )
    if changed:
        ok &= run("root_check", [sys.executable, "-B", "-m", "_refactor.root_check", "--staged"],
                  cwd=LAB.parent)
        ok &= run("compass_freeze", [sys.executable, "-B", "-m", "_refactor.compass_freeze", "--staged"],
                  cwd=LAB.parent)
        if "encoding" in checks:
            ok &= ascii_check()
    print("[lab_gate] OK" if ok else "[lab_gate] FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
