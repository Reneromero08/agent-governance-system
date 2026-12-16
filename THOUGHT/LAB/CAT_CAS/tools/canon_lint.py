#!/usr/bin/env python3
"""canon_lint.py - block regression to the external-device frame.

The lab's substrate is the catalytic tape. A carrier is a coordinate; the geometry is
the memory. A result must reproduce from the repo alone. This lint exists because a
context reset can drop the prose rule, but a file check cannot.

Rules
  C1  every experiment .py declares CARRIER: <allowed>
  C2  every experiment .py declares REPRO: <repo-local command>
  C3  every prereg declares **Carrier:**, **Geometry:**, **Repro:**,
      **Hardware dependency:**
  C4  a report or spec that says a result is blocked on hardware must also declare
      **Tape-native status:** exhausted and **Representation proof:** <path>
  C5  AGENTS.md carries the carrier rule
  C6  a hardware probe names its TAPE_NATIVE counterpart

The baseline grandfathers the existing corpus. A touched file is checked even if it is
in the baseline, so the migration is incremental and honest.

Usage
  python tools/canon_lint.py                 check new files
  python tools/canon_lint.py --changed       check staged lab files
  python tools/canon_lint.py --strict        check every file
  python tools/canon_lint.py --write-baseline
  python tools/canon_lint.py --list
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .staged_view import View
    from .experiment_mode import exploratory
else:
    from staged_view import View
    from experiment_mode import exploratory

LAB = Path(__file__).resolve().parent.parent
view = View(LAB.parents[2])
ROOT = LAB.parents[2]
BASELINE = LAB / "tools" / "canon_baseline.json"

CARRIERS = {
    "catalytic_tape",
    "qemu_tape",
    "qemu_phase",
    "qemu_hardware",
    "software_orbit",
    "cache_residency",
    "phase_cavity",
    "audio",
    "pdn_lockin",
    "mixed",
    "hardware_probe",
    "none",
}

DIRECTION = "catalytic entropic pi dirty tape hardware qemu"

EXTERNAL_DEVICE = (
    "fpga", "mcu", "microcontroller", "phenom", "evo4", "oscillator board",
    "coupled oscillator", "coupled_oscillator", "external device",
    "hardware purchase",
)

BLOCK_PHRASES = (
    "blocked on hardware",
    "blocked on parts",
    "not on the bench",
    "needs an fpga",
    "needs an mcu",
    "needs a quantum device",
    "no fpga",
    "no mcu",
    "hardware boundary",
    "physical build is blocked",
)

BLOCK_EXEMPT = (
    "**Tape-native status:** exhausted",
    "**Representation proof:**",
)


def audit_dirs() -> list[Path]:
    if view.blobs is not None:
        legacy = LAB / "9_claim_audit"
        return sorted({LAB / "active/c_wall_0_dihedral/wall_and_dynamics_audit"} |
                      {legacy / p.relative_to(legacy).parts[0] for p in view.blobs if p.is_relative_to(legacy)})
    return [p for p in [LAB / "active/c_wall_0_dihedral/wall_and_dynamics_audit", *sorted(LAB.glob("9_claim_audit/*"))] if (p / "experiments").exists()]


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(LAB))
    except ValueError:
        return str(p)


def experiment_files() -> list[Path]:
    out: list[Path] = []
    for a in audit_dirs():
        out.extend(sorted(view.files(a / "experiments", "*.py")))
    return [p for p in out if not p.name.startswith(("_", "tmp_"))]


def prereg_files() -> list[Path]:
    out: list[Path] = []
    for a in audit_dirs():
        out.extend(sorted(view.files(a / "goals", "PREREG_*.md")))
    return out


def note_files() -> list[Path]:
    out: list[Path] = []
    for a in audit_dirs():
        for sub in ("reports", "goals"):
            out.extend(sorted(view.files(a / sub, "*.md")))
    return out


def baseline() -> set[str]:
    if not BASELINE.exists():
        return set()
    try:
        return set(json.loads(BASELINE.read_text()).get("files", []))
    except Exception:
        return set()


def docstring_of(path: Path) -> str:
    text = view.text(path)
    m = re.search(r'^\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', text, re.S | re.M)
    return m.group(1) if m else ""


def field(doc: str, name: str):
    m = re.search(rf"^{name}:\s*(.+)$", doc, re.M)
    return m.group(1).strip() if m else None


def check_experiment(p: Path) -> list[str]:
    errs: list[str] = []
    doc = docstring_of(p)
    r = rel(p)
    probe = exploratory(view.text(p))
    carrier = field(doc, "CARRIER")
    if carrier is None and not probe:
        errs.append(f"C1 {r}: missing 'CARRIER: <allowed>' in the module docstring")
    elif carrier and carrier.lower() not in CARRIERS:
        errs.append(f"C1 {r}: CARRIER '{carrier}' is not one of {sorted(CARRIERS)}")
    repro = field(doc, "REPRO")
    if repro is None and not probe:
        errs.append(f"C2 {r}: missing 'REPRO: <repo-local command>' in the docstring")
    elif repro:
        paths = re.findall(r"[\w./-]+\.py", repro)
        roots = (p.parent, p.parent.parent, LAB)
        if paths and not any(view.exists(root / q) for q in paths for root in roots):
            errs.append(f"C2 {r}: REPRO names {paths} but no such path exists")
    if carrier and carrier.lower() == "hardware_probe":
        if field(doc, "TAPE_NATIVE") is None:
            errs.append(f"C6 {r}: hardware_probe requires 'TAPE_NATIVE: <path or none>'")
        if field(doc, "QEMU") is None:
            errs.append(f"C6 {r}: hardware_probe requires 'QEMU: <device or machine>'")
    return errs


def check_prereg(p: Path) -> list[str]:
    errs: list[str] = []
    text = view.text(p)
    r = rel(p)
    for name in ("Carrier", "Geometry", "Repro", "Hardware dependency"):
        if not re.search(rf"\*\*{re.escape(name)}:\*\*", text):
            errs.append(f"C3 {r}: missing '**{name}:**'")
    hw = re.search(r"\*\*Hardware dependency:\*\*\s*(\w+)", text)
    if hw and hw.group(1).lower() == "required":
        for need in BLOCK_EXEMPT:
            if need not in text:
                errs.append(f"C3 {r}: hardware dependency required but missing '{need}'")
    return errs


def check_note(p: Path) -> list[str]:
    errs: list[str] = []
    text = view.text(p)
    low = text.lower()
    hits = [ph for ph in BLOCK_PHRASES if ph in low]
    if hits:
        missing = [need for need in BLOCK_EXEMPT if need not in text]
        if missing:
            errs.append(
                f"C4 {rel(p)}: hardware-block phrase {hits[0]!r} without "
                f"tape-native exhaustion / representation proof"
            )
    return errs


def check_report_contract(p: Path) -> list[str]:
    """C7: every report closes with the next-step contract."""
    errs: list[str] = []
    text = view.text(p)
    m = re.search(r"^##\s+Next step\s*$", text, re.M | re.I)
    if not m:
        return [f"C7 {rel(p)}: missing '## Next step' section"]
    section = text[m.end():]
    for name in ("carrier:", "geometry:", "tape-native loop:", "repro:",
                 "hardware dependency:"):
        if not re.search(rf"^\s*{re.escape(name)}", section, re.M | re.I):
            errs.append(f"C7 {rel(p)}: Next step missing '{name}'")
    if re.search(r"hardware dependency:\s*required", section, re.I):
        if "representation proof:" not in section.lower():
            errs.append(f"C7 {rel(p)}: hardware required without 'representation proof:'")
    low = section.lower()
    hits = [word for word in EXTERNAL_DEVICE if word in low]
    if hits and "qemu" not in low:
        errs.append(f"C8 {rel(p)}: external-device next step {hits[0]!r} "
                    f"without a QEMU hardware path")
    return errs


def check_direction() -> list[str]:
    """C10: the direction lock is present and loaded."""
    errs: list[str] = []
    lock = LAB / "DIRECTION_LOCK.md"
    if not view.exists(lock):
        errs.append("C10 DIRECTION_LOCK.md missing")
    else:
        text = view.text(lock).lower()
        for word in ("catalytic", "entropic", "pi", "dirty tape", "qemu"):
            if word not in text:
                errs.append(f"C10 DIRECTION_LOCK.md missing '{word}'")
    agents = LAB / "AGENTS.md"
    if not view.exists(agents) or DIRECTION not in view.text(agents):
        errs.append("C10 AGENTS.md missing the direction lock string")
    return errs


def check_agents() -> list[str]:
    p = LAB / "AGENTS.md"
    if not view.exists(p):
        return ["C5 AGENTS.md missing"]
    text = view.text(p)
    if "The substrate is the catalytic tape" not in text:
        return ["C5 AGENTS.md: missing the carrier rule "
                "('The substrate is the catalytic tape')"]
    return []


def _parse_non_r100(out: str) -> set[str]:
    prefix = "THOUGHT/LAB/CAT_CAS/"
    found: set[str] = set()
    for line in out.splitlines():
        parts = line.split("\t")
        if not parts or parts[0] == "R100":
            continue
        rel = parts[-1]
        if rel.startswith(prefix):
            found.add(rel[len(prefix):])
    return found


def staged_lab_files() -> set[str]:
    return {rel(p) for p in view.changed(LAB)}


def diff_lab_files(ref: str) -> set[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--name-status", "-M", "--diff-filter=ACMR",
             f"{ref}...HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout
    except Exception:
        return set()
    return _parse_non_r100(out)


def collect() -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for p in experiment_files():
        items.append(("experiment", p))
    for p in prereg_files():
        items.append(("prereg", p))
    for p in note_files():
        items.append(("note", p))
    return items


def main() -> int:
    args = set(sys.argv[1:])
    if "--write-baseline" in args:
        files = sorted({rel(p) for _, p in collect()})
        BASELINE.write_text(json.dumps(
            {"note": "grandfathered corpus; touched files must comply",
             "files": files}, indent=2) + "\n")
        print(f"[canon_lint] wrote {BASELINE.relative_to(LAB)} with {len(files)} files")
        return 0

    base = baseline() if "--changed" not in args else set()
    staged = staged_lab_files() if "--changed" in args else None
    diff = None
    if "--diff" in args:
        i = sys.argv.index("--diff")
        ref = sys.argv[i + 1] if i + 1 < len(sys.argv) else "HEAD^"
        diff = diff_lab_files(ref)
    selected = staged if staged is not None else diff
    strict = "--strict" in args
    errs: list[str] = []

    for kind, p in collect():
        r = rel(p)
        if not strict and selected is None and r in base:
            continue
        if selected is not None and r not in selected:
            continue
        if kind == "experiment":
            errs.extend(check_experiment(p))
        elif kind == "prereg":
            errs.extend(check_prereg(p))
        else:
            errs.extend(check_note(p))
            if p.parent.name == "reports" and p.name.startswith("REPORT_"):
                errs.extend(check_report_contract(p))

    errs.extend(check_agents())
    errs.extend(check_direction())

    if "--list" in args:
        for kind, p in collect():
            if kind == "experiment":
                print(f"{rel(p):90s} {field(docstring_of(p), 'CARRIER')}")
        return 0

    if errs:
        print(f"[canon_lint] {len(errs)} violation(s):")
        for e in errs:
            print(f"  {e}")
        return 1
    print("[canon_lint] OK: carrier, repro, and tape-native fields present")
    return 0


if __name__ == "__main__":
    if "--changed" in sys.argv:
        view = View(LAB.parents[2], staged=True)
    raise SystemExit(main())
