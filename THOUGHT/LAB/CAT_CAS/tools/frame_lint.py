#!/usr/bin/env python3
"""frame_lint.py - block regression to the readout / factoring frame.

The lab's forward frame is the BRIDGE: carry a family of unresolved possibilities,
compose it, and never resolve a member. A READOUT harness resolves a value, which is
the factoring frame. It is allowed to exist, but it must be labelled and marked
OFF-FRAME so it cannot silently re-enter the record as if it were the programme.

This exists because the same regression happened five times in one session, and the
operating-mode rule in AGENTS.md is prose, which a context reset can drop. A file check
cannot be dropped.

Rules
  F1  every experiment .py declares FRAME: bridge | readout | calibration
  F2  a readout file ALSO says OFF-FRAME or WITHDRAWN in its docstring
  F3  a bridge file declares CONSTRUCTION INPUTS and VERIFICATION INPUTS separately
  F4  no audit .md claims a crossing without a withdrawal in the same file
  F5  AGENTS.md still carries the frame rule (guards the guard)

Usage
  python tools/frame_lint.py            check, exit 1 on violation
  python tools/frame_lint.py --list     list every experiment and its frame
"""
from __future__ import annotations

import re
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
AUDIT = LAB / "active/c_wall_0_dihedral/wall_and_dynamics_audit"
FRAMES = ("bridge", "readout", "calibration")
FRONTIER_FRAMES = ("bridge", "readout", "calibration", "exploration")

CROSSING_CLAIMS = (
    "CROSSED",
    "we crossed",
    "crossed the wall",
    "crossing achieved",
)
WITHDRAWAL_MARKS = (
    "WITHDRAWN",
    "not a crossing",
    "NOT a crossing",
    "OFF-FRAME",
)


def docstring_of(path: Path) -> str:
    text = view.text(path)
    m = re.search(r'^\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', text, re.S | re.M)
    return m.group(1) if m else ""


def declared_frame(doc: str, allow_exploration: bool = False):
    pat = r"FRAME:\s*(bridge|readout|calibration|exploration)" if allow_exploration else r"FRAME:\s*(bridge|readout|calibration)"
    m = re.search(pat, doc, re.I)
    return m.group(1).lower() if m else None


def check_target_paths(targets: list[Path]) -> list[str]:
    """Scan explicit CLI target files or directories (including neon_catalytic_phase_frontier)."""
    errs: list[str] = []
    for raw in targets:
        target = raw.resolve()
        if not target.exists():
            errs.append(f"F0 {raw}: target path does not exist")
            continue
        files = [target] if target.is_file() else sorted(target.rglob("*"))
        for p in files:
            if not p.is_file() or ".lake" in p.parts or "__pycache__" in p.parts:
                continue
            try:
                rel = p.relative_to(LAB)
            except ValueError:
                rel = p
            if p.suffix == ".py" and not p.name.startswith(("_", "tmp_")):
                doc = docstring_of(p)
                fr = declared_frame(doc, allow_exploration=True)
                if fr is None:
                    errs.append(
                        f"F1 {rel}: missing 'FRAME: bridge|readout|calibration|exploration' in docstring"
                    )
                    continue
                if fr == "readout" and not any(m in doc for m in WITHDRAWAL_MARKS):
                    errs.append(f"F2 {rel}: FRAME is readout but docstring lacks OFF-FRAME/WITHDRAWN")
                if fr == "bridge":
                    for need in ("CONSTRUCTION INPUTS", "VERIFICATION INPUTS"):
                        if need not in doc.upper():
                            errs.append(f"F3 {rel}: FRAME is bridge but docstring lacks '{need}'")
            elif p.suffix == ".md":
                text = view.text(p)
                hit = None
                for claim in CROSSING_CLAIMS:
                    for m in re.finditer(re.escape(claim), text):
                        before = text[max(0, m.start() - 6):m.start()]
                        if re.search(r"(NOT_|NOT\s|not\s)$", before, re.I):
                            continue
                        hit = claim
                        break
                    if hit:
                        break
                if hit and not any(m in text for m in WITHDRAWAL_MARKS):
                    errs.append(f"F4 {rel}: contains '{hit}' with no withdrawal in the same file")
    return errs


def experiment_files():
    out = []
    if view.blobs is None and not AUDIT.exists():
        return out
    for p in sorted(view.files(AUDIT, "experiments/*.py", recursive=True)):
        if p.name == "__init__.py":
            continue
        # scratch files are exempt: a probe that starts with _ is not a result
        if p.name.startswith(("_", "tmp_")):
            continue
        out.append(p)
    return out


def check() -> list[str]:
    errs: list[str] = []

    # F1, F2, F3
    experiments = experiment_files()
    notes = view.files(AUDIT, "*.md", recursive=True)
    view.preload(experiments + notes)
    for p in experiments:
        doc = docstring_of(p)
        rel = p.relative_to(LAB)
        fr = declared_frame(doc, allow_exploration=exploratory(view.text(p)))
        if fr is None:
            errs.append(f"F1 {rel}: missing 'FRAME: bridge|readout|calibration' "
                        f"in the module docstring")
            continue
        if fr == "readout":
            if not any(m in doc for m in WITHDRAWAL_MARKS):
                errs.append(f"F2 {rel}: FRAME is readout but the docstring does "
                            f"not mark it OFF-FRAME or WITHDRAWN")
        if fr == "bridge":
            for need in ("CONSTRUCTION INPUTS", "VERIFICATION INPUTS"):
                if need not in doc.upper():
                    errs.append(f"F3 {rel}: FRAME is bridge but the docstring "
                                f"does not declare '{need}'")

    # F4. A negation is not a claim: SMALL_WALL_NOT_CROSSED is a token.
    for p in sorted(notes):
        text = view.text(p)
        hit = None
        for claim in CROSSING_CLAIMS:
            for m in re.finditer(re.escape(claim), text):
                before = text[max(0, m.start() - 6):m.start()]
                if re.search(r"(NOT_|NOT\s|not\s)$", before, re.I):
                    continue
                hit = claim
                break
            if hit:
                break
        if hit and not any(m in text for m in WITHDRAWAL_MARKS):
            errs.append(f"F4 {p.relative_to(LAB)}: contains '{hit}' with no "
                        f"withdrawal in the same file")

    # F5
    agents = LAB / "AGENTS.md"
    if not view.exists(agents):
        errs.append("F5 AGENTS.md is missing")
    else:
        a = view.text(agents)
        for need in ("FRAME", "bridge", "phase_lock"):
            if need not in a:
                errs.append(f"F5 THOUGHT/LAB/CAT_CAS/AGENTS.md no longer mentions "
                            f"'{need}': the frame rule was removed")

    return errs


def listing() -> int:
    print(f"{'file':<44} {'frame':<12} notes")
    print("-" * 78)
    for p in experiment_files():
        doc = docstring_of(p)
        fr = declared_frame(doc, allow_exploration=exploratory(view.text(p)))
        note = ""
        if fr == "readout":
            note = "OFF-FRAME" if any(m in doc for m in WITHDRAWAL_MARKS) else "-"
        elif fr is None:
            note = "UNDECLARED"
        print(f"{p.name:<44} {str(fr):<12} {note}")
    return 0


def main(argv: list[str]) -> int:
    if "--list" in argv:
        return listing()
    cli_targets = [Path(a) for a in argv if not a.startswith("-")]
    errs = check()
    if cli_targets:
        errs.extend(check_target_paths(cli_targets))
    if not errs:
        print("[frame_lint] OK: every experiment declares a frame; no unqualified "
              "crossing claims")
        return 0
    print("[frame_lint] FRAME REGRESSION")
    for e in errs:
        print(f"  {e}")
    print()
    print("  The forward frame is the bridge: carry a family, never resolve a member.")
    print("  A readout harness is allowed but must say OFF-FRAME.")
    print("  See THOUGHT/LAB/CAT_CAS/AGENTS.md section 0.")
    return 1


if __name__ == "__main__":
    if "--changed" in sys.argv:
        view = View(LAB.parents[2], staged=True)
    raise SystemExit(main(sys.argv[1:]))
