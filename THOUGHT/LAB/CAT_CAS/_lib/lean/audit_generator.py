#!/usr/bin/env python3
"""Deterministic AxiomAudit.lean generator for the CAT_CAS shared Lean library.

Implements the extraction recommendation recorded in
control/LEAN_COMMON_AUDIT.json: each stage keeps a thin, generated
AxiomAudit.lean instead of a hand-maintained copy. Generation is driven by the
stage module name plus its theorem inventory.

Usage:
  python3 audit_generator.py --module CatalyticNC --theorems A.b,A.c
  python3 audit_generator.py --manifest stage_manifest.json
  python3 audit_generator.py --self-test

Manifest schema:
  {"module": "CatalyticNC", "theorems": ["A.b", "A.c"]}

Output is pure ASCII and byte-for-byte deterministic for a given input.
"""

import argparse
import json
import re
import sys
from typing import List, Sequence

NL = chr(10)
SORRY_TOKENS = ("sorry", "admit")
_SORRY_WORD_RE = re.compile(r"\b(?:sorry|admit)\b", re.IGNORECASE)

HEADER_LINES = [
    "-- SPDX-License-Identifier: Apache-2.0",
    "-- GENERATED FILE: do not edit by hand.",
    "-- Regenerate with _lib/lean/audit_generator.py.",
]

SELF_TEST_EXPECTED = """-- SPDX-License-Identifier: Apache-2.0
-- GENERATED FILE: do not edit by hand.
-- Regenerate with _lib/lean/audit_generator.py.
import CatCasLib

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of every audited theorem
in `CatCasLib`. Each theorem MUST depend only on subsets of
`{propext, Classical.choice, Quot.sound}`: no unproved goals, no
`Lean.ofReduceBool`, and no custom axioms.
-/

#print axioms CatCasLib.demo_one
#print axioms CatCasLib.demo_two
"""


def _is_ident_start(ch: str) -> bool:
    return ch.isascii() and (ch.isalpha() or ch == "_")


def _is_ident_part(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in ("_", "'"))


def _clean_name(value, kind: str) -> str:
    if not isinstance(value, str):
        raise ValueError(kind + " must be a string")
    name = value.strip()
    if not name:
        raise ValueError(kind + " must not be empty")
    segments = name.split(".")
    for segment in segments:
        if not segment or not _is_ident_start(segment[0]):
            raise ValueError(kind + " is not a dotted Lean identifier: " + repr(value))
        for ch in segment[1:]:
            if not _is_ident_part(ch):
                raise ValueError(kind + " is not a dotted Lean identifier: " + repr(value))
        if segment.lower() in SORRY_TOKENS:
            raise ValueError(kind + " must not contain the forbidden tactic token " + repr(segment))
    return name


def render(module: str, theorems: Sequence[str]) -> str:
    """Render one deterministic AxiomAudit.lean text for module and theorems."""
    module = _clean_name(module, "module")
    if not theorems:
        raise ValueError("at least one theorem name is required")
    names: List[str] = []
    seen = set()
    for raw in theorems:
        name = _clean_name(raw, "theorem")
        if name not in seen:
            seen.add(name)
            names.append(name)
    lines = list(HEADER_LINES)
    lines.append("import " + module)
    lines.append("")
    lines.append("/-!")
    lines.append("# Formal Axiom Audit (`AxiomAudit.lean`)")
    lines.append("")
    lines.append("Prints the exact Lean 4.35.0 kernel axiom dependencies of every audited theorem")
    lines.append("in `" + module + "`. Each theorem MUST depend only on subsets of")
    lines.append("`{propext, Classical.choice, Quot.sound}`: no unproved goals, no")
    lines.append("`Lean.ofReduceBool`, and no custom axioms.")
    lines.append("-/")
    lines.append("")
    for name in names:
        lines.append("#print axioms " + name)
    text = NL.join(lines) + NL
    if not text.isascii():
        raise ValueError("generated audit must be pure ASCII")
    if _SORRY_WORD_RE.search(text):
        raise ValueError("generated audit must contain zero sorry/admit tactic tokens")
    return text


def parse_manifest(data) -> str:
    """Render from an already-decoded manifest object."""
    if not isinstance(data, dict):
        raise ValueError("manifest must be a JSON object")
    if "module" not in data or "theorems" not in data:
        raise ValueError("manifest requires the keys 'module' and 'theorems'")
    theorems = data["theorems"]
    if not isinstance(theorems, list):
        raise ValueError("manifest.theorems must be a list")
    return render(data["module"], theorems)


def load_manifest(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return parse_manifest(json.load(handle))


def self_test() -> int:
    module = "CatCasLib"
    theorems = ["CatCasLib.demo_one", "CatCasLib.demo_two"]
    problems: List[str] = []
    actual = render(module, theorems)
    if actual != SELF_TEST_EXPECTED:
        problems.append("rendered output does not match the expected literal")
    if not actual.isascii():
        problems.append("rendered output is not pure ASCII")
    if _SORRY_WORD_RE.search(actual):
        problems.append("rendered output contains a sorry/admit tactic token")
    # Valid identifier containing substring 'admit' must be accepted
    adm_out = render(module, ["CatCasLib.admissible_bound"])
    if "#print axioms CatCasLib.admissible_bound" not in adm_out:
        problems.append("valid identifier containing substring 'admit' was wrongly rejected")
    deduped = render(module, ["CatCasLib.demo_one", "CatCasLib.demo_one", "CatCasLib.demo_two"])
    if deduped != SELF_TEST_EXPECTED:
        problems.append("duplicate theorem names are not collapsed deterministically")
    if parse_manifest({"module": module, "theorems": theorems}) != SELF_TEST_EXPECTED:
        problems.append("manifest rendering diverges from CLI rendering")
    for bad_module in ("Bad Module", "", "9bad", "Cat-Cas"):
        try:
            render(bad_module, theorems)
        except ValueError:
            pass
        else:
            problems.append("invalid module was accepted: " + repr(bad_module))
    try:
        render(module, [])
    except ValueError:
        pass
    else:
        problems.append("empty theorem list was accepted")
    if problems:
        for problem in problems:
            sys.stderr.write("SELF_TEST_FAIL: " + problem + NL)
        return 1
    sys.stdout.write("AUDIT_GENERATOR_SELF_TEST_PASS" + NL)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a deterministic AxiomAudit.lean for one Lean module."
    )
    parser.add_argument("--module", help="Lean module name to import and audit")
    parser.add_argument("--theorems", help="comma-separated theorem names to print")
    parser.add_argument("--manifest", help="JSON file with module and theorems keys")
    parser.add_argument("--output", help="write the rendered text to this path")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        if args.manifest:
            if args.module or args.theorems:
                raise ValueError("--manifest cannot be combined with --module/--theorems")
            text = load_manifest(args.manifest)
        else:
            if not args.module or not args.theorems:
                raise ValueError("provide --module and --theorems, or --manifest")
            text = render(args.module, args.theorems.split(","))
        if args.output:
            with open(args.output, "w", encoding="ascii", newline=NL) as handle:
                handle.write(text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError) as exc:
        sys.stderr.write("AUDIT_GENERATOR_ERROR: " + str(exc) + NL)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
