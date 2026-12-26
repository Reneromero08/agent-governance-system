"""Read-only companions for the three historical CatOS strict replay failures."""
from hashlib import sha256
import json
from pathlib import Path
import re

from _lib import lean_replay
from _refactor.local_paths import local_path

HERE = Path(__file__).parent
# Original theorems, new helper theorems, published axiom queries.
COUNTS = {426: (10, 9, 8), 427: (11, 9, 7), 428: (64, 0, 6)}


def require_digest(text, expected, label):
    if sha256(text.encode()).hexdigest() != expected:
        raise ValueError(f"Changed {label}")


def companion(version, original):
    """Apply only the reviewed line replacements to the exact original in memory."""
    if version not in COUNTS:
        raise ValueError(f"No companion for v{version}")
    spec = json.loads(local_path(HERE, f"v{version}.json").read_bytes())
    require_digest(original, spec["original_sha256"], "original source")
    lines = original.splitlines()
    limit = len(lines)
    for edit in reversed(spec["edits"]):
        start = edit["line"] - 1
        stop = start + len(edit["original"])
        if not 0 <= start < stop <= limit or lines[start:stop] != edit["original"]:
            raise ValueError(f"Unexpected companion edit at line {start + 1}")
        lines[start:stop] = edit["companion"]
        limit = start
    if version in (426, 427):
        at = spec["insert_helper_before"] - 1
        lines.insert(at, local_path(HERE, "det4.lean.inc").read_text(encoding="utf-8"))
    source = "\n".join(lines) + "\n"
    require_digest(source, spec["companion_sha256"], "companion source")
    return source, spec


def original_rejection(binary, original, spec):
    """Require the exact historical failure. Never count it as a passing proof."""
    result = lean_replay.compile_source(binary, original)
    if result.returncode or result.stderr:
        raise ValueError(f"Unexpected original compiler failure: {(result.stderr or result.stdout)[:500]}")
    require_digest(result.stdout, spec["original_stdout_sha256"], "original Lean diagnostics")
    try:
        lean_replay.checked_names(original, result)
    except ValueError as error:
        if str(error).startswith(("LEAN_AXIOM_ERROR:", "LEAN_KERNEL_OUTPUT:")):
            return result.stdout
        raise
    raise ValueError("Strict checker unexpectedly accepted the original")


def with_queries(source, commands):
    # Each pinned source has a single namespace. Keep the original queries intact.
    before, end = source.rsplit("\nend ", 1)
    return before + "\n" + commands + "\nend " + end


def theorem_types(binary, source, names, prior):
    """Check the full elaborated types, including implicit arguments and universes."""
    commands = "set_option pp.all true\n" + "\n".join("#check @" + n for n in names)
    result = lean_replay.compile_source(binary, with_queries(source, commands))
    if result.returncode or result.stderr or not result.stdout.startswith(prior):
        raise ValueError("Lean output changed during theorem type comparison")
    return result.stdout[len(prior):]


def verify(version, data, binary):
    original = data.decode("utf-8")
    source, spec = companion(version, original)
    old_output = original_rejection(binary, original, spec)
    result = lean_replay.compile_source(binary, source)
    reports = lean_replay.checked_names(source, result)
    require_digest(result.stdout, spec["companion_stdout_sha256"], "companion Lean reports")

    existing = re.findall(r"^theorem\s+(\w+)", original, re.MULTILINE)
    names = re.findall(r"^theorem\s+(\w+)", source, re.MULTILINE)
    queries = re.findall(r"^#print axioms (\w+)", original, re.MULTILINE)
    if (queries != re.findall(r"^#print axioms (\w+)", source, re.MULTILINE)
            or [n for n in names if n in existing] != existing
            or (len(existing), len(names) - len(existing), len(reports)) != COUNTS[version]):
        raise ValueError("Changed CatOS theorem list or published queries")

    # A proof used only indirectly (or a new helper) must also pass the strict parser.
    extra = "\n".join("#print axioms " + n for n in names if n not in queries)
    full = lean_replay.check(binary, with_queries(source, extra).encode())
    if len(full) != len(names):
        raise ValueError("Incomplete companion axiom coverage")
    types = theorem_types(binary, original, existing, old_output)
    require_digest(types, spec["theorem_types_sha256"], "original theorem types")
    if types != theorem_types(binary, source, existing, result.stdout):
        raise ValueError("Companion changes original theorem types")
    return len(reports), (f"v{version} original FAIL ({spec['original_rejection']}) | "
                          f"companion PASS ({len(reports)} published reports, "
                          f"{len(full)} theorems checked, {len(existing)} original types matched)")
