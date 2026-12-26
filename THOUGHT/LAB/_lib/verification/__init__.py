"""Pinned standalone Lean evidence. Keep historical partial lines separate from live reports."""
from hashlib import sha256
import re

from _lib import lean_replay


def require_checks():
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Remove -O and PYTHONOPTIMIZE.")


def check_record(data, path, record, count):
    """Check the shared CatOS and QCAT receipt fields before invoking the compiler."""
    expected = dict(lean_file=path, lean_sha256=sha256(data).hexdigest(), bytes=len(data),
                    exit_code=0, non_ascii_bytes=0, theorem_count=count, has_sorryAx=False,
                    has_warnings_or_errors=False)
    if "lines" in record:
        expected["lines"] = data.count(b"\n")
    if (not data.isascii() or not isinstance(record.get("axioms"), list)
            or len(record["axioms"]) != count or count <= 0
            or any(type(record.get(k)) is not type(v) or record[k] != v for k, v in expected.items())):
        raise ValueError(f"Failed Lean receipt for {path}")


def reports(binary, data, *, expected, historical_lines=None):
    """Require complete live output even for a pinned writer that saved first lines only."""
    require_checks()
    source = data.decode("utf-8")
    result = lean_replay.compile_source(binary, source)
    names = lean_replay.checked_names(source, result)
    if len(names) != expected or result.stderr:
        raise ValueError("Unexpected Lean report count or stderr")
    heads = [line for line in result.stdout.splitlines() if line.startswith("'")]
    if historical_lines is not None and historical_lines != heads:
        raise ValueError("Historical axiom lines differ from the live reports")
    full = [line for line in re.sub(r"\n[ \t]+", " ", result.stdout).splitlines() if line]
    if len(full) != len(names) or any(not line.startswith(f"'{n}' ") for line, n in zip(full, names)):
        raise ValueError("Incomplete live Lean reports")
    return dict(source_sha256=sha256(data).hexdigest(), names=names, axioms=full,
                wrapped=sum(a != b for a, b in zip(heads, full)))
