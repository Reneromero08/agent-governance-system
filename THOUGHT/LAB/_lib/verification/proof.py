"""Write or check complete proof receipts for reviewed standalone Lean sources."""
from _lib import lean_replay
from _lib.experiments import inputs, record
from _lib.verification import reports, require_checks
from _refactor.local_paths import local_path

LEAN = "4.37.1"


def receipt(root, source, digest, *, expected, historical_lines=None):
    """Optional legacy lines impose an extra check. Always return the full live reports."""
    require_checks()
    if not source.endswith(".lean") or type(expected) is not int or expected < 1:
        raise ValueError("Expected a Lean source and positive declaration count")
    pins = {source: digest}
    data = inputs(root, pins)[source]
    result = reports(lean_replay.compiler(LEAN), data, expected=expected,
                     historical_lines=historical_lines)
    if inputs(root, pins)[source] != data:
        raise ValueError("Source changed while verifying")
    return dict(schema="lab.lean.v1", lean_version=LEAN, source=source, sha256=digest,
                bytes=len(data), names=result["names"], axioms=result["axioms"])


def verify(root, source, digest, output, *, expected, check=True):
    """Replay by default. Explicit capture only creates a new JSON file."""
    if not output.endswith(".json"):
        raise ValueError("Expected a JSON receipt")
    local_path(root, output, require_file=check is not False)
    result = receipt(root, source, digest, expected=expected)
    record(local_path(root, output, require_file=check is not False), result, check=check)
    return result
