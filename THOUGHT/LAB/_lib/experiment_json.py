"""Compass-style compact JSON for new experiments and read-only replay."""
import json
from pathlib import Path


def _compact(value, *, sort_keys=False):
    return json.dumps(value, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False)


def check_result(name, expected, actual):
    """Ignore object order but distinguish JSON booleans, integers and floats."""
    if _compact(expected, sort_keys=True) != _compact(actual, sort_keys=True):
        raise ValueError(f"measurement mismatch in {name}")


def record(path, value, *, check=True):
    """Compare by default. Only an explicit first capture may create a file."""
    path = Path(path)
    if check:
        check_result(path.name, json.loads(path.read_bytes()), value)
        return
    # Match the sealed Picard format. Serialize before opening, so invalid
    # measurements cannot leave an empty file that looks like a first capture.
    data = (_compact(value) + "\n").encode("ascii")
    with path.open("xb") as stream:
        stream.write(data)
