"""Capture once. Verify pinned inputs and compare named measurements on replay."""
from hashlib import sha256
import json
from pathlib import Path

from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path


def checked_bytes(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed input: {path}")
    return data


def inputs(root, pins):
    """Read paths relative to a trusted root. Never follow a redirected input."""
    if not pins:
        raise ValueError("Empty input set")
    return {name: checked_bytes(local_path(root, name), digest) for name, digest in pins.items()}


def _distinct(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name}")
        result[name] = value
    return result


def _compact(value, *, sort_keys=False):
    _validate_keys(value)
    return json.dumps(value, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False)


def _validate_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON keys must be strings")
            _validate_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_keys(item)


def decode(data):
    value = json.loads(data, object_pairs_hook=_distinct)
    _compact(value)  # Also reject nonfinite values, including overflow such as 1e999.
    return value


def check_result(name, expected, actual):
    """Ignore object order. Keep array order, number types and every field."""
    if _compact(expected, sort_keys=True) != _compact(actual, sort_keys=True):
        raise ValueError(f"measurement mismatch in {name}")


def compare_blocks(label, expected, callbacks):
    """Require complete coverage of an explicitly selected measurement mapping."""
    if not expected or expected.keys() != callbacks.keys():
        raise ValueError(f"{label}: measurement block mismatch")
    for key, callback in callbacks.items():
        check_result(f"{label} {key}", expected[key], callback())
    return len(expected)


def record(path, value, *, check=True):
    """Compare by default. First capture requires check=False and a new file."""
    path = Path(path)
    if check is True:
        check_result(path.name, decode(path.read_bytes()), value)
    elif check is False:
        data = (_compact(value) + "\n").encode("ascii")
        create_once(path, data)
    else:
        raise ValueError("Choose check=True or check=False explicitly")
