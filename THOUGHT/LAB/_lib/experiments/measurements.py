"""Byte-exact measurement formats for new Lab drivers. Capture once, verify by default."""
from hashlib import sha256
import json

from _lib.experiments import _compact, decode, _validate_keys
from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path


def encode(value, *, style):
    if style == "raw":
        if type(value) is not bytes:
            raise ValueError("Expected encoded bytes")
        return value
    if style == "cadence":
        from _lib.experiments.compass import encoded
        return encoded(value)
    _validate_keys(value)
    if style == "observer":
        text = json.dumps(value, indent=2, allow_nan=False)
    elif style == "picard":
        text = _compact(value)
    elif style == "bank":
        text = _compact(value, sort_keys=True)
    else:
        raise ValueError("Choose observer, picard, bank, cadence or raw")
    return (text + "\n").encode("ascii")


def verify(data, value, *, style):
    """Preserve key order, types, whitespace and the final newline."""
    if style != "raw":
        decode(data)
    if data != encode(value, style=style):
        raise ValueError("Measurement bytes differ")
    return sha256(data).hexdigest()


def record(root, name, value, *, style, check=True):
    extensions = (".jsonl", ".holo") if style == "raw" else (".json",)
    if type(check) is not bool or not name.endswith(extensions):
        raise ValueError("Expected an output matching its format and a boolean mode")
    if style == "raw" and name.endswith(".jsonl"):
        raw = encode(value, style=style)
        if not raw.endswith(b"\n"):
            raise ValueError("Expected newline-terminated JSONL")
        for line in raw[:-1].split(b"\n"):
            decode(line)
    path = local_path(root, name, require_file=check)
    if not check:
        data = encode(value, style=style)
        create_once(path, data)
    return verify(local_path(root, name).read_bytes(), value, style=style)
