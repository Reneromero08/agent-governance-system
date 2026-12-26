"""Check observer and Picard measurement files without changing their historical serialization."""
from hashlib import sha256
import json

from _lib.experiments import _compact, decode, _validate_keys
from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path


def encode(value, *, style):
    _validate_keys(value)
    if style == "observer":
        text = json.dumps(value, indent=2, allow_nan=False)
    elif style == "picard":
        text = _compact(value)
    else:
        raise ValueError("Choose observer or picard")
    return (text + "\n").encode("ascii")


def verify(data, value, *, style):
    """Preserve key order, types, whitespace and the final newline."""
    decode(data)
    if data != encode(value, style=style):
        raise ValueError("Measurement bytes differ")
    return sha256(data).hexdigest()


def record(root, name, value, *, style, check=True):
    if type(check) is not bool or not name.endswith(".json"):
        raise ValueError("Choose a JSON output and an explicit boolean mode")
    path = local_path(root, name, require_file=check)
    if not check:
        data = encode(value, style=style)
        create_once(path, data)
    return verify(local_path(root, name).read_bytes(), value, style=style)
