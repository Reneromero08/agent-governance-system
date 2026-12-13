"""Stable encodings and costs shared by the instrument, reader and independent scorer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB/"FORMALGEN"))
LIMIT = 32
WIDTH = 8


def check(condition, why):
    if not condition:
        raise ValueError(why)


def pack(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(data):
    return sha256(data).hexdigest()


def ident(data):
    return digest(pack(data))


def filehash(name):
    return digest((HERE/name).read_bytes())


def pins(*sources):
    return {k: filehash(k) for k in sources}


def retain(name, data, write):
    content = data if isinstance(data, bytes) else pack(data)+b"\n"
    file = HERE/name
    if write and not file.exists():
        with file.open("xb") as f:
            f.write(content)
    check(file.read_bytes() == content, "Changed evidence "+name)
    return digest(content)


def unique(obj):
    check(len(obj) == len(dict(obj)), "Duplicate field")
    return dict(obj)


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def canonical(items):
    # Remove arbitrary token names. The order of the repeatable handles remains.
    lut = {}
    return [lut.setdefault(x, len(lut)) for x in items]


def cells(labels):
    return len(set(labels))


def add_reading(labels, measurement):
    check(type(measurement) is int and 0 <= measurement < 1 << len(labels), "Malformed reading")
    return canonical((c, (measurement >> j) & 1) for j, c in enumerate(labels))


def span(rows):
    basis = {}
    for value in rows:
        while value:
            key = value.bit_length()
            if key not in basis:
                basis[key] = value
                break
            value ^= basis[key]
    return len(basis)


def legal(word, taps):
    check(isinstance(word, list) and 1 <= len(word) <= min(taps, WIDTH) and
          all(type(i) is int and 0 <= i < taps for i in word) and
          len(set(word)) == len(word), "Illegal pulse sequence")
    return sum(1 << i for i in word)


def residual(response, word):
    value = 0
    for i in word:
        value ^= response[i]
    return value
