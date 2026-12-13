"""Keep training, prediction and test artifacts bound to their producers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent))

from labio import HERE, ROOT, check, decode, digest, filehash, pack
from recheck_formalgen import archive


def hashes(*names):
    return {name: filehash(HOME/name) for name in names}


def retain(name, data, write):
    path = HOME/name
    raw = data if isinstance(data, bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes() == raw, "Replay mismatch for " + name)
    return digest(raw)


def read(name, key):
    raw = (HOME/name).read_bytes()
    check(digest(raw) == key, "Wrong " + name)
    obj = decode(raw)
    check(hashes(*obj["hashes"]) == obj["hashes"], "Changed input to " + name)
    return obj


def mode():
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    return sys.argv[1] == "record"
