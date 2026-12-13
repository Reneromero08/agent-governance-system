"""Shared admission inputs for a new policy on the verified second reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
OLD = BASE.parent/"learned_coordinates/closure"
sys.path.insert(0, str(OLD))
from origin import WIDTH, archive, bits, check, decode, digest, filehash, ident, mode, pack
from closure.ask import PIN as PARENT
from ledger import span
from succession import reopen as reopen_parent

DEV = "27abb4a86c5098b164180ee8325c8c6912de08f05621e204e532f1605bc4d0c0"


def pins(*names):
    return {name: filehash(BASE/name) for name in names}


def retain(name, content, write):
    payload = content if type(content) is bytes else pack(content)+b"\n"
    file = BASE/name
    if write and not file.exists():
        with file.open("xb") as handle:
            handle.write(payload)
    check(file.read_bytes() == payload, "Replay drift "+name)
    return digest(payload)


def checked(name, pin):
    raw = (BASE/name).read_bytes()
    check(digest(raw) == pin, "Changed "+name)
    obj = decode(raw)
    check(pins(*obj["hashes"]) == obj["hashes"], "Changed producer of "+name)
    return obj


def predecessor(raw):
    pattern, xor = reopen_parent(raw, PARENT)
    child = decode(raw)["geometry"]["coordinates"]["child"]
    check(child["program"] == xor, "Disconnected core")
    return pattern, xor, child["weights"]


def parent():
    archive()
    return predecessor((OLD/"successor.holo").read_bytes())
