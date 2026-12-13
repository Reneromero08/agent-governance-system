"""Inherit the preceding packet and declare only public candidate laws.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
LAST = HERE.parent/"paired_search"
sys.path.insert(0, str(LAST))
from bridge import check, decode, digest, ident, mode, pack

PIN = "7cbf562f8d00942a66789bbd1887a05c09657e923ef52b37b34360caef63a4a0"
OLD = [136 | (q & 7) | ((q >> 3) << 4) for q in range(64)]
EXTRA = [z for z in range(256) if z//16 and z%16 and z not in OLD]
Random(8006921).shuffle(EXTRA)
BOOK = [OLD, EXTRA[:64]]


def hashes(*names):
    return {name: digest((HERE/name).read_bytes()) for name in names}


def keep(name, obj, write):
    raw = obj if type(obj) is bytes else pack(obj)+b"\n"
    file = HERE/name
    if write and not file.exists():
        with file.open("xb") as f:
            f.write(raw)
    check(file.read_bytes() == raw, "Replay drift "+name)
    return digest(raw)


def load(name, pin):
    blob = (HERE/name).read_bytes()
    check(digest(blob) == pin, "Wrong pin "+name)
    data = decode(blob)
    check(data["hashes"] == hashes(*data["hashes"]), "Wrong producer")
    return data
