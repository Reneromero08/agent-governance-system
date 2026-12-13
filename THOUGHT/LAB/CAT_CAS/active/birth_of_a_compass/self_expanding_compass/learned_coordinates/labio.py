"""Bind the new experiment to the previous reader and verified observation format.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from ledger import HERE, check, decode, digest, filehash, pack

PREVIOUS = "594c2bfe53b6af956ec4c0be4a84abbe7092694b1836357841407ba0b41be40d"
STUDENT = "fdaffb67435ace3af83959720c2fd2461dbe7f94d442e0d537bbca33c4aeb3f3"


def verify_parent():
    from loop import training
    check(filehash("SHA256SUMS") == PREVIOUS, "Changed first study")
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(filehash(name) == key, "Old input changed "+name)
    return training()["engine"]


def pin(*names):
    return {name: filehash(ROOT/name) for name in names}


def keep(name, obj, writing):
    path = ROOT/name
    raw = obj if isinstance(obj, bytes) else pack(obj)+b"\n"
    if writing and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Replay mismatch for "+name)
    return digest(raw)


def verified(name, expected):
    raw = (ROOT/name).read_bytes()
    check(digest(raw) == expected, "Wrong record "+name)
    data = decode(raw)
    check(pin(*data["hashes"]) == data["hashes"], "Changed sources for "+name)
    return data
