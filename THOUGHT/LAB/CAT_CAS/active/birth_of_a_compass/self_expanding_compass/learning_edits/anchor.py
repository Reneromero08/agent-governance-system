"""Link the live native reader and define the new evidence boundary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"joint_invention"
sys.path.insert(0, str(PARENT))
from base_joint import check, decode, digest, ident, mode, pack

PIN = "e1f2073b072a7e7db42fc9132c385bf2455d731ebbc9812a82a00c33d6be2150"
FILES = ("anchor.py", "install.py", "edits.py", "propose.py", "native_updates.py",
         "enroll.py", "cycle_edit.py", "compete.py", "measure_edit.py", "assessment.py",
         "Change.lean", "PROTOCOL.md", "../joint_invention/reader.holo",
         "../joint_invention/wave_readout.py", "../joint_invention/seal_joint.py",
         "../paired_search/plastic.py", "../learned_coordinates/discovery/native.py")


def hashes(*paths):
    return {f: digest((ROOT/f).read_bytes()) for f in paths}


def save(path, obj, write):
    value = obj if type(obj) is bytes else pack(obj)+b"\n"
    file = ROOT/path
    if write and not file.exists():
        with file.open("xb") as out:
            out.write(value)
    check(file.read_bytes() == value, "Replay mismatch "+path)
    return digest(value)


def checked(name, sha):
    payload = (ROOT/name).read_bytes()
    check(digest(payload) == sha, "Changed "+name)
    obj = decode(payload)
    check(hashes(*obj["hashes"]) == obj["hashes"], "Producer drift")
    return obj
