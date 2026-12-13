"""Link to the existing lineage, without reading the pilot outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PILOT = HOME.parent/"search_policy"
sys.path.insert(0, str(PILOT))
from lineage import check, decode, digest, ident, mode, pack

INITIAL = "9057c8cdfd9a667d211f607b2a2441eb53107a21cb17f6820af49bd65dc3a0be"
PROOF = "5bea3018312fb16852eafee767c1a36aaf7c06d623587113402d86ef23aff772"
PROGRAM = ("PROTOCOL.md", "Joint.lean", "bridge.py", "deck.py", "hunter.py", "plastic.py",
           "receipt.py", "blind_joint.py", "cycle.py", "../search_policy/candidate.holo",
           "../search_policy/editor.py", "../search_policy/checkpoint.py", "../geometry.py",
           "../learned_coordinates/discovery/native.py", "../learned_coordinates/closure/compose.py")


def hashes(*names):
    return {name: digest((HOME/name).read_bytes()) for name in names}


def runtime():
    # Only code, never the outcome of a previous round.
    return hashes(*(s for s in PROGRAM if s.endswith((".py", ".lean")) and
                    s not in ("cycle.py", "deck.py")))


def preserve(name, item, write):
    raw = item if isinstance(item, bytes) else pack(item)+b"\n"
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes() == raw, "Replay changed "+name)
    return digest(raw)
