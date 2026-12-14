"""Protect exact evidence from a replay on altered inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ACTIVE = HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"learning_the_hidden_sources"))
from apparatus import check,digest,parcel,open_record
from ledger import pack


def save(name,mode,data,kind=None):
    check(mode in ("record","check"),"Use record or check")
    raw = parcel(kind,data,"preserve_decision_witnesses") if kind else pack(data)+b"\n"
    if kind:
        check(open_record(raw,digest(raw),kind)==data,"Failed restoration")
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Changed "+name)
    print(name,digest(raw),len(raw))
