"""Catalytic record format and public experiment vocabulary inherited from the last order study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORDER = HERE.parent/"learning_which_comparisons_count"
sys.path[:0] = [str(HERE.parent),str(ORDER)]
from geometry import check,digest,ident,envelope,open_record,transition
from rank_orders import order
from counting import pick

PARENT = "bd1a32352db4688cfec57aef16a188c8b5908f6468fd4699fccedc448b8b74d5"
ORDERS = [(a,b) for a in range(8) for b in range(8)]+[(8,8)]
SURVEY = len(ORDERS)*6*6
CAL = 6*768
TRAIN = 6*576
START = SURVEY+CAL
TEST = 8192
LIMIT = START+TEST


def parent_choice():
    packet = open_record((ORDER/"order.holo").read_bytes(),PARENT,"compass.partial_order.v1")
    study = packet["data"]["study"]["learned"]
    check(study["model"]==[1,3],"Missing coverage criterion")
    # All widths use the same 3/5 pair fraction, below the old branch point.
    return ORDERS.index(tuple(pick(study["code"],100,100,60,14)))


def parcel(kind,data,op):
    raw = envelope(kind,data,[transition({},data,op,0)],"preserve alternative predictive sources")
    check(open_record(raw,digest(raw),kind)==data,"Damaged loan")
    return raw


def save(name,mode,raw):
    check(mode in ("record","check"),"Unknown action")
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Changed "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)
