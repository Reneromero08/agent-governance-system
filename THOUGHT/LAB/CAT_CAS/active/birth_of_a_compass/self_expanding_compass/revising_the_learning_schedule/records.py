"""Preserve competing models, training traces and the inherited reader in catalytic records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"learning_the_hidden_sources"
sys.path.insert(0,str(PARENT))
from apparatus import check,parcel,open_record,digest,ident,LIMIT,START,parent_choice
from ledger import pack

ANCESTOR = "9cd1e7d8835cc2371397accb97b896c3bf07550ff2d2d658f6c997de1f691453"
LEARN = "compass.schedule_experience.v1"
WEIGHTS = "compass.schedule_reader.v1"
TRANSFER = "compass.schedule_trial.v1"


def read(name,pin,kind):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)
    check(raw==parcel(kind,data,kind),"Invalid catalytic record")
    return data


def save(name,mode,body,kind=None):
    raw = parcel(kind,body,kind) if kind else pack(body)+b"\n"
    check(mode in ("record","check"),"Bad mode")
    path = ROOT/name
    if mode=="record" and not path.exists():
        with path.open("xb") as file:
            file.write(raw)
    check(raw==path.read_bytes(),"Changed "+name)
    print(name,digest(raw),len(raw),flush=True)
    return digest(raw)


def sources(*files):
    return {k:digest((ROOT/k).read_bytes()) for k in files}
