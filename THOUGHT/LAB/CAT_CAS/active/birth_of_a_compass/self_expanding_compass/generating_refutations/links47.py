"""Load the released lesson and move the next instrument as a distinct packet.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"generating_counterexamples"
sys.path.insert(1,str(PRIOR))
from link46 import (old,fetch as prior,require,pin,build,pack,open_record,transition,
                    move,digest,envelope,checksum,lineage,masked_replay,transform,PRIMARY,
                    historical,halves,pick,checked,paired)
from run46 import settings,LESSON,files as files46,schedules,LONG,START
from measure46 import vote,verify as original
from peer45 import window
from rivals46 import select

P46 = "3062124c6670619677e35d9d9e0855daddf94ec9d14a49df9f40f9cd7d216768"


def instructions():
    base,memory,terms = lineage()
    return base,memory,terms,settings()["learned"]


def seal(name,contents,mode):
    require(mode in ("check","record"),"mode")
    payload = json.loads(pack(contents))
    kind = "compass.refute."+name
    raw = envelope(kind,payload,[transition({},payload,"generate a test for a possible answer",0)],
                   "reject unsupported forecasts")
    block,proof = move(raw)
    sha = digest(block)
    require(block==raw and proof["restored"] and proof["pre_hash"]==proof["post_hash"] and
            open_record(block,sha,kind)==payload,"packet transfer failed")
    for ext,data in ((".holo",block),(".sha256",(sha+"\n").encode())):
        path = HERE/(name+ext)
        if mode=="record" and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        require(path.read_bytes()==data,"record differs "+name)
    print(name,sha,len(raw),flush=True)
    return sha


def fetch(name):
    raw,proof = move((HERE/(name+".holo")).read_bytes())
    sha = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"] and digest(raw)==sha,"record missing")
    return open_record(raw,sha,"compass.refute."+name),sha
