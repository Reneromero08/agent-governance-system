"""Separate the teaching transcript from the new bank and seal reversible records.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"generating_refutations"
sys.path.insert(1,str(PARENT))
from links47 import (require,pack,open_record,move,transition,envelope,digest,pin,
                     vote,transform,fetch as previous,checksum,historical,pick,halves,
                     checked,paired,PRIMARY,LONG,window)
from evidence44 import training

PREV = "c1f81939a7de0ff48777c5a282fb69c15efb22850f813b04de7570ce4f35024e"


def lineage():
    from eighth47 import load
    plan,params,ref = load()
    require(ref==PREV and plan==(1,3,1),"wrong ancestor")
    return plan,params


def logs(base):
    trails,expenses = training(base[-1])
    atoms = base[1][0][1:]
    material = [[(a,s,f,transform((vote(a,s),(a,1024+s,2048+f)),atoms))
                 for a,s,f in rows] for rows in trails]
    return material,dict(past_bill=expenses,filter_work=sum(map(len,trails))*(len(atoms)+1))


def seal(name,obj,mode):
    require(mode in ("record","check"),"mode")
    payload = json.loads(pack(obj))
    kind = "compass.cold."+name
    raw = envelope(kind,payload,[transition({},payload,"generate a separating calendar",0)],
                   "learn acquisition without a fixed transcript")
    block,proof = move(raw)
    ref = digest(block)
    require(block==raw and proof["restored"] and proof["pre_hash"]==proof["post_hash"]
            and open_record(block,ref,kind)==payload,"packet integrity")
    for ext,data in ((".holo",block),(".sha256",(ref+"\n").encode())):
        path = HERE/(name+ext)
        if mode=="record" and not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        require(path.read_bytes()==data,"record drift "+name)
    print(name,ref,len(raw),flush=True)


def fetch(name):
    block,proof = move((HERE/(name+".holo")).read_bytes())
    ref = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"] and digest(block)==ref,"damaged record")
    return open_record(block,ref,"compass.cold."+name),ref
