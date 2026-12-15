"""Decode only the measured signs in the prior prediction record. Do not inspect its grades.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import json
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_compare_handles"
sys.path.insert(1,str(PARENT))
from bridge49 import (require,pack,open_record,move,transition,envelope,digest,pin,fetch as earlier,
                      vote,transform,checksum,historical,pick,halves,checked,PRIMARY,LONG,window)
from run49 import files as older
from buyer48 import WINDOW
from rivals47 import LIMIT

PREV = "49f7ebd33ad4576f90ecb8d60456753684abd1b312c5a25d2645995bb1f2fd07"
HISTORY = "49e923606fdd94a9368e2a4b5fe60ceee624d86dd613b8473d5fd47920c48c0a"


def lineage():
    from tenth49 import load
    feature,learner,plan,params,ref = load()
    require(ref==PREV,"ancestor")
    return feature,learner,plan,params


def project_history(feature,learner,params):
    data,sha = earlier("predict49")
    require(sha==HISTORY and data["reader"]==PREV and data["inputs"]==older(),"payment archive")
    edits = params[0][1][0][1:]
    atoms = learner[0]
    histories = set()
    paid = work = 0
    for bag in data["archive"]:
        for item in bag.values():
            note = item["notes"]["active"]
            witness = note["witness"]
            require(checksum([witness,note["last"]])==note["trace"],"bad receipt")
            events = []
            for t,a,s,f,test,v,k in witness:
                x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
                for site,fee,rel in atoms:
                    if not x and (site,fee)==(s,f):
                        x = rel*(2*a-33)
                require(test==int(x==0) and k==2*test,"access")
                work += 3+len(edits)+3*len(atoms)+test
                events.append((t,x or feature[2]*v))
            histories.add(tuple(events))
            paid += item["rows"]["active"][1]
    records = sorted(histories)
    Random(501128).shuffle(records)
    return records,dict(historical_paid=paid,project=work,unique=len(records))


def seal(name,obj,mode):
    require(mode in ("record","check"),"mode")
    payload = json.loads(pack(obj))
    kind = "compass.expand."+name
    raw = envelope(kind,payload,[transition({},payload,"generate a family from conflict",0)],
                   "test the boundary of a confident prediction")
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
    return open_record(block,ref,"compass.expand."+name),ref
