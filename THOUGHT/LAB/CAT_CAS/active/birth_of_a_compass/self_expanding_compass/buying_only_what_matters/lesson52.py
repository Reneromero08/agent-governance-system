"""Remove handles and promotions. Train only on first-stage receipts in anonymous order.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import subprocess
import json
from pathlib import Path
from types import FunctionType
from random import Random

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_the_horizon"
sys.path.insert(1,str(PARENT))
import frame51 as frame
from frame51 import (previous,require,checksum,vote,transform,pin,HISTORY,READER,older,lineage,
                     WINDOW,HORIZON)
from fit50 import LIMIT_PAID

# Keep the unmodified tape and digest protocol, bind only the destination.
seal = FunctionType(frame.seal.__code__,dict(frame.seal.__globals__,HERE=HERE))
fetch = FunctionType(frame.fetch.__code__,dict(frame.fetch.__globals__,HERE=HERE))


def sources():
    return dict(parent=frame.sources(),history=HISTORY,reader=READER,teacher={f:pin(HERE/f) for f in
              ("family52.py","lesson52.py","induct52.py")})


def anonymous():
    bank,tag = previous("predict50")
    require(tag==HISTORY and bank["reader"]==READER and bank["inputs"]==older(),"history")
    _,(atoms,_),_,params = lineage()
    edits = params[0][1][0][1:]
    categories = {}
    distinct = set()
    work = paid = 0
    for bag in bank["archive"]:
        for item in bag.values():
            note = item["notes"]["learned"]
            trail = note["witness"]
            require(checksum([trail,note["last"]])==note["trace"],"unbound history")
            rows = []
            for t,a,s,f,ask,_,_ in trail:
                x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
                for site,fee,relation in atoms:
                    if not x and (site,fee)==(s,f):
                        x = relation*(2*a-33)
                require(ask==int(x==0) and categories.setdefault((s,f),ask)==ask,"mixed target")
                rows.append((t,a,s,f,x))
                work += 4+len(edits)+3*len(atoms)
            paid += len(rows)+1
            distinct.add(tuple(rows))
    records = sorted(distinct)
    Random(5207633).shuffle(records)
    return records,dict(projection=work,historical_paid=paid,distinct=len(records))


def fit(mode):
    seqs,bill = anonymous()
    study = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct52.py")],
                input=json.dumps([seqs,LIMIT_PAID-1]),capture_output=True,text=True)
    require(study.returncode==0,study.stderr[:1500])
    record = json.loads(study.stdout)
    print(bill,record,flush=True)
    if mode!="inspect":
        seal("school52",dict(source=READER,history=HISTORY,files=sources(),study=record,bill=bill),mode)


if __name__=="__main__":
    fit(sys.argv[1])
