"""Extract signed purchases without names, nominees or future performance.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import json
import subprocess
from pathlib import Path
from random import Random
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"combining_contradictions"
sys.path.insert(1,str(PARENT))
import source56 as base
from source56 import require,pin,checksum,WINDOW,HORIZON
from run56 import files as older,restore,READER as PREVIOUS
from receipt52 import inspect

HISTORY = ["98d43cdd45f204c451c2f5a021177e44068fd982456fd2a45b2d9ddc42c4c50c",
           "34c77cf0496ebad48288ee70fce0586643245d51b8c7a22ab044c41342322fc8",
           "fb196e544352dbfe719822b283eda3f91355effc598119ef5a147e87c6f1a898",
           "0994abc64822e3a92eaba7038270b965f52510abfac766bd280e5126e38521ea",
           "670dd1fd85b866aa90902df9b52b090050e7ce3dc1826b3111fdadcb34212ec7",
           "20c8a20be4cfee77aa630c054c77a5f8d9498f4c8260eebee64268b128c4f257",
           "b9ed801da7321f75118d87f0f4fc128f3490fadd9b290ff4b57d67170a428817",
           "c717a576eaf41b326ff529e6e247ad663ea233bc12d58fa52034d95e476bfe56"]
seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),history=HISTORY,projection=pin(base.base.base.base.PARENT/"receipt52.py"),
                teacher={k:pin(HERE/k) for k in ("source57.py","induct57.py","game57.py","engine57.py")})


def anonymous():
    from sixteenth56 import load
    spec,policy,plan,relation,rules,level,feature,learner,params,tag = load()
    bank,refs = restore()
    require(refs==HISTORY and tag==PREVIOUS,"receipt archive")
    histories = []
    picks = set(Random(571603).sample(range(2048),16))
    paid = signs = projection = rows = 0
    cursor = 0
    for bag in bank:
        for key in sorted(bag):
            cursor += 1
            if cursor-1 not in picks:
                continue
            entry = bag[key]
            events = inspect(entry,feature,learner,rules,params)
            visits = len(entry["notes"]["active"]["witness"])
            projection += visits*(5+len(params[0][1][0][1:])+3*(len(learner[0])+len(rules)))
            paid += visits+1
            rows += 1
            signs += len(events)
            histories.append((tuple(events),visits))
    require(cursor==2048 and rows==16,"sample")
    records = sorted(histories)
    Random(571603).shuffle(records)
    return records,[spec,level],dict(old_purchases=paid,signs=signs,distinct=len(set(records)),
                                    projection=projection,rows=rows,indices=sorted(picks))


def fit(mode):
    records,grammar,bill = anonymous()
    answer = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct57.py")],
                   input=json.dumps([records,grammar]),
                   text=True,capture_output=True)
    require(answer.returncode==0,answer.stderr[:1600])
    study = json.loads(answer.stdout)
    print(bill,{k:v for k,v in study.items() if k not in ("certificates","tables")},flush=True)
    if mode!="inspect":
        seal("school57",dict(reader=PREVIOUS,study=study,bill=bill,grammar=grammar,histories=checksum(records),
             inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])
