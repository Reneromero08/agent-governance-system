"""Recover signed chronology and isolate all new induction from old targets and graders.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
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
PARENT = HERE.parent/"generating_challengers"
sys.path.insert(1,str(PARENT))
import source53 as base
from source53 import require,pin,checksum,WINDOW,HORIZON
from run53 import files as older,restore,READER as PREVIOUS
from receipt52 import inspect

HISTORY = ["67fa4f1bad1261116b7dabe136496e37c9f2d42f25819987e003a0f1d06a2ce3",
           "fa23b5e60fa9452cb6510323657ce49dd4203065af512544c52c8ff8f584a584",
           "26b4dc24470b94af04ceaec0c58f4a1b82139eb452b75fa797a5bcf0356fbf72",
           "9d0e087542a339bf95750b6a9b7fe0091b36593d64d25d31643669592ed3990c"]
seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),history=HISTORY,projection=pin(base.PARENT/"receipt52.py"),
                teacher={k:pin(HERE/k) for k in ("source54.py","invent54.py","family54.py","timing54.py")})


def anonymous():
    from thirteenth53 import load
    relation,rules,level,feature,learner,params,tag = load()
    bank,refs = restore()
    require(refs==HISTORY and tag==PREVIOUS,"receipt archive")
    histories = set()
    paid = signs = projection = rows = 0
    for bag in bank:
        for entry in bag.values():
            events = inspect(entry,feature,learner,rules,params)
            visits = len(entry["notes"]["active"]["witness"])
            projection += visits*(5+len(params[0][1][0][1:])+3*(len(learner[0])+len(rules)))
            paid += visits+1
            rows += 1
            signs += len(events)
            histories.add(tuple(events))
    records = sorted(histories)
    Random(540928).shuffle(records)
    return records,dict(old_purchases=paid,signs=signs,distinct=len(records),projection=projection,rows=rows)


def fit(mode):
    records,bill = anonymous()
    answer = subprocess.run([sys.executable,"-I","-B",str(HERE/"invent54.py")],
                   input=json.dumps([records,bill["signs"],bill["old_purchases"]-bill["rows"]]),
                   text=True,capture_output=True)
    require(answer.returncode==0,answer.stderr[:1600])
    study = json.loads(answer.stdout)
    print(bill,{k:v for k,v in study.items() if k!="certificates"},flush=True)
    if mode!="inspect":
        seal("school54",dict(reader=PREVIOUS,study=study,bill=bill,histories=checksum(records),
             inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])
