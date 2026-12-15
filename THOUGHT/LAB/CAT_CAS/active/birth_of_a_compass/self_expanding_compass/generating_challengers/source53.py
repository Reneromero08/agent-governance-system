"""Recover the parent program and isolate anonymous histories. No grade or forecast is passed.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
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
PARENT = HERE.parent/"buying_only_what_matters"
sys.path.insert(1,str(PARENT))
import lesson52 as base
from lesson52 import require,pin,checksum,WINDOW,HORIZON
from run52 import files as older,restore,READER as PREVIOUS
from receipt52 import inspect

HISTORY = ["99e7d068b446b2bccd37b8252febe6d8f81db71f1c133e813e3b2d9724c98b17",
           "738f3bd5229d2cc165d80aec3d0a0b9d1ada8f91abce029207c1abb0037f20d5",
           "77b508a058d7afe03adfde3fea32b3cbb7b72891697b1ad4f39e89b48403b628",
           "5390ae2fc6b42b1b5e4d50078f787b2e9ed21911f5fbd0b696c536a7590f92a6"]
seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),history=HISTORY,projection=pin(PARENT/"receipt52.py"),
                teacher={k:pin(HERE/k) for k in ("source53.py","clock53.py","induct53.py")})


def anonymous():
    from twelfth52 import load
    rules,level,feature,learner,params,tag = load()
    bank,refs = restore()
    require(refs==HISTORY and tag==PREVIOUS,"receipt archive")
    histories = set()
    paid = signs = projection = 0
    for bag in bank:
        for entry in bag.values():
            events = inspect(entry,feature,learner,rules,params)
            visits = len(entry["notes"]["active"]["witness"])
            projection += visits*(5+len(params[0][1][0][1:])+3*(len(learner[0])+len(rules)))
            paid += visits+1
            signs += len(events)
            histories.add(tuple(events))
    records = sorted(histories)
    Random(535035).shuffle(records)
    return records,dict(old_purchases=paid,signs=signs,distinct=len(records),projection=projection)


def fit(mode):
    records,bill = anonymous()
    answer = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct53.py")],
                   input=json.dumps(records),text=True,capture_output=True)
    require(answer.returncode==0,answer.stderr[:1600])
    study = json.loads(answer.stdout)
    print(bill,{k:v for k,v in study.items() if k!="certificates"},flush=True)
    if mode!="inspect":
        seal("school53",dict(reader=PREVIOUS,study=study,bill=bill,histories=checksum(records),
             inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])
