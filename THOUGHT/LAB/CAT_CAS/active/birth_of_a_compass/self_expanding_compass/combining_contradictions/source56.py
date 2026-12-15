"""Extract signed purchases without names, nominees or future performance.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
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
PARENT = HERE.parent/"questioning_the_clock"
sys.path.insert(1,str(PARENT))
import source55 as base
from source55 import require,pin,checksum,WINDOW,HORIZON
from run55 import files as older,restore,READER as PREVIOUS
from receipt52 import inspect

HISTORY = ["70c35ee015cbe13e7bc56fea8a20f0117d94f98e3f09b041b83acf657d0da1f0",
           "1d63e235a4b0d01ef8baacabaff9a13db7a44e4f475967b18b7c24e837255705",
           "4eaf14293a041546e43587d8a4a48c0126ec377b03cddefc910cca68344aaefe",
           "356bac4bab62d48a929b84faf26341a797efc9b252eea7274552673448680ae9",
           "4fc950b49e9b8b31a6fc59be80823590a62ce63091aa3b0094fc55a759fdc5ba",
           "491ef52a92eff8a9aad11cb9edee15055eb854ac194bcdc70a07fcc7665821df",
           "b8c6830a08709a8c6d68e0604d67bc8ae75a00279c67bdf8d45d58645b8fac84",
           "a5993d2b906d380f20b442dcb5efb2c98351730a5c01311279487b181793a955"]
seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),history=HISTORY,projection=pin(base.base.base.PARENT/"receipt52.py"),
                teacher={k:pin(HERE/k) for k in ("source56.py","induct56.py","cost56.py")})


def anonymous():
    from fifteenth55 import load
    policy,plan,relation,rules,level,feature,learner,params,tag = load()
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
    Random(560982).shuffle(records)
    return records,[plan[2],level],dict(old_purchases=paid,signs=signs,distinct=len(records),projection=projection,rows=rows)


def fit(mode):
    records,grammar,bill = anonymous()
    answer = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct56.py")],
                   input=json.dumps([records,grammar]),
                   text=True,capture_output=True)
    require(answer.returncode==0,answer.stderr[:1600])
    study = json.loads(answer.stdout)
    print(bill,{k:v for k,v in study.items() if k not in ("certificates","tables")},flush=True)
    if mode!="inspect":
        seal("school56",dict(reader=PREVIOUS,study=study,bill=bill,grammar=grammar,histories=checksum(records),
             inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])
