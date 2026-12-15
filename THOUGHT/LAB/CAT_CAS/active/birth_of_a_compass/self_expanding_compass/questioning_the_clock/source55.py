"""Extract signed purchases without names, nominees or future performance.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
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
PARENT = HERE.parent/"learning_when_to_look"
sys.path.insert(1,str(PARENT))
import source54 as base
from source54 import require,pin,checksum,WINDOW,HORIZON
from run54 import files as older,restore,READER as PREVIOUS
from receipt52 import inspect

HISTORY = ["d3755ca8634502c9b03d11493e10732914bae0363ef87fe96aeced22c9b57bff",
           "2d898adaa54a200de5ac8b75587c876c85428f2b1cb69349f2c2b812ec1f0312",
           "4104bc892e96f23a2d4b381d1d2ef058682eb80a8c2b6e7b132556aadfae06d9",
           "6fbc2b73bb6f40e430f90feeb95289b282c11e433e4eac28ba4c95b92511d20c",
           "5514befc6a7c70284fa4862646a41ad23780e8d1ceb4fe777238d3b798eec789",
           "61b4671917b85959187be094d6f2ad341c933fca1d622cd32c5d4627e1c9dea0",
           "3738513b8e61da1de8810f7d6382a3d3710761894e8a33f002cacc28f54ad35e",
           "cfa80724686be853ffd3c285e3e5ad081b2d860e7032be1b3136e0be6887b631"]
seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),history=HISTORY,projection=pin(base.base.PARENT/"receipt52.py"),
                teacher={k:pin(HERE/k) for k in ("source55.py","induct55.py","sparse55.py","laws55.py")})


def anonymous():
    from fourteenth54 import load
    plan,relation,rules,level,feature,learner,params,tag = load()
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
    Random(555461).shuffle(records)
    return records,[plan[2],level],dict(old_purchases=paid,signs=signs,distinct=len(records),projection=projection,rows=rows)


def fit(mode):
    records,grammar,bill = anonymous()
    answer = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct55.py")],
                   input=json.dumps([records,grammar]),
                   text=True,capture_output=True)
    require(answer.returncode==0,answer.stderr[:1600])
    study = json.loads(answer.stdout)
    print(bill,{k:v for k,v in study.items() if k not in ("certificates","tables")},flush=True)
    if mode!="inspect":
        seal("school55",dict(reader=PREVIOUS,study=study,bill=bill,grammar=grammar,histories=checksum(records),
             inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])
