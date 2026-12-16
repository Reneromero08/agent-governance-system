"""Separate fit and prediction calls. No future score enters the policy process.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
import subprocess
from panel74 import Panel,keys,TRAIN,PRACTICE,HERE,sys,stamp,json
from orbits74 import Cuts
from rank74 import FIXED,select


def call(job,rows):
    result = subprocess.run([sys.executable,"-IB",str(HERE/"rank74.py")],
                            input=json.dumps([job,rows]),stdout=subprocess.PIPE,
                            text=True,check=True)
    return json.loads(result.stdout)


def slate(P,C):
    return [pos//P.q for pos in P.slate(P.u.failed)]


def observed(C,ids):
    return [list(C.measure(i,0,"shared")[1]) for i in ids]


def reward(P,C,ids,mode):
    return [sum(P.all.bit_count()-C.measure(i,j,mode)[0].bit_count()
                for j in range(1,len(P.tables))) for i in ids]


def practice(parent,rule):
    data = []
    for key in keys(TRAIN,32,PRACTICE):
        P = Panel(key,PRACTICE,parent,rule)
        C = Cuts(P)
        if P.u.failed and len(P.tables)>1:
            ids = slate(P,C)
            data.append([observed(C,ids),reward(P,C,ids,"shared")])
        P.close()
        C.close()
    result = call("fit",data)
    result["data"] = stamp(data)
    result["reference"] = {name:sum(y[i] for (_,y),i in zip(data,select([x for x,y in data],w),
                                                      strict=True)) for name,w in FIXED.items()}
    return result
