"""Measure the old reply procedure on abstract single-bit downstream requests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from pathlib import Path
import sys

PREVIOUS = Path(__file__).resolve().parent.parent/"distinguishing_continuations"
sys.path.insert(0,str(PREVIOUS))
from plan_replies import check,plan


def states(bits):
    while bits:
        low = bits&-bits
        yield low.bit_length()-1
        bits ^= low


def character(t,w):
    return (t&w).bit_count()%2


def votes(n,requests):
    return [tuple((j&1)^character(t,j//2) for t in requests) for j in range(2*n)]


def measure(tree,outputs,mode):
    pending = [0]
    paid = errors = 0
    while pending:
        nd = tree["nodes"][pending.pop()]
        group = list(states(int(nd["family"],16)))
        first = outputs[group[0]]
        equal = {"unique":len(group)==1,"wiring":len({j&1 for j in group})==1,
                 "first":all(outputs[j][0]==first[0] for j in group),
                 "all":all(outputs[j]==first for j in group)}[mode]
        if equal:
            errors += sum(outputs[j]!=first for j in group)
        else:
            paid += len(group)
            pending.extend(k for k in nd["next"] if k is not None)
    return paid,errors


def spectrum(saving):
    n = len(saving)
    out = {}
    for m in range(n):
        value = sum((-1 if character(m,x) else 1)*y for x,y in enumerate(saving))
        if value:
            check(value%n==0,"Fractional coefficient")
            out[m] = value//n
    check(all(sum(v*(-1 if character(t,k) else 1) for k,v in out.items())==s
              for t,s in enumerate(saving)),"Inverse failed")
    return out


def pilot(r,tree):
    n = 4**r
    saved = [tree["total"]-measure(tree,votes(n,[t]),"all")[0] for t in range(n)]
    return dict(rank=r,paid=tree["total"],saved=saved,
                coefficients=sorted(spectrum(saved).items()))


if __name__=="__main__":
    for r in (1,2,3):
        result = pilot(r,plan(r,(20,0)))
        print(r,result["paid"],result["saved"][0],result["coefficients"])
