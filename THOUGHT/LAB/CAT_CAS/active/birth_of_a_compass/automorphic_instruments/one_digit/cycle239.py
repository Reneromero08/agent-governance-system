"""Test a local sufficient condition with one mixed list and no Alice.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cycle239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations
from flint import ctx
from bound235 import pins,load
from read239 import cases,RUNS,parity,P
from wave239 import args,PAID
from review238 import band
from common236 import feasible
from peel227 import need,save,encoded

SRC = ("cycle239.py","SPLIT_PLAN239.md","common236.py","review238.py","read239.py",
       "bound235.json","bound236.json","wave239.py")


def cycles(base,obs,opts):
    _,x,y = base
    k,z = obs
    # A cell records possible mixed packet numbers for this x,y edge.
    cells = [[{n for n,u in enumerate(z) if feasible(a,b,(band(opts[k],u),))}
              for b in y] for a in x]
    count = 0
    for s in P:
        fits = [i for i,q in enumerate(P)
                if all(s[j] in cells[t][j] for t,j in enumerate(q))]
        count += len(fits)
        for i,j in combinations(fits,2):
            cycle = all(v!=w for v,w in zip(P[i],P[j],strict=True))
            need(cycle==(parity(i)==parity(j)),"Parity characterization")
            if cycle:
                return True
    need(count>0,"Absent matching")
    return False


def run(group,write):
    ctx.threads,ctx.prec = 1,192
    src = group+"_wave239.json"
    out = {k:[[],[]] for k in RUNS}
    for i,(rows,_,_,opts) in enumerate(cases(group,load(src)["lifts"])):
        for k,_,b,paid in rows:
            for j,o in enumerate(paid):
                if cycles(b,o,opts):
                    out[k][j].append(i)
    for k,c in out.items():
        print(group,k,"cycles",list(map(len,c)))
    save(group+"_cycle239.json",encoded(dict(inputs=pins(*SRC,src),positions=PAID,fail=out)),write)


if __name__=="__main__":
    a = args()
    run(a.group,a.write)
