"""Enclose independent cosine coordinates after the spatial forecast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh companion242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from flint import arb,ctx
from bound235 import load
from forecast242 import PLAN
from cosine239 import TARGET
from even230 import Inversion
from grade230 import enclose
from peel227 import need,lock,mode,save,encoded,digest

SRC = (PLAN,"companion242.py","forecast242.json","levels242.json","levels242.py",
       "cosine239.py","grade230.py","even230.py","bound235.py","peel227.py")
M,Q = 29,30


def read(seed):
    v = Inversion(seed,M,Q,(607,677))
    v.cols = [v.modes.index(mu) for mu in TARGET]
    obs = [x+arb(0,sum(cost)) for x,*cost in v.certify()]
    _,m,c,s,t = obs
    need(1+c-m*m>0,"Uncertain branch at "+seed)
    a = (1+c-m*m).sqrt()
    gaps = [enclose(2*a),enclose(2*(t-m*s)/a)]
    return dict(seed=seed,coefficients=list(map(enclose,obs)),gaps=gaps)


def run(write):
    inputs = {k:digest(lock(k)) for k in SRC}
    ctx.threads,ctx.prec = 1,224
    rows = []
    for row in load("levels242.json")["test"]:
        r = read(row["seed"])
        rows.append(r)
        print(row["seed"],[h-l for l,h in r["gaps"]],flush=True)
    need(len(rows)==33,"All levels required")
    save("companion242.json",encoded(dict(inputs=inputs,rows=rows,targets=TARGET,
         precision=224,cutoff=M,q=Q,heights=(607,677))),write)


if __name__=="__main__":
    run(mode())
