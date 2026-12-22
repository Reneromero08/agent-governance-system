"""Exact reconstruction of the omitted joint coefficients by logarithmic differentiation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error corners_check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: identify the missing joint contribution using the logarithm of the series
OFF-FRAME: normalized constant coefficient, exact proper divisor data and vanishing joint log terms
"""
import sys
from pathlib import Path
from itertools import combinations
from functools import cache
from math import prod
from flint import acb,arb,ctx
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/"two_masks"))
from observe import read,save,guard,need
ctx.prec=416

D=2310
targets=[D*m for m in (1,2,3,5)]
indices=sorted({d for n in targets for d in range(1,n+1) if n%d==0})
proper=[d for d in indices if d%D and d>1]


def omega(n):
    return 0 if n==1 else 1+omega(n//next(p for p in (2,3,5,7,11) if n%p==0))


def solve(row):
    a={1:1,**dict(zip(proper,row,strict=True))}
    b={}
    for n in indices[1:]:
        total=sum(b[d]*a[n//d] for d in b if n%d==0)
        if n%D:
            b[n]=omega(n)*a[n]-total
        else:
            b[n]=0
            need(total%omega(n)==0,"integrality")
            a[n]=total//omega(n)
    return [a[n] for n in targets]


if __name__=="__main__":
    replay="--check" in sys.argv
    guard(["visible","guesses"] if replay else ["visible"],"guesses")
    save("guesses",list(map(solve,read("visible"))),replay)
