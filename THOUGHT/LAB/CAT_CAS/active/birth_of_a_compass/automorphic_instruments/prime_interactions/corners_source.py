"""Generate a Fourier tape using sparse pentagonal factors.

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

from secrets import SystemRandom
from itertools import product
from flint import fmpz_poly
from corners import proper
N=11550


def panels():
    for level in (11,14,15):
        for i,j in combinations([2,3,5,7,11],2):
            for a,b in product([-1,1],repeat=2):
                yield [level,[[i*j,a],[2310//(i*j),b]]]
        for a in (-1,1):
            yield [level,[[d,a] for d in [6,15,35,77]]]


@cache
def eta(level):
    f=fmpz_poly([0,1])
    for d in {11:[1,1,11,11],14:[1,2,7,14],15:[1,3,5,15]}[level]:
        t=[0]*(N+1)
        for i in range(-110,111):
            k=d*i*(3*i-1)//2
            if k<=N:
                t[k]=(-1)**abs(i)
        f=f.mul_low(fmpz_poly(t),N+1)
    return f


def open_tape(level,factors):
    f=eta(level)
    @cache
    def term(n,k):
        if k==0:
            return int(f[n])
        d,c=factors[k-1]
        return term(n,k-1)+(c*d*term(n//d,k-1) if n%d==0 else 0)
    return [term(n,len(factors)) for n in proper]


if __name__=="__main__":
    replay="--check" in sys.argv
    if not replay:
        roster=list(panels())
        SystemRandom().shuffle(roster)
        save("forms",roster,False)
    roster=read("forms")
    need(sorted(roster)==sorted(panels()),"roster")
    save("visible",[open_tape(*k) for k in roster],replay)
