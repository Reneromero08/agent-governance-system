"""A family-only exclusion threshold. No external alternatives as inputs.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources
"""
from fractions import Fraction as F
import json
from pathlib import Path
import sys

ERROR = F(1,64)


def require(t,why):
    if not t:
        raise ValueError(why)


def envelope(m):
    # f from n=3, rescaled f(2z) from n=2 and f(4z) from n=1.
    # d(3)=2, d(n)<=n. Ratios decrease with the summation index.
    a = 2*F(3,4)**m + 4*F(1,2)**m/(1-F(5,4)*F(5,8)**m)
    b = 8*F(1,2)**m/(1-F(3,2)*F(3,8)**m)
    c = 2*F(1,2)**m/(1-2*F(1,8)**m)
    return a+b+c


def rule():
    cap = F(141422,100000)
    require(cap**2>2,"Deligne rounding")
    fee = envelope(18)
    require(fee<F(12,1000),"uniform tail")
    safe = cap+fee+ERROR
    ticks = (20*safe).__ceil__()
    require(safe<F(ticks,20),"threshold")
    return F(ticks,20)


def verdict(interval):
    lo,hi = interval
    require(lo<=hi,"interval")
    cut = rule()
    if lo-ERROR>cut:
        return 1
    if hi+ERROR<-cut:
        return -1
    if lo-ERROR>=-cut and hi+ERROR<=cut:
        return 0
    return None


def record():
    cut = rule()
    require(verdict([F(0),F(0)])==0 and verdict([cut,cut]) is None,"controls")
    return dict(max_error=str(ERROR),cut=str(cut),tail_nano=(10**9*envelope(18)).__ceil__())


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    result = record()
    if sys.argv[1:]:
        require(result==json.loads(Path("rule.json").read_bytes()),"gate drift")
        print(result)
    else:
        with Path("rule.json").open("x") as out:
            print(json.dumps(result,indent=1),file=out)
