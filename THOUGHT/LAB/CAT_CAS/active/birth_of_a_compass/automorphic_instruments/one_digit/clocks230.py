"""Verify the board schedule, norm-13 timings and a two-site order decision with Arb.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh clocks230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

from contextlib import contextmanager
from unittest.mock import patch
from math import log,pi

import numpy as np
from flint import arb,ctx

from angular229 import DESIGNS
from budget229 import representatives,column,up,certify
from peel227 import HERE,digest,encoded,mode,need,save
from verify229 import outward

NEON = (0,35,109,286,572,860,1145)
FAMILY = {"four":((28,258,335,488),0,1,3),
          "five":((6,36,45,62,82),1,3,4),
          "six":((5,6,7,8,9,13),9,10,4)}
METHODS = ("four","five","six","neon","eight")
SIGN = 753


def plan(name):
    # Site coordinates use the original unit T5/120. Work in exact Arb intervals.
    if name=="eight":
        return DESIGNS["eight"]
    if name=="neon":
        return NEON,6
    if name=="sign":
        return (-SIGN,SIGN),0
    steps,num,den,k = FAMILY[name]
    return tuple(120*(arb(a)+arb(num)/den)*arb(5).log()/arb(13).log() for a in steps),k


def schedule(name):
    sites,k = plan(name)
    return tuple(map(float,sites)),k


@contextmanager
def full(name):
    # Use the existing full-tail code path without changing the frozen files.
    with patch.dict(DESIGNS,{"seven":plan(name)}):
        yield "seven"


def budget(name):
    with full(name) as key:
        record = certify(key)
    sites = record.pop("sites")
    record["heights"] = [up(arb(k)*arb.pi()/(30*arb(5).log())) for k in sites]
    record["ceiling"] = outward(record)
    need(max(record["ceiling"])<30_000_000_000,"Threshold")
    return record


def choose():
    z=np.array([complex(a,b) for a,b in representatives(64) if b>0 and a>=3])
    j=np.arange(1,1146)
    t=pi*j/(30*log(5))
    s=abs(np.sin(pi*j/60))
    r=1/125
    lo=2*r*(10296/15625*s-(2*r+r*r)/(1-r)**2)
    noise=2/99999
    u=abs(z)**-6
    cost=8*abs(np.sin(np.outer(t,np.log(abs(z)))))@(abs(np.sin(12*np.angle(z)))*u)
    cost+=4*sum(u*u/(1-u))+2/(64**4*(1-65**-6))
    score=(cost+noise)/np.where(lo>0,lo,np.nan)
    k=np.nanargmin(score)
    return int(j[k]),score[k]


def orient(j):
    # The real primes and 1+i are even. A split pair contributes an odd difference.
    q=column((2,1),[-j,j])
    r=arb(1)/125
    lo=q[1].real-q[0].real
    lower=abs(lo)-2*r*(2*r+r*r)/(1-r)**2
    need(lower>0,"Unresolved slope")
    U=arb(0)
    for a,b in representatives(64):
        if a<3 or b<=0:continue
        x,y=column((a,b),[-j,j])
        u=arb(1)/(a*a+b*b)**3
        U+=4*abs(x.real-y.real)+4*u*u/(1-u)
    U+=2/(arb(64)**4*(1-arb(65)**-6))
    cost=U+arb(2)/99999
    return dict(site=j,positive=bool(lo>0),slope=int((lower*10**12).lower().floor().unique_fmpz()),
                error=up(cost),gap=up(cost/lower))


def run(write):
    ctx.prec,ctx.threads = 192,1
    rows = {name:budget(name) for name in METHODS}
    for name,r in rows.items():
        print(name,r["ceiling"],max(r["heights"])/1e12,flush=True)
    chosen,_ = choose()
    need(chosen==SIGN,"Changed sign choice")
    sign = orient(SIGN)
    comparison = orient(30)
    print(sign,comparison)
    names = ("clocks230.py","budget229.py","angular229.py","verify229.py","peel227.py")
    src = {n:digest((HERE/n).read_bytes()) for n in names}
    data = encoded(dict(inputs=src,unit="1e-12",designs=rows,sign=sign,quarter=comparison))
    save("clocks230.json",data,write)


if __name__=="__main__":
    run(mode())
