"""Emit actual complex readings on seven prime periods, not normalized phases.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from hashlib import sha256
from flint import arb,acb,ctx,arb_mat,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_concurrence"))
import compass as C
from observe import read,save,guard,need,signal
ctx.prec=212

import emit as E
from spin import P,refs
from secrets import SystemRandom


def panel():
    return [[p,d,(-1)**j] for j,(p,d) in enumerate(zip(P,[16,3,10,15,7,12,5]))]+[[0,0,1]]


@cache
def base(p,j):
    s=acb(arb(1)/2,arb(17)/100+arb.pi()*j/32/arb(p).log())
    E.S.append(s)
    v=E.value(11,5,1,len(E.S)-1)
    return s,v


def emitrow(key):
    r,d,sign=key
    a,_,_=E.arithmetic(11,5,1)
    def packet(p,j):
        s,y=base(p,j)
        c=1+sign*acb(r)**((arb(1)/2-s)*d) if r else 1
        row=[]
        for q in [p]+refs(p):
            u=acb(q)**(-s)
            x=y*(1-a[q]*u+(a[q]**2-a[q*q])*u*u)*(1 if q==r else c)
            tick=[int((v.mid()*10**24).floor().unique_fmpz()) for v in (x.real,x.imag)]
            need(abs(x-acb(*tick)/10**24)<arb("1e-18"),"wire")
            row.append(tick)
        return row
    return [[packet(p,j) for j in range(65)] for p in P]


if __name__=="__main__":
    check="--check" in sys.argv
    if not check:
        rows=panel()
        SystemRandom().shuffle(rows)
        save("spin_keys",rows,False)
    rows=read("spin_keys")
    need(sorted(rows)==sorted(panel()),"panel")
    save("spins",list(map(emitrow,rows)),check)
