"""Numerical proposals for finite alternatives. Never evidence on their own.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_compass").resolve()))
from core import *
from random import Random
import numpy as np
from scipy.optimize import linprog
SCALE=10**13


def candidates():
    blind=load("blind")
    fits=load("forecast")
    for r in load("grade"):
        i=r["row"]
        for which in range(2):
            y=blind[i][:]
            if which:
                Random(20261222).shuffle(y)
            for q in fits[i][which]["direct"]:
                if not which and int(q)==r["q"]:
                    continue
                yield i,which,int(q),y


def solve(y,q):
    rows=[]
    for j,(a,h) in enumerate(y):
        if 2*h>=U:
            continue
        if 2*a>U:
            a-=U
        z=np.exp(-1j*(j-7.5)*.35*np.log(q))
        for sign in (-1,1):
            d=sign*np.exp(-1j*np.pi*((a+sign*h)/U))
            x=d*z
            w=x*z
            rows.append([x.imag,x.real,w.imag,w.real,d.imag])
    M=np.array(rows)
    obj=np.array([0.,0.,0.,0.,-1.])
    A=np.column_stack([M[:,:4],np.ones(len(M))])
    # Unbounded coefficients. A valid solution must pass separate disk checks.
    result=linprog(obj,A,-M[:,4],bounds=(None,None),method="highs")
    if not result.success:
        return None
    return [[round(float(k)*SCALE) for k in v]
            for v in (result.x[:4],-result.ineqlin.marginals)]


if __name__=="__main__":
    save("proposals",[[i,s,q,solve(y,q)] for i,s,q,y in candidates()])
