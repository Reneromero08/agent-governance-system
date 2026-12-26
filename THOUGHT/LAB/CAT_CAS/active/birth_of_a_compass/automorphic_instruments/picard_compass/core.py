"""Projective measurements in integer half-turn units and output guards.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=245
ctx.threads=1
U=10**14
FULL=[0,U//2]


def measure(pair):
    u=C(*(R(a).union(R(b))/10**16 for a,b in pair))
    z=u.mid()
    if not abs(z)>u.rad():
        return FULL
    # Rotate near the real branch cut into the right half-plane before taking arg.
    if z.real<0:
        z=-z
    a=int((z.arg()*U/R.pi()+R(1)/2).floor().unique_fmpz())%U
    h=int(((u.rad()/abs(z)).asin()*U/R.pi()).upper().ceil().unique_fmpz())+1
    return [a,h] if h<U//2 else FULL


def intersects(x,y):
    d=abs(x[0]-y[0])
    return min(d,U-d)<=x[1]+y[1]
