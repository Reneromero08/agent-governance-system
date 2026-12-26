"""Protocol constants and access checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,load,save,need
from flint import arb as R,acb as C,ctx
ctx.prec=248
ctx.threads=1
D=12451
BITS=1536
SCALE=[D*(1<<i) for i in range(9)]
E=R("1e-14")


def height(seed):
    return R(19)/10+R(seed)/(10*(1<<BITS))


def point(H,t):
    z=C(-1,t)/H
    S=[z,z/(H*z+1)]
    if H==D:
        a=pow(3,-1,D)
        S.append((a*z+(3*a-1)//D)/(D*z+3))
    return S


def packed(z):
    need(z.rad()<R("1e-21"),"spatial accuracy")
    return [c.mid().str(29,radius=False) for c in (z.real,z.imag)]


def value(d):
    return C(*map(R,d))
