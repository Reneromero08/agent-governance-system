"""Only accessible measurement units, menus and read gates.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,save,load,need
from flint import acb as C, arb as R, ctx
ctx.prec=512
ctx.threads=1
high=list(range(3,15))
low=list(range(-14,0))
levels=[1,-1,3,-3,5]
def pos(x,t):
    return C(x,R(t)/4)
targets=[C(R(a)/d,R(b)/e) for a,d,b,e in [(1,2,7,6),(2,3,-5,3),(9,4,1,7),(1,5,11,5)]]
Z=10**55
def pack(z):
    pts=[int((a.mid()*Z+R("0.5")).floor().unique_fmpz()) for a in (z.real,z.imag)]
    need(abs(z-C(*pts)/Z)<R(2)/Z,"wire precision")
    return pts
def unpack(t):
    return C(*t)/Z+C(R(0,2),R(0,2))/Z
def enc(z):
    return [z.real.str(55),z.imag.str(55)]
def dec(z):
    return C(R(z[0]),R(z[1]))
