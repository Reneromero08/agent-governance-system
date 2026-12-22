"""Shared units, guard and serialization.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
import sys,json
from pathlib import Path
from functools import lru_cache
from itertools import combinations,combinations_with_replacement,product
from math import isqrt
from flint import arb as R,acb as C,ctx,arb_mat as Mat
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import need,load,save,guard
ctx.prec=420
ctx.threads=1
def u():
    return R("1024.5").sqrt()
def encode(t,m):
    b=10**m
    x=[int((v.mid()*b+R(".5")).floor().unique_fmpz()) for v in (t.real,t.imag)]
    need(all(abs(v*b-a)<1 for a,v in zip(x,(t.real,t.imag))),"input precision")
    return x
def read(row,m):
    b=10**m
    return [C(R(x,1)/b,R(y,1)/b) for x,y in row]
def radial(n):
    return R(n).sqrt()
def pack(z):
    return [z.real.str(43,more=True),z.imag.str(43,more=True)]
def spin(M,x):
    return [sum(z*v for z,v in zip(row,x)) for row in M.tolist()]
def queries():
    return [C("1.3",".17"),C(".8","-.91"),C("1.4","2.35")]
