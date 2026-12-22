"""Input units and process-local data flow checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
import sys,json
from pathlib import Path
from math import isqrt,gcd,comb
from functools import lru_cache
from itertools import product
from flint import arb as R,acb as C,ctx,arb_mat as Mat,acb_mat as CM
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import need,load,save,guard
ctx.prec=380
ctx.threads=1
def pack(x):
    return x.str(53,more=True)
def put(z):
    return [pack(z.real),pack(z.imag)]
def box(x,e):
    return x+R(0,e.upper())
def disk(z,e):
    b=R(0,e.upper())
    return z+C(b,b)
def prime(n):
    return n>1 and all(n%p for p in range(2,isqrt(n)+1))
times=[C(".5","1.25"),C(3,".7")]
