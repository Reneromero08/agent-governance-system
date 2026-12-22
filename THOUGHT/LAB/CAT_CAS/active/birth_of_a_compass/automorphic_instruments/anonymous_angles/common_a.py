"""Finite tape format and guarded source access.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
import sys,json
from pathlib import Path
from itertools import combinations,permutations,product
from functools import lru_cache
from math import isqrt
from flint import arb as R,acb as C,ctx,arb_mat,acb_mat,fmpz_poly
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import need,load,save,guard
ctx.prec=240
ctx.threads=1
def widen(x,e):
    return x+R(0,e.upper())
def box(z,e):
    b=R(0,e.upper())
    return z+C(b,b)
def pack(z):
    return [z.real.str(28),z.imag.str(28)]
def unpack(a):
    return C(*map(R,a))
def put(x):
    return x.str(26,more=True)
def coeff(data):
    return [{int(q):R(s) for q,s in t.items()} for t in data["coeff"]]
