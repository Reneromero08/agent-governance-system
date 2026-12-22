"""Shared coefficient format.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

import itertools as it
from math import isqrt
U=[1,5,13,17,29,37,41]
V=[1,53,61,73,89,97,101,109]
R=[1,113,137,149,157,173,181]
angles=list(range(4,25,4))
choices=[5,13]
bases={5:2+1j,13:3+2j,17:4+1j}
edges=list(it.combinations(bases,2))
forbidden={25,169,65,85,221}
def phase(p,n):
    return (bases[p].conjugate()/(p**.5))**n
def val(z):
    return [round(float(z.real),11),round(float(z.imag),11)]
def mid(z):
    return complex(*[sum(x)/(2*Z) for x in z])
def decode(p,n,b):
    z=phase(p,n)
    return [b.real/(2*z.real)+s*b.imag/(2*z.imag) for s in (1,-1)]
def protect(inputs,out):
    sys.path.insert(0,str(Path("../two_masks").resolve()))
    from observe import guard
    ctx.prec=160
    guard(inputs+([out] if "--check" in sys.argv else []),out)
