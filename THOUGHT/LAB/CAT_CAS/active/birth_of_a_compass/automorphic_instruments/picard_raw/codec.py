"""One observation contract for all packets.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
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

from math import isqrt
from flint import arb_mat, fmpz_poly
J=4800
N=1201
targets=[1,2,4,8,16,5]
def cis(m):
    return acb(0,-arb(m).log()/4).exp()
def quant(x):
    return int((x.mid()*Z+arb(1)/2).floor().unique_fmpz())
def disk(z):
    return acb(*[arb(x)/Z for x in z])
def up(x):
    return int((x*Z).upper().ceil().unique_fmpz())
def protect(inputs,out):
    sys.path.insert(0,str(Path("../two_masks").resolve()))
    from observe import guard
    guard(inputs+([out] if "--check" in sys.argv else []),out)
