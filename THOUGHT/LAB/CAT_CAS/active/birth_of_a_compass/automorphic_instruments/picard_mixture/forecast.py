"""Transfer already committed traces to the missing Fourier directions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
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

sys.path.insert(0,str(Path("../two_masks").resolve()))
from observe import guard


def extend(t):
    result={}
    for k in ("0","1"):
        for b in ("0","1"):
            def trace(j,flip=0):
                return unpack(t["prime"+k+str(int(b)^flip)+str(j)])
            p,q,r,s=trace(1),trace(1,1),trace(2),trace(2,1)
            entries=[p*p-1,q*q-1,p*q,r*r-1,s*s-1,r*s,p*r,p*s,q*r,q*s]
            result[k+b]=list(map(box,entries))
    return result


if __name__=="__main__":
    guard(["predictions","spatial"] if "--check" in sys.argv else ["predictions"],"spatial")
    record("spatial",{name:extend(get("predictions")[name]) for name in ("point","propagated")})
