"""Direct time-domain check of the filter on a finite midpoint signal.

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

from math import isqrt
from emit import table,legal,grid
ctx.prec=196


def audit():
    used=set()
    source=[table(path,used)[0] for path in ("../picard_transport/odd","odd")]
    keys=get("keys")
    total=sum(map(sum,keys))
    # Include every available norm <=96, plus the direct long indices used by the reader.
    indices=[m for m in range(1,97) if legal(m) and any(a*a+b*b==m for a in range(1,10) for b in range(10))]
    indices.extend([130,170])
    coeff={}
    for n in indices:
        v=sum(w*wave(n,4,sgn) for wave,pair in zip(source,keys,strict=True)
              for w,sgn in zip(pair,(1,-1),strict=True))/total
        coeff[n]=acb(v.real.mid(),v.imag.mid())
    nodes={m:acb(0,-arb(m).log()/4).exp() for m in indices}
    # Recenter phase blocks so interval wrapping never compounds for a long run.
    width=arb(7000)
    denominator=width*(2*arb.pi()).sqrt()
    out={m:acb(0) for m in grid}
    for j in range(-77000,77001):
        if j==-77000 or j%24==0:
            phase={n:acb(0,-j*arb(n).log()/4).exp() for n in indices}
        else:
            phase={n:phase[n]*nodes[n] for n in indices}
        wave=sum(coeff[n]*phase[n]/n**5 for n in indices)
        f=wave*(-arb(j*j)/(2*width**2)).exp()/denominator
        for n in grid:
            out[n]+=f*phase[n].conjugate()
    errors={str(n):box(abs(out[n]*n**5-coeff[n]))[1] for n in grid}
    need(max(errors.values())<Z//10**8,"filter mismatch")
    print("direct finite check",len(indices),max(errors.values()),Z)
    record("direct",dict(norms=indices,upper=errors,scale=Z,samples=154001))


if __name__=="__main__":
    audit()
