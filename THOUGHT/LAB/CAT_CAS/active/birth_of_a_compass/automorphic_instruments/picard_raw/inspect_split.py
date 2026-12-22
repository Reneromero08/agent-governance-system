"""Check the new three shells from the underlying real spatial entries.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from codec import *

from source import energy,weights,draw,reps

def raw(key,h,m):
    n=key["n"]
    row=weights(key,h)
    ans=acb(0)
    for i,w,s,mixed in row:
        coeff,_=energy(i)
        for z in reps(m):
            c,d=coeff(z)
            sig=s*(-arb(1)/3 if mixed else 1)
            theta=(arb(int(z.imag))/int(z.real)).atan()
            ans+=w*(c+sig*d)*acb(0,-n*theta).exp()
    return ans/sum(w for i,w,s,mixed in row)

if __name__=="__main__":
    key=get("secret")
    for a in get("split")["answers"]:
        h=key["ids"][a["index"]]
        need(h in [7,9],"case")
        need(h==9 or key["n"] in a["orders"],"false rejection")
        for p,m in zip(a["extra"],[10,20,25],strict=True):
            need(unrect(p).overlaps(raw(key,h,m)),"spatial inconsistency")
        print("case",h,"surviving orders",a["orders"])
