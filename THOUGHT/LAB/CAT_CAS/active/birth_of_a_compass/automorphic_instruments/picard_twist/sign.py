"""Respond to the chosen measurement using additive translations of the parent.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from space import *

@lru_cache(None)
def base():
    W=source.table("odd")
    C=source.table("even")
    d=(C[2,1]**2-C[5,0]).sqrt()
    need(d>0,"branch")
    def trace(z):
        x,y=z
        j=max(x,y),min(x,y)
        return C[j]+(1 if x>y else -1)*d*W.get(j,arb(0))
    return trace

def compare(l,z):
    if z is None:
        return None
    need(norm(l)!=norm(z),"sealed")
    c=base()(z)
    measured=c*gauss(l)(tuple(z),0)
    if measured.contains(0) or c.contains(0):
        return None
    return 1 if measured*c>0 else -1

if __name__=="__main__":
    out=[compare(tuple(l),q["ask"]) for l,q in zip(get("secret"),get("questions"),strict=True)]
    print("signs",sum(s is not None for s in out))
    record("reply",out)
