"""Uniform lower bound over every rotation, conditional on actual mirror transport.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
from invariant import *
from math import prod

def outcome(a,b,r,s,q,reply):
    _,err=bounds()
    z,j=harmonics(a,0,err)
    w=sum(unpack(x)/10**34*acb(0,-2*pi*8*i/64).exp() for i,x in enumerate(a))/16
    e=arb(0,err.upper())
    w+=acb(e,e)
    need(not j.contains(0),"orientation")
    # Divide by upper bounds only, so a wide magnitude interval remains safe.
    t,u=abs(z).upper(),abs(w).upper()
    margin=2*arb(2).sqrt()*abs(j)/(t**4+4*t*t*u*u).sqrt()
    least=int((margin*Z).lower().floor().unique_fmpz())
    need(least>0,"zero margin")
    ok=b["opposite"]
    if ok:
        p,=b["options"]
        for x,y in s["factors"]:
            need((p[0]*x+p[1]*y)%(x*x+y*y)==(p[1]*x-p[0]*y)%(x*x+y*y)==0,"factor mismatch")
        need(prod(x*x+y*y for x,y in s["factors"])==sum(x*x for x in p),"norm")
    # Absolute intervals on the single reply, holding the two numerical forecasts fixed.
    x=unpack(reply)/10**34
    center=sum(arb(float(v)) for v in q["pred"])/2
    gap=(x-center)*(1 if q["pred"][1]>q["pred"][0] else -1)
    need(gap>0,"reply straddles decision")
    return dict(floor=least,obs=ok,active_clearance=int((gap*Z).lower().floor().unique_fmpz()))

if __name__=="__main__":
    rows=[outcome(*x) for x in zip(*map(get,["boxes_fresh","invariant","fit","score","ask","boxes_reply"]),strict=True)]
    print("minimum RMS floor",min(r["floor"] for r in rows)/Z,
          "weakest reply clearance",min(r["active_clearance"] for r in rows)/Z)
    record("margin",rows)
