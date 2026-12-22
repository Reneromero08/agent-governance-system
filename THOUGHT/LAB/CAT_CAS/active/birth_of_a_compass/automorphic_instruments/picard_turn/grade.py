"""Compare the sealed measurements. Endpoints are kept outward.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from shared import *
guard(["left","right","radial_values"],"grade")
sp=load("left")
gas=load("right")
ker=load("radial_values")
err=R(gas["log_tail"])
r=center+ball(radius)
deg=180/pi
def ends(a):
    if not a.is_finite():
        return None
    return [a.lower().str(19),a.upper().str(19)]
def M(w,h):
    return (pi*r/2).exp()*((w+h+C(0,r))/2).gamma()*((w+h-C(0,r))/2).gamma()/(4*(pi.log()*(w+h)).exp())
def phase(v,tail=0):
    if v.contains(0) or not v.is_finite():
        return R(0,180)
    return (v.arg()+ball(tail))*deg
def discrepancy(J,G,K):
    # A missing Euler log of absolute size err permits radius exp(err)-1.
    return abs(J/(G*K)-1)-(err.exp()-1)
rows=[]
for h in hs:
    key=str(h)
    for i,t in enumerate(freq):
        J=decode(sp["integrals"][key][i])
        G=decode(gas["product"][key][i])
        H=decode(gas["product"][str(-h)][i])
        A,D=map(decode,ker["integrals"][key][i])
        w=C(offset,t)
        s=w/2
        base=(-4*s*pi.log()).exp()
        for x in (-1,1):
            for y in (-1,1):
                base*=(s+x*(h//2)+C(0,y*r/2)).gamma()
        U=C((pi*r).cosh(),(pi*t).sinh())/2
        expected=U.arg()*deg
        two=((pi*(t-r)).exp().atan()-(-pi*(t+r)).exp().atan())*deg
        need(two.overlaps(expected) and (base*U).overlaps(M(w,h)/M(2-w,h)),"turn")
        need(A.overlaps(M(w,h)) and D.overlaps(M(2-w,h)),"kernel")
        radial=phase(A/(D*base))
        full=phase(J/(D*G*base),err)
        agree=discrepancy(J,G,A)
        reverse=discrepancy(J,H,A)
        gap=abs(full-expected)
        item=dict(h=h,i=i,expected=ends(expected),radial=ends(radial),phase=ends(full),
                  angle_ok=full.overlaps(expected),kernel_ok=radial.overlaps(expected),
                  no_zero=not J.contains(0),zero_excluded=not full.contains(0),
                  within_two=bool(gap<2),matched_possible=not agree>0,reversed_rejected=bool(reverse>0),
                  matched_margin=ends(agree),reversed_margin=ends(reverse))
        rows.append(item)
        print(h,i,"forecast %.5f kernel %.6f to %.6f spatial %.5f to %.5f"%tuple(map(float,
              [expected.mid(),radial.lower(),radial.upper(),full.lower(),full.upper()])),
              "match",item["matched_possible"],"reject",item["reversed_rejected"])
save("grade",dict(rows=rows))
