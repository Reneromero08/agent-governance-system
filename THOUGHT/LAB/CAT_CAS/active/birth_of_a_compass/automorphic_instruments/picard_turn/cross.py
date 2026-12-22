"""Separate split-prime enumeration, analytic budgets on four windows.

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
files=[("picard_transport/odd","picard_pair/even",2),("picard_mixture/odd","picard_mixture/second",2),
       ("picard_unpaired/odd","picard_unpaired/cosine",4),("picard_clock/odd","picard_clock/fourth",2)]
guard(["../"+s for w,e,x in files for s in (w,e)],"cross")
N=100000
p=set(range(2,N+1))
for a in range(2,isqrt(N)+1):
    if a in p:
        p.difference_update(range(a*a,N+1,a))
def rows(record):
    return {(x,y):R(a).union(R(b))/record["scale"] for x,y,a,b in record["rows"]}
def initial():
    a=R(-3)/4
    b=4*(1+R(1)/N)/(1-R(N)**(a-1))*R(N)**a/(-a)
    return b,b*(R(N).log()-1/a)/2
def calc(w,e,x,h):
    W,E=rows(w),rows(e)
    need(w["center"]==e["center"] and W[x,1]==1,"normalization")
    d=(E[x,1]**2-E[x*x+1,0]).sqrt()
    b,v=initial()
    indices={i*i+j*j:(i,j) for i,j in W}
    for q in sorted(p):
        if q%4!=1:
            continue
        f=R(q).log()/2
        k0=1
        if q<=484:
            i,j=indices[q]
            z=(C(i,-j)/R(q).sqrt())**h
            L=E[i,j]+d*W[i,j]
            H=E[i,j]-d*W[i,j]
            a,c=R(2),R(2)
            l,r=L,H
            for k in range(1,9):
                term=(l-r)*(z**k).imag*2*(-offset*k*f).exp()/k
                if q==5 and k==1:
                    lead=term
                else:
                    b+=abs(term)
                    v+=abs(term)*k*f
                a,l=l,L*l-a
                c,r=r,H*r-c
            k0=9
        t=(-R(7)*f/2).exp()
        m=4*t**k0*(1+R(1)/q)/(1-t)
        b+=m/k0
        v+=m*f
    gap=abs(lead)-b
    margin=abs(lead)*R(5).log()/2-v
    print(w["center"],h,"mass",gap.str(7),"speed",margin.str(7))
    return dict(center=w["center"],h=h,lead=lead.str(24),gap=gap.str(24),margin=margin.str(24),
                separated=bool(gap>0),clockwise=bool(gap>0 and margin>0))
save("cross",dict(rows=[calc(load("../"+w),load("../"+e),x,h) for w,e,x in files for h in hs]))
