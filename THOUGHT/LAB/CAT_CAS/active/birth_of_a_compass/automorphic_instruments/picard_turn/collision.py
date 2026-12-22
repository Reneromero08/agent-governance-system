"""A sign crossing from three entire local log factors.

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
guard(["../picard_unpaired/odd","../picard_unpaired/cosine"],"collision")
def chart3(path):
    a=load("../picard_unpaired/"+path)
    need(a["center"]=="64.64224840134801","window")
    return {(i,j):R(l).union(R(u))/a["scale"] for i,j,l,u in a["rows"]}
E,W=chart3("cosine"),chart3("odd")
d=(E[4,1]**2-E[17,0]).sqrt()
need(d>0 and W[4,1]==1,"anchor")
def local(i,j,h,sign):
    q=i*i+j*j
    x=sign*R(q)**(-offset/2)
    z=C(i,-j)**h/R(q)**(h//2)
    c,e=E[i,j]+d*W[i,j],E[i,j]-d*W[i,j]
    D=(1-c*x*z+x*x*z*z)*(1-e*x*z.conjugate()+x*x*z.conjugate()**2)
    need(D.real>0,"log branch")
    r=-2*D.arg()
    need(r*((c-e)*x*z.imag)>0,"sign")
    return r
def proof(h):
    a=local(2,1,h,1)
    terms=[a]
    signs=[1]
    for i,j in ((3,2),(4,1)):
        sign=-1 if a*local(i,j,h,1)>0 else 1
        terms.append(local(i,j,h,sign))
        signs.append(sign)
    b=sum(terms)
    print(h,signs,[v.str(8) for v in terms],b.str(8),a*b<0)
    return dict(signs=signs,terms=[v.str(24) for v in terms],total=b.str(24),crossing=bool(a*b<0))
save("collision",dict(orders={str(h):proof(h) for h in hs}))
