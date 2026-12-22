"""Direct Euler evaluation. No use of the spatial transform.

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
guard(["../picard_pair/even","../picard_transport/odd"],"right")
cosines=chart("../picard_pair/even")
sines=chart("../picard_transport/odd")
d=(cosines[2,1]**2-cosines[5,0]).sqrt()
need(d>0 and sines[2,1]==1,"normalization")

P=100000
composite=set()
for p in range(2,isqrt(P)+1):
    if p not in composite:
        composite.update(range(p*p,P+1,p))
err=R(0)
factors=[]
for p in range(2,P+1):
    if p in composite:
        continue
    q=p*p if p%4==3 else p
    if q>484:
        a=R(q)**(R(-7)/4)
        err+=(2 if p%4==1 else 1)*a*(1+R(1)/q)/(1-a)
        continue
    x,y=next((a,isqrt(q-a*a)) for a in range(isqrt(q),0,-1) if a*a+isqrt(q-a*a)**2==q)
    need(x>=y,"quadrant")
    for sign in ([1,-1] if 0<y<x else [1]):
        factors.append((q,x,sign*y,cosines[x,y]+sign*d*sines.get((x,y),R(0))))
# At most two ideals over each p. Each logarithm costs <=2 p^(-7/4).
err+=R(16)/3*R(P)**(R(-3)/4)
def value(t,h):
    z=C(1)
    for q,x,y,c in factors:
        a=C(x,-y)**h/R(q)**(h//2)
        u=a*(C(-offset,-t)*R(q).log()/2).exp()
        z/=1-c*u+u*u
    return encode(z)
out=dict(log_tail=err.str(30),count=len(factors),normalization=d.str(18),
         product={str(h):[value(t,h) for t in freq] for h in hs+[-h for h in hs]})
save("right",out)
print("Euler",len(factors),"log remainder",err.str(12))
