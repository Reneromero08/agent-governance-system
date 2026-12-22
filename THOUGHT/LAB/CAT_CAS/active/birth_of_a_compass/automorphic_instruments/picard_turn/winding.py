"""Bound the first angular log harmonic against all other terms on a half-plane.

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
guard(["../picard_transport/odd","../picard_pair/even"],"winding")
E=chart("../picard_pair/even")
W=chart("../picard_transport/odd")
d=(E[2,1]**2-E[5,0]).sqrt()
N=100000
omega=R(5).log()/2
def prime(p):
    return all(p%a for a in range(3,isqrt(p)+1,2))
# Include all integers above N, even the nonsplit ones.
fac=4*(1+R(1)/N)/(1-R(N)**(R(-7)/4))
mass=fac*R(N)**(R(-3)/4)*4/3
slope=mass*(R(N).log()+R(4)/3)/2
known=[]
for p in range(5,N+1,4):
    if not prime(p):
        continue
    k=9 if p<=484 else 1
    t=R(p)**(R(-7)/4)
    b=4*(1+R(1)/p)*t**k/(1-t)
    mass+=b/k
    slope+=b*R(p).log()/2
    if k==9:
        x,y=next((x,y) for x in range(2,23) for y in range(1,x) if x*x+y*y==p)
        known.append((p,x,y))
def power(c):
    a,b=R(2),c
    for k in range(8):
        yield b
        a,b=b,b*c-a
def budget(h):
    b0,b1=mass,slope
    for p,x,y in known:
        u,v=E[x,y],d*W[x,y]
        z=C(x,-y)**h/R(p)**(h//2)
        for k,(f,g) in enumerate(zip(power(u+v),power(u-v)),1):
            coeff=2*(z**k).imag*(f-g)*R(p)**(-offset*k/2)/k
            if p==5 and k==1:
                a=abs(coeff)
                sign=1 if coeff>0 else -1
                need(a>0,"leading split")
            else:
                b0+=abs(coeff)
                b1+=abs(coeff)*k*R(p).log()/2
    print(h,sign,*[v.str(9) for v in [a,b0,omega*a,b1,a-b0,omega*a-b1]])
    out=dict(sign=sign,A=a.str(24),B=b0.str(24),D=b1.str(24),
             gap=(a-b0).str(24),velocity_margin=(omega*a-b1).str(24))
    if a>b0:
        angle=(b0/a).asin()
        need(b1<omega*a,"derivative margin")
        dev=b1/a
        need(a+b0<pi,"principal")
        out.update(angle_degrees=(angle*180/pi).str(24),speed_error=dev.str(24),
                   speed_min=(omega-dev).str(24),speed_max=(omega+dev).str(24))
        print("angle degrees",out["angle_degrees"],"min speed",out["speed_min"])
    return out
save("winding",dict(split=len(known),tail=mass.str(20),derivative_tail=slope.str(20),
                    orders={str(h):budget(h) for h in hs}))
