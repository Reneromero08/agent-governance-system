"""Cartesian Gaussian moments, independent of orbit enumeration in lattice.py.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
from math import comb
def basis(y,L,d,m):
    # Powers of a or b weighted by exp(-pi*y*d*t^2/4) for each class mod L.
    c=R.pi()*y*d/4
    s=isqrt(8*m//d)
    # Direct real Gaussian evaluations for nonnegative integer arguments.
    out=[[R(0) for _ in range(L)] for _ in range(5)]
    out[0][0]=R(1)
    for t in range(1,s+1):
        v=(-c*(t*t)).exp()
        for j in range(5):
            out[j][t%L]+=v
            out[j][(-t)%L]+=(-v if j%2 else v)
            v*=t
    return out
def field(row,y):
    c,p,h,slots=row
    d=8*c-1
    L=4*p
    a=2*R.pi()*y
    m=int((R(170)/a).ceil().unique_fmpz())
    m=max(10,m)
    n=m+1
    rho=(-a).exp()*(R(n+1)/n)**(h+1)
    need(rho<1,"cartesian ratio")
    eps=16*n**(h+1)*(-a*n).exp()/(1-rho)
    need(eps<R("1e-45"),"cartesian tail")
    A=basis(y,L,1,m)
    B=basis(y,L,d,m)
    fac=[comb(2*h,j)*C(0,R(d).sqrt())**j/8**h for j in range(2*h+1)]
    out=[]
    for x,z in slots:
        v=C(0)
        for r in range(z,L,p):
            for j,f in enumerate(fac):
                v+=f*A[2*h-j][(4*x+r)%L]*B[j][r]
        out.append(v*(1 if x==z==0 else R(2).sqrt()))
    return out
def bound():
    # In centered completed units, also covers all the omitted mesh points.
    a=R(".13")
    need(2*R.pi()/R(2600).sqrt()>R(".12"),"domain")
    need(2*R.pi()/R(2303).sqrt()>a and R(1).cos()*a>R(".06"),"strip")
    norm=6*16*2*R(2).exp()*40320/R(".06")**9
    alias=2*norm/((48*R.pi()).exp()-1)
    cutoff=R(7).exp()
    need((R(1)/24).exp()-1>R(".04"),"mesh")
    tail=2*5*16*2*cutoff**9*(-a*cutoff).exp()*2
    need(16*R("1e-45")*R(10)**14+alias+tail<R("1e-28"),"error")
    print("integration",alias.str(4),tail.str(4))
def run(key,left):
    c,p,h,L=key
    k=2*h+1
    times=[C(R(k)/2+R(3)/8,"1.25"),C(R(k)/2,".75"),C(R(k)+R("3.5"),".5")]
    if left:
        times=[k-s for s in times]
    sums=[[C(0) for _ in L] for _ in times]
    for i in range(-264,97):
        u0=R(i)/24
        row=field(key,u0.exp())
        for s,v in zip(times,sums):
            factor=(s*u0).exp()/24
            for j,z in enumerate(row):
                v[j]+=factor*z
    out=[]
    for s,v in zip(times,sums):
        # Only the tail proof uses the true N. Values are in raw coordinates.
        N=p*p*(8*c-1)
        H=(2*R.pi()).log()
        b=R(0,(R("1e-28")*R(N)**(-s.real/2)).upper())
        f=(s*H).exp()/s.gamma()
        def record(t):
            w=(t+C(b,b))*f
            if left:
                return pack(w)
            def expose(a):
                scale=10**38
                m=(a.mid()*scale+R(".5")).floor()
                return R(m/scale,(a.rad()+1/R(scale)).upper()).str(48,more=True)
            return [expose(w.real),expose(w.imag)]
        out.append([record(w) for w in v])
    return out
if __name__=="__main__":
    bound()
    left="--left" in sys.argv
    save("integral_left" if left else "integral_right",[run(k,left) for k in load("keys")])
