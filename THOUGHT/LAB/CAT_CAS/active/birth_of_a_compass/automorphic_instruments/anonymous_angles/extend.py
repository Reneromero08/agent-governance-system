"""Predict the hidden fourth channel by Euler arithmetic and upper gamma sums.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["decode"],"predicted")
N=384
@lru_cache(None)
def coefs(d,j):
    # Multiplicative Dirichlet coefficients from each local Euler polynomial.
    a=[R(1)]*(N+1)
    for p in range(2,N+1):
        if any(p%k==0 for k in range(2,isqrt(p)+1)):
            continue
        L=R((-1)**j if p==d else 0)
        det=0 if p==d else -1
        if p!=d:
            for b in range(1,isqrt(4*p//d)+1):
                x=isqrt(4*p-d*b*b)
                if x*x+d*b*b==4*p:
                    L=2*((R(x*x)/(2*p)-1).acos()*j).cos()
                    det=1
                    break
        u,v=R(1),L
        n=p
        while n<=N:
            for r in range(n,N+1,n):
                if (r//n)%p:
                    a[r]*=v
            u,v=v,L*v-det*u
            n*=p
    return a
@lru_cache(None)
def kernel(d,case,n):
    s=times[case]
    X=2*R.pi()*n/R(d).sqrt()
    power=X.log()
    return (X,C(X).gamma_upper(s)*(s*(-power)).exp(),
            C(X).gamma_upper(1-s)*((s-1)*power).exp())
@lru_cache(None)
def ratios(d,j,case):
    s=times[case]
    h=2*R.pi()/R(d).sqrt()
    a=coefs(d,j)
    K=C(0)
    spatial=R(0)
    for n in range(1,N+1):
        if a[n]==0:
            continue
        x,g,b=kernel(d,case,n)
        e=(-x).exp()
        for r in range(j):
            g=(s+r)*g+e
            b=(1-s+r)*b+e
            e*=x
        K+=a[n]*(g+b)
        if not case:
            spatial+=a[n]*(x*2)**j*(-x*2).exp()*R(2).sqrt()
    # X>=0.49*n, each upper integral costs at most X^j exp(-X)/(X-j-3).
    n=N+1
    X=h*n
    rho=(R(n+1)/n)**(j+1)*(-h).exp()
    need(X>j+4 and rho<1,"tail")
    bound=n*X**j*(-X).exp()/(1-rho)
    peak=widen(spatial,2**(j+1)*bound) if not case else R(0)
    return box(K,2*bound/(X-j-3))*(s*h.log()).exp()/(s+j).gamma(),peak
times=[C(3,".7"),C(".5","1.25"),C(".5","3.5")]
def forecast(group):
    if len(group["laws"])!=1:
        return dict(order=group["order"],abstain=True)
    d,m,h=group["laws"][0]
    a,b=m+4*h,m-4*h
    need(1<=b<a<=24,"range")
    full=[]
    sham=[]
    for i in range(3):
        num=ratios(d,a,i)[0]
        den=ratios(d,b,i)[0]
        Z=num/den
        Y=ratios(d,m+3*h,i)[0]/ratios(d,m-3*h,i)[0]
        need(Z.is_finite() and Y.is_finite(),"poles")
        full.append(pack(Z))
        sham.append(pack(Y))
    return dict(order=group["order"],D=d,indices=[a,b],answer=full,repeat_third=sham,
                theta=[put(ratios(d,j,0)[1]) for j in (a,b)])
out=[forecast(g) for g in load("decode")["groups"]]
save("predicted",dict(rows=out))
print("sealed analytic forecasts",len(out))
