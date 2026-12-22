"""Direct Fourier coefficient products and log-height integration on both half-lines.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from collections import Counter
from source import *


def jac(a,p):
    if a%p==0:
        return 0
    return 1 if any(i*i%p==a%p for i in range(1,p)) else -1


def support(n):
    return [p for p in (3,5,7) if not n%p]


def direct(r):
    a=[1]+[0]*255
    for d in r["parts"]:
        for j in range(d,256,d):
            for i in range(255,j-1,-1):
                a[i]-=a[i-j]
    if r["twist"]:
        a=[v*prod(jac(n,p) for p in support(r["m"])) for n,v in enumerate(a,1)]
    return a


def quadrature(r,k,N):
    c=2*R.pi()/R(N).sqrt()
    a=c*R(1).cos()
    # Strip |Im u|<=1. Bound n^7 by 7! times binom(n+6,7).
    B=4*R("1.25").exp()*5040*120/(a**6*(1-(-a).exp())**8)
    alias=2*B/((64*R.pi()).exp()-1)
    h=R(k)/2
    s=C(h,"1.25")
    n=0
    while c*(R(n+1)/32).exp()<180:
        n+=1
    y=(R(n+1)/32).exp()
    ratio=(R(6)/32-c*y*((R(1)/32).exp()-1)).exp()
    need(ratio<1 and (1-(-c*y).exp())**8>R(".5"),"sum")
    end=8*5040*y**6*(-c*y).exp()/32/(1-ratio)
    err=(alias+end).upper()
    need(err<R("1e-30"),"strip")
    total=0
    for i in range(-n,n+1):
        u=R(i)/32
        z=C(0,u.exp()/R(N).sqrt())
        f=spatial(z,r) if r["twist"] else eta(z,r["parts"])
        need(f.imag.contains(0),"real wave")
        total+=f.real*(s*u).exp()
    radius=R(0,err)
    return (s*c.log()).exp()/s.gamma()*(total/32+C(radius,radius)),2*n+1


def inspect(r,t,data,cases):
    k=len(r["parts"])//2
    N,m=r["N"],r["m"]
    P=1 if r["twist"] else m
    level=N*(m//P)**2
    det=(-1)**k*prod(r["parts"])
    chi=prod(jac(det,p) for p in support(m))
    epsilon=chi*prod(jac(-N,p) for p in support(m)) if r["twist"] else 1
    need((t["weight"],t["scale"],t["loss"],t["parent"])==(k,N*m*m,P,level),"physics")
    need(epsilon==data["epsilon"] and t["leading"]==(epsilon if r["twist"] else chi),"signs")
    a=direct(r)
    need(data["parent"]==a[:49],"prefix")
    local=[[p,jac(det,p),a[p-1]] for p in support(P)]
    need(data["local"]==local,"factors")
    for p,sign,v in local:
        need(a[p*p-1]==v*v-sign*p**(k-1),"local recurrence")
    need(any(g["terms"]==sorted(r["parts"]) and g["B"]==N and g["twist"]==m//P
             for g in cases),"true description")
    ell,cost=quadrature(r,k,level)
    delta=R(0)
    gap=[]
    for g in cases:
        need(g["fresh"]==a[49:],"fresh terms")
        pred=C(*map(R,g["value"]))
        need(ell.overlaps(pred) and abs(ell-pred)<R("1e-8"),"critical value")
        delta=max(delta,abs(ell-pred).upper())
        if r["twist"]:
            gap.append(float(abs(ell-C(*map(R,g["base"]))).lower()))
    hits=[j for j in range(1,50) if gcd(j,P)!=1]
    return dict(k=k,N=N,twist=r["twist"],m=m,scale=N*m*m,epsilon=epsilon,
                lead=t["leading"],count=len(cases),factors=len(local),
                square_needed=sum(v==0 for p,sign,v in local),erased=len(hits),
                nonzero=sum(a[j-1]!=0 for j in hits),
                dual_hits=sum(a[j-1]==data["dual"][j-1] for j in hits),
                points=cost,discrepancy=float(delta),base_gap=min(gap) if gap else None)


if __name__=="__main__":
    need(Path("prediction.sha256").exists(),"unsealed")
    out=[]
    for i,row in enumerate(zip(*(load(x) for x in ["sources","centers","coefficients","answers"]),strict=True)):
        out.append(inspect(*row))
        if i%8==7:
            print("checked",i+1,flush=True)
    print({k:sum(r[k] for r in out) for k in ("count","factors","square_needed","erased","nonzero","dual_hits","points")})
    print("intervals",max(r["discrepancy"] for r in out),min(r["base_gap"] for r in out if r["twist"]))
    groups={}
    for cols in [("scale","k"),("scale","k","lead"),("scale","k","lead","twist")]:
        hist=Counter(tuple(r[x] for x in cols) for r in out)
        groups["+".join(cols)]=len(hist)
    print(groups)
    save("grade",dict(records=out,groups=groups))
