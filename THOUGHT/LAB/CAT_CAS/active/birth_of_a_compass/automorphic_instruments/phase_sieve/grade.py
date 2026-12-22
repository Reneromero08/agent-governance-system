"""Independent arithmetic and analytic validation, including both spatially disjoint time slots.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from units import *
from functools import lru_cache
def symbol(p,m):
    u=pow(p,(m-1)//2,m)
    return u if u<=1 else -1
@lru_cache(None)
def primitive(m,k):
    s=acb(arb(1)/2,129+arb(k)/8)
    return acb(m)**(-s)*sum(symbol(a,m)*acb.zeta(s,acb(a)/m) for a in range(1,m))
def independent(m,n,bases,k):
    t=129+arb(k)/8
    s=acb(arb(1)/2,t)
    z=primitive(m,k)*primitive(n,k)
    for b in bases:
        for p in (m,n):
            z*=1-symbol(b,p)*acb(b)**(-s)
    q=z*s.gamma()*acb(2*pi)**(-s)
    need(abs(z)>arb(".01999"),"weak")
    return q/q.conjugate()
def check():
    total=first=both=erased=0
    results=[]
    keys=get("key")
    need(len(keys)==len(set(map(str,keys)))==20,"inventory")
    for (m,n,E),row,tape,sol,ans in zip(keys,get("harmonics"),get("angles"),
            get("sealed"),get("answers"),strict=True):
        labels=[]
        for b in E:
            x,y=symbol(b,m),symbol(b,n)
            labels.append([b,x+y,x*y])
        need(sol["n"]==m*n and sol["eps"]==1 and sol["items"]==labels,"blind result")
        need(len(row["bases"])==24,"dictionary")
        erased+=tape.count(None)
        for u in row["bases"]:
            b=u["b"]
            a,d=[(a,d) for p,a,d in labels if p==b][0] if b in E else (0,0)
            need(u["d"]==[d] and u["a"]==[a] and unpack(u["trace"]).contains(a)
                 and unpack(u["det"]).contains(d),"box")
            need(u["first_only"]==bool(a),"first")
            first+=int(u["first_only"])
            both+=int(d!=0)
            total+=1
        gaps=[]
        for k,observed,saved,margin in zip([0,sol["ask"]],ans,sol["prediction"],sol["margins"],strict=True):
            z=independent(m,n,E,k)
            need(observed is not None and unrect(saved).overlaps(z),"Hurwitz phase")
            y=acb(0,arb(observed)/10000).exp()
            need(abs(y-z)<arb(".0002"),"reply")
            gaps.append(margin[0])
        results.append(dict(N=n*m,first=sum(int(a!=0) for b,a,d in labels),count=len(E),
                            margins=gaps,ask=sol["ask"],rivals=sol["rivals"]))
    margins=[[r["margins"][j] for r in results] for j in range(2)]
    return dict(total=total,first=first,both=both,blank=erased,minimum=list(map(min,margins)),
                robust=[sum(x>4*Z//10000 for x in v) for v in margins],
                rivals=sum(r["rivals"] for r in results),rows=results)
if __name__=="__main__":
    data=check()
    print({k:v for k,v in data.items() if k!="rows"})
    record("grade",data)
