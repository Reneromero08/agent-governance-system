"""Data custodian. Count local traces, then transform the deleted series directly.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from units import *
from secrets import SystemRandom
from functools import lru_cache
# a1,a2,a3,a4,a6
models=[[0,0,1,-1,0],[0,1,1,-1873,-31833],[0,1,1,0,0],[1,-1,1,0,0]]
levels=[37,37,43,53]
def trace(model,p):
    a,b,c,d,e=model
    cnt=[0]*p
    for y in range(p):
        cnt[y*y%p]+=1
    total=0
    for x in range(p):
        t=a*x+c
        h=((x+b)*x+d)*x+e
        total+=cnt[(4*h+t*t)%p] if p>2 else sum((y*y+t*y-h)%p==0 for y in range(p))
    return p-total
@lru_cache(None)
def table(i):
    A=[0,1]
    for n in range(2,1025):
        q=next((k for k in range(2,isqrt(n)+1) if n%k==0),n)
        if n==q:
            x=trace(models[i],q)
            need(abs(x)==1 if q==levels[i] else x*x<=4*q,"local reduction")
        else:
            x=A[q]*A[n//q]
            if n%(q*q)==0 and q!=levels[i]:
                x-=q*A[n//q//q]
        A.append(x)
    return A
def inventory():
    cases=[]
    for i in range(4):
        for p in (2,3,5):
            a=table(i)[p]
            b=4*p-a*a
            # triple (r,s,v) means u=(r+sign(s)*sqrt(|s|)*i)/2.
            rows=[[0,0,0],[-a,b,0],[-a,-b,0],[-2*a,0,p],[0,0,p],[0,0,-p],[2,0,1]]
            for j,x in enumerate(rows):
                if x not in rows[:j]:
                    cases.append([i,p,*x])
    return cases

@lru_cache(None)
def gas(i,p):
    a=table(i)
    h=2*pi/arb(levels[i]*p*p).sqrt()
    eps=a[levels[i]]
    data=[]
    for t in times:
        s=timed(t)
        upper=sum(a[n]*acb(h*n)**(-s)*acb(h*n).gamma_upper(s)
                  for n in range(1,1025) if n%p and a[n])
        L=(upper+eps*upper.conjugate()+delta("1e-48"))*h**s/s.gamma()
        data.append(writeball(L))
    return data
def spatial(key,js):
    i,p,r,s,v=key
    u=acb(r,((s>0)-(s<0))*arb(abs(s)).sqrt())/2
    A=table(i)
    ans=[]
    for j in js:
        q=(-2*pi*j/(8*p)).exp()
        z=acb(0)
        for n in range(1024,0,-1):
            a=acb(A[n])
            if n%p==0:
                a+=u*A[n//p]
            if n%(p*p)==0:
                a+=v*A[n//(p*p)]
            z=q*(z+a)
        ans.append(writeball(z+delta("1e-48")))
    return ans
if __name__=="__main__":
    if sys.argv[1]=="gas":
        cases=inventory()
        if "--check" in sys.argv:
            perm=get("key")
            need(sorted(cases)==sorted(perm),"inventory")
        else:
            perm=cases.copy()
            SystemRandom().shuffle(perm)
        record("key",perm)
        record("gas",[gas(i,p) for i,p,*_ in perm])
        print("anonymous tasks",len(perm))
    elif sys.argv[1]=="tape":
        record("masked",[[a if n%p else 0 for n,a in enumerate(table(i)[:257])]
                       for i,p,*_ in get("key")])
    else:
        args=get("queries")
        record("reply",[spatial(k,x["js"]) for k,x in zip(get("key"),args,strict=True)])
