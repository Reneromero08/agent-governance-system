"""Rebuild via multiplicative convolution. Sum the two cusps separately.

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
from functools import lru_cache
from collections import Counter
N=[37,37,43,53]
sign=[-1,1,-1,-1]
@lru_cache(None)
def coefficients(i):
    a=[1]*1025
    a[0]=0
    # odd primes via quadratic characters of the completed square.
    for l in range(2,1025):
        if any(l%j==0 for j in range(2,isqrt(l)+1)):
            continue
        b=[-2,0,-2,-1][i]
        if l!=2:
            b=0
            for x in range(l):
                d=[4*x**3-4*x+1,4*(x**3+x*x-1873*x-31833)+1,
                   4*x**3+4*x*x+1,4*x**3-4*x*x+(x+1)**2][i]
                w=pow(d,(l-1)//2,l)
                b+=1 if w==l-1 else -w
        q,h,k=l,b,1
        while q<len(a):
            for j in range(q,len(a),q):
                if j%(q*l):
                    a[j]*=h
            q,h,k=q*l,b*h-(l if l!=N[i] else 0)*k,h
    need(a[N[i]]==sign[i],"bad prime")
    return a

points=[timed(t) for t in times]+[held,2-held]
@lru_cache(None)
def kernel(M,k,lower):
    h=2*pi/arb(M).sqrt()
    s=points[k]
    t=2-s if lower else s
    return [acb(0)]+[h**s/s.gamma()*acb(j*h).gamma_upper(t)/acb(j*h)**t for j in range(1,1025)]
@lru_cache(None)
def sums(i,p,m,k):
    a=coefficients(i)
    rows=[]
    for lower in (False,True):
        c=kernel(N[i]*p**m,k,lower)
        rows.append([sum(c[d*n]*a[n] for n in range(1,1024//d+1))
                     for d in [p**j for j in range(m+1)]])
    return rows
def reference(i,p,u,v,k):
    m=2 if v else (0 if u.is_zero() else 1)
    b,c=sums(i,p,m,k)
    if m==2:
        z=b[0]+u*b[1]+v*b[2]+sign[i]*(c[0]*v/p**2+u*c[1]+p*p*c[2])
    elif m==1:
        z=b[0]+u*b[1]+sign[i]*(u*c[0]/p+p*c[1])
    else:
        z=b[0]+sign[i]*c[0]
    return z+delta("1e-38")
def test():
    actual,bogus,key,resolved,queries,pred,tape,reply=[get(f) for f in
        ("actual","gas","key","resolved","queries","prediction","masked","reply")]
    records=set()
    blind=set()
    counts=Counter()
    graph={}
    largest=arb(0)
    for label,g,sham,result,choice,o,T,w in zip(key,actual,bogus,resolved,queries,pred,tape,reply,strict=True):
        i,p,r,h,v=label
        u=acb(r,((h>0)-(h<0))*arb(abs(h)).sqrt())/2
        a=coefficients(i)
        tag=i,p
        if tag not in records:
            for j in range(2):
                z=reference(i,p,acb(-a[p]),p,j)
                need(z.overlaps(readball(g[j])) and not z.overlaps(readball(sham[j])),"gas source")
            need(T==[x if n%p else 0 for n,x in enumerate(a[:257])],"coefficient mask")
            records.add(tag)
            blind.add(str(g))
        need(str(g)==graph.setdefault(tag,str(g)),"leak")
        need(result["scalar"] is None and result["primitive"]==dict(
             N=N[i],B=N[i]*p*p,k=2,p=p,eps=sign[i],trace=a[p]),"phase")
        need(o["u"]==[r,h] and o["v"]==[2*v,0],"alphabet")
        need(readball(o["raw"][0]).contains(u) and readball(o["raw"][1]).contains(v),"continuous")
        for j,rec in zip(choice["js"],w,strict=True):
            t=(-pi*j/(4*p)).exp()
            def sample(d):
                return sum(a[n]*t**(d*n) for n in range(1,257))
            got=sample(1)+u*sample(p)+v*sample(p*p)
            need((got+delta("1e-11")).overlaps(readball(rec)),"intact")
        kind=2 if v else int(bool(r or h))
        need(o["level"]==N[i]*p**kind,"width")
        need(o["mode"]==("scalar" if not kind else "neither"),"symmetry")
        counts[str(kind)]+=1
        if choice["js"]==[1,2]:
            counts["fixed"]+=1
        for k in (2,3):
            z=reference(i,p,u,v,k)
            e=readball(o["L"][k-2])
            need(z.overlaps(e) and abs(z-e)<arb("1e-9"),"held")
            largest=max(largest,abs(z-e).upper())
            masked=reference(i,p,acb(-a[p]),p,k)
            if not e.overlaps(masked):
                counts["masked_miss"]+=1
        s=held
        Q=N[i]*p**kind
        def completed(t,val):
            return (arb(Q).sqrt()/(2*pi))**t*t.gamma()*readball(val)
        x=completed(s,o["L"][0])
        y=completed(2-s,o["L"][1])
        if not x.overlaps(y) and not x.overlaps(-y):
            counts["scalar_miss"]+=1
    need(len(records)==len(blind)==12,"packet count")
    return dict(counts=dict(counts),cases=len(key),groups=len(blind),worst_at_1e24=up(largest*10**8))
if __name__=="__main__":
    data=test()
    print(data)
    record("audit",data)
