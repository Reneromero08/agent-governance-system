"""Extend one row by integer phase addition. Use floating point only to propose sparse actions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
import numpy as np
from math import prod


def signature(d,p):
    if p==2:
        return 2 if d%8==7 else 0
    return 1 if d%p==0 else 2 if pow(-d,(p-1)//2,p)==1 else 0


def discriminate(degrees):
    remaining=list(range(3,262145,4))
    stop=None
    for p,t in zip(P,degrees,strict=True):
        remaining=[d for d in remaining if signature(d,p)==t]
        if stop is None and len(remaining)==1:
            stop=p
    need(len(remaining)==1,"discriminant")
    d=remaining[0]
    return d,stop,[signature(d,p) for p in NEW]


def widths(A,o,T):
    reached={o}
    lists=[set() for _ in T]
    keys=[() for _ in T]
    steps=[]
    for p in BANK:
        M=A[p]
        if len(M[o])!=2:
            continue
        j=M[o][0]
        keys=[k+(r[j],) for k,r in zip(keys,T,strict=True)]
        for h,L in enumerate(lists):
            L.update(M[h])
        todo=list(reached)
        while todo:
            z=todo.pop()
            for v in lists[z]-reached:
                reached.add(v)
                todo.append(v)
        steps.append([p,len(reached),len(set(keys))])
    return steps


def graph(T,h,w,o,g):
    n=len(T)
    F=np.cos((2*np.pi/h)*T)
    scale=np.array([2/h]+[4/h]*(n-1))
    # Sum and difference in the character basis, then invert by orbit weights.
    proposal=(F.T*(scale*F[:,g]))@F*w[None,:]
    out=np.rint(proposal).astype(np.int64)
    need(np.all(out>=0) and np.all(out.sum(axis=1)==2),"degree")
    a=np.repeat(np.arange(n)[None,:].repeat(n,axis=0).ravel(),out.ravel()).reshape(n,2)
    need(a[o,0]==a[o,1]==g,"origin")
    exact(T,h,g,a)
    return a.tolist()


def exact(T,h,g,rows):
    r=T[:,g,None]
    x=(T+r)%h
    y=(T-r)%h
    x=np.minimum(x,h-x)
    y=np.minimum(y,h-y)
    j,k=T[:,rows[:,0]],T[:,rows[:,1]]
    need(np.array_equal(x+y,j+k) and np.array_equal(np.minimum(x,y),np.minimum(j,k)),
         "transport")


def center(T,h,x,rows,lookup):
    # Each possible new phase is one of the two differences with the first endpoint.
    a=T[:,x,None]
    b=T[:,[u for u,v in rows]]
    c=T[:,[v for u,v in rows]]
    opts=[]
    for sign in (1,-1):
        g=(a+sign*b)%h
        g=np.minimum(g,h-g)
        l=(a-g)%h
        r=(a+g)%h
        l=np.minimum(l,h-l)
        r=np.minimum(r,h-r)
        ok=(l+r==b+c)&(np.minimum(l,r)==np.minimum(b,c))
        opts.append((g,ok))
    (u,i),(v,j)=opts
    need(np.all(i|j) and not np.any(i&j&(u!=v)),"nonunique phase")
    good=np.where(i,u,v)
    return [lookup[col.tobytes()] for col in good.T]


def solve(bank,law,access):
    o,h=law["root"],law["total"]
    t=law["phase"]
    n=len(t)
    w=np.array([1 if j==o else 2 for j in range(n)])
    T=np.array(t,dtype=np.int64)
    lookup={col.tobytes():j for j,col in enumerate(T.T)}
    need(len(lookup)==n,"columns")
    base=dict(zip(access["bank"],bank,strict=True))
    x=access["port"]
    need(x!=o,"unmarked")
    rows=[base[p][x] for p in BANK]+access["rows"]
    degrees=list(map(len,rows))
    roots=iter(center(T,h,x,[row for row in rows if len(row)==2],lookup))
    g=[next(roots) if len(r)==2 else o if r else -1 for r in rows]
    for j,p in enumerate(BANK):
        if degrees[j]:
            need(base[p][o][0]==g[j],"left endpoint")
    unseen=[]
    for q in TEST:
        j=P.index(q)
        d=degrees[j]
        A=graph(T,h,w,o,g[j]) if d==2 else [[i]*d for i in range(n)]
        need(A[x]==rows[j],"port")
        unseen.append(A)
    d,stop,nextdegree=discriminate(degrees)
    orders=Counter(h//gcd(h,*a) for a in t)
    # Explicit list rather than a dictionary with integer keys for replay.
    return dict(d=d,stop=stop,nextdegree=nextdegree,degree=degrees,rootlinks=g,unseen=unseen,
                orders=[[s,1 if s==1 else 2*k] for s,k in sorted(orders.items())],
                steps=widths(base,o,t),n=n,port=x)


if __name__=="__main__":
    guard(["blind","basis","access"],"extension")
    data=[]
    for M,F,a in zip(load("blind"),load("basis"),load("access"),strict=True):
        if "error" in F or not F["control"]:
            data.append(None)
            continue
        r=solve(M,F,a)
        print(r["d"],r["orders"],r["stop"],next(k for k in r["steps"] if k[1]==r["n"]),
              next(k for k in r["steps"] if k[2]==r["n"]),flush=True)
        data.append(r)
    save("extension",data)
