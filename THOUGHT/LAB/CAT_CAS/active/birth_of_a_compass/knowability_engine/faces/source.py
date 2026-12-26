"""Direct norm shells for independent mixed readings on two new prime banks.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from math import isqrt
import sys
import numpy as np
from ledger23 import HERE,read,pin,need,S
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import possible,directions,reduce_form
sys.path.insert(0,str(HERE.parent/"epstein"))
from panel import raw,catos,derivative,invert
from flint import arb,ctx
ctx.threads=1
ctx.prec=192

N=224
M=N+1


def primes():
    ps=[p for p in range(8193,15000,2) if all(p%j for j in range(3,isqrt(p)+1,2))]
    need(len(ps)>=2*N,"prime census")
    return ps[:N],ps[N:2*N]


def chain(d,n):
    forms=possible(d)
    fs=[forms[0]]
    while len(fs)<len(forms):
        left=set(directions(fs[-1])[0])-set(fs)
        need(len(left)==1,"single orbit")
        fs.append(left.pop())
    h=2*n+1
    need(sorted(fs)==forms and len(fs)==n+1,"class census")
    for i,f in enumerate(fs):
        need(sorted(directions(f)[0])==sorted(fs[min(t%h,(-t)%h)] for t in (i-1,i+1)),
             "cycle")
    return fs


def field(d,n,P,Q,oracle):
    fs=chain(d,n)
    loc={f:i for i,f in enumerate(fs)}
    h=2*n+1
    def idx(m,b):
        c,r=divmod(b*b+d,4*m)
        need(r==0,"root")
        return loc[reduce_form(m,b,c)]
    # One row per inverse pair and one column per nontrivial character pair.
    values=[]
    for j in range(h):
        z=(2*arb.pi()*j/h).cos()*(S//4)
        word=int((z+arb(1)/2).floor().unique_fmpz())
        need(abs(z-word)<1 and abs(word)<=S//4,"phase")
        values.append(word)
    lut=np.array([[values[(i*j)%h] for j in range(1,n+1)] for i in range(n+1)],dtype=np.int64)
    out=np.zeros((M,M,n),np.int64)
    out[0,0,:]=S
    roots={}
    ranks={}
    for p in P+Q:
        bs=[b for b in range(1,2*p,2) if (b*b+d)%(4*p)==0]
        need(len(bs)==(2 if pow(-d,(p-1)//2,p)==1 else 0),"prime roots")
        roots[p]=bs
        ids=[idx(p,b) for b in bs]
        need(len(set(ids))<=1,"conjugate class")
        if ids:
            ranks[p]=ids[0]
    for i,p in enumerate(P,1):
        if roots[p]:
            out[i,0]=4*lut[ranks[p]]
    for j,q in enumerate(Q,1):
        if roots[q]:
            out[0,j]=4*lut[ranks[q]]
    a=fs[0]
    principal=invert(derivative(oracle,a[2]),range(1,257))
    for i in range(1,65):
        need(principal[4*i-1]*2==raw(*a,i),"CatOS principal shell")
    # Direct CRT of the integer congruences, preserving repeated classes.
    # No marginal coefficient or estimated weight enters the product shell.
    samples={(0,0),(0,N-1),(N-1,0),(N-1,N-1),(N//2,N//2)}
    samples.add(next((i,j) for i,p in enumerate(P) for j,q in enumerate(Q) if roots[p] and roots[q]))
    nonempty=0
    repeated=0
    for i,p in enumerate(P):
        for j,q in enumerate(Q):
            indices=[]
            if roots[p] and roots[q]:
                m=p*q
                lift=pow(2*p,-1,q)
                for b in roots[p]:
                    for c in roots[q]:
                        t=b+2*p*(((c-b)*lift)%q)
                        indices.append(idx(m,t))
                out[i+1,j+1]=sum(lut[t] for t in indices)
                nonempty+=1
                repeated+=int(len(set(indices))==1)
                # Separate exact test of class multiplicativity, after acquisition.
                want=sorted(min(t%h,(-t)%h) for t in
                            (u*ranks[p]+v*ranks[q] for u in (-1,1) for v in (-1,1)))
                need(sorted(indices)==want,"class product")
            if (i,j) in samples:
                counts=Counter(indices)
                for t,f in enumerate(fs):
                    need(raw(*f,p*q)==counts[t]*(2 if t==0 else 1),"independent shell")
    need(int(np.max(np.abs(out)))<=S,"range")
    return out,dict(d=d,n=n,catos=64,products=N*N,split_both=nonempty,
                    repeated=repeated,direct_counts=len(samples)*len(fs))


def arithmetic():
    key=read("../entropy/menu_key")
    need(key["public"]==pin("../entropy/menu.json"),"E20 key binding")
    P,Q=primes()
    oracle=catos(256)
    for p,info in enumerate(key["info"]):
        vals=[]
        logs=[]
        for d,n in zip(info["fields"],info["sizes"],strict=True):
            f,log=field(d,n,P,Q,oracle)
            vals.append(f)
            logs.append(log)
        yield p,np.concatenate(vals,axis=2),logs
        vals.clear()
