"""Retrospective necessary-condition audit on the opening only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from codec import *

from flint import acb_mat
import numpy as np
from scipy.linalg import qr

def reject(p,roots):
    x,y=next((x,y) for x in range(2,isqrt(p)+1) for y in range(1,x) if x*x+y*y==p)
    bound=arb(p).sqrt()*(1+arb(1)/p)
    for n in angles:
        z=acb(x,-y)**n/p**(n//2)
        if any(abs(b.real/z.real)+abs(b.imag/z.imag)>2*bound for b in roots):
            yield n

def audit(row):
    raw=np.array(row,dtype=object).reshape(len(U),len(V),len(R),2,2)
    bad={}
    failed=[]
    lower=[]
    for axis,labels in enumerate((U,V,R)):
        t=np.moveaxis(raw,axis,0)
        h=np.array([[mid(z) for z in r] for r in t[0]])
        rad=sum(((b-a)/(2*Z))**2 for r in t[0] for z in r for a,b in z)**.5
        l,s,r=np.linalg.svd(h,full_matrices=False)
        k=int(sum(s>rad+1e-10))
        I=qr(l[:,:k].T,pivoting=True,mode="economic")[2][:k]
        J=qr(r[:k],pivoting=True,mode="economic")[2][:k]
        def block(m):
            return acb_mat([[unrect(t[m,i,j]) for j in J] for i in I])
        H=block(0)
        need(not H.det().contains(0),"singular minor")
        lower.append(k)
        inv=H.inv()
        for m,p in enumerate(labels[1:],1):
            try:
                roots=(block(m)*inv).eig(multiple=True)
            except ValueError:
                failed.append(p)
                continue
            for n in reject(p,roots):
                bad.setdefault(str(n),[]).append(p)
    need(len(set(lower))==1,"different ranks")
    return dict(lower=lower[0],excluded=bad,uncertain=failed,
                survivors=[n for n in angles if str(n) not in bad])

if __name__=="__main__":
    protect(["packet"],"bounded")
    results=list(map(audit,get("packet")))
    record("bounded",results)
    print("sole survivor",sum(len(x["survivors"])==1 for x in results),
          "unresolved spectra",sum(len(x["uncertain"]) for x in results))
