"""Blind joint diagonalization, inferred pair maps and active square request.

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

import numpy as np
import scipy.linalg as la
from flint import acb_mat

def invertible(raw,L,B,k):
    i=la.qr(L.T,pivoting=True,mode="economic")[2][:k]
    j=la.qr(B,pivoting=True,mode="economic")[2][:k]
    block=acb_mat([[unrect(raw[(int(x)*len(V)+int(y))*len(R)]) for y in j] for x in i])
    return dict(rows=i.tolist(),cols=j.tolist(),certified=not block.det().contains(0))

def learn(a,b):
    x,y=(np.column_stack([v.real,v.imag]) for v in (a,b))
    m=len(U)-1
    F=np.linalg.lstsq(x[:m],y[:m],rcond=None)[0]
    def rel(t):
        return np.linalg.norm(x[t]@F-y[t])/max(1e-12,np.linalg.norm(y[t]))
    tr,te=rel(slice(m)),rel(slice(m,None))
    ort=np.linalg.norm(F.T@F-np.eye(2))
    accept=bool(max(tr,te)<.01 and ort<.02 and np.linalg.det(F)<0)
    return dict(F=F.round(10).tolist(),train=round(float(tr),10),test=round(float(te),10),accept=accept)

def forecast(w,A,p,n):
    z=phase(p,n)
    out=0j
    for u,b in zip(w,A[U.index(p)]):
        a,d=decode(p,n,b)
        out+=u*(b*b-a*d-2*(z*z).real)
    return val(out)

def read(raw):
    Y=np.array([mid(x) for x in raw]).reshape(len(U),len(V),len(R))
    rad=sum(((b-a)/(2*Z))**2 for z in raw[::len(R)] for a,b in z)**.5
    H=Y[:,:,0]
    L,s,B=np.linalg.svd(H,full_matrices=False)
    k=int(sum(s>rad+1e-10))
    need(0<k<=4,"inconsistent cap")
    L,B=L[:,:k],B[:k]
    minor=invertible(raw,L,B,k)
    stack=[(L.conj().T@Y[:,:,r]@B.conj().T)/s[:k] for r in range(1,len(R))]
    def quality(M):
        d,F=np.linalg.eig(M)
        gap=min((abs(x-y) for x,y in it.combinations(d,2)),default=1)
        return gap/np.linalg.cond(F),F
    pivot,(gap,F)=max(enumerate(map(quality,stack)),key=lambda t:t[1][0])
    A=L@F
    A=A/A[0]
    wV=np.linalg.lstsq(A,H,rcond=None)[0]
    w=wV[:,0].real
    Vt=wV/w[:,None]
    tags=np.array([np.diag(np.linalg.solve(F,M@F)) for M in stack])
    signatures=np.vstack([A[1:],Vt.T[1:],tags]).T
    maps=[[i,j,learn(signatures[i],signatures[j])] for i,j in it.combinations(range(k),2)]
    preds=[[forecast(w,A,p,n) for n in angles] for p in choices]
    margins=[min(abs(a[0]-b[0]) for a,b in it.combinations(q,2))/2 for q in preds]
    return dict(k=k,minor=minor,pivot=R[pivot+1],gap=round(float(gap),10),radius=round(rad,10),
                singular=s.round(10).tolist(),weights=w.round(11).tolist(),maps=maps,
                sig=[[val(z) for z in row] for row in signatures],squares=preds,
                margins=margins,ask=choices[int(np.argmax(margins))])

if __name__=="__main__":
    protect(["packet"],"requests")
    record("requests",list(map(read,get("packet"))))
