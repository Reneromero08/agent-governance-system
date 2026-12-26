"""Post-test mathematical checks on the frozen distances and first separator.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger import read,pin,save,need,S
from fractions import Fraction as F
from itertools import combinations
from math import acos
import numpy as np


def metric(rule):
    n=len(rule["groups"])
    D=np.zeros((n,n))
    for (i,j),p in zip(rule["pairs"],rule["forecast"],strict=True):
        D[i,j]=D[j,i]=acos(p["coef"][1]/2)
    i,j=map(int,np.unravel_index(D.argmax(),D.shape))
    x=D[i]
    slack=np.max(abs(D-abs(x[:,None]-x[None,:])))
    centered=np.eye(n)-np.ones((n,n))/n
    gram=-centered@(D**2)@centered/2
    spectrum=np.linalg.eigvalsh(gram)
    tags=np.array(read("transfer")["fields"])
    y=np.log(tags/tags[i])
    mis=min(max(abs(x-y)),max(abs(x+y)))
    return dict(endpoints=[i,j],positions=x.tolist(),max_residual=float(slack),
                max_error=float(mis),spectrum=spectrum.tolist())


def affine():
    old=read("../fields/waves")
    obs=read("observed")
    seq=read("certificates")["paths"]["complex"]
    need([c["t"] for c in seq]==[40,39],"path")
    tags=np.repeat(old["fields"],old["sizes"])
    a=[k for k,t in enumerate(tags) if t in (1031,1151,1223)]
    b=[k for k,t in enumerate(tags) if t in (1039,1063,1103)]
    n=len(a)+len(b)
    X=old["rows"]+[list(r) for c in seq for r in zip(*obs["critical"][c["t"]-25])]
    M=np.array([[S]*len(a)+[0]*len(b),[0]*len(a)+[S]*len(b)]+
               [[row[i] for i in a]+[-row[i] for i in b] for row in X],object)
    m=len(M)
    Q=2**44
    B=np.array([[round(t*Q) for t in row] for row in np.linalg.pinv(M.astype(float)/S)],object)
    norm=F(max(sum(abs(v)) for v in B),Q)
    defect=F(max(sum(abs(v)) for v in M@B-S*Q*np.eye(m,dtype=object)),S*Q)
    worst=defect+n*norm/S
    need(worst<1,"uncertain rank")
    cert=seq[-1]
    w=cert["w"]
    scores=[sum(v*r[i] for v,r in zip(w,X,strict=True)) for i in a+b]
    left,right=scores[:len(a)],scores[len(a):]
    gap=min(left)-max(right)
    drift=sum(map(abs,w))
    width=max(max(left)-min(left),max(right)-min(right))
    floor=F(gap-2*drift,width+2*drift)
    need(floor>0 and gap>2*cert["tax"],"cone margin")
    return dict(rows=m,cols=n,free=n-m,defect=str(worst),negative_mass=str(floor),
                gap=gap,width=width,calibration=drift)


def main():
    g=metric(read("rule"))
    v=affine()
    print(g)
    print(v["free"],float(F(v["defect"])),float(F(v["negative_mass"])))
    save("geometry",dict(metric=g,affine=v,certificates=pin("certificates.json"),rule=pin("rule.json")))


if __name__=="__main__":
    main()
