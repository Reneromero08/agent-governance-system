"""Opposite Manin sector, integral images and a different central split.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from paths import Space
from winding import Plus
from flint import fmpq_poly as Poly
from math import prod
R=arb
ctx.prec=580
ctx.threads=1


def powers(H,n):
    a=[eye(H.nrows())]
    for _ in range(n-1):
        a.append(a[-1]*H)
    return a


def comp(H,M):
    d=H.nrows()
    return [trace(U*M) for U in powers(H,d)]


def central(N,space,T,H,f,rows):
    # Merel matrices on all positive symbols, then subtract the single boundary line.
    d=len(rows)
    B=space.bound
    scalar=sum(a*(1+p) for p,a in f["word"])
    need(H*B==scalar*B,"boundary")
    e=Mat([space.project.tolist()[N]])
    W=e*(T(2)-3*eye(d+1))
    need(W*B==Mat(1,1),"cusp")
    U=powers(H,d)
    nonzero=Mat([(W*M).entries() for M in U]).rank()
    m=[int(trace(X)-scalar**k) for k,X in enumerate(powers(H,2*d))]
    need(m==f["mom"],"power traces")
    # The first 144 coefficients are all away from the conductor.
    L=144
    sigma=[sum(r for r in range(1,n+1) if not n%r) for n in range(1,L+1)]
    cols=Mat([[trace(h*T(n+1))-s*scalar**k for n,s in enumerate(sigma)] for k,h in enumerate(U)])
    G=Mat([m[k:k+d] for k in range(d)])
    poly=G.inv()*cols
    roots=[R(r["root"]) for r in rows]
    # Certify every proposed spectral label in the independent space.
    q=H.charpoly()//Poly([-scalar,1])
    need(q.degree()==d and all(a<b for a,b in zip(roots,roots[1:])),"simple labels")
    for x in roots:
        left,right=x.lower().fmpq(),x.upper().fmpq()
        need(q(left)*q(right)<=0,"root enclosure")
    # Refine from independent roots to prevent loss evaluating high powers.
    refined=sorted((x.real for x,j in q.complex_roots() if j==1),key=float)
    need(len(refined)==d and all(y.overlaps(x) for x,y in zip(roots,refined)),"pairing")
    for x in refined:
        if x.contains(0) and not q(0):
            continue
        need(q(x.lower().fmpq())*q(x.upper().fmpq())<=0,"isolated")
    V=arb_mat([[prod([x]*j) for j in range(d)] for x in refined])
    actual=(V*arb_mat(poly)).tolist()
    c=2*R.pi()/R(N).sqrt()
    v=(-c*5/4).exp()
    w=(-c*4/5).exp()
    tail=4*w**(L+1)/(1-w)
    worst=R(0)
    nz=0
    for row,a in zip(rows,actual):
        need(R(row["a"]).overlaps(a[1]),"second coefficient")
        ell=sum(z*(v**n+row["sign"]*w**n)/n for n,z in enumerate(a,1))+R(0,tail.upper())
        pred=R(row["central"])
        need(pred.overlaps(ell) and abs(pred-ell)<R("1e-8"),"central")
        nz+=int(not ell.contains(0))
        worst=max(worst,abs(pred-ell).upper())
    need(nonzero==nz and nz==sum(x["sign"]==1 for x in rows),"winding")
    return dict(zero=d-nonzero,worst=float(worst))


def audit(b,y):
    N=b["level"]
    s=Space(N)
    d=s.d
    need(12*d==N+1-3*(1+(-1 if N%4==3 else 1))-4*(1+(-1 if N%3==2 else 1)),"genus")
    H=sum((a*s.op(p) for p,a in b["word"]),Mat(d,d))
    U=s.op(2)
    F=s.fricke()
    need(-F==s.op(N) and F*F==eye(d),"Fricke")
    need(y["N"]==N and len(y["series"])==d and b["mom"][0]==d,"panel")
    need(all(r["bad"]==r["sign"] for r in y["series"]),"sign equality")
    for field,M in [("t2",U),("t4",s.op(4)),("signs",-F),("tn",s.op(N))]:
        need(comp(H,M)==y[field],field)
    plus=Plus(N)
    T=lru_cache(None)(plus.action)
    hp=sum((a*T(p) for p,a in b["word"]),Mat(d+1,d+1))
    scalar=sum(a*(1+p) for p,a in b["word"])
    for j,h in enumerate(powers(hp,d)):
        need(trace(h*T(2))-3*scalar**j==y["t2"][j],"positive sector")
        need(trace(h*T(4))-7*scalar**j==y["t4"][j],"fourth")
    stats=central(N,plus,T,hp,b,y["series"])
    # Exact rank of 1,T3,... and the dimension gained when adjoining T2.
    h3=s.op(3)
    B=powers(h3,d)
    rank=lambda arr: Mat([v.entries() for v in arr]).rank()
    a=rank(B)
    c=rank([x*z for x in B for z in powers(U,d)])
    def serialize(q):
        return [int(x) for x in q.coeffs()]
    stats.update(level=N,d=d,rank3=a,rank32=c,visibility=serialize(h3.charpoly()),
                 target=serialize(U.charpoly()),zero2=d-U.rank())
    print(N,d,a,c,stats["zero"],stats["zero2"],stats["worst"],flush=True)
    return stats


if __name__=="__main__":
    need(Path("predicted.sha256").exists(),"forecast not committed")
    save("grade",[audit(x,y) for x,y in zip(load("signals"),load("forecast"),strict=True)])
