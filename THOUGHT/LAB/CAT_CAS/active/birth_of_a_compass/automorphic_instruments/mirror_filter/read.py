"""Infer the shortest reciprocal correction from censored trace data only.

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
from flint import fmpq_poly as Poly
from math import factorial,prod
from itertools import product
R=arb
A=arb_mat
ctx.prec=540
ctx.threads=1
K=971


def pack(x):
    return x.str(36,more=True)


def isolate(f):
    roots=[]
    grid=10**120
    for r,m in f.complex_roots():
        need(m==1 and r.imag.contains(0),"not simple real")
        j=int((r.real*grid).floor().unique_fmpz())
        lo,hi=Q(j-1,grid),Q(j+2,grid)
        need(f(lo)*f(hi)<0,"root witness")
        roots.append(R(Q(j,grid),Q(2,grid)))
    roots.sort(key=float)
    need(len(roots)==f.degree() and all(x<y for x,y in zip(roots,roots[1:])),"incomplete")
    return roots


def algebra(b):
    moments=b["mom"]
    d=moments[0]
    N=b["level"]
    need(len(moments)==2*d,"powers")
    G=Mat([moments[j:j+d] for j in range(d)])
    Gi=G.inv()
    f=Poly((-Gi*Mat(d,1,moments[d:])).entries()+[1])
    roots=isolate(f)
    cols={int(p):c for p,c in b["columns"].items()}
    need(list(cols)==[j for j in range(3,K+1,2) if j%N and gcdprime(j)==j],"mask")
    C=Mat([moments[:d],*cols.values()]).transpose()
    pol=Gi*C
    V=A([[prod([x]*k) for k in range(d)] for x in roots])
    table=(V*A(pol)).transpose().tolist()
    vals=dict(zip([1,*cols],table))
    need(all((sum(a*vals[p][j] for p,a in b["word"])-x).contains(0)
             for j,x in enumerate(roots)),"wrong binding")
    # A basis of bounded insertions avoids rounding large powers of H.
    M,r=C.rref()
    piv=[next(j for j,x in enumerate(row) if x) for row in M.tolist()]
    need(r==d,"spanning insertions")
    B=Mat([pol.transpose().tolist()[i] for i in piv]).transpose()
    basis=[list(vals)[i] for i in piv]
    solve=B*(B.transpose()*G*B).inv()
    return roots,vals,basis,solve,G


def weights(N):
    rows=[]
    tails=[]
    for j in range(1,6):
        x=2*R.pi()/j/R(N).sqrt()
        q=(-x).exp()
        ev=[q**n/j for n in range(1,K+1,2)]
        coeff=[1]
        for h in range(12):
            def calc(t):
                y=R(0)
                for a in reversed(coeff):
                    y=y*t+a
                return y/factorial(h)
            rows.append([v*calc(x*n) for v,n in zip(ev,range(1,K+1,2))])
            # All n>K, even included. Bound each n^(l+1) exp(-xn) geometrically.
            m=K+1
            ratio=q*(R(m+1)/m)**(h+1)
            need(ratio<1,"tail")
            e=2*m*q**m/j*sum(abs(a)*(x*m)**l for l,a in enumerate(coeff))
            tails.append(R(0,(e/factorial(h)/(1-ratio)).upper()))
            coeff=[(i+1)*a-(coeff[i-1] if i else 0) for i,a in enumerate(coeff+[0])]
    return A(rows),tails


def lift(N,v,sign):
    seq={1:v[1]}
    for n in range(3,K+1,2):
        p=gcdprime(n)
        if p==N:
            seq[n]=[sign*x for x in seq[n//p]]
        elif n==p:
            seq[n]=v[n]
        else:
            seq[n]=[x*y for x,y in zip(v[p],seq[n//p])]
            if not n%(p*p):
                seq[n]=[x-p*y for x,y in zip(seq[n],seq[n//(p*p)])]
    return A(list(seq.values()))


def null(rows):
    # A nonsingular five-row minor rejects every nonzero filter.
    for cut in combinations(rows,5):
        if not A(list(cut)).det().contains(0):
            return None
    for cut in combinations(rows,4):
        M=A([v[1:] for v in cut])
        if M.det().contains(0):
            continue
        x=[R(1)]+M.solve(A([[-v[0]] for v in cut])).entries()
        if all(sum(u*w for u,w in zip(x,row)).contains(0) for row in rows):
            return x
        return None
    raise ValueError("rank too low")


def infer(jets,tails,i):
    survivors=[]
    for (bad,J),eps in product(jets,[-1,1]):
        rows=[[J[12*j+h,i]+tails[12*j+h] for j in range(5)]
              for h in range(int(eps==1),12,2)]
        filt=null(rows)
        if filt is None:
            continue
        need(any(not row[0].contains(0) for row in rows),"scalar sham")
        survivors.append((bad,eps,filt))
    need(len(survivors)==1,"sign ambiguity")
    return survivors[0]


def exact(values,v,basis,solve,G,roots):
    tr=[]
    for p in basis:
        t=sum(a*b for a,b in zip(values,v[p]))
        k=t.unique_fmpz()
        need(k is not None,"trace too wide")
        tr.append(int(k))
    h=solve*Mat(len(tr),1,tr)
    V=A([[prod([x]*j) for j in range(len(tr))] for x in roots])
    re=(V*A(h)).entries()
    need(all(x.overlaps(y) for x,y in zip(values,re)),"failed reconstruction")
    result=(G*h).entries()
    need(all(x.q==1 for x in result),"noninteger forecast")
    return [int(x) for x in result],re


def forecast(b):
    N=b["level"]
    roots,v,basis,solve,G=algebra(b)
    w,tails=weights(N)
    jets=[(s,w*lift(N,v,s)) for s in (-1,1)]
    result=[infer(jets,tails,i) for i in range(len(roots))]
    bad=[R(x) for x,e,c in result]
    eps=[R(e) for x,e,c in result]
    h=[c for x,e,c in result]
    for c in h:
        need(c[2].contains(0) and c[4].contains(0) and c[3].contains(R(1)/2),"unknown scale")
        need(all(z.rad()<R("1e-8") for z in c),"wide filter")
    def resolve(x):
        return exact(x,v,basis,solve,G,roots)
    t2,a=resolve([-2*c[1] for c in h])
    t4,_=resolve([x*x-2 for x in a])
    tn,_=resolve(bad)
    signs,_=resolve(eps)
    # Central value by split Mellin integral for the restored wave.
    byodd=lift(N,v,1).tolist()
    out=[]
    heat=2*R.pi()/R(N).sqrt()
    q=(-heat).exp()
    err=4*q**(K+1)/(1-q)
    for i,(s,e,c) in enumerate(result):
        t=[R(0)]
        for n in range(1,K+1):
            if n%2:
                t.append(byodd[n//2][i]*(s if n%N==0 else 1))
            else:
                t.append(t[n//2]*a[i]-(2*t[n//4] if not n%4 else 0))
        L=(1+e)*sum(q**n*t[n]/n for n in range(1,K+1))
        if e>0:
            L+=R(0,err.upper())
        out.append(dict(root=pack(roots[i]),factor=[pack(z) for z in c],bad=s,
                        sign=e,a=pack(a[i]),central=pack(L)))
    print(N,len(roots),"negative",sum(e==-1 for _,e,_ in result),
          "worst radius",max(float(z.rad()) for c in h for z in c),flush=True)
    return dict(N=N,basis=basis,series=out,t2=t2,t4=t4,tn=tn,signs=signs)


if __name__=="__main__":
    guard(["signals"],"forecast")
    save("forecast",[forecast(b) for b in load("signals")])
