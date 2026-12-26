"""Produce only anonymous mixture responses before product selection.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from data24 import HERE,N,S,save,pin,need,dot
import sys
from functools import lru_cache
from math import isqrt
from random import Random
from collections import Counter
import numpy as np
from scipy.linalg import qr
from flint import arb as R,acb as C,dirichlet_char,ctx,fmpz_mat
sys.path.insert(0,str(HERE.parent/"critical"))
from source import critical,matrix,grid,box,catos,derivative,invert
from holdout import split
from panel import raw
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import reduce_form,directions
ctx.threads=1
ctx.prec=512
D=3119


def prime(k):
    return k>=2 and all(k%j for j in range(2,isqrt(k)+1))


def inventory():
    ps=[k for k in range(13001,22000,2) if prime(k)][:536]
    need(len(set(ps))==536,"primes")
    return ps[:512],ps[512:520],ps[520:]


def moduli():
    return [q for q in range(5,1000,4) if prime(q)][:N]


def characters():
    ans=[]
    for q in moduli():
        c=dirichlet_char(q,q-1)
        need(c.order()==2 and c.is_primitive() and c.is_real(),"character")
        need(all(c(a)==sign(q,a) for a in range(q)),"Euler criterion")
        ans.append(c)
    return ans


def sign(q,a):
    t=pow(a,(q-1)//2,q)
    return -1 if t==q-1 else t


def mixtures(p):
    rng=Random(240091+p)
    cols=[[rng.randint(1,7) for _ in range(N)] for _ in range(N)]
    need(fmpz_mat(cols).rank()==N,"mixtures")
    return cols


def enclose(x):
    k=int((x.mid()*S+R(1)/2).floor().unique_fmpz())
    need(abs(x*S-k)<1,"entry width")
    return k


def mixed(row,columns):
    return [enclose(dot(row,col)/sum(col)) for col in columns]


class Coefficients:
    def __init__(self,p):
        self.p=p
        self.checked=self.calls=0
        if p:
            self.qs=moduli()
            self.chars=characters()
        else:
            f=grid(D)
            self.fs=[f[0]]
            for _ in range(N):
                choices=set(directions(self.fs[-1])[0])-set(self.fs)
                need(len(choices)==1,"cycle")
                self.fs.append(choices.pop())
            need(sorted(self.fs)==f,"field")
            self.values=[[ (2*R.pi()*j*k/(2*N+1)).cos() for k in range(1,N+1)]
                         for j in range(N+1)]

    @lru_cache(None)
    def roots(self,p):
        bs=[b for b in range(1,2*p,2) if (b*b+D)%(4*p)==0]
        need(len(bs)==(2 if sign(p,-D)==1 else 0),"root count")
        return bs

    def measure(self,p,q=None,audit=False):
        self.calls+=1
        need(q is None or p!=q,"distinct primes")
        m=p if q is None else p*q
        if self.p:
            values=[R(sign(d,m)) for d in self.qs]
            if audit:
                need(all(c(m)==v for c,v in zip(self.chars,values,strict=True)),"character check")
                self.checked+=N
            return values
        bs=self.roots(p)
        if q is not None:
            h=pow(2*p,-1,q)
            bs=[b+2*p*(((c-b)*h)%q) for b in bs for c in self.roots(q)]
        indices=[]
        for b in bs:
            c,r=divmod(b*b+D,4*m)
            need(r==0,"norm residue")
            indices.append(self.fs.index(reduce_form(m,b,c)))
        if audit:
            count=Counter(indices)
            for j,f in enumerate(self.fs):
                need(raw(*f,m)==count[j]*(1 if j else 2),"lattice")
                self.checked+=1
        scale=2 if q is None else 4
        return [sum((self.values[j][k] for j in indices),R(0))/scale for k in range(N)]


def waves(p,columns,source):
    checks=calls=cat=0
    if not p:
        W=matrix(D,N)
        z=invert(derivative(catos(256),D),range(1,257))
        x=box(grid(D)[0],64)
        need(all(z[4*j-1]==x.get(j,0) for j in range(1,65)),"CatOS")
        cat=64
    H=[[S]*N]
    other=[]
    for t in range(105,138):
        if p:
            ctx.prec=224
            s=C(R(1)/2,t)
            vals=[s.dirichlet_l(c) for c in source.chars]
            calls+=N
            if t in (105,121,137):
                for q,v in zip(source.qs,vals,strict=True):
                    w=C(q)**(-s)*sum(sign(q,a)*s.zeta(R(a)/q) for a in range(1,q))
                    need(abs(v-w)<R(2)**-100,"Hurwitz")
                    checks+=1
        else:
            ctx.prec=768
            base,k=critical(D,R(t))
            calls+=k
            vals=[dot(w,base) for w in W]
            if t in (105,121,137):
                alt,tail,_=split(D,t)
                for w,v in zip(W,vals,strict=True):
                    need(abs(dot(w,alt)-v)+tail*sum(map(abs,w))<R(2)**-72,"theta")
                    checks+=1
        line=[dot(vals,col)/sum(col) for col in columns]
        a=[enclose(v.real) for v in line]
        b=[enclose(v.imag) for v in line]
        if t<137:
            H.append(a if t%2 else b)
            other.append(b if t%2 else a)
        else:
            other.append(a)
    return H,other,dict(calls=calls,checks=checks,catos=cat)


def acquire(p):
    aux,x,y=inventory()
    columns=mixtures(p)
    source=Coefficients(p)
    H,other,log=waves(p,columns,source)
    ctx.prec=256
    def get(q,r=None,audit=False):
        return mixed(source.measure(q,r,audit),columns)
    bank=[get(a) for a in aux]
    sel=qr(np.asarray(bank,dtype=float).T/float(S),mode="economic",pivoting=True)[2][:N+8].tolist()
    M=[bank[i] for i in sel]
    X=[get(a) for a in x]
    Y=[get(a) for a in y]
    ops=[]
    audited=False
    for a in x:
        block=[]
        for j in sel:
            v=get(a,aux[j])
            if not audited and any(v):
                need(get(a,aux[j],True)==v,"auxiliary check")
                audited=True
            block.append(v)
        ops.append(block)
    need(audited,"nonzero auxiliary")
    log.update(coefficient_verifications=source.checked,acquisitions=source.calls,
               chosen=sel,auxiliary=pin("measure.py"))
    print("panel",p,"checks",log["checks"],"coefficients",source.calls,flush=True)
    return dict(H=H,other=other,A=M,X=X,Y=Y,AX=ops),log


if __name__=="__main__":
    panels,logs=zip(*(acquire(p) for p in range(2)))
    save("calibration",dict(panels=panels))
    save("audit",dict(panels=logs,inventory=inventory(),moduli=moduli(),source=pin("measure.py"),
                      calibration=pin("calibration.json"),plan=pin("PLAN.md")))
