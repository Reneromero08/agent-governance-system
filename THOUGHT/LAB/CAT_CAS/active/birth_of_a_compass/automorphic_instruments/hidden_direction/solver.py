"""Infer the exception, reflected length and null polynomial from anonymous masks.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from hashlib import sha256
from flint import arb,acb,ctx,arb_mat,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_concurrence"))
import compass as C
from observe import read,save,guard,need,signal
ctx.prec=212

from math import prod


def point(p,j):
    if j<5:
        return acb(arb("0.5"),arb(["0.4","1.4","2.6","0.9","3.4"][j]))
    return acb(arb("0.25" if j>=21 else "0.5"),(arb(j-21 if j>=21 else j-5)+arb(1)/2)*arb.pi()/16/arb(p).log())


def coord(p,j):
    return acb(p)**(arb(1)/2-point(p,j))


def opening(row):
    sets=C.solve(row)
    if isinstance(sets,str):
        raise ArithmeticError(sets)
    good={p for group,_,_ in sets for p in group}
    if len(good)!=6:
        raise ArithmeticError("exception ambiguous")
    p,=set(C.P)-good
    a=min(good)
    # Use one well-conditioned triple among the six forced good masks.
    design={q:[w*signal(t) for w,t in zip(C.W[q],row[C.P.index(q)])] for q in sorted(good)}
    M=max((acb_mat([design[q] for q in qs]) for qs in combinations(design,3)),
          key=lambda mat:float(abs(mat.det()).lower()))
    if not abs(M.det())>0:
        raise ArithmeticError("singular opening")
    Z=M.solve(acb_mat([[1],[1],[1]])).entries()
    w=[(signal(t)*v-1)/u for t,u,v in zip(row[C.P.index(a)],C.U[a],Z)]
    B=(w[0]-w[1])/(C.U[a][0]-C.U[a][1])
    A=w[0]-C.U[a][0]*B
    ratios=[1/(v*signal(t)) for v,t in zip(Z,row[C.P.index(p)])]
    def ratio(j,packet):
        trial,ref=map(signal,packet)
        u=acb(a)**(-point(p,j))
        return ref/(trial*(1+u*(A+u*B)))
    return p,a,ratios,ratio


def rot(p,j,d,sign):
    return acb(0,point(p,j).imag*d*arb(p).log()/2).exp()*(1 if sign>0 else acb(0,-1))


def best(rows,n):
    if n==0:
        return []
    subset=max(combinations(range(len(rows)),n),key=lambda g:float(abs(arb_mat([rows[i] for i in g]).det()).lower()))
    M=arb_mat([rows[i] for i in subset])
    if not abs(M.det())>0:
        raise ArithmeticError("singular")
    return subset


def identify(p,R):
    choices=[]
    for d in range(2,17):
        for sign in (-1,1):
            rows=[]
            for j,v in enumerate(R):
                u=acb(p)**(-point(p,j))
                t=rot(p,j,d,sign)*v
                rows.append([(t*u).imag,(t*u).real,(t*u*u).imag,(t*u*u).real,-t.imag])
            if abs(arb_mat(rows).det())>0:
                continue
            indices=best([r[:4] for r in rows],4)
            x=arb_mat([rows[i][:4] for i in indices]).solve(arb_mat([[rows[i][4]] for i in indices])).entries()
            A,B=acb(*x[:2]),acb(*x[2:])
            if abs(B).contains(1) and not abs(A)>2:
                choices.append((d,sign,A,B))
    if len(choices)!=1:
        raise ArithmeticError("phase survivors "+str(len(choices)))
    return choices[0]


def choose(p,d,sign,n):
    ask=[]
    roots=[]
    def x(j):
        z=coord(p,j)
        return z+1/z
    for j in range(5):
        roots.append(x(j))
    def strength(j):
        z=coord(p,j)
        y=x(j)
        r=d//2
        h=(1+sign*z) if d%2 else (1 if sign>0 else z-1/z)
        return abs(z**r*h*prod(y-a for a in roots))
    gaps=[]
    while len(roots)<n:
        off=n-len(roots)>1
        grid=range(21,37) if off else range(5,21)
        i=max(grid,key=lambda j:float(strength(j).lower()))
        gap=strength(i)
        if not gap>0:
            raise ArithmeticError("no separation")
        gaps.append(float(gap.lower()))
        ask.append(i)
        roots.append(x(i))
        if off:
            roots.append(x(i).conjugate())
    if len(ask)>2:
        raise ArithmeticError("budget")
    return ask,gaps


def recover(p,d,sign,A,B,indices,R,n):
    rows=[]
    target=[]
    for j,v in zip(indices,R,strict=True):
        u=acb(p)**(-point(p,j))
        z=coord(p,j)
        t=v*(1+u*(A+u*B))-(1+sign*z**d)
        vec=[z**h+(sign*z**(d-h) if 2*h!=d else 0) for h in range(1,n+1)]
        if j<21:
            w=rot(p,j,d,sign)
            if not (w*t).imag.contains(0):
                raise ArithmeticError("phase")
            rows.append([(w*x).real for x in vec])
            target.append((w*t).real)
        else:
            rows.extend([[x.real for x in vec],[x.imag for x in vec]])
            target.extend([t.real,t.imag])
    subset=best(rows,n)
    sol=arb_mat([rows[i] for i in subset]).solve(arb_mat([[target[i]] for i in subset])).entries()
    if any(not sum(x*y for x,y in zip(line,sol)).overlaps(t) for line,t in zip(rows,target)):
        raise ArithmeticError("copies")
    cs=[arb(1)]+sol+[arb(0)]*(d-n)
    for h in range(n+1):
        cs[d-h]=sign*cs[h]
    return cs


def spatial(p,A,B,cs,raw):
    # Coefficients of C(z)/P(z/sqrt(p)). W(z)=y^(k/2) F(z).
    n=len(raw)
    alpha,beta=A/arb(p).sqrt(),B/p
    inv=[acb(1)]
    for j in range(1,n):
        inv.append(-alpha*inv[-1]-(beta*inv[-2] if j>=2 else 0))
    terms=[sum(c*inv[j-i] for i,c in enumerate(cs[:j+1])) for j in range(n)]
    y=arb(p**n)/32
    need(y>=16,"spatial tail")
    def apply(weights,norm):
        v=sum(x*signal(t) for x,t in zip(weights,raw,strict=True))
        tail=4*norm*(n+1)*y**6*(-6*y).exp()
        e=arb(0,tail.upper())
        return C.bounds(v+acb(e,e))
    return apply(terms,sum(map(abs,cs))),apply(inv,1)


def process(x):
    try:
        p,a,R,ratio=opening(x[0])
        out=dict(p=p,anchor=a,ask=[3,4])
        if len(x)==1:
            return out
        R.extend(ratio(j,raw) for j,raw in zip((3,4),x[1],strict=True))
        d,sign,A,B=identify(p,R)
        n=(d-1)//2+int(d%2==0 and sign>0)
        extra,gaps=choose(p,d,sign,n)
        out.update(d=d,sign=sign,local=[C.bounds(A),C.bounds(B)],dim=n,missing=max(0,n-5),ask=extra,strength=gaps)
        if len(x)==2:
            return out
        R.extend(ratio(j,raw) for j,raw in zip(extra,x[2],strict=True))
        cs=recover(p,d,sign,A,B,list(range(5))+extra,R,n)
        s=acb(arb("0.79"),arb("2.03"))
        u=acb(p)**(-s)
        z=u*arb(p).sqrt()
        forecast=sum(c*z**j for j,c in enumerate(cs))/(1+u*(A+B*u))
        stops=[h for h in range(12) if p**h<512]
        out.update(coeff=[C.bounds(acb(c))[0] for c in cs],ratio=C.bounds(forecast),ask=stops)
        if len(x)==3:
            return out
        out["wave"],out["base_only"]=spatial(p,A,B,cs,x[3])
        return out
    except (ArithmeticError,ZeroDivisionError) as err:
        return dict(reason=str(err),ask=[])


if __name__=="__main__":
    stage=sys.argv[1]
    replay="--check" in sys.argv
    names=["opening","phase","extra","space"]
    stages=["ask_phase","ask_extra","ask_space","prediction"]
    inputs=names[:stages.index(stage)+1]
    guard(inputs+([stage] if replay else []),stage)
    result=[process(x) for x in zip(*map(read,inputs),strict=True)]
    save(stage,result,replay)
    print(stage,len(result),sum("reason" in v for v in result))
