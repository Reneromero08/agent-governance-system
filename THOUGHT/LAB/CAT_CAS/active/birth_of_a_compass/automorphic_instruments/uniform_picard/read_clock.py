"""Projected angular slabs covering every frequency in a closed interval.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_compass").resolve()))
from core import *
from flint import arb_mat as Mat
from functools import lru_cache
from random import Random
ctx.prec=160
TIMES=[R(7)*(2*j-15)/20 for j in range(16)]
DEPTH=13
END=1<<DEPTH


def vector(row):
    need(len(row)==16,"sites")
    return [(i,C(0,-R.pi()*a/U).exp(),R.pi()*h/U)
            for i,(a,h) in enumerate(row) if 2*h<U]


def ball(e):
    return R(0,e.upper())


@lru_cache(maxsize=4096)
def nodes(fstr):
    return [C(0,-t*R(fstr)).exp() for t in TIMES]


def outer(rows,f):
    # Reparse a ball guaranteed to enclose the midpoint. The exact exp at
    # that midpoint is therefore in every interval matrix entry.
    z=nodes(f.mid().str(48,more=True))
    shifts=[abs(TIMES[i])*f.rad() for i,d,e in rows]
    A=C(ball(R(2)),ball(R(2)))
    B=C(ball(R(1)),ball(R(1)))
    if len(rows)<4:
        return A,B
    W=[]
    data=[]
    for (i,d,e),s in zip(rows,shifts,strict=True):
        w=1/(e+s+R("0.000001"))
        a=d*z[i]
        b=a*z[i]
        W.append([w*v for v in (a.imag,a.real,b.imag,b.real)])
        data.append((z[i],d,e,s,w))
    M=Mat(W)
    try:
        left=(M.transpose()*M).solve(M.transpose())
    except ZeroDivisionError:
        return A,B
    for _ in range(5):
        y=[]
        aa=min(R(2),abs(A).upper())
        bb=min(R(1),abs(B).upper())
        for x,d,e,s,w in data:
            P=1+x*(A+x*B)
            # Phase rotation costs e*|P(center)|. Frequency motion costs
            # s*(|A|+2|B|) by the chord inequality, at the true line.
            err=e*min(1+aa+bb,abs(P).upper())+s*(aa+2*bb)
            if abs((d*P).imag)>err:
                return None
            y.append([w*(-d.imag+ball(err))])
        v=left*Mat(y)
        parts=[A.real,A.imag,B.real,B.imag]
        if any(not u.overlaps(v[j,0]) for j,u in enumerate(parts)):
            return None
        p=[u.intersection(v[j,0]) for j,u in enumerate(parts)]
        A,B=C(*p[:2]),C(*p[2:])
        if abs(A)>2 or abs(B)>1:
            return None
    return A,B


def edge(n):
    return (R(34)+R(174)*n/END)/100


def search(rows):
    runs=[]
    visited=0
    def visit(i,j):
        nonlocal visited
        visited+=1
        if outer(rows,edge(i).union(edge(j))) is None:
            return
        if j-i==1:
            if runs and runs[-1][1]==i:
                runs[-1][1]=j
            else:
                runs.append([i,j])
            return
        m=(i+j)//2
        visit(i,m)
        visit(m,j)
    visit(0,END)
    return runs,visited


def forecast(coeff,f):
    a,b=coeff
    values=[]
    for t in ("-7.11","6.12","9.43"):
        z=C(0,-R(t)*f).exp()
        y=1+z*(a+z*b)
        values.append([x.str(38,more=True) for x in (y.real,y.imag)])
    return dict(box=[x.str(38,more=True) for x in (a.real,a.imag,b.real,b.imag)],predicted=values)


def infer(row):
    if all(intersects(z,[0,0]) for z in row):
        return dict(intact=True)
    r=vector(row)
    cover,n=search(r)
    integers=[]
    direct={}
    for q in range(2,65):
        f=R(q).log()/2
        if any(edge(i).union(edge(j)).overlaps(f) for i,j in cover):
            integers.append(q)
        c=outer(r,f)
        if c is not None:
            direct[str(q)]=forecast(c,f)
    return dict(intact=False,usable=len(r),visits=n,cover=cover,integers=integers,direct=direct)


if __name__=="__main__":
    guard(["blind"],"forecast")
    need(R(64).log()/2<edge(END) and R(2).log()/2>edge(0)
         and R(".7")*R(64).log()<R.pi(),"domain")
    result=[]
    for j,row in enumerate(load("blind")):
        control=row[:]
        Random(20261222).shuffle(control)
        x,y=infer(row),infer(control)
        result.append([x,y])
        print(j,x.get("visits"),len(x.get("integers",[])),len(x.get("direct",{})),
              len(y.get("direct",{})),flush=True)
    save("forecast",result)
