"""Only anonymous ranks and requested responses enter the reader.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from itertools import combinations
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *


def infer(cols,fold=True):
    n=len(cols[0])
    def lift(c):
        m=max(c)+1
        if n%m or any(c.count(i)!=n//m for i in range(m)):
            return None
        def angle(j):
            return ((j+1)//2 if j%2 else -j//2) if fold else j
        return tuple((angle(j)-angle(c[0]))%m*(n//m) for j in c)
    axes=[lift(c) for c in cols]
    if None in axes:
        return None
    rows=list(zip(*axes))
    lookup={x:i for i,x in enumerate(rows)}
    if len(lookup)!=n:
        return None
    def plus(x,y):
        return tuple((a+b)%n for a,b in zip(x,y))
    tab=[[lookup.get(plus(x,y),-1) for y in rows] for x in rows]
    if min(map(min,tab))<0:
        return None
    # Generate the dual by pointwise products of normalized rank characters.
    dual={(0,)*n}
    for v in axes:
        if v not in dual:
            queue=list(dual)
            while queue:
                y=plus(queue.pop(),v)
                if y not in dual:
                    dual.add(y)
                    queue.append(y)
    need(len(dual)==n,"incomplete dual")
    def spans(js):
        return all(any(a[j] for j in js) for a in dual if any(a))
    gs=next(js for d in range(1,n) for js in combinations(range(1,n),d) if spans(js))
    return dict(table=tab,first=[0,*gs],plain=spans(range(1,1+len(gs))),
                modes=[list(a) for a in sorted(dual) if a<=tuple(-i%n for i in a)])


def learn():
    guard(["ranks"],"laws")
    rng=random.Random(9703)
    out=[]
    for bank in load("ranks"):
        t=infer(bank["cols"])
        need(t is not None,"missing group")
        broken=[rng.sample(c,len(c)) for c in bank["cols"]]
        def compare(k):
            return "reject" if k is None else "same" if k["table"]==t["table"] else "other"
        t.update(raw=compare(infer(bank["cols"],False)),shuffled=compare(infer(broken)))
        out.append(t)
    save("laws",out)


@lru_cache(None)
def circle(n):
    return [(2*R.pi()*k/n).sin_cos() for k in range(n)]


def fits(law,js,vals):
    n=len(law["table"])
    u=circle(n)
    digits=vals
    vals=[R(j)/10**14 for j in digits]
    a=box(vals[0],R("5.01e-15"))
    for v in law["modes"]:
        # Equal images give equal readings. The reverse uses the genericity promise.
        if any((v[i]==v[j])!=(x==y)
               for (i,x),(j,y) in combinations(zip(js,digits),2)):
            continue
        if not any(v):
            yield [a]*n
            continue
        k=next(t for t,i in enumerate(js) if v[i])
        s,c=u[v[js[k]]]
        b=(box(vals[k],R("5.01e-15"))-a*c)/s
        pred=[a*u[j][1]+b*u[j][0] for j in v]
        if all(pred[j].overlaps(box(x,R("5.01e-15"))) for j,x in zip(js,vals)):
            yield pred


def forecast(final):
    guard(["laws","initial"]+(["extra","questions"] if final else []),
          "forecasts" if final else "questions")
    if final:
        queries=load("questions")
        answers=load("extra")
    out=[]
    for k,(t,packet) in enumerate(zip(load("laws"),load("initial"),strict=True)):
        row=[]
        for col,ys in enumerate(packet):
            js=t["first"][:]
            if final:
                q=queries[k][col]["next"]
                if q is not None:
                    js.append(q)
                    ys=ys+[answers[k][col]]
            paths=list(fits(t,js,ys))
            need(paths,"no mode")
            if final:
                need(len(paths)==1,"unresolved")
                row.append([pack(x) for x in paths[0]])
            else:
                j=None
                if len(paths)>1:
                    g=next(g for g,y in zip(js,ys) if y!=ys[0])
                    j=t["table"][g].index(0)
                    need(j not in js,"bad pivot")
                row.append(dict(next=j,count=len(paths),
                                contenders=[] if j is None else [pack(x[j]) for x in paths]))
        out.append(row)
    save("forecasts" if final else "questions",out)


if __name__=="__main__":
    step=sys.argv[1]
    if step=="learn":
        learn()
    elif step=="ask":
        forecast(False)
    elif step=="finish":
        forecast(True)
    else:
        raise ValueError(step)
