"""Forecast parity ambiguity from the even wave only, before sampling any new angular list.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from fractions import Fraction as Q
from itertools import combinations
from bound235 import pins,load
from companion241 import PLAN
from forecast240 import T,H,Y,AX,AY,OPTIONS
from common236 import feasible,overlap
from read235 import box,reverse
from read236 import P
from binding239 import parity
from peel227 import need,mode,save,encoded

SRC = (PLAN,"forecast241.py","companion241.json","companion241.py","forecast240.py",
       "bound235.py","bound235.json","bound236.json","low_cosine239.json","high_cosine239.json",
       "companion240.json","binding239.py","read235.py","read236.py","common236.py","peel227.py")
C = OPTIONS[7]["c"]
E = OPTIONS[7]["cap"]
# Multiply x coordinates by C, y and mixed readings by T. Work in exact ticks.
A,B = C*H,T*(Y+E)
L = A+B
I = range(3)


def triples(g):
    if g=="new":
        return combinations(range(22),3)
    need(g=="mixed","Group")
    return (t for t in combinations(range(86),3) if t[0]<64<=t[2])


def lifts(rows):
    v = []
    for r in rows:
        x,y = r["gaps"]
        v.extend(((x,y),(reverse(x),reverse(y))))
    need(all(-4*T<=a<=b<=4*T for row in v for a,b in row),"Invalid rectangle")
    return v


def pool(g):
    new = lifts(load("companion241.json")["rows"])
    if g=="new":
        return new
    return sum((lifts(load(s+".json")["rows"]) for s in
                ("low_cosine239","high_cosine239","companion240")),[])+new


def distances(missing):
    # K3,3 minus a perfect matching is an alternating six-cycle.
    def dist(i,j):
        if i==j:
            return 0
        if i//3==j//3:
            return 2
        return 3 if missing[min(i,j)]==max(i,j)-3 else 1
    return [[dist(i,j) for j in range(6)] for i in range(6)]


DISTS = [distances(m) for m in P]


def cone(domains,d,L=L):
    least = [max(u-L*d[i][j] for j,(u,_) in enumerate(domains)) for i in range(6)]
    if any(a>v for a,(_,v) in zip(least,domains,strict=True)):
        return None
    need(all(abs(a-b)<=L*d[i][j] for i,a in enumerate(least)
             for j,b in enumerate(least)),"Non-Lipschitz extension")
    return least


def domains(rows,u):
    # u sends y indices to pilot indices. When u[j]==j the two y terms cancel.
    x,y = zip(*rows)
    result = [(lo*C-A,hi*C+A) for lo,hi in x]
    for j,k in enumerate(u):
        lo,hi = (0,0) if j==k else (y[k][0]-y[j][1],y[k][1]-y[j][0])
        result.append((C*x[k][0]+T*lo-B,C*x[k][1]+T*hi+B))
    return result


def cycles(rows):
    for i,u in enumerate(P):
        bounds = domains(rows,u)
        for j,d in enumerate(DISTS):
            v = cone(bounds,d)
            if v is not None:
                yield [i,j,v]


def span(rows):
    return C*(max(x[0] for x,y in rows)-min(x[1] for x,y in rows))


def ideal(rows):
    # Double the ticks so that midpoints and the ideal pilot are exact.
    # Clip the independent coordinate reports to the known latent square.
    x,y = [list(map(sum,col)) for col in zip(*rows)]
    def interval(a,h):
        return max(-8*T,a-2*h),min(8*T,a+2*h)
    xs = [interval(v,H) for v in x]
    ys = [interval(v,Y) for v in y]
    ax = [interval(v,AX) for v in x]
    ay = [interval(v,AY) for v in y]
    z = [(C,C*a+T*b-2*E*T,C*a+T*b+2*E*T) for a,b in zip(x,y,strict=True)]
    # Each edge must also admit a common assignment of Alice's paired rows.
    def fits(i,j,k,t,rev):
        a,b = (reverse(ax[t]),reverse(ay[t])) if rev else (ax[t],ay[t])
        return feasible(overlap(xs[i],a),overlap(ys[j],b),[z[k]])
    graph = {(i,j,k,r):{t for t in I if fits(i,j,k,t,r)} for i in I for j in I
             for k in I for r in (False,True)}
    out = []
    for code,u in enumerate(P):
        links = [i for i,p in enumerate(P) if any(
            all(q[a] in graph[a,b,u[b],r] for a,b in enumerate(p))
            for r in (False,True) for q in P)]
        if not code:
            need(0 in links,"Lost ideal link")
        for i,j in combinations(links,2):
            if parity(i)==parity(j):
                out.append([code,i,j])
    return out


def forecast(g):
    rows = pool(g)
    result = {}
    n = 0
    for i,t in enumerate(triples(g)):
        n += 1
        r = [rows[k] for k in t]
        w = span(r)
        if w>2*(A+L):
            continue
        cones = list(cycles(r))
        point = ideal(r)
        x = sorted(sum(v)*C for v,y in r)
        neighbors = max(x[1]-x[0],x[2]-x[1])<=2*L
        need(not neighbors or any(u==0 for u,p,q in point),"Ideal neighbor mismatch")
        need(not point or cones,"Ideal escaped the envelope")
        result[i] = dict(triple=t,span=w,cycles=cones,ideal=point,neighbors=neighbors)
    f = {k:[i for i,r in result.items() if r[k]] for k in ("cycles","ideal","neighbors")}
    f["truth"] = [i for i,r in result.items() if any(u==0 for u,j,w in r["cycles"])]
    f["diameter"] = list(result)
    print(g,n,{k:len(v) for k,v in f.items()},f["ideal"],flush=True)
    return dict(n=n,alarms=f,details=result)


def run(write):
    need(A>B and AX*C>=B and AY>=Y,"Design")
    groups = {g:forecast(g) for g in ("new","mixed")}
    save("forecast241.json",encoded(dict(inputs=pins(*SRC),groups=groups,limits=[A,B,L],
         clean=str(Q(2*(A+L),C*T)),measured=str(Q(2*L,C*T)))),write)


if __name__=="__main__":
    run(mode())
