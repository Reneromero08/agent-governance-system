"""Check the continuous central band by exhaustive raw fault pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit281.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish two reachable directions from a shared coefficient fault
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves mixture evidence on known coefficient intervals
"""
from fractions import Fraction as Q
from itertools import combinations,product
from pathlib import Path
import json

from infer279 import check, pin, save
from verify280 import S, NEW

# This checker builds its own rows from integer Gaussian arithmetic.
P = [(2,1),(3,2),(4,1)]
W = [(2,1),(3,1),(3,2),(4,1),(4,2),(4,3),(5,1),(5,2),(5,3)]
E = 10**12


def terms(p,m):
    a,b = p
    x,y = m
    n = a*a+b*b
    for t in (1,-1):
        yield t,tuple(sorted((abs(x*a-t*y*b),abs(y*a+t*x*b)),reverse=True))
        u,v = abs(x*a+t*y*b),abs(y*a-t*x*b)
        if u%n==v%n==0:
            yield t,tuple(sorted((u//n,v//n),reverse=True))


def data():
    rows = {}
    layout = [list(terms(p,m)) for p,m in product(P,W)]
    for path in NEW:
        shard = json.loads(Path(path).read_bytes())
        for r in shard["rows"]:
            d = dict(zip(map(tuple,shard["targets"]),r["coeff"],strict=True))
            d[(1,0)] = [S,S]
            def bounds(cell):
                check(len({k for _,k in cell})==len(cell),"reused in cell")
                return tuple(sum(t*d[k][end if t>0 else 1-end] for t,k in cell)
                             +(2*end-1)*len(cell)*2*E for end in (0,1))
            rows[r["id"]] = [bounds(cell) for cell in layout]
    return layout,rows


def hull(x,y):
    products = [u*v for u in x for v in y]
    return min(products),max(products)


def certify(u,v,indices):
    a,b,c,d = indices
    def bounds(s,t):
        # Independent lower and upper product endpoints.
        xy = hull(s[a],t[d])
        zw = hull(s[b],t[c])
        return xy[0]-zw[1],xy[1]-zw[0]
    # The three Bernstein coefficients, with the middle doubled.
    left,right = bounds(u,u),bounds(v,v)
    mid = tuple(map(sum,zip(bounds(u,v),bounds(v,u),strict=True)))
    return min(left[0],mid[0],right[0])>0 or max(left[1],mid[1],right[1])<0


def control():
    # Rank-one components with three observed row and column coordinates.
    u,v = (1,2,4),(1,-1,3)
    s,t = (2,1,-2),(3,2,1)
    def channel(x,y,z,w,weight):
        return [[(1-weight)*a*b+weight*c*d for b,d in zip(y,w)] for a,c in zip(x,z)]
    def areas(X):
        return [X[i][a]*X[j][b]-X[i][b]*X[j][a]
                for i,j in combinations(range(3),2) for a,b in combinations(range(3),2)]
    def exterior(x,y):
        return [x[i]*y[j]-x[j]*y[i] for i,j in combinations(range(3),2)]
    bivector = [a*b for a,b in product(exterior(u,s),exterior(v,t))]
    check(any(bivector),"nonzero wedge")
    for w in [Q(1,100),Q(1,4),Q(1,2),Q(3,4),Q(99,100)]:
        mix = channel(u,v,s,t,w)
        check(areas(mix)==[w*(1-w)*a for a in bivector],"weight factor")
        check(not any(areas(channel(u,v,u,t,w))),"shared response")
        single = channel(u,v,s,t,0)
        leak = [[(1-w)*single[i][j]+w*s[i]*t[j] for j in range(3)] for i in range(3)]
        check(leak==mix,"coherent crosstalk")
    return bivector


def run():
    cert = json.loads(Path("score281.json").read_bytes())
    layout,rows = data()
    cells = [(9*i+x,9*i+y,9*j+x,9*j+y)
             for i,j in combinations(range(3),2) for x,y in combinations(range(9),2)]
    raw = list(map(tuple,cert["slots"]))
    check(len(raw)==len(set(raw))==46 and len(cells)==108,"geometry")
    sets = [{k for idx in m for _,k in layout[idx]} for m in cells]
    masks = [sum(1<<raw.index(k) for k in cell) for cell in sets]
    check(masks==[int(m,16) for m in cert["footprints"]],"fault sharing")
    safe = [sum(1<<j for j,f in enumerate(sets) if k not in f) for k in raw]
    survivors = [a&b for a,b in combinations(safe,2)]
    counts = []
    for line,(i,j) in zip(cert["pairs"],combinations(range(76),2),strict=True):
        check([i,j]==line["pair"],"coverage")
        def endpoint(x,y):
            return [(3*a+c,3*b+d) for (a,b),(c,d) in zip(x,y,strict=True)]
        left,right = endpoint(rows[i],rows[j]),endpoint(rows[j],rows[i])
        mask = sum(1<<n for n,m in enumerate(cells) if certify(left,right,m))
        minimum = min((mask&s).bit_count() for s in survivors)
        check(minimum>0 and line["quarter"]==3,"uncovered central case")
        counts.append((minimum,i,j))
    check(len(cert["faults"])==76*46 and all(n>0 for _,_,n in cert["faults"]),"injection")
    return dict(inputs={f:pin(f) for f in [*NEW,"score281.json","audit281.py"]},
                pairs=len(counts),fault_sets=len(survivors),tests=len(counts)*len(survivors),
                least=min(counts),wedge=control())


if __name__=="__main__":
    d = run()
    print({k:v for k,v in d.items() if k!="inputs"})
    save("audit281.json",d)
