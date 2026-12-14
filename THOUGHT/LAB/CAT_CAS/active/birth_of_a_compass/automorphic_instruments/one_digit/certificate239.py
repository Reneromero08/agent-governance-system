"""Extract two small exact integer certificates and audit the two-recorder costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh certificate239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations,product
from collections import Counter

from binding239 import alternatives,xmap
from bound235 import pins,load
from pairs239 import raw,mixed
from read236 import UNIT,axes,zlist
from read239 import P
from wave239 import PAID,triples
from graph239 import report
from peel227 import save,mode,need,encoded

SRC = ("certificate239.py","binding239.py","read239.py","pairs239.py","graph239.py",
       "wave239.py","bound235.json","bound236.json","low_read239.json","high_read239.json",
       "low_wave239.json","high_wave239.json","mix239.json","low_binding239.json",
       "high_binding239.json","pairs239.json")
FOUR = (0,1,2,3,3,0)


def lean_tables():
    # Ordered by x midpoint for Alice. Both mixed lists are sorted separately.
    readers,ds = load("bound235.json")["readers"],load("bound236.json")["options"]
    def table(t,xs,ys):
        pool = raw()
        rows = [pool[i] for i in t]
        a,b = axes([r[:8] for r in rows],readers[0],False)
        x,y = axes([r[8:16] for r in rows],readers[1],False)
        order = sorted(range(3),key=lambda i:sum(a[i]))
        z = [sorted(v//UNIT for v in zlist([r[16+2*k:18+2*k] for r in rows],ds[j],False))
             for k,j in enumerate(PAID)]
        need(all(len(set(map(sum,w)))==3 for w in (a,x,y)) and
             all(len(set(w))==3 for w in z),"Ranks")
        data = [xs,ys,sorted(x,key=sum),sorted(y,key=sum),
                [a[i] for i in order],[b[i] for i in order],*z]
        def lit(v):
            if isinstance(v,tuple):
                return "("+",".join(map(str,v))+")"
            return "("+str(v)+")" if v<0 else str(v)
        def triple(v):
            return "at3 "+" ".join(map(lit,v))
        return ",\n   ".join(map(triple,data))
    low = table(list(triples())[74],[-2530,-2380,3415],[770,780,810])
    cross = table(mixed()[2603],[2270,2340,2345],[50,92,1120])
    c,d = (ds[j] for j in PAID)
    return (f"def slopes : Int \u00d7 Int := ({c['c']},{d['c']})\n"
            f"def errors : Int \u00d7 Int := ({c['cap']},{d['cap']})\n"
            f"def low : Data :=\n  \u27e8{low}\u27e9\n"
            f"def cross : Data :=\n  \u27e8{cross}\u27e9")


def edges(r):
    # y recorder sends the exact first mixed permutation. What pairs of x
    # permutations can still name distinct links? Check all feasible records.
    links = alternatives(r)
    for (i,a),(j,b) in combinations(links.items(),2):
        for (u,_),(v,_) in product(a,b):
            if u==v:
                yield tuple(sorted((xmap(i,u),xmap(j,u))))


def audit():
    mix = load("mix239.json")
    groups = {g:load(g+"_read239.json")["cases"] for g in ("low","high")}
    groups["mix"] = {k:list(rs.values()) for k,rs in mix["detail"].items()}
    graphs = {}
    union = set()
    total = 0
    for g,data in groups.items():
        graphs[g] = {}
        for k,rows in data.items():
            e = {p for r in rows for p in edges(r)}
            need(all(FOUR[i]!=FOUR[j] for i,j in e),"Four-symbol collision")
            graphs[g][k] = dict(graph=report(e,6),edges=sorted(e))
            union.update(e)
            total += 3840 if g=="mix" else len(rows)
    # These two measured histories alone force the respective message counts.
    l = alternatives(groups["low"]["nominal"][74])
    c = alternatives(mix["detail"]["nominal"]["2603"])
    need(all((P.index(tuple(p.index(j) for j in range(3))),)*2 in l[i]
             for i,p in enumerate(P)) and all((0,0) in c[i] for i in range(4)),
         "Missing rectangular witnesses")
    failed = mix["results"]["nominal"]["totals"]["scores"]["split"]["failures"]
    def inspect(k):
        pairs = load("pairs239.json")["results"][k]["swaps"]
        covered = Counter(sum({i,j}<=set(t) for i,j,_,_ in pairs) for t in mixed())
        twice = [n for n,t in enumerate(mixed()) if sum({i,j}<=set(t) for i,j,_,_ in pairs)>1]
        return dict(counts=dict(covered),overlap=twice,
                    failures=mix["results"][k]["totals"]["scores"]["split"]["failures"])
    print("cases",total,"edges",sorted(union),"mixed parity misses",failed)
    return dict(inputs=pins(*SRC),graphs=graphs,union=sorted(union),count=total,
                repairs=FOUR,diagnostics={k:inspect(k) for k in mix["results"]},
                examples=[list(triples())[74],mixed()[2603]],lean_tables=lean_tables())


if __name__=="__main__":
    write = mode()
    save("certificate239.json",encoded(audit()),write)
