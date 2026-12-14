"""Check the cost of an anonymous rank-matching message on the reused Picard data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh colour238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations,product
from flint import ctx

from ask238 import prefix_only
from bound235 import load,pins
from grade236 import shuffle
from predict238 import P,components,mask,decode
from review238 import band
from peel227 import need,save,mode,encoded

SRC = ("colour238.py","pilot238.json","parity238.json","bound235.json","bound236.json",
       "grade236.py","ask238.py","predict238.py","review238.py")
CODE = (0,1,2,1,2,0)


def ranks(values):
    need(len(set(values))==3,"Tied ranks")
    return sorted(range(3),key=values.__getitem__)


def maps(base,paid,worlds,ds):
    # Sort y packets by their interval midpoint and both projections by reading.
    # A vertex is the pair of permutations from y ranks to projection ranks.
    order = ranks([sum(b) for b in base[2]])
    table = {}
    for key,r in worlds:
        choices = []
        for n,(j,z) in enumerate(paid):
            v = [band(ds[j],t) for t in z]
            idx = ranks(z)
            links = []
            for p in P:
                if all(row[1][n]==v[t] for row,t in zip(r,p,strict=True)):
                    links.append(P.index(tuple(idx.index(p[P[key[1]].index(a)]) for a in order)))
            need(len(links)==1,"Ambiguous report rank")
            choices.append(links[0])
        table.setdefault(key[1],set()).add(tuple(choices))
    return table


def true_map(i,base,paid):
    y = shuffle("picard"+str(i)+".y")
    order = [y[t] for t in ranks([sum(b) for b in base[2]])]
    actual = []
    for j,z in paid:
        perm = shuffle("picard"+str(i)+".z"+str(j))
        obs = [perm[t] for t in ranks(z)]
        actual.append(P.index(tuple(obs.index(v) for v in order)))
    x = shuffle("picard"+str(i)+".x")
    return P.index(tuple(y.index(r) for r in x)),tuple(actual)


def evaluate(rows,stress):
    readers,ds = load("bound235.json")["readers"],load("bound236.json")["options"]
    witnesses = {}
    repaired,unresolved = [],[]
    for i,row in enumerate(rows):
        b,paid = prefix_only(row,readers,ds,(0,5),stress,False)
        w = list(components(b,paid,ds))
        if decode(mask(key for key,r in w),"link"):
            continue
        links = maps(b,paid,w,ds)
        key,actual = true_map(i,b,paid)
        need(actual in links[key],"Actual mapping absent")
        resolved = True
        for x,y in combinations(links.values(),2):
            for u,v in product(x,y):
                pair = tuple(sorted((u,v)))
                witnesses.setdefault(pair,i)
                resolved &= CODE[u[0]]!=CODE[v[0]]
        (repaired if resolved else unresolved).append(i)
    return dict(repaired=repaired,unresolved=unresolved,
                edges=[[u,v,i] for (u,v),i in sorted(witnesses.items())])


def run(write):
    ctx.threads,ctx.prec = 1,192
    rows = load("pilot238.json")["rows"]["picard"]
    stats = {k:evaluate(rows,k=="stress") for k in ("nominal","stress")}
    h = stats["nominal"]
    graph = {(u,v) for u,v,i in h["edges"]}
    triple = [(0,0),(1,1),(2,4)]
    need(set(combinations(triple,2))<=graph and
         all(CODE[u[0]]!=CODE[v[0]] for u,v in graph),"Three symbols")
    for k,d in stats.items():
        print(k,len(d["repaired"]),len(d["unresolved"]),len(d["edges"]))
    save("colour238.json",encoded(dict(inputs=pins(*SRC),code=CODE,triangle=triple,stats=stats)),write)


if __name__=="__main__":
    run(mode())
