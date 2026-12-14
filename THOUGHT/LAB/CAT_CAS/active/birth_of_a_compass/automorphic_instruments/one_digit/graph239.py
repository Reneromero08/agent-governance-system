"""Track conflict graphs as Picard candidates arrive. Report loops explicitly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh graph239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations
from binding239 import alternatives
from bound235 import load,pins
from read239 import CODE,rivals,RUNS,P
from wave239 import triples
from peel227 import need,save,encoded,mode

FILES = ("low_read239.json","high_read239.json","graph239.py","binding239.py","read239.py",
         "colour238.py","colour238.json","wave239.py","TRANSFER_PLAN239.md")


def maximum(adj):
    best = ()
    def visit(path,free):
        nonlocal best
        if len(path)>len(best):
            best = path
        while len(path)+len(free)>len(best):
            v = max(free,key=lambda w:(len(adj[w]&free),w))
            free.remove(v)
            visit(path+(v,),free & adj[v])
    visit((),set(adj))
    return sorted(best)


def color(adj,clique):
    def extend(d,k):
        if len(d)==len(adj):
            return d
        def seen(u):
            return {d[v] for v in adj[u] if v in d}
        w = max(set(adj)-d.keys(),key=lambda u:(len(seen(u)),len(adj[u]),u))
        # Unused color names are interchangeable.
        for c in sorted(set(range(min(max(d.values())+2,k)))-seen(w)):
            winner = extend({**d,w:c},k)
            if winner:
                return winner
    for k in range(len(clique),len(adj)+1):
        table = extend({v:i for i,v in enumerate(clique)},k)
        if table:
            need(all(table[u]!=table[v] for u in adj for v in adj[u]),"Color conflict")
            return table
    raise ValueError("No simple coloring")


def index(u):
    return 6*u[0]+u[1]


def report(edges,n,online=None):
    adj = {v:set() for v in range(n)}
    loops = []
    for u,v in sorted(edges):
        if u==v:
            loops.append(v)
        else:
            adj[u].add(v)
            adj[v].add(u)
    clique = maximum(adj)
    table = color(adj,clique)
    q = len(set(table.values()))
    info = dict(edges=len(edges),loops=loops,clique=clique,colors=[table[i] for i in range(n)],
                simple_chi=q,chi=None if loops else q)
    if online is not None:
        for u in sorted({v for e in edges for v in e}):
            if u not in online:
                used = {online[v] for v in adj[u] if v in online}
                online[u] = min(set(range(n))-used)
        info.update(online=[online.get(v) for v in range(n)],
                    online_bad=sum(online[u]==online[v] for u,v in edges),
                    frozen_bad=sum(CODE[u//6]==CODE[v//6] for u,v in edges))
    return info


def old(key):
    def relabel(i):
        return P.index(tuple(2-j for j in reversed(P[i]))) if RUNS[key][1] else i
    def encode(v):
        return index(tuple(map(relabel,v)))
    h = "stress" if RUNS[key][0] else "nominal"
    return {tuple(sorted((encode(u),encode(v)))) for u,v,_ in load("colour238.json")["stats"][h]["edges"]}


def stream(records,key):
    edges = old(key)
    online = {v:CODE[v//6] for e in edges for v in e}
    stages = [dict(source="old",rank=report(edges,36,online))]
    local = {}
    direct = set()
    for group,data in records.items():
        first,links = {},set()
        ordered = list(triples())
        for level in range(1,9):
            for i,(r,t) in enumerate(zip(data[key],triples(),strict=True)):
                if 1+t[-1]//2!=level:
                    continue
                d = alternatives(r)
                links.update(combinations(sorted(d),2))
                for u,v in rivals(d):
                    first.setdefault((index(u),index(v)),i)
            direct.update(links)
            edges.update(first)
            stages.append(dict(source=group,level=level,rank=report(edges,36,online),
                               direct=report(direct,6)))
        alone = report(set(first),36)
        bad = [(1+ordered[i][-1]//2,i,u,v) for (u,v),i in first.items()
               if CODE[u//6]==CODE[v//6]]
        local[group] = dict(rank=alone,direct=report(links,6),first=min(bad,default=None),
                            witnesses=sorted([u,v,i] for (u,v),i in first.items()))
    return dict(stages=stages,local=local)


def run(write):
    records = {g:load(g+"_read239.json")["cases"] for g in ("low","high")}
    results = {k:stream(records,k) for k in RUNS}
    for h in results["nominal"]["stages"]:
        d = h["rank"]
        print(h["source"],h.get("level",0),d["edges"],len(d["loops"]),len(d["clique"]),
              d["simple_chi"],d["frozen_bad"],d["online_bad"])
    save("graph239.json",encoded(dict(inputs=pins(*FILES),results=results)),write)


if __name__=="__main__":
    run(mode())
