"""Check signed capacity, residual implications and their complete solution family.

FRAME: readout
OFF-FRAME: independent scalar scoring and exhaustive calibration only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
from collections import defaultdict

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from wiring import require


def reachable(seeds,adj):
    seen = set(seeds)
    fringe = list(seen)
    while fringe:
        for dst in adj[fringe.pop()]:
            if dst not in seen:
                seen.add(dst)
                fringe.append(dst)
    return seen


def binary(nodes):
    return sum(1<<int(i) for i in nodes)


def independent(g,sites):
    n,bmap,edges = g
    left = {bmap[j] for j in sites}
    right = set(bmap.values())-left
    cap = sum(c for _,_,c in edges)+1
    arcs = [(a,b,c) for u,v,c in edges for a,b in ((u,v),(v,u))]
    arcs.extend((n,i,cap) for i in left)
    arcs.extend((i,n+1,cap) for i in right)
    a,b,c = zip(*arcs,strict=True)
    m = csr_matrix((c,(a,b)),shape=(n+2,n+2),dtype="int64")
    result = maximum_flow(m,n,n+1,method="dinic")
    residual = (m-result.flow).tocoo()
    fwd,rev = defaultdict(set),defaultdict(set)
    for i,j,x in zip(residual.row.tolist(),residual.col.tolist(),residual.data.tolist(),strict=True):
        require(x>=0,"Negative capacity")
        if x:
            fwd[i].add(j)
            rev[j].add(i)
    fixed = reachable([n],fwd)-{n}
    banned = reachable([n+1],rev)-{n+1}
    require(n+1 not in fixed and n not in banned and not fixed&banned,"Open residual")
    free = set(range(n))-fixed-banned
    relations = tuple(binary(reachable([i],fwd)&free) for i in sorted(free))
    return int(result.flow_value),(binary(fixed),binary(fixed|free),relations)


def verify_flow(g,sites,row):
    n,bmap,edges = g
    left = {bmap[j] for j in sites}
    right = set(bmap.values())-left
    divergence = [0]*n
    pos,neg = [int(z,16) for z in row["flow"]]
    require(0<=pos<1<<len(edges) and 0<=neg<1<<len(edges) and pos&neg==0,"Bad edge")
    for i,(u,v,c) in enumerate(edges):
        x = (pos>>i&1)-(neg>>i&1)
        require(abs(x)<=c,"Capacity")
        divergence[u] += x
        divergence[v] -= x
    for i,x in enumerate(divergence):
        require(x==0 or i in left and x>0 or i in right and x<0,"Bad divergence")
    flux = sum(divergence[i] for i in left)
    require(row["pins"] is not None,"No witness")
    for pin in row["pins"]:
        x = int(pin,16)
        require(0<=x<1<<n and (binary(left)&x)==binary(left) and not binary(right)&x,"Bad pin")
        cut = sum(c for u,v,c in edges if (x>>u ^ x>>v)&1)
        require(cut==flux,"Nonzero slack")
    return flux
