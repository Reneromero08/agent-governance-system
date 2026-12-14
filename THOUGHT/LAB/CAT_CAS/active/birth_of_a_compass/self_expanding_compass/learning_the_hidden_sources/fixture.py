"""Pre-generate measurement banks and an exogenous source sequence. No controller or policy inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from functools import lru_cache
from itertools import combinations
from math import comb
from random import Random

import networkx as nx

from apparatus import LIMIT,START,TEST,ORDERS,order,ident,check


def mix(columns,width,rng):
    basis = [1<<i for i in range(width)]
    for _ in range(width*10):
        a,b = rng.sample(range(width),2)
        basis[a] ^= basis[b]
    return [sum_xor(basis,j) for j in columns]


def sum_xor(columns,mask):
    total = 0
    while mask:
        low = mask & -mask
        total ^= columns[low.bit_length()-1]
        mask ^= low
    return total


def binary(rng,m,k):
    # One dependency per disjoint block of at least eleven. Every
    # nonzero kernel word is a union of complete blocks.
    blocks = m//11
    width = m-blocks
    columns = [1<<j for j in range(width)]
    for a in range(blocks):
        columns.append(sum(columns[j] for j in range(a,width,blocks)))
    rng.shuffle(columns)
    banks = mix(columns,width,rng)
    pool = []
    for label in range(k):
        group = range(label*m//k,(label+1)*m//k)
        group = list(group)
        while len(group)<6:
            group.append((group[-1]+1)%m)
        source = []
        for j in range(48):
            loc = rng.sample(group if j<40 else range(m),5)
            source.append(sum(1<<t for t in loc))
        pool.append(source)
    return banks,pool


def routes(rng,scale,k):
    # Independent graph construction. Order physical edges by distance
    # from a random root and group genuine five-edge routes spatially.
    check(nx.__version__=="3.6.1","Unexpected topology library")
    g0,factor = (nx.cubical_graph(),3) if scale==0 else (nx.petersen_graph(),4)
    g = nx.Graph()
    fresh = len(g0)
    for a,b in g0.edges:
        nx.add_path(g,[a,*range(fresh,fresh+factor-1),b])
        fresh += factor-1
    check(nx.girth(g)>10,"A five-edge path may be ambiguous")
    d = nx.single_source_shortest_path_length(g,rng.randrange(len(g)))
    edges = sorted(g.edges,key=lambda e:(d[e[0]]+d[e[1]],rng.random()))
    addresses = {frozenset(e):i for i,e in enumerate(edges)}
    banks = mix([(1<<a)|(1<<b) for a,b in edges],len(g),rng)
    paths = []
    for a in g:
        for b,path in nx.single_source_shortest_path(g,a,cutoff=5).items():
            if a<b and len(path)==6:
                taps = sum(1<<addresses[frozenset(e)] for e in zip(path,path[1:]))
                paths.append((sum(d[t] for t in path),rng.random(),taps))
    ordered = [z for _,_,z in sorted(paths)]
    return banks,[ordered[i*len(paths)//k:(i+1)*len(paths)//k] for i in range(k)]


@lru_cache(None)
def catalogue(m):
    x,y = comb(m,2),comb(m,3)
    i,j = 3*x//5,y//7
    left,right = {},{}
    for idx,(a,b) in enumerate(ORDERS):
        for dest,size,mode,n,seed in ((left,2,a,i,0),(right,3,b,j,0x7f4a7c15)):
            for z in order(m,size,mode,n,seed):
                mask = sum(1<<t for t in z)
                dest[mask] = dest.get(mask,0)|(1<<idx)
    return left,right,i,j


def responses(m,target):
    # Invert the subset streams. Exactly ten complementary splits
    # can hit a unique five-tap answer.
    L,R,_,_ = catalogue(m)
    taps = [1<<j for j in range(m) if (target>>j)&1]
    check(len(taps)==5,"Bad target")
    out = 0
    for a,b in combinations(taps,2):
        out |= L.get(a|b,0)&R.get(target^(a|b),0)
    return out


def world(domain,scale,kind,number,development=False):
    seed = (9103258 if development else 8110210)+scale*20000+number+(
        10000 if domain=="network" else 0)+1000*("stable","redraw","shock","blind").index(kind)
    rng = Random(seed)
    k = 2+number%3
    if development:
        check(domain=="binary","Graph leak")
        bank,pools = binary(rng,22+2*(number%5),k)
    elif domain=="network":
        bank,pools = routes(rng,scale,k)
    else:
        bank,pools = binary(rng,24 if not scale else 48,k)
    if kind=="blind":
        pools = [pools[0][:] for _ in range(k)]
    # The source never sees a chosen order. Independent redraw is
    # implemented by resampling the state, allowing the same one again.
    delay = (24,56,112,200)[(number//3)%4]
    state = rng.randrange(k)
    targets,labels = [],[]
    for step in range(LIMIT):
        current = delay
        if kind=="shock" and step>=START+TEST//2:
            current = 1
        if kind=="redraw" or rng.randrange(current)==0:
            state = rng.randrange(k)
        labels.append(state)
        targets.append(rng.choice(pools[state]))
    m = len(bank)
    unique = sorted(set().union(*pools))
    mapping = {x:responses(m,x) for x in unique}
    # Truth available to the scoring side only.
    rows = [mapping[x] for x in targets]
    return dict(bank=bank,pools=pools,state=labels,placements=targets,mapping=mapping,
                seed=seed,rows=rows,stamp=ident([bank,pools,labels,targets]))


def draws(c):
    check(c in (0,1),"Wrong cohort")
    out = [(domain,c,kind,i) for domain in ("binary","network") for kind,n in
           (("stable",12),("redraw",4),("shock",2),("blind",2)) for i in range(n)]
    Random(332074+c).shuffle(out)
    return out
