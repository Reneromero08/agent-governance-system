"""One sensor interface for policy rehearsal and transfer. No file access.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random


ROOT = tuple(range(7))
PEOPLE = tuple(range(24))
MODES = ('live','greedy','left','reserve','random_order','empirical','reset','first','second')


def visible(signals, group, edges):
    bounds = (-1,)+edges+(7,)
    cols = []
    for left,center,right in zip(bounds,bounds[1:],bounds[2:]):
        col = 0
        for i in group:
            row = signals[i]
            a = sum(row[left+1:center+1])
            b = sum(row[center+1:right+1])
            if a*(right-center)>b*(center-left):
                col |= 1<<i
        cols.append(col)
    return tuple(cols)


def divide(group, col):
    return tuple(tuple(i for i in group if (col>>i)&1==v) for v in (0,1))


@lru_cache(None)
def pattern(edges,code):
    return tuple(0 if j not in edges else 1+((code>>edges.index(j))&1) for j in ROOT)


def pairs(group,edges,cols):
    bits = {i:sum(((m>>i)&1)<<j for j,m in enumerate(cols)) for i in group}
    return [(i,k,pattern(edges,bits[i]^bits[k])) for i,k in combinations(group,2)]


@lru_cache(None)
def avoid(status):
    # A cut destroys both neighboring comparisons. Newly exposed ones are unknown.
    if not status:
        return 1
    return sum(avoid(erase(status,i)) for i,v in enumerate(status) if v!=2)


def erase(s,i):
    return tuple(1 if abs(j-i)==1 else x for j,x in enumerate(s) if j!=i)


@lru_cache(None)
def analytic(mode,s,a):
    if mode=='greedy':
        return 1
    active = tuple(x for x in s if x)
    left = erase(active,sum(bool(x) for x in s[:a]))
    if mode=='reserve':
        return len(active)-left.count(2)
    assert mode=='random_order'
    return avoid(left)


def choose(mode,weights,group,edges,cols):
    if mode=='left':
        return edges[0]
    hist = Counter(s for _,_,s in pairs(group,edges,cols))
    def cost(a):
        if weights is not None:
            return sum(count*weights[s,a] for s,count in hist.items() if s[a]==1)
        return sum(count*analytic(mode,s,a) for s,count in hist.items() if s[a]==1)
    return min(edges,key=cost)


def deploy(signals,mode,weights):
    log = []
    def walk(group,edges):
        if not edges or len(group)<2:
            return
        cols = visible(signals,group,edges)
        action = choose(mode,weights,group,edges,cols)
        log.append([list(group),list(edges),list(cols),action])
        for part in divide(group,cols[edges.index(action)]):
            walk(part,tuple(j for j in edges if j!=action))
    walk(PEOPLE,ROOT)
    return log


def lessons(panels,weights):
    failures,total = Counter(),Counter()
    effort = Counter()
    for number,signals in enumerate(panels):
        states = set()
        rng = Random(55000+number)
        for _ in range(4):
            order = list(ROOT)
            rng.shuffle(order)
            frontier,edges = [PEOPLE],ROOT
            for a in order:
                children = []
                for g in frontier:
                    states.add((g,edges))
                    col = visible(signals,g,edges)[edges.index(a)]
                    children.extend(h for h in divide(g,col) if len(h)>1)
                frontier = children
                edges = tuple(e for e in edges if e!=a)

        @lru_cache(None)
        def finish(g,edges):
            if len(g)<2:
                return ()
            if not edges:
                return (g,)
            effort['follow'] += 1
            cols = visible(signals,g,edges)
            a = choose('greedy',weights,g,edges,cols)
            nxt = tuple(j for j in edges if j!=a)
            return tuple(leaf for h in divide(g,cols[edges.index(a)]) for leaf in finish(h,nxt))

        for g,edges in sorted(states):
            effort['states'] += 1
            cols = visible(signals,g,edges)
            observed = pairs(g,edges,cols)
            for a,col in zip(edges,cols,strict=True):
                effort['forced'] += 1
                nxt = tuple(j for j in edges if j!=a)
                leaf = {i:h for part in divide(g,col) for h in finish(part,nxt) for i in h}
                for i,j,s in observed:
                    if s[a]==1:
                        total[s,a] += 1
                        # Singletons have no entry and cannot share a terminal leaf.
                        failures[s,a] += int(i in leaf and j in leaf and leaf[i]==leaf[j])
        finish.cache_clear()
    return [[list(s),a,failures[s,a],n] for (s,a),n in sorted(total.items())], dict(effort)
