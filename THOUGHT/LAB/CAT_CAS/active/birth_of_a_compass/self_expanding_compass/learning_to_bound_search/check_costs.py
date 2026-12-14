"""Verify returned policies and estimate floors independently of the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from functools import cache
from itertools import combinations
from journal import check,ident


def oracle(t,depth):
    # Tuple states, no bounds and no grouping of equal queries.
    @cache
    def visit(ids,budget):
        if len(ids)==1:
            return 0
        if not budget:
            return None
        prices = []
        for col in t:
            blocks = {}
            for i in ids:
                blocks.setdefault(col[i],[]).append(i)
            if len(blocks)<2:
                continue
            bills = [visit(tuple(block),budget-1) for block in blocks.values()]
            if None not in bills:
                prices.append(len(ids)+sum(bills))
        return min(prices,default=None)
    result = visit(tuple(range(len(t[0]))),depth)
    stats = visit.cache_info()
    visit.cache_clear()
    return result,stats.misses


def validate(t,d,proposal):
    if proposal['tree'] is None:
        check(proposal['bill'] is None and proposal['status']!='ready','Missing plan')
        return {}
    paid = {}
    def walk(tree,remaining,steps):
        check(len(steps)<=d,'Depth')
        if type(tree)==int:
            check(remaining==[tree] and tree not in paid,'Not a uniquely forced leaf')
            paid[tree] = len(steps)
            return
        i,edges = tree
        check(i not in steps and 0<=i<len(t),'Invalid query')
        replies = set(t[i][h] for h in remaining)
        check(set(dict(edges))==replies and len(edges)==len(replies)>1,'Invalid edges')
        for reply,next_tree in edges:
            walk(next_tree,[h for h in remaining if t[i][h]==reply],steps+[i])
    walk(proposal['tree'],list(range(len(t[0]))),[])
    check(len(paid)==len(t[0]) and sum(paid.values())==proposal['bill'],'Wrong price')
    return [paid[i] for i in range(len(t[0]))]


def check_floors(law,nmax,rmax):
    from trees import bound
    result = []
    for r in range(2,rmax+1):
        # Enumerate all ordered positive compositions including permutations.
        b,setup = bound(2,tuple(law),nmax,r)
        simple,_ = bound(1,(),nmax,r)
        closed,_ = bound(3,(),nmax,r)
        check(b[1]==simple[1]==0,'Leaf cost')
        count = 0
        for n in range(2,nmax+1):
            best = None
            for width in range(2,min(n,r)+1):
                for cuts in combinations(range(1,n),width-1):
                    children = [right-left for left,right in zip((0,)+cuts,cuts+(n,),strict=True)]
                    candidate = n+sum(b[k] for k in children)
                    check(b[n]<=candidate and simple[n]<=n+sum(simple[k] for k in children),
                          'Unsafe floor')
                    count += 1
                    best = min(best,candidate) if best is not None else candidate
            check(b[n]==best,'Missed partition')
        result.append(dict(r=r,ordered=count,training=setup,floor=list(b),matches_closed=b==closed))
    return result
