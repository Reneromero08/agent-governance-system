"""Price every possible first pool independently, and find a global optimum on tiny banks.

FRAME: readout
OFF-FRAME: exact reference methods are used only after selection
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from functools import cache
from itertools import combinations
from probe_history import check


def enumerate_moves(t):
    for k in range(1,len(t)+1):
        for word in combinations(range(len(t)),k):
            hit = frozenset(i for j in word for i,x in enumerate(t[j]) if x)
            if 0<len(hit)<len(t[0]):
                yield word,hit


def traces(t,tree):
    # Index decisions by the complete sequence of earlier replies.
    for i,row in enumerate(zip(*t,strict=True)):
        seq = ()
        node = tree
        while type(node) is not int:
            q,edges = node
            b = int(any(row[j] for j in q))
            seq += (b,)
            node = dict(edges)[b]
        check(node==i,'Bad reference')
        yield seq


def oracle(t,d,tree,hist):
    words = dict(enumerate_moves(t))
    routes = list(traces(t,tree))
    def score(seq):
        return {k:sum(a*b for a,b in zip(seq,w,strict=True)) for k,w in hist.items()}
    best = score(list(map(len,routes)))
    for word,hit in words.items():
        prefixes = set()
        for i,seq in enumerate(routes):
            prefixes.update((i in hit,seq[:k]) for k in range(1,len(seq)+1))
        # Surviving prefixes with an occupied sibling still require payment.
        steps = [1+sum((i in hit,seq[:j]+(1-b,)) in prefixes for j,b in enumerate(seq))
                 for i,seq in enumerate(routes)]
        if max(steps)<=d:
            for k,v in score(steps).items():
                best[k] = min(best[k],v)
    optimum = None
    if len(t)<=6:
        masks = set(words.values())
        @cache
        def dp(s,r):
            if len(s)==1:
                return (0,)*len(hist)
            if len(s)>2**r:
                return None
            splits = {s&mask for mask in masks}
            choices = []
            for a in splits:
                if not a or a==s:
                    continue
                x,y = dp(a,r-1),dp(s-a,r-1)
                if x is not None and y is not None:
                    choices.append(tuple(j+k for j,k in zip(x,y,strict=True)))
            if not choices:
                return None
            return tuple(sum(w[i] for i in s)+min(z[j] for z in choices)
                         for j,w in enumerate(hist.values()))
        minimum = dp(frozenset(range(len(routes))),d)
        optimum = dict(zip(hist,minimum,strict=True))
        check(all(optimum[k]<=v for k,v in best.items()),'Oracle discrepancy')
    return dict(legal=len(words),restricted=best,global_min=optimum)
