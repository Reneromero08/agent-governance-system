"""Direct query simulation and a separate feasibility search on tiny instances.

FRAME: readout
OFF-FRAME: enumerate physical replies and tiny reference trees only after selection
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from functools import cache
from itertools import combinations
from archive import check,ident


def simulate(t,d,tree,claim):
    classes = {}
    paid = 0
    depth = 0
    for i,row in enumerate(zip(*t,strict=True)):
        node = tree
        history = ()
        while type(node) is list:
            taps,children = node
            check(len(taps)==len(set(taps))>0 and min(taps)>=0 and max(taps)<len(t),'Invalid taps')
            hit = int(any(row[j] for j in taps))
            history += (hit,)
            node = dict(children)[hit]
        depth = max(depth,len(history))
        paid += len(history)
        if node is None:
            classes.setdefault(history,[]).append(i)
        else:
            check(type(node) is int and i==node,'False resolution')
    groups = sorted(classes.values())
    check(depth<=d and sorted(sum(groups,[]))==claim,'Invalid transcript')
    return dict(tree=ident(tree),paid=paid,depth=depth,groups=groups,missing=len(claim))


def exact(t,d):
    # Reference columns are explicitly generated from sets of buttons.
    n = len(t[0])
    possibilities = set(range(n))
    columns = set()
    for j in range(1,len(t)+1):
        for word in combinations(range(len(t)),j):
            proposed = frozenset(i for i in possibilities if any(t[k][i] for k in word))
            if 0<len(proposed)<n:
                columns.add(proposed)
    @cache
    def decide(s,r):
        if len(s)==1:
            return True
        if not r:
            return False
        for hit in sorted({s&k for k in columns},key=lambda x:(abs(2*len(x)-len(s)),sorted(x))):
            if hit and hit!=s and len(hit)<=2**(r-1) and len(s-hit)<=2**(r-1):
                if decide(hit,r-1) and decide(s-hit,r-1):
                    return True
        return False
    feasible = decide(frozenset(possibilities),d)
    count = decide.cache_info().misses
    decide.cache_clear()
    return dict(feasible=feasible,states=count,columns=len(columns))


def novel(t,tree):
    # Count partitions absent from every singleton and every prefix in the
    # four orderings at the *same* node. Check both response orientations.
    count = 0
    def visit(node,rows):
        nonlocal count
        if type(node) is not list:
            return
        word,edges = node
        target = frozenset(i for i in rows if any(t[j][i] for j in word))
        complement = rows-target
        check(complement and target,'Empty branch')
        unique = {}
        for j,c in enumerate(t):
            x = frozenset(i for i in rows if c[i])
            if x and x!=rows:
                unique.setdefault(x,j)
        items = list(unique)
        familiar = target in unique or complement in unique
        for order in (items,items[::-1],sorted(items,key=len),sorted(items,key=len,reverse=True)):
            if familiar:
                break
            current = set()
            for x in order:
                current.update(x)
                if current==target or current==complement:
                    familiar = True
                    break
        count += int(not familiar)
        visit(dict(edges)[0],complement)
        visit(dict(edges)[1],target)
    visit(tree,frozenset(range(len(t[0]))))
    return count
