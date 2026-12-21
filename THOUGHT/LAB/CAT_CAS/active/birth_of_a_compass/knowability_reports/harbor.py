"""Invent a decision test from an inconsistent memory update.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from collections import Counter
from itertools import combinations


def learn(edges,menus,compare,prior):
    # The planner sees only a numbered diagram, a list of offers and
    # the result of each comparison it makes. State zero is pre-signal.
    n = len(edges)
    symbols = range(len(edges[0]))
    cost = Counter()
    cells = {}
    def buy(i,j):
        if not i:
            return 0
        if (i,j) not in cells:
            cost['comparisons'] += 1
            cells[i,j] = compare(i,j)
        return cells[i,j]

    tests,events,bans = [],[],{}
    library = list(prior)
    def outcome(i,test):
        word,j = test
        for a in word:
            cost['steps'] += 1
            i = edges[i][a]
            if i<0:
                return 0
        return buy(i,j)

    def promote(u,v,proposal,parent):
        u,v = sorted((u,v))
        chosen = proposal
        source = 'derived'
        for test in prior:
            word,j = test
            if j<len(menus) and all(a in symbols for a in word):
                cost['retests'] += 1
                if outcome(u,test)*outcome(v,test)<0:
                    chosen,source = test,'archive'
                    break
        if chosen not in library:
            library.append(chosen)
        scores = [outcome(i,chosen) for i in range(n)]
        assert scores[u]*scores[v]<0 and (u,v) not in bans
        before = len(bans)
        for x,y in combinations(range(n),2):
            if scores[x]*scores[y]<0:
                bans.setdefault((x,y),len(tests))
        cost['pair_checks'] += n*(n-1)//2
        events.append([u,v,proposal,parent,source,chosen,len(bans)-before])
        tests.append(chosen)

    def compile_once():
        groups,rows,actions = [],[],[]
        def contain(required):
            for i,g in enumerate(groups):
                if required<=g:
                    return i
            g = set(required)
            for x in range(n):
                if all((min(x,y),max(x,y)) not in bans for y in g):
                    g.add(x)
            groups.append(g)
            return len(groups)-1
        contain({0})
        for group in groups:
            if len(groups)>512:
                return 'cap'
            ids = sorted(group)
            row = []
            for a in symbols:
                predecessors = {edges[i][a]:i for i in ids if edges[i][a]>=0}
                for key in combinations(sorted(predecessors),2):
                    if key in bans:
                        parent = bans[key]
                        word,j = tests[parent]
                        x,y = key
                        promote(predecessors[x],predecessors[y],[[a]+word,j],parent)
                        return None
                row.append(contain(set(predecessors)))
            rows.append(row)
            choices = []
            for j in range(len(menus)):
                seen = {}
                for i in ids:
                    b = buy(i,j)
                    if b and -b in seen:
                        promote(seen[-b],i,[[],j],-1)
                        return None
                    if b:
                        seen[b] = i
                choices.append(int(-1 in seen))
            actions.append(choices)
        return [rows,actions] if len(groups)<=512 else 'cap'

    while True:
        cost['compilations'] += 1
        result = compile_once()
        if result is not None or len(events)>=512:
            return (result or 'cap'),library,events,dict(cost)
