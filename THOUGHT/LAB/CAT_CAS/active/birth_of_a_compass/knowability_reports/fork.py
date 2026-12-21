"""Induce competing context sets from failed directional implications.

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B audit_fork.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter


def order(x):
    return x.bit_count(),x


def bits(mask):
    while mask:
        low = mask & -mask
        yield low
        mask ^= low


def refine(front,obligations,k,work):
    for need in sorted(obligations,key=order):
        if not front:
            break
        work['clauses'] += 1
        options = set()
        changed = False
        for g in front:
            if g&need:
                options.add(g)
            else:
                changed = True
                if g.bit_count()<k:
                    for b in bits(need):
                        options.add(g|b)
                        work['branches'] += 1
        if changed:
            compact = []
            for g in sorted(options,key=order):
                if not any((g&h)==h for h in compact):
                    compact.append(g)
            front = compact
            work['largest'] = max(work['largest'],len(front))
    return front


def learn(n,k,read,front):
    table = [-1]*(1<<n)
    work = Counter(largest=len(front))
    edges = {a:[[],[]] for a in bits((1<<n)-1)}
    asked,events,trace = [],[],[]
    for x in sorted(range(1<<n),key=order):
        need = [{},{}]
        for a in bits(x):
            low = table[x^a]
            assert low>=0
            # Only the answer opposite to low produces a strict edge.
            for other in edges[a][low]:
                work['comparisons'] += 1
                need[1-low].setdefault(a|(other^x),(a,other))
        preferred = front[0]
        choices = [refine(front,clauses,k,work) for clauses in need]
        assert any(choices)
        trace.append(int(bool(choices[0]))+2*int(bool(choices[1])))
        if all(choices):
            answer = read(x)
            asked.append([x,answer])
        else:
            answer = int(not choices[0])
        table[x] = answer
        front = choices[answer]
        if front[0]!=preferred:
            clause = min((c for c in need[answer] if not preferred&c),key=order)
            a,y = need[answer][clause]
            predicts = not any(not preferred&c for c in need[1-answer])
            events.append(dict(setting=x,old=preferred,new=front[0],axis=a,other=y,
                               clause=clause,challenged=predicts and trace[-1]==3,
                               forced=int(predicts),survivors=front))
        for a in bits(x):
            if answer!=table[x^a]:
                edges[a][answer].append(x)
    assert work['largest']<=1<<n
    return table,dict(asked=asked,events=events,front=front,work=dict(work),
                      access=max((x.bit_count() for x,_ in asked),default=0),
                      viable=bytes(trace).hex())
