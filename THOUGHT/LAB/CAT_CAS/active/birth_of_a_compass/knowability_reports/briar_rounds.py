"""Post-run bounds and an independent two-batch exhaustive audit.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_rounds.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from itertools import product
import json
from pathlib import Path
from briar_check import branch


@cache
def waste(h,r):
    if h==0:
        return 0,()
    if r==1:
        return (1<<h)-1-h,(h,)
    return min(((1<<(k-1))-1+waste(h-k,r-1)[0],(k,)+waste(h-k,r-1)[1])
               for k in range(1,h+1))


def plan(h,r):
    w,widths = waste(h,r)
    return h+w,widths


def prefixes(pairs):
    path = [0]
    for a,_ in pairs:
        path.append(path[-1]|a)
    return path


def project(public,x):
    p = 0
    for a,b in public:
        if x&a and x&b:
            return None
        if not x&(a|b):
            break
        p |= x&(a|b)
    return p


def brute(d):
    public = [(1<<(2*j),2<<(2*j)) for j in range(d)]
    worlds = [[pair[::orientation] for pair,orientation in zip(public,signs)]
              for signs in product((-1,1),repeat=d)]
    paths = [prefixes(p) for p in worlds]
    nodes = sorted(set().union(*paths))
    for x in range(1<<(2*d)):
        p = project(public,x)
        replies = {}
        for hidden,path in zip(worlds,paths):
            a = branch(hidden,p) if p is not None else None
            assert replies.setdefault(a,branch(hidden,x))==branch(hidden,x)
            if x in path:
                assert x==p
    needs = [sum(1<<nodes.index(x) for x in path) for path in paths]
    rows = [[branch(hidden,x) for x in nodes] for hidden in worlds]
    best = len(nodes)
    count = 0
    for batch in range(1<<len(nodes)):
        count += 1
        actions = [i for i in range(len(nodes)) if batch>>i&1]
        after = {}
        for row,need in zip(rows,needs):
            obs = tuple(row[i] for i in actions)
            after[obs] = after.get(obs,0)|(need&~batch)
        best = min(best,len(actions)+max(s.bit_count() for s in after.values()))
    assert best==plan(d+1,2)[0] and len(nodes)==plan(d+1,1)[0]
    return d,len(nodes),count,best


def speculative(public,widths,read):
    # On any other process a failed consistency check requires fallback.
    full = (1<<(2*len(public)))-1
    history = {}
    prefix = 0
    depth = 0
    deferred = []
    for j,k in enumerate(widths):
        last = j==len(widths)-1
        steps = range(k) if last else [k-1]
        batch = [prefix|sum(seq) for i in steps
                 for seq in product(*public[depth:depth+i])]
        asked = batch+(deferred if last else [])
        assert not history.keys()&set(asked) and len(set(asked))==len(asked)
        history.update((q,read(q)) for q in asked)
        if last:
            break
        # The unique successful deep guess reveals the missing ancestors.
        hit, = [q for q in batch if history[q]!=full]
        for a,b in public[depth:depth+k-1]:
            deferred.append(prefix)
            prefix |= hit&(a|b)
        assert prefix==hit
        prefix = history[hit]
        depth += k
    x = 0
    for _ in range(len(public)+1):
        if x==history[x]:
            return x,len(history)
        x = history[x]
    raise AssertionError('no stable prefix')


def verify(pairs,r):
    public = [sorted(p) for p in pairs]
    bound,widths = plan(len(public)+1,r)
    answer,price = speculative(public,widths,lambda x:branch(pairs,x))
    assert answer==prefixes(pairs)[-1] and price==bound


def main():
    for d in (1,2,3):
        print('two rounds',brute(d))
    for d in range(1,9):
        for orientations in product((-1,1),repeat=d):
            pairs = [(1<<(2*i),2<<(2*i))[::sign] for i,sign in enumerate(orientations)]
            for r in range(1,d+2):
                verify(pairs,r)
    stream = json.loads(Path(__file__).with_name('briar_stream.json').read_bytes())
    for row in stream['sites']:
        if not row['pairs']:
            continue
        d = len(row['pairs'])
        h = d+1
        for b in (h,2*h,(2*d)**2):
            r = next(i for i in range(1,h+1) if plan(h,i)[0]<=b)
            verify(row['pairs'],r)
            print('d, budget, rounds, cost, cost with one fewer',d,b,r,plan(h,r)[0],
                  plan(h,r-1)[0] if r>1 else '-')


if __name__=='__main__':
    assert __debug__
    main()
