"""Direct last-sensor tests, all-cut oracle and obstruction replay.

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B peel_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from itertools import combinations,product
import numpy as np


def direct(n,q,d,read):
    values,uses = {},[[] for _ in range(n)]
    for h in range(min(d,n)+1):
        for ids in combinations(range(n),h):
            for xs in product(range(1,q),repeat=h):
                key = tuple(zip(ids,xs))
                values[key] = read(key)
                for i in ids:
                    uses[i].append((sum(1<<j for j in ids),key))
    states = []
    tests = 0
    active = list(range(n))
    while len(active)>1:
        mask = sum(1<<i for i in active)
        legal = []
        for i in active:
            mapping = {}
            for m,key in uses[i]:
                if m & ~mask:
                    continue
                tests += 1
                before = values[tuple(pair for pair in key if pair[0]!=i)]
                arg = before,dict(key)[i]
                if mapping.setdefault(arg,values[key])!=values[key]:
                    break
            else:
                legal.append(i)
        states.append((active[:],legal))
        if not legal:
            break
        active.remove(legal[0])
    return states,values,tests


def replay(run,values,n,q):
    # Reconstruct each constraint from two experiments sharing the same
    # proposed old register value. No representation from the solver is used.
    forbidden = [[] for _ in range(n)]
    def order():
        active = set(range(n))
        route = []
        while len(active)>1:
            eligible = [i for i in sorted(active)
                        if not any(reason<=active for reason in forbidden[i])]
            if not eligible:
                return None,sorted(active)
            active.remove(eligible[0])
            route.append(eligible[0])
        return list(active)+route[::-1],[]
    for h in run['history']:
        assert order()[0]==h['order']
        i,j = h['i'],h['j']
        prev = set(h['order'][:h['order'].index(i)])
        assert j==min(prev)
        x = dict(h['test'])
        a = x[i]
        before = tuple(sorted((u,x[u]) for u in x if u in prev))
        actual = values[tuple(sorted(before+((i,a),)))]
        assert actual==h['answer'] and values[before]==h['pre']
        ref, = [key for key in [()]+[((j,b),) for b in range(1,q)]
                if values[key]==values[before]]
        assert values[tuple(sorted(ref+((i,a),)))]!=actual
        need = {u for u,_ in before}|{j}
        assert sorted(need)==h['need']
        forbidden[i].append(need)
    route,core = order()
    if run['status']=='compiled':
        assert route==[i for i,_ in run['model'][1]]
        assert all(t[z][0]==z for _,t in run['model'][1][1:] for z in range(q))
        assert all(play(run['model'],dict(key))==v for key,v in values.items())
    if run['status']=='impossible':
        assert core==run['core'] and len(core)>1


def play(model,x):
    z,steps = model
    for i,table in steps:
        z = table[z][x.get(i,0)]
    return z


def exhaustive(n,q,values):
    # Count possible permutations by a path recurrence on subsets. Each edge
    # consumes one new input. Width is the number of distinct future functions.
    array = np.array(values,dtype=np.uint8).reshape([q]*n)
    allowed,ways = {},{0:1}
    for mask in range(1,1<<n):
        prefix = [i for i in range(n) if mask>>i&1]
        suffix = [i for i in range(n) if not mask>>i&1]
        mat = array.transpose(prefix+suffix).reshape(q**len(prefix),-1)
        allowed[mask] = len({row.tobytes() for row in mat})<=q
        ways[mask] = sum(ways[mask^(1<<i)] for i in prefix) if allowed[mask] else 0
    mask = (1<<n)-1
    last = [i for i in range(n) if ways[mask^(1<<i)]]
    return ways[mask],last,all(allowed[(1<<i)-1] for i in range(1,n+1))


if __name__=='__main__':
    import json
    from pathlib import Path
    from audit_peel import worlds,evaluate
    assert __debug__
    rows = json.loads(Path(__file__).with_name('peel_stream.json').read_bytes())
    for row,(n,r,tree) in zip(rows,worlds(),strict=True):
        read = lambda key: evaluate(tree,dict(key))
        path,values,count = direct(n,3,max(3,r),read)
        for mode in ('cold','live','thin'):
            replay(row[mode],values if mode!='thin' else {k:v for k,v in values.items() if len(k)<max(3,r)},n,3)
        if n<=6:
            scores = exhaustive(n,3,[read(tuple(enumerate(x))) for x in product(range(3),repeat=n)])
            assert list(scores)==row['oracle']
        assert row['direct']['tests']==count
        assert row['direct']['options']==[legal for _,legal in path]
    print('independent replay',len(rows))
