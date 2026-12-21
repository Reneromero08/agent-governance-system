"""Independent full-table checks, transfer, ablations and counterexamples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive construction and reuse of observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic reversible finite tables, no speed claim
"""
from collections import Counter, defaultdict
from itertools import product, permutations
from random import Random
from pathlib import Path
import json
import sys
from growth import learn, Compass


def worlds():
    for j,w in enumerate(product(permutations(range(3)),repeat=3)):
        yield 'three', j, w
    rng = Random(913711)
    for n,dense in ((8,True),(8,False),(12,False)):
        for j in range(16):
            w = []
            for _ in range(n):
                p = list(range(n))
                if dense:
                    rng.shuffle(p)
                else:
                    a,b = rng.sample(p,2)
                    p[a],p[b] = b,a
                w.append(tuple(p))
            yield ('dense' if dense else 'sparse')+str(n), j, tuple(w)


def bench(w):
    # Reversible stack implementation. A right register selects the
    # permutation, is unchanged and remains available during rollback.
    inv = [[p.index(i) for i in range(len(p))] for p in w]

    def lamp(q):
        tape, stack, undo = [], [], []
        for c in reversed(q):
            if c == '+':
                a,b = stack.pop(),stack.pop()
                tape[a] = w[tape[b]][tape[a]]
                undo.append((a,b))
                stack.append(a)
            else:
                assert c in 'ab'
                stack.append(len(tape))
                tape.append(int(c=='b'))
        assert len(stack)==1
        answer = int(tape[stack[0]]==0)
        for a,b in reversed(undo):
            tape[a] = inv[tape[b]][tape[a]]
        assert tape == [int(c=='b') for c in reversed(q) if c!='+']
        return answer
    return lamp


def value(w,q,x=None):
    tokens = iter(q)
    def visit():
        c = next(tokens)
        if c=='+':
            l,r = visit(),visit()
            return w[r][l]
        return x if c=='?' else int(c=='b')
    result = visit()
    assert next(tokens,None) is None
    return result


def reachable(w):
    states = {0,1}
    while True:
        more = {w[b][a] for a in states for b in states} - states
        if not more:
            return sorted(states)
        states.update(more)


def depths(w,states):
    # Shortest distance to a lamp disagreement in the ordered pair graph.
    pairs = list(product(states,repeat=2))
    d = {(a,b):0 for a,b in pairs if (a==0)!=(b==0)}
    while True:
        new = {}
        for a,b in pairs:
            if (a,b) in d:
                continue
            choices = [d[p] for c in states for p in
                       ((w[c][a],w[c][b]),(w[a][c],w[b][c])) if p in d]
            if choices:
                new[a,b] = 1+min(choices)
        if not new:
            return d
        d.update(new)


def counterexample(w,m):
    # Least closed relation spanning both stocks. Every member has
    # a recipe witness, and every finite recipe belongs by induction.
    if m is None:
        return 'cap'
    paths = {(x,i):c for x,i,c in zip((0,1),m['stocks'],'ab')}
    while True:
        prior = list(paths)
        for x,i in prior:
            if m['lamp'][i] != int(x==0):
                return paths[x,i]
        for x,i in prior:
            for y,j in prior:
                k = (w[y][x], m['table'][i][j])
                if k not in paths:
                    paths[k] = '+'+paths[x,i]+paths[y,j]
        if len(paths)==len(prior):
            return None


def inspect(w,run,history,states,d):
    def pattern(p):
        assert p.count('?') == 1
        bits = tuple(value(w,p,x)==0 for x in states)
        return tuple(b!=bits[0] for b in bits)

    def split(p,x,y):
        return (value(w,p,x)==0) != (value(w,p,y)==0)

    probes = run['probes']
    depth = [0]
    chain = [0]
    strict = [0]
    removed = {}
    for i,s in enumerate(run['steps'],1):
        p = probes[i]
        a,b = s['witness']
        x,y = value(w,a),value(w,b)
        assert not any(split(q,x,y) for q in probes[:i])
        assert split(p,x,y)
        parent = s['parent']
        s['minimum'] = d[x,y]
        if s['inherited']:
            assert p in history
            depth.append(None)
            chain.append(0)
            strict.append(0)
            continue
        assert 0 <= parent < i
        # A borrowed root is not a newly invented step.
        k = None if depth[parent] is None else depth[parent]+1
        depth.append(k)
        valid = k == d[x,y] and chain[parent]==k-1
        chain.append(k if valid else 0)
        essential = parent==0
        if parent and valid:
            if parent not in removed:
                blocked = pattern(probes[parent])
                alt = learn(bench(w),history,blocked=lambda q:pattern(q)==blocked)
                removed[parent] = alt
            alt = removed[parent]
            essential = alt['model'] is not None and not any(
                split(q,x,y) for q in alt['probes'])
            s['ablation'] = ('cap' if alt['model'] is None else
                             'lost' if essential else 'alternate')
        strict.append(k if valid and essential and strict[parent]==k-1 else 0)
        s['strict'] = strict[-1]
    run['depth'] = max(chain)
    run['strict'] = max(strict)
    run['removed'] = {str(i):[a['reads'],a['operations']] for i,a in removed.items()}


def trial(w,run):
    miss = counterexample(w,run['model'])
    run['miss'] = miss
    if miss and miss!='cap':
        assert bench(w)(miss) == (value(w,miss)==0)
    return run


def record():
    pilot = Compass()
    records = []
    for panel,j,w in worlds():
        # The active run finishes and persists programs before any grading.
        history = tuple(pilot.library)
        if panel!='three':
            live = pilot.enter(bench(w))
        cold = learn(bench(w))
        flat = learn(bench(w),flat=True)
        states = reachable(w)
        d = depths(w,states)
        classes = len({tuple((a,b) in d for b in states) for a in states})
        row = dict(panel=panel, index=j, reachable=len(states), classes=classes,
                   attainable=max(d.values()), table=w)
        for arm,run in [('cold',cold),('flat',flat)]+(
                [('live',live)] if panel!='three' else []):
            row[arm] = trial(w,run)
            if arm!='flat':
                inspect(w,run,history if arm=='live' else (),states,d)
            if run['miss'] is None:
                assert len(run['model']['samples'])==classes
            if arm=='live':
                run['library'] = len(pilot.library)
        records.append(row)
    return {'worlds':records,'library':pilot.library}


def report(data):
    totals = defaultdict(Counter)
    for row in data['worlds']:
        for arm in ('cold','live','flat'):
            if arm not in row:
                continue
            r = row[arm]
            t = totals[row['panel'],arm]
            ok = r['miss'] is None
            t['ok'] += ok
            t['cap'] += r['miss']=='cap'
            t['reads'] += r['reads']
            t['ops'] += r['operations']
            t['steps'] += len(r['steps'])
            t['borrowed'] += sum(s['inherited'] for s in r['steps'])
            if arm!='flat':
                t['depth'] = max(t['depth'],r['depth'])
                t['strict'] = max(t['strict'],r['strict'])
                t['certified'] = max(t['certified'],r['strict'] if ok else 0)
                t['multi'] += ok and r['strict']>=2
    for k,t in totals.items():
        print(*k,dict(t))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('Run record or check with assertions')
    data = record()
    path = Path(__file__).with_name('growth_results.json')
    text = json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(text)
    assert path.read_text()==text
    report(data)
