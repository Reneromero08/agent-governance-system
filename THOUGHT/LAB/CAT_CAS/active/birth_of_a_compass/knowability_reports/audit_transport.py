"""Frozen census. All hidden tables and evaluation stay outside transport.py.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_transport.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random
import json
import sys

from audit_growth import bench, counterexample, depths, reachable, value
from growth import learn
from growth_invariant import ring, transient
from transport import solve


def cases():
    fixed = tuple(range(5))
    for i,p in enumerate(permutations(fixed)):
        yield 'five',i,(p,)+(fixed,)*4
    swaps = [tuple(range(4))]
    for a,b in combinations(range(4),2):
        swaps.append(tuple(i^a^b if i in (a,b) else i for i in range(4)))
    for i,w in enumerate(product(swaps,repeat=4)):
        yield 'four',i,w
    rng = Random(621893)
    for n in (8,10):
        for i in range(12):
            cols = []
            for _ in range(n):
                p = list(range(n))
                if n==8:
                    rng.shuffle(p)
                else:
                    a,b = rng.sample(p,2)
                    p[a],p[b] = b,a
                cols.append(tuple(p))
            yield 'dense' if n==8 else 'sparse',i,tuple(cols)
    for n in range(3,13):
        yield 'cycle',n,tuple(ring(n))


def reflect(q):
    stack = []
    for c in reversed(q):
        if c=='+':
            x,y = stack.pop(),stack.pop()
            stack.append('+'+y+x)
        else:
            stack.append(c)
    assert len(stack)==1
    return stack[0]


def depth(q):
    stack = []
    for c in reversed(q):
        if c=='+':
            x,y = stack.pop(),stack.pop()
            stack.append(None if x is None and y is None else 1+(x if y is None else y))
        else:
            stack.append(0 if c=='?' else None)
    return stack[0]


def examine(w,lamp,law,run):
    states = reachable(w)
    d = depths(w,states)
    def mask(q):
        v = [value(w,q,x)==0 for x in states]
        return tuple(x!=v[0] for x in v)

    cuts = {q:mask(q) for q in run['probes']}
    removed = {}
    strict,dependency = [0],[0]
    for i,s in enumerate(run['steps'],1):
        a,b = [value(w,q) for q in s['witness']]
        u,v = [value(w,q) for q in s['inputs']]
        j = s['parent']
        assert 0<=j<i
        def splits(p,x,y):
            return cuts[p][states.index(x)]!=cuts[p][states.index(y)]
        assert splits(run['probes'][j],u,v)
        assert not any(splits(p,a,b) for p in run['probes'][:i])
        assert splits(s['probe'],a,b)
        s['minimum'] = d[a,b]
        s['actual'] = depth(s['probe'])
        assert 0<s['minimum']<=s['actual']
        ok = True
        if j:
            if j not in removed:
                banned = cuts[run['probes'][j]]
                again = solve(lamp,law,'stream' if run['start'] else 'learn',
                              blocked=lambda q:mask(q)==banned)
                removed[j] = again
            again = removed[j]
            alternate = any((value(w,p,a)==0)!=(value(w,p,b)==0) for p in again['probes'])
            ok = not alternate and again['model'] is not None
            s['without'] = 'alternate' if alternate else 'cap' if again['model'] is None else 'lost'
        dep = (dependency[j]+1 if ok and (not j or dependency[j]) else 0)
        dependency.append(dep)
        strict.append(dep if dep==s['minimum']==s['actual'] and strict[j]==dep-1 else 0)
        s['dependency'] = dep
        s['strict'] = strict[-1]
    run['ablation'] = [[k,v['reads'],v['operations']] for k,v in removed.items()]
    run['strict'] = max(strict)
    run['dependency'] = max(dependency)
    run['intrinsic'] = max([s['minimum'] for s in run['steps']]+[0])


def evaluate(books):
    live = mirror = 'learn'
    results = {}
    native = books['native'][0]
    reverse = books['mirror'][0]
    for family,i,w in cases():
        if family=='cycle' and i==3:
            live = mirror = 'learn'
        group = results.setdefault(family,{})
        lab = bench(w)
        def flipped(q):
            return lab(reflect(q))
        twin = tuple(zip(*w))
        current = solve(lab,native,live)
        reflected = solve(flipped,reverse,mirror)
        live = 'stream' if current['stream'] else live
        mirror = 'stream' if reflected['stream'] else mirror
        # Keep a fresh copy of the sealed cold benchmark. History is never
        # shared between the grades and either active learner.
        runs = dict(live=current, mirror=reflected,
                    direct=solve(lab,(0,'0'),'stream'),
                    literal=solve(lab,native,'literal'),
                    plain=solve(lab,native,'plain'),
                    growth=learn(lab), mismatch=solve(flipped,native,'stream'))
        for arm,r in runs.items():
            actual = twin if arm in ('mirror','mismatch') else w
            r['miss'] = counterexample(actual,r['model'])
            if arm in ('live','mirror'):
                examine(actual,flipped if arm=='mirror' else lab,
                        reverse if arm=='mirror' else native,r)
                if r['model'] and arm=='live':
                    r['violates'] = transient(r['model'])
            group.setdefault(arm,[]).append((i,r))
    return results


def summarize(results):
    panels = {}
    for family,group in results.items():
        arms = {}
        for name,rows in group.items():
            totals = Counter()
            digest = sha256()
            outcomes = []
            examples = {}
            for i,r in rows:
                digest.update(json.dumps([i,r],sort_keys=True).encode())
                outcome = 'Y' if r['miss'] is None else 'C' if r['miss']=='cap' else 'N'
                outcomes.append(outcome)
                totals[outcome] += 1
                for key in ('reads','operations'):
                    totals[key] += r[key]
                totals['query_bytes'] += r.get('query_bytes',r.get('bytes',0))
                totals['steps'] += len(r['steps'])
                if name in ('live','mirror'):
                    if r['rejection']:
                        examples['change'] = i,r
                    for key in ('strict','dependency','intrinsic'):
                        totals[key] = max(totals[key],r[key])
                        if outcome=='Y' and r[key]>totals[key+'_exact']:
                            totals[key+'_exact'] = r[key]
                            examples[key] = i,r
                    totals['multi_exact'] += outcome=='Y' and r['dependency']>=2
                    totals['strict_multi_exact'] += outcome=='Y' and r['strict']>=2
                    totals['wrong_reversible'] += outcome=='N' and r.get('violates') is False
                    for _,reads,ops in r['ablation']:
                        totals['deletion_reads'] += reads
                        totals['deletion_operations'] += ops
                    if outcome=='N':
                        examples.setdefault('wrong',(i,r))
            arms[name] = dict(totals=dict(totals),status=''.join(outcomes),
                              sha256=digest.hexdigest(),examples=examples)
        panels[family] = arms
    return panels


def load_laws():
    return json.loads(Path(__file__).with_name('transport_law.json').read_text())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('record or check with assertions enabled')
    data = summarize(evaluate(load_laws()))
    out = json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    path = Path(__file__).with_name('transport_results.json')
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(out)
    assert path.read_text()==out
    for family,d in data.items():
        print(family,{k:v['totals'].get('Y',0) for k,v in d.items()},d['live']['totals'])
