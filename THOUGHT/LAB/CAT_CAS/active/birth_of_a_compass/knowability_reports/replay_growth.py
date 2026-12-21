"""Audit the persistent run and inherited dependency without editing the score.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay_growth.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive construction and reuse of observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic reversible finite tables, no speed claim
"""
from itertools import product
import json
from pathlib import Path
from growth import learn


def parse(q):
    def step(i):
        if q[i]!='+':
            return q[i],i+1
        x,j = step(i+1)
        y,k = step(j)
        return (x,y),k
    out,end = step(0)
    assert end==len(q)
    return out


def evaluate(tree,f,x=None):
    if type(tree) is str:
        return {'a':0,'b':1,'?':x}[tree]
    return f(*(evaluate(t,f,x) for t in tree))


def audit(data):
    bank = []
    losses = []
    for r in data['worlds']:
        w = r['table']
        def f(x,y):
            return w[y][x]
        states = [0,1]
        for x in states:
            for y in states:
                for z in (f(x,y),f(y,x)):
                    if z not in states:
                        states.append(z)
        assert len(states)==r['reachable']
        # All observable functions in a layer, not the grading pair graph.
        lamp = tuple(int(i==0) for i in states)
        def profile(p):
            tree = parse(p)
            return tuple(int(evaluate(tree,f,i)==0) for i in states)
        layers = [{lamp}]
        while True:
            expanded = layers[-1].copy()
            for mask,c in product(layers[-1],states):
                expanded.add(tuple(mask[states.index(f(x,c))] for x in states))
                expanded.add(tuple(mask[states.index(f(c,x))] for x in states))
            if expanded==layers[-1]:
                break
            layers.append(expanded)
        assert len(layers)-1 >= r['attainable']
        for arm in ('cold','flat','live'):
            if arm not in r:
                continue
            result = r[arm]
            masks = [profile(p) for p in result['probes']]
            for i,step in enumerate(result['steps'],1):
                a,b = [states.index(evaluate(parse(q),f)) for q in step['witness']]
                assert all(m[a]==m[b] for m in masks[:i]) and masks[i][a]!=masks[i][b]
                if arm!='flat':
                    assert step['minimum']==next(j for j,layer in enumerate(layers)
                                                  if any(m[a]!=m[b] for m in layer))
            if result['miss']=='cap':
                continue
            m = result['model']
            if result['miss'] is not None:
                q = parse(result['miss'])
                assert (evaluate(q,f)==0) != bool(m['lamp'][evaluate(q,lambda x,y:m['table'][x][y])])
            else:
                # Independent homomorphism test for all successful models.
                labels = list(zip(*masks))
                index = {labels[states.index(evaluate(parse(q),f))]:i
                         for i,q in enumerate(m['samples'])}
                h = {x:index[labels[i]] for i,x in enumerate(states)}
                assert [h[0],h[1]]==m['stocks']
                assert all(m['lamp'][h[x]]==(x==0) for x in states)
                assert all(h[f(x,y)]==m['table'][h[x]][h[y]] for x,y in product(states,repeat=2))
        if 'live' not in r:
            continue
        if (r['panel'],r['index'])==('sparse12',1):
            first = r['live']['steps'][0]
            assert first['inherited'] and first['probe'] in bank
            assert r['cold']['probes']==r['live']['probes']
            assert r['cold']['strict']==2 and r['live']['miss'] is None
            def test(q):
                return int(evaluate(parse(q),f)==0)
            # Intervene on transfer alone, then remove the behavior even
            # if the learner tries to propose it again in a new spelling.
            p = first['probe']
            target = profile(p)
            def disabled(q):
                v = profile(q)
                return v==target or v==tuple(1-b for b in target)
            memory = learn(test,[q for q in bank if q!=p])
            disabled_run = learn(test,bank,blocked=disabled)
            assert disabled_run['model'] is not None
            for s in r['live']['steps'][1:]:
                a,b = s['witness']
                def lost(run):
                    return all(test(q.replace('?',a))==test(q.replace('?',b)) for q in run['probes'])
                losses.append((lost(memory),lost(disabled_run)))
            print('Memory deletion / behavior block, lost child splits:',losses)
            print('Intervention reads and operations:',[(x['reads'],x['operations']) for x in (memory,disabled_run)])
        for q in r['live']['probes'][1:]:
            if q not in bank:
                bank.append(q)
    assert bank==data['library'] and losses
    print('Verified all',len(data['worlds']),'tables. Library size',len(bank))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    audit(json.loads(Path(__file__).with_name('growth_results.json').read_text()))
