"""Independently replay model choice, policy traces, generalization and bills.

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parent


def pin(obj):
    return sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()


def boards():
    for d,first in [(4,995101),(5,995201),(6,995301)]:
        rng = Random(first-1)
        a,b = list(range(d)),list(range(d))
        rng.shuffle(a)
        rng.shuffle(b)
        for offset in range(8):
            if offset and offset%2==0:
                l,r = rng.sample(range(d),2)
                b[l],b[r] = b[r],b[l]
            rnd = Random(first+offset)
            gates = [rnd.choice([1,2,4,6,7,8,9,11,13,14])
                                               for _ in range(d)]
            stock = rnd.sample(range(2**d),3)
            x = np.arange(4**d)
            truth = np.zeros_like(x)
            for i,t in enumerate(gates):
                k = ((x>>a[i])%2)+2*((x>>(b[i]+d))%2)
                truth += ((t>>k)%2)<<i
            yield first+offset,d,stock,truth.tolist()


@lru_cache(None)
def hypotheses(d):
    # Enumerate ALL completions on each pair of positions and deduplicate
    # by their entire truth vectors. Compute essential inputs by flipping.
    x = np.arange(4**d)
    all_rows = {}
    for i,j in combinations(range(2*d),2):
        labels = 2*((x>>i)%2)+((x>>j)%2)
        for v in product((0,1),repeat=4):
            col = np.array(v,dtype=np.int8)[labels]
            all_rows[col.tobytes()] = col
    matrix = np.stack(list(all_rows.values()))
    masks = sum(np.any(matrix!=matrix[:,x^(1<<k)],axis=1).astype(int)<<k for k in range(2*d))
    assert len(masks)==2+4*d+10*d*(2*d-1)
    return matrix,masks


def reachable(start,d,answer):
    have = set(start)
    while True:
        add = {answer[x+(y<<d)] for x,y in product(have,repeat=2)}-{None}-have
        if not add:
            return have
        have |= add


def check(e,truth,out,mode,prior,omit=-1):
    d = e['d']
    mat,supp = hypotheses(d)
    versions = [np.arange(len(mat)) for _ in range(d)]
    weights = [1+7*np.isin(supp,old) for old in (prior if len(prior)==d else [[]]*d)]
    held = list(e['stock'])
    log = iter(out['trace'])
    counts = scans = 0
    ground = {}
    handoff = {}
    route = []
    while True:
        # All tables on all formal pairs, even currently inaccessible ones.
        scores = np.zeros(4**d,dtype=int)
        results = np.zeros_like(scores)
        for bit,ids in enumerate(versions):
            assert len(ids)
            w = weights[bit][ids]
            yes = np.sum(mat[ids]*w[:,None],axis=0)
            scores += np.minimum(yes,w.sum()-yes)
            results += (yes==w.sum()).astype(int)<<bit
        outputs = results.tolist()
        for t in np.flatnonzero(scores):
            outputs[t] = None
        for t,y in ground.items():
            scores[t],outputs[t] = 0,y
        order = held.copy()
        way = {}
        choices = {}
        while True:
            level = order.copy()
            for a,b in product(level,repeat=2):
                t = a+(b<<d)
                s = int(scores[t])
                if s:
                    choices[a,b] = s
                elif outputs[t] not in order:
                    way[outputs[t]] = (a,b)
                    order.append(outputs[t])
            if mode=='local' or order==level:
                scans += len(level)**2
                break

        def silent(z):
            if z in held:
                return
            a,b = way[z]
            silent(a)
            silent(b)
            assert next(log)==[a,b,z,0] and truth[a+(b<<d)]==z
            held.append(z)
            route.append([a,b,z])

        if not choices:
            if mode=='local' and way:
                silent(next(iter(way)))
                continue
            route.extend([a,b,z] for z,(a,b) in way.items())
            break
        pair = next(iter(choices)) if mode=='first' else max(choices,key=choices.get)
        a,b = pair
        silent(a)
        silent(b)
        t = a+(b<<d)
        y = truth[t]
        assert next(log)==[a,b,y,1]
        if y not in held:
            held.append(y)
            route.append([a,b,y])
        if mode=='live' and omit<0:
            handoff[counts] = (held.copy(),outputs,t,y)
        if counts==omit:
            ground[t] = y
        else:
            versions = [v[mat[v,t]==((y>>i)&1)] for i,v in enumerate(versions)]
        counts += 1
    assert next(log,None) is None
    assert set(order)==reachable(e['stock'],d,truth)
    assert all(outputs[x+(y<<d)]==truth[x+(y<<d)] for x,y in product(order,repeat=2))
    cost = len(out['trace'])+len(order)-3
    assert counts==out['readings']<=256 and cost==out['combinations']<=512
    assert out['status']=='exact'
    if omit>=0:
        return cost+8*counts
    assert out['total']==cost+8*counts and out['scans']==scans and out['items']==len(order)
    assert out['program']==route and out['survivors']==list(map(len,versions))
    assert out['sheet']==pin([[truth[x+(y<<d)] for y in order] for x in order])
    return [sorted(set(supp[v].tolist())) for v in versions],handoff


def links(e,truth,prior,handoff):
    live = e['live']
    q = [r[:2] for r in live['trace'] if r[-1]]
    wanted = [i for i in range(len(q)-1) if not set(q[i+1])<=set(handoff[i][0])]
    assert [cut['i'] for cut in e['cuts']]==wanted
    kept = []
    for cut in e['cuts']:
        i = cut['i']
        start,outputs,t,y = handoff[i]
        outputs[t] = y
        missing = set(q[i+1])-reachable(start,e['d'],outputs)
        price = check(e,truth,cut,'live',prior,i)
        alt = [r[:2] for r in cut['trace'] if r[-1]]
        assert alt[:i+1]==q[:i+1] and cut['changed']==(alt[i+1:i+2]!=q[i+1:i+2])
        assert price-live['total']==cut['delta']
        if missing and cut['changed'] and cut['delta']>0:
            kept.append(i)
        print(e['seed'],i,sorted(missing),cut['delta'],alt[i+1:i+2])
    chain = {}
    for i in kept:
        chain[i] = 1+chain.get(i-1,0)
    return len(kept),max(chain.values(),default=0)


def main():
    assert __debug__
    events = list(map(json.loads,(ROOT/'kiln_stream.jsonl').read_text().splitlines()))
    scores = json.loads((ROOT/'kiln_pairs.json').read_bytes())
    raw = (ROOT.parents[3]/'_research/gates/compass-counterfactual/013.plan.json').read_bytes()
    assert scores['plan_sha256']==sha256(raw).hexdigest()
    modes = ['live','cold','local','first']
    memory = {m:[] for m in modes}
    totals = Counter()
    for e,(seed,d,stock,truth) in zip(events,boards(),strict=True):
        assert (e['seed'],e['d'],e['stock'])==(seed,d,stock)
        assert e['neg']==e['live'] or all(e['neg'][k]==e['live'][k]
                                          for k in ('total','sheet','program','trace'))
        for m in modes:
            prior = memory[m]
            state,handoff = check(e,truth,e[m],m,prior)
            if m in ('live','local'):
                memory[m] = state
            if m=='live':
                k,chain = links(e,truth,prior,handoff)
                totals.update(links=k,boards=int(k>0),cuts=len(e['cuts']),entries=e[m]['items']**2,
                              silent=sum(not row[-1] for row in e[m]['trace']),
                              delivery=len(e[m]['program']))
                totals['depth'] = max(totals['depth'],chain)
    for block,label in enumerate(json.loads(raw)['holdouts']):
        group = events[8*block:8*block+8]
        def summary(m):
            return dict(value=sum(e[m]['total'] for e in group),
                        costs={k:max(e[m][k] for e in group) for k in ('readings','combinations')})
        a = summary('live')
        b = min(map(summary,modes[1:]),key=lambda z:z['value'])
        assert scores['rows'][label]==dict(candidate=a,baseline=b,noise=0,valid=True,
                   uncertainty=0,signal=max(0,summary('local')['value']-a['value']))
        free = sum(e['local']['readings']*9+len(e['local']['program']) for e in group)
        print(label,'local with free silent calibration',free,'gap',free-a['value'])
    print(totals)
    for m in modes:
        print(m,[sum(e[m][k] for e in events) for k in ('total','readings','combinations','scans')],
              max(e[m]['size'] for e in events))
    print('cut costs',sum(c['combinations']+8*c['readings'] for e in events for c in e['cuts']))


if __name__=='__main__':
    main()
