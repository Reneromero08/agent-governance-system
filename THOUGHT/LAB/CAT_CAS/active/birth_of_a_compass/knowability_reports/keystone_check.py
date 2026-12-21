"""Independent launch and cut certificates without planner imports.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import json

ROOT = Path(__file__).resolve().parent
MODES = 'live linear binary uniform direct neg'.split()


def fixtures():
    for n,seed in ((40,999101),(64,999201),(17,999301)):
        rng = Random(seed)
        price_rng = Random(seed+1) if n==17 else rng
        for _ in range(12):
            if n==40:
                spec = dict(groups=[rng.sample(range(n),2+rng.randrange(5)) for _ in range(9)])
            elif n==64:
                spec = dict(arcs=[rng.sample(range(7),2) for _ in range(64)])
            else:
                a = [[0,0] for _ in range(4)]
                for _ in range(14):
                    low = 1<<rng.randrange(4)
                    x = low+rng.randrange(low)
                    y = rng.randrange(2*x+1)-x
                    if rng.getrandbits(1):
                        x,y = y,x
                    if rng.getrandbits(1):
                        x = -x
                    a.append([x,y])
                rng.shuffle(a)
                radii = [max(map(abs,v)) for v in a]
                alphabet = [[-1,0],[0,-1],[0,1],[1,0]]
                spec = dict(offsets=a,target=radii.index(max(radii)),
                            errors=[alphabet[rng.randrange(4)] for _ in range(18)])
            yield spec,[[1+price_rng.randrange(40) for _ in range(n)] for _ in range(4)]


def oracle(spec):
    if 'groups' in spec:
        return lambda q: all(any(q>>i&1 for i in g) for g in spec['groups'])
    if 'arcs' in spec:
        # Reachability iff each nonempty vertex set excluding source has an inlet.
        incoming = [sum(1<<i for i,(a,b) in enumerate(spec['arcs'])
                        if s>>b&1 and not s>>a&1) for s in range(2,128,2)]
        return lambda q: all(q&c for c in incoming)
    target = spec['target']
    off = [x+640*y for x,y in spec['offsets']]
    real = [v+x+640*y for v,(x,y) in zip(off,spec['errors'])]
    labels = [i for i in range(18) if i!=target]

    @lru_cache(maxsize=None)
    def works(q):
        pool = [j for i,j in enumerate(labels) if q>>i&1]
        span = {0}
        while off[target] not in span:
            j = next((j for j in pool if off[j] in span),None)
            if j is None:
                return False
            pool.remove(j)
            x = real[j]
            span = span | {a+x for a in span} | {a-x for a in span}
        return True
    return works


def cost(x,prices):
    return sum(v for j,v in enumerate(prices) if x>>j&1)


def prove(log,prices,answer):
    # Prove every cheaper configuration impossible from the receipts alone.
    n = len(prices)
    full = (1<<n)-1
    if answer is None:
        assert [full,0] in log
        return
    assert [answer,1] in log
    groups = sorted({full^m for m,y in log if not y},key=int.bit_count)
    assert all(g&answer for g in groups)
    limit = (cost(answer,prices),answer)
    # Enumerate only branches that can still beat the stated solution.
    failed = set()
    def check(mask,total):
        if mask in failed or (total,mask)>=limit:
            return
        missing = next((g for g in groups if g&mask==0),None)
        assert missing is not None
        failed.add(mask)
        while missing:
            x = missing&-missing
            missing ^= x
            check(mask|x,total+prices[x.bit_length()-1])
    check(0,0)


def inspect(e):
    test = oracle(e['spec'])
    n = len(e['prices'][0])
    full = (1<<n)-1
    for mode in MODES:
        arm = e[mode]
        log = arm['log']
        assert len(log)==len(set(m for m,y in log))==arm['calls']<=4096
        assert sum(m.bit_count() for m,y in log)==arm['visits']<=262144
        assert arm['total']==64*len(log)+arm['visits']
        assert all(0<=m<=full and test(m)==y for m,y in log)
        for prices,o,ref in zip(e['prices'],arm['orders'],e['live']['orders'],strict=True):
            assert o['answer']==ref['answer']
            prove(log[:o['end']],prices,o['answer'])
            for block in o['blocks']:
                c = block['cut']
                base = full^c
                assert block['proposal']&c==0
                assert [base,0] in log[:block['end']]
                assert all(test(base|(1<<j)) for j in range(n) if c>>j&1)
    assert e['neg']['log']==e['live']['log']
    for o in e['live']['orders']:
        for i,(b,d) in enumerate(zip(o['blocks'],o['edits'],strict=True)):
            log = e['live']['log']
            alt = d['first']
            before = log[:b['begin']]
            after = log[:b['end']]
            assert all(alt&m!=alt for m,y in before if not y)
            assert bool(d['unseen'])==all(alt!=m for m,y in after)
            assert d['net']==d['delta']-sum(64+m.bit_count() for m,y in log[b['begin']:b['end']])
            if d['changed']:
                assert any(alt&m==alt for m,y in log[b['begin']:b['end']] if not y)


def packing(e):
    # Post-score lower bound for any learner under only monotonicity.
    # Every chosen mask is better than some delivered answer and failed.
    # Each pair's union contains an actual success, so no one failure
    # can cover both. Greedy packing is sufficient for a lower bound.
    log = e['live']['log']
    prices = e['prices']
    answers = [o['answer'] for o in e['live']['orders']]
    positive = sorted((q for q,y in log if y),key=int.bit_count)
    needed = []
    for x,y in log:
        if y:
            continue
        if any(a is None or (cost(x,p),x)<(cost(a,p),a) for p,a in zip(prices,answers)):
            needed.append(x)
    chosen = []
    for x in sorted(needed,key=lambda z:(-z.bit_count(),z)):
        if all(any(p&(x|z)==p for p in positive) for z in chosen):
            chosen.append(x)
    assert chosen or not needed
    return len(chosen),len(set(answers)-{None})


def dependence(events):
    # Retain every other observation through the end of the first order.
    # Audit the longest net streak in each setting, including joint deletion.
    for site,start,stop in ((12,2,7),(13,0,8),(32,1,10)):
        e = events[site-1]
        arm = e['live']
        prices = e['prices'][0]
        o = arm['orders'][0]
        log = arm['log'][:o['end']]
        ans = o['answer']
        limit = (cost(ans,prices),ans)
        blocks = o['blocks'][start:stop]
        for d in o['edits'][start:stop]:
            assert d['net']>0 and d['unseen'] and d['changed']

        def gap(remove):
            gone = {k for b in remove for k in range(b['begin'],b['end'])}
            left = [z for k,z in enumerate(log) if k not in gone]
            if [ans,1] not in left:
                return 'missing confirmation'
            full = (1<<len(prices))-1
            constraints = sorted({full^x for x,y in left if not y},key=int.bit_count)
            @lru_cache(maxsize=None)
            def find(x):
                if (cost(x,prices),x)>=limit:
                    return None
                group = next((c for c in constraints if not c&x),0)
                if not group:
                    return x
                for j in sorted((j for j in range(len(prices)) if group>>j&1),
                                key=prices.__getitem__):
                    witness = find(x|(1<<j))
                    if witness is not None:
                        return witness
                return None
            witness = find(0)
            find.cache_clear()
            return witness

        print('terminal holes',site,[gap([b]) for b in blocks],'joint',gap(blocks))


def skeleton(arm):
    return [[(b['proposal'],b['cut'],[s[:2] for s in b['steps']])
             for b in o['blocks']] for o in arm['orders']]


def forks(e):
    # Diagnostic using only receipts paid by the live arm at the same site.
    # Count once per refinement. No later answer enters an earlier decision.
    log = e['live']['log']
    pos = [q for q,y in log if y]
    neg = [q for q,y in log if not y]
    results = Counter()
    for order in e['live']['orders']:
        for b in order['blocks']:
            if not b['cut']:
                continue
            trials = [b['proposal']|(1<<i) for i in range(b['cut'].bit_length()) if b['cut']>>i&1]
            if any(x&q==x for x in trials for q in neg):
                results['multiple'] += 1
            elif all(any(x&q==q for q in pos) for x in trials):
                results['unique'] += 1
            else:
                results['unknown'] += 1
    return results


def summary(events):
    for e in events:
        assert all(skeleton(e[m])==skeleton(e['live']) for m in ('linear','uniform','binary'))
    print('changed threshold paths',sum(s!=t for e in events
        for o,u in zip(e['live']['orders'],e['uniform']['orders'])
        for b,c in zip(o['blocks'],u['blocks'])
        for s,t in zip(b['steps'],c['steps'])))
    for i in range(0,len(events),12):
        g = events[i:i+12]
        print('retrospective alternative cuts',sum((forks(e) for e in g),Counter()))
        orders = [o for e in g for o in e['live']['orders']]
        blocks = [b for o in orders for b in o['blocks']]
        edits = [d for o in orders for d in o['edits']]
        print('stratum',i//12+1,'prices',[sum(e[m]['total'] for e in g) for m in MODES],
              'calls',[sum(e[m]['calls'] for e in g) for m in MODES])
        print('site gain vs uniform',[e['uniform']['total']-e['live']['total'] for e in g])
        print('orders',len(orders),'impossible',sum(o['answer'] is None for o in orders),
              'groups',len(blocks),'singletons',sum(b['cut'].bit_count()==1 for b in blocks),
              'empty',sum(b['cut']==0 for b in blocks),'thresholds',sum(len(b['steps']) for b in blocks))
        print('replan calls/fee',sum(d['calls'] for d in edits),sum(d['total'] for d in edits))
        print('packing negatives and positives',[sum(col) for col in zip(*map(packing,g))])
        for metric in ('delta','net'):
            count = 0
            peak = (0,)
            for k,o in enumerate(orders):
                depth = 0
                for j,d in enumerate(o['edits'][:-1]):
                    keep = d['changed'] and d['unseen'] and d[metric]>0
                    count += keep
                    depth = depth+1 if keep else 0
                    peak = max(peak,(depth,i+k//4+1,k%4+1,j+1))
            print(metric,count,peak)


if __name__=='__main__':
    assert __debug__
    events = list(map(json.loads,(ROOT/'keystone_stream.jsonl').read_text().splitlines()))
    summary(events)
    dependence(events)
    for e,(spec,prices) in zip(events,fixtures(),strict=True):
        assert e['spec']==spec and e['prices']==prices
        inspect(e)
    print('checked',len(events),'sites')
