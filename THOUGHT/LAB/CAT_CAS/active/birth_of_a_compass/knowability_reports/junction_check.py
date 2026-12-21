"""Offline checks via true service geometry and dual candidate enumeration.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from itertools import product
from math import comb
from pathlib import Path
from random import Random
import json

ROOT = Path(__file__).resolve().parent
ARMS = ('live','endpoint','serial','binary','neg')


def fixtures():
    for seed,n in ((1000101,40),(1000201,64),(1000301,16)):
        rng = Random(seed)
        for _ in range(8):
            if n==40:
                spec = dict(groups=[rng.sample(range(n),2+rng.randrange(5)) for _ in range(9)])
            elif n==64:
                spec = dict(arcs=[rng.sample(range(7),2) for _ in range(n)])
            else:
                edges = [[i//4,i%4] for i in range(n)]
                rng.shuffle(edges)
                spec = dict(edges=edges)
            yield spec,[[[1+rng.randrange(40) for i in range(n)] for j in range(12)] for k in (0,1)]


def geometry(spec):
    # Each positive program is a path through increasing sets of satisfied
    # demands, reached vertices, or assigned columns. Outages are blockers.
    if 'groups' in spec:
        gs = spec['groups']
        blocks = [sum(1<<i for i in g) for g in gs]
        goal = (1<<len(gs))-1
        cover = [sum(1<<j for j,g in enumerate(gs) if i in g) for i in range(40)]
        def moves(s):
            for i,c in enumerate(cover):
                if s|c!=s:
                    yield s|c,i
        start = 0
    elif 'arcs' in spec:
        arcs = spec['arcs']
        blocks = [sum(1<<i for i,(a,b) in enumerate(arcs)
                      if s>>b&1 and not s>>a&1) for s in range(2,128,2)]
        start,goal = 1,127
        def moves(s):
            for i,(a,b) in enumerate(arcs):
                if s>>a&1 and not s>>b&1:
                    yield s|(1<<b),i
    else:
        edges = spec['edges']
        # Too few columns left for some nonempty row set.
        blocks = [sum(1<<i for i,(a,b) in enumerate(edges) if rows>>a&1 and not cols>>b&1)
                  for rows in range(1,16) for cols in range(16)
                  if cols.bit_count()+1==rows.bit_count()]
        start,goal = 0,15
        def moves(s):
            for i,(a,b) in enumerate(edges):
                if a==s.bit_count() and not s>>b&1:
                    yield s|(1<<b),i

    def truth(q):
        return int(all(q&m for m in blocks))

    def optimum(prices,dual):
        if dual:
            return min(blocks,key=lambda m:(sum(p for i,p in enumerate(prices) if m>>i&1),m))
        best = {start:(0,0)}
        for s in range(start,goal):
            if s in best:
                v,m = best[s]
                for t,j in moves(s):
                    trial = (v+prices[j],m|(1<<j))
                    if t not in best or trial<best[t]:
                        best[t] = trial
        return best[goal][1] if goal in best else None
    return truth,optimum


def gain(x,ls,ds,full):
    # Each still open optimum can either be eliminated or confirmed.
    ok = sum((d&x)==0 for d in ds)+sum(l==x for l in ls)
    no = sum((l|x)==x for l in ls)+sum((full^d)==x for d in ds)
    return no,ok


def rank(x,ls,ds,full):
    a,b = gain(x,ls,ds,full)
    return min(a,b),a+b


def dual_bound(ls,ds,full):
    # Symmetric argument using unions of outages, ignoring price tie breaks.
    pool = {0}
    for d in ds:
        pool.update([d|y for y in pool])
    return max(rank(q,ls,ds,full) for q in {full^v for v in pool}|set(ls))


def inspect(e):
    test,opt = geometry(e['site'])
    full = (1<<len(e['prices'][0][0]))-1
    true = [[opt(p,i>=6) for i,p in enumerate(menu)] for menu in e['prices']]
    for mode in (*ARMS,'swap'):
        if mode not in e:
            continue
        row = e[mode]
        log = row['log']
        assert len(log)==len({x for x,y in log})==row['calls']<=4096
        assert sum(x.bit_count() for x,y in log)==row['visits']<=262144
        assert 64*len(log)+row['visits']==row['total']
        assert all(0<=x<=full and test(x)==y for x,y in log)
        at = 0
        for part,answers in zip(row['parts'],true,strict=True):
            assert part['answer']==answers
            cost = 0
            for s in part['steps']:
                assert s['begin']==at
                x,y = log[at]
                ls,ds = s['ls'],s['ds']
                endpoints = ls+[full^d for d in ds]
                assert s['new']==(x not in endpoints)
                assert tuple(s['gains'])==gain(x,ls,ds,full)
                assert min(s['gains'])>=1
                if mode in ('live','binary','neg','swap') and not s['replaced']:
                    assert rank(x,ls,ds,full)==dual_bound(ls,ds,full)
                elif mode=='serial':
                    assert endpoints[0]==x
                else:
                    assert x in endpoints and rank(x,ls,ds,full)==max(
                        rank(z,ls,ds,full) for z in endpoints)
                fact = s['fact']
                assert test(fact)==y
                assert all(test(fact^(1<<j))!=y for j in range(full.bit_length())
                           if (fact>>j&1)==y)
                assert (fact&x)==(fact if y else x)
                cost += sum(64+q.bit_count() for q,_ in log[at:s['end']])
                at = s['end']
            assert at==part['end'] and cost==part['fee']
        assert at==len(log)
    assert e['live']['log']==e['neg']['log']
    bets = [i for i,s in enumerate(e['live']['parts'][0]['steps']) if s['new']]
    assert bool(bets)==('swap' in e)
    if bets:
        k = bets[0]
        s = e['live']['parts'][0]['steps'][k]
        other = e['swap']['parts'][0]['steps']
        assert [i for i,t in enumerate(other) if t['replaced']]==[k]
        assert other[k]['begin']==s['begin']
        assert e['live']['log'][:s['begin']]==e['swap']['log'][:s['begin']]


def summarize(events):
    for mode in ARMS:
        print(mode,[sum(e[mode][k] for e in events) for k in ('total','calls','visits')],
              [sum(e[mode]['parts'][i]['fee'] for e in events) for i in (0,1)])
    links = fresh = high = highnew = settled = 0
    for i,e in enumerate(events):
        live = e['live']
        first,later = live['parts']
        initial = later['steps'][0] if later['steps'] else dict(ls=[],ds=[])
        settled += 12-len(initial['ls'])-len(initial['ds'])
        for part in live['parts']:
            length = lengthnew = 0
            for s in part['steps']:
                ok = all(s.get('link',[False]))
                length = length+1 if ok else 0
                lengthnew = lengthnew+1 if ok and s['new'] else 0
                links += ok
                fresh += ok and s['new']
                high = max(high,length)
                highnew = max(highnew,lengthnew)
        if 'swap' in e:
            alt = e['swap']
            a = next(s for s in first['steps'] if s['new'])
            b = next(s for s in alt['parts'][0]['steps'] if s['replaced'])
            def fact(r,t):
                return r['log'][t['begin']][1],t['fact']
            print('swap',i+1,fact(live,a)!=fact(alt,b),alt['total']-live['total'],
                  alt['parts'][1]['fee']-later['fee'])
    print('links, new, peak, peak new, settled before later',links,fresh,high,highnew,settled)
    steps = [s for e in events for p in e['live']['parts'] for s in p['steps']]
    print('all, new, max guaranteed',len(steps),sum(s['new'] for s in steps),
          max(min(s['gains']) for s in steps))


def small():
    # All consistent partial three-handle transcripts with a fixed price menu.
    menus = [[1+5*(i==j) for i in range(3)] for j in range(3)]*4
    masks = range(8)
    def bounds(log):
        ans = []
        for i,p in enumerate(menus):
            side = i>=6
            seen = [(7^x if side else x,y^side) for x,y in log]
            possible = [m for m in masks if not any(not y and m&x==m for x,y in seen)]
            if not possible:
                continue
            w = min(possible,key=lambda m:(sum(c for j,c in enumerate(p) if m>>j&1),m))
            if not any(y and w&x==x for x,y in seen):
                ans.append((i,w))
        return set(ans)
    total = 0
    for labels in product((-1,0,1),repeat=8):
        log = [(x,y) for x,y in enumerate(labels) if y>=0]
        if any(y and not v and x&m==x for x,y in log for m,v in log):
            continue
        current = bounds(log)
        if not current:
            continue
        ls = [x for i,x in current if i<6]
        ds = [x for i,x in current if i>=6]
        choices = {}
        for x in masks:
            if any((x&m==m if y else x&m==x) for m,y in log):
                continue
            pair = tuple(len(current-bounds(log+[(x,y)])) for y in (0,1))
            assert pair==gain(x,ls,ds,7)
            choices[x] = (min(pair),sum(pair),-x.bit_count(),-x)
        pool = {0}
        for l in ls:
            pool.update([q|l for q in pool])
        pool.update(7^d for d in ds)
        assert max(choices,key=choices.get) in pool
        total += 1
    print('small census',total)


def freedom():
    # Enumerate all monotone three-input services, then all consistent
    # transcripts up to duplicates and order. Here bits index masks.
    pairs = [(x,y) for x in range(8) for y in range(8)]
    worlds = [w for w in range(256)
              if all(x&y!=x or w>>x&1<=w>>y&1 for x,y in pairs)]
    assert len(worlds)==20
    count = comparisons = 0
    for values in product((-1,0,1),repeat=8):
        pool = [w for w in worlds if all(v<0 or w>>x&1==v for x,v in enumerate(values))]
        if not pool:
            continue
        count += 1
        for x,y in pairs:
            can = any((w>>x&1) and not (w>>y&1) for w in pool)
            formula = (x&y!=x and not any(v==0 and x&m==x for m,v in enumerate(values))
                       and not any(v==1 and m&y==m for m,v in enumerate(values)))
            assert can==formula
            comparisons += 1
    print('transcripts and ordered implications',count,comparisons)
    print('threshold boundary',[(n,comb(n+1,n//2)) for n in (16,40,64)])


if __name__=='__main__':
    assert __debug__
    small()
    freedom()
    events = list(map(json.loads,(ROOT/'junction_supply.jsonl').read_text().splitlines()))
    def supply():
        source = fixtures()
        for _ in range(8):
            yield next(source)
    for e,(site,menu) in zip(events,supply(),strict=True):
        assert e['site']==site and e['prices']==menu
        inspect(e)
    summarize(events)
    print('checked',len(events),'sites')
