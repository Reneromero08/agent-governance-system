"""Independent cost, optimizer, link and width checks. No learner imports.

FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALL = 2**64-1
UNITS = list(range(64))
ARMS = 'live fresh mid exact single neg'.split()


def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()


def fee(n):
    return n+8*n.bit_length()


def seq(t):
    return [t] if type(t)==int else seq(t[0])+seq(t[1])


def subtrees(t):
    yield t
    if type(t)==list:
        for s in t:
            yield from subtrees(s)


def paths(blocks,past):
    choices = {}
    for b in blocks:
        a = seq(b)
        choices[a[0]] = a
        choices[a[-1]] = a[::-1]
    order = []
    while choices:
        if not order:
            k = min(choices)
        else:
            p = order[-1]
            k = min(choices,key=lambda x:(sum(((v>>x)^(v>>p))&1 for v in past),x))
        a = choices[k]
        choices.pop(k)
        choices.pop(a[-1],None)
        order.extend(a)
    return tuple(order)


@lru_cache(maxsize=64)
def best(order,past,mid):
    # Compute by top-down recursion with raw masks, independent of signatures.
    @lru_cache(maxsize=None)
    def node(i,j):
        if i+1==j:
            return 0,order[i]
        mask = sum(1<<x for x in order[i:j])
        mixed = sum(0<v&mask<mask for v in past)
        choices = [(i+j)//2] if mid else range(i+1,j)
        cost,k = min((node(i,k)[0]+node(k,j)[0]+mixed*fee(min(k-i,j-k)),k)
                     for k in choices)
        return cost,[node(i,k)[1],node(k,j)[1]]
    @lru_cache(maxsize=None)
    def forest(j):
        if j==0:
            return 0,[]
        cost,i = min((forest(i)[0]+node(i,j)[0]+len(past)*fee(j-i),i) for i in range(j))
        return cost,forest(i)[1]+[node(i,j)[1]]
    answer = forest(len(order))
    node.cache_clear()
    forest.cache_clear()
    return answer


def branch(a):
    k = len(a)//2
    return [branch(a[:k]),branch(a[k:])] if k else a[0]


def replay(v,past,blocks,arm):
    a = b = None
    keep = False
    if not past or arm=='single':
        forest = UNITS
    elif arm=='exact':
        c = {}
        for x in UNITS:
            c.setdefault(tuple((w>>x)&1 for w in past),[]).append(x)
        forest = [branch(g) for g in c.values()]
    else:
        a,forest = best(paths(UNITS,past),past,arm=='mid')
        if arm in ('live','neg'):
            b,other = best(paths(blocks,past),past,False)
            if b<a:
                keep,forest = True,other
    reads = []
    def read(t):
        m = sum(1<<x for x in seq(t))
        reads.append([m,(v&m).bit_count()])
    for root in forest:
        read(root)
        for t in subtrees(root):
            if type(t)==list and len({(v>>x)&1 for x in seq(t)})==2:
                read(min(t,key=lambda u:len(seq(u))))
    reads.append([ALL,0])
    sizes = [m.bit_count() for m,_ in reads]
    state = [list(past[-15:])+[v],forest if arm in ('live','neg') else []]
    if arm=='single':
        state = [[],[]]
    return dict(forest=forest,prices=[a,b],carry=keep,reads=reads,calls=len(reads),
                visits=sum(sizes),total=v.bit_count()+sum(map(fee,sizes)),bytes=len(dump(state)))


def links(events):
    depth,old,high,streak,longest = {},[],0,0,0
    seen = []
    for i,e in enumerate(events):
        v,live = e['mask'],e['live']
        past = tuple(seen[-16:])
        for arm in ARMS:
            flip = ALL if arm=='neg' else 0
            assert replay(v^flip,tuple(w^flip for w in past),old,arm)==e[arm]
        seen.append(v)
        streak = streak+1 if live['total']<e['fresh']['total'] else 0
        longest = max(longest,streak)
        roots = live['forest']
        now = {}
        expected = []
        if live['carry']:
            for k,t in enumerate(old):
                if type(t)==int:
                    continue
                alt = replay(v,past,old[:k]+seq(t)+old[k+1:],'live')
                delta = alt['total']-live['total']
                changed = alt['reads']!=live['reads']
                expected.append(dict(root=k,changed=changed,delta=delta,
                                     calls=alt['calls'],visits=alt['visits'],
                                     pin=sha256(dump(alt)).hexdigest()))
                if changed and delta>0:
                    for j,r in enumerate(roots):
                        if t!=r and t in subtrees(r):
                            now[j] = max(now.get(j,0),depth.get(k,0)+1)
                            print('strict link into job',i+1,k,j,delta,now[j])
        assert expected==e['edits']
        high = max([high,*now.values()])
        depth,old = now,roots
    print('strict and loose',high,longest)


def marginal(rows,s):
    return Counter(y for x in rows for y in (x&s,(~x)&s))


def separate(a,b,n):
    assert len(a)==len(b)
    s = (1<<n)-1
    if marginal(a,s)==marginal(b,s):
        return 0
    # Equality persists under restriction. No second sweep is needed.
    for j in range(n):
        t = s^(1<<j)
        if marginal(a,t)!=marginal(b,t):
            s = t
    assert 2**s.bit_count()<=4*len(a) and s.bit_count()%2==0
    assert sum(0<x&s<s for x in a)!=sum(0<x&s<s for x in b)
    return s


def witnesses(events):
    for n in range(2,12,2):
        a,b = [[v for v in range(1<<(n-1)) if v.bit_count()%2==p] for p in (0,1)]
        full = (1<<n)-1
        assert separate(a,b,n)==full
        assert all(marginal(a,full^(1<<j))==marginal(b,full^(1<<j)) for j in range(n))
        assert separate(a,[~v if j%2 else v for j,v in enumerate(a[::-1])],n)==0
        print('sharp',n,len(a))
    masks = [e['mask'] for e in events]
    windows = [masks[i:i+16] for i in range(len(masks)-15)]
    print('all window pairs',Counter(separate(x,y,64).bit_count()
                                     for i,x in enumerate(windows) for y in windows[:i]))


def counts(events):
    def stats(d):
        return [sum(x>0 for x in d),sum(x<0 for x in d),d.count(0),sum(d)]
    for i in range(0,96,32):
        g = events[i:i+32]
        d = [z for e in g for z in e['edits']]
        print(i,[sum(e[m]['total'] for e in g) for m in ARMS],
              stats([e['fresh']['total']-e['live']['total'] for e in g if e['live']['carry']]),
              stats([z['delta'] for z in d]),sum(z['calls'] for z in d),sum(z['visits'] for z in d))
    for arm in ARMS:
        print(arm,[sum(e[arm][k] for e in events) for k in ('total','calls','visits')],
              max(e[arm]['bytes'] for e in events))
    print('flips',sum(e['mask'].bit_count() for e in events))


if __name__=='__main__':
    assert __debug__
    rows = list(map(json.loads,(ROOT/'canopy_stream.jsonl').read_text().splitlines()))
    assert len(rows)==96
    counts(rows)
    links(rows)
    witnesses(rows)
