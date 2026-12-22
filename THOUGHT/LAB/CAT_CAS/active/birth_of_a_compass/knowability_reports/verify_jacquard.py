"""Check unidentified routes from scratch and price alternative installations.

FRAME: readout
OFF-FRAME: anonymous route learning from disposable rehearsals
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_jacquard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile predictable experiments across unidentified recurring routes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
from jacquard import MODES


def words(values,subset):
    return Counter(v&subset for v in values)


def from_scratch(tx,rx,t,u):
    current = ((1<<u)-1)<<(3*t)
    old = (1<<(3*t))-1
    possible = []
    before = set()
    for s in range(1<<t):
        active = sum(7<<(3*r) for r in range(t) if s>>r&1)
        if words(tx,old^active)!=words(rx,old^active):
            continue
        if words(tx,active|current)==words(rx,active|current):
            possible.append(s)
            if u==2:
                before.add(active|current)
    return possible,before


def predict(tx,rx,h,sent,answer,rules):
    # Connect all sender labels meeting the same receiver in any explanation.
    graph = {x:{x} for x in h}
    attachments = [set() for _ in h]
    for rule in rules:
        supports = defaultdict(set)
        for i,v in enumerate(tx):
            supports[v&rule].add(h[i])
        for k,v in enumerate(rx):
            attachments[k].update(supports[v&rule])
    assignments = dict(zip(h,sent))
    for i,neighbors in enumerate(attachments):
        assert neighbors and {assignments[x] for x in neighbors}=={answer[i]}
        v = min(neighbors)
        graph[v].update(neighbors)
        for x in neighbors:
            graph[x].add(v)
    unseen = set(h)
    size = 0
    while unseen:
        stack = [unseen.pop()]
        size += 1
        while stack:
            new = graph[stack.pop()]&unseen
            stack.extend(new)
            unseen.difference_update(new)
    return size


def loss(h):
    return sum(comb(n,2) for n in Counter(h).values())


def audit_round(h,z,past,route,now,t):
    buckets = defaultdict(list)
    for i,a in enumerate(h):
        buckets[a].append(i)
    pairs = [p for part in buckets.values() for p in combinations(part,2)]
    diffs = [h[route[i]]^h[route[j]] for i,j in pairs]
    basis = [0]
    for j in range(t+1):
        vec = int.from_bytes(bytes((x>>j)&1 for x in diffs),'little')
        basis += [v^vec for v in basis]
    affine = len(pairs)-max(v.bit_count() for v in basis)
    pilot = min(sum(((f>>(z[i]&3))^(f>>(z[j]&3)))&1==0 for i,j in pairs)
                for f in range(0,16,2))
    novel = None
    if past is not None:
        for i,j in pairs:
            a,b = route[i],route[j]
            if now[i]!=now[j] and past[a]==past[b]:
                assert h[a]!=h[b]
                novel = [i,j,a,b]
                break
    value = loss(now)
    return dict(pairs=value,pilots=pilot,affine=affine,novel=novel,
                strict=value<min(pilot,affine))


def verify(bits,routes,logs):
    scores = {}
    events = []
    for mode in MODES:
        h,z = list(bits),[0]*256
        tx,rx = [0]*256,[0]*256
        past = None
        assert len(logs[mode])==24
        for j,trial in enumerate(logs[mode]):
            t,u = divmod(j,3)
            route = routes[t]
            labels = list(zip(h,z))
            assert sorted([a,b,n] for (a,b),n in Counter(labels).items())==trial['hist']
            mask = set(trial['mask'])
            assert mask<=set(h) and len(mask)==len(trial['mask'])
            sent = [int(a in mask) for a in h]
            answer = [sent[i] for i in route]
            if mode=='live':
                candidates,rules = from_scratch(tx,rx,t,u)
                assert candidates==trial['options']
            if u==2:
                pred = {(a,b):v for a,b,v in trial['forecast']}
                assert [pred[k] for k in labels]==answer
                new = [2*a+b for a,b in zip(h,answer)]
                if mode=='live':
                    size = predict(tx,rx,h,sent,answer,rules)
                    assert trial['width']==size
                    event = audit_round(h,z,past,route,new,t)
                    event.update(width=size,options=len(candidates))
                    events.append(event)
                past,h = h,new
            else:
                z = [2*a+b for a,b in zip(z,answer)]
            tx = [v+(a<<j) for v,a in zip(tx,sent)]
            rx = [v+(a<<j) for v,a in zip(rx,answer)]
        scores[mode] = loss(h)
    links = [j+2 for j,(a,b) in enumerate(zip(events,events[1:]))
             if a['strict'] and b['strict'] and b['novel'] is not None]
    return dict(scores=scores,events=events,links=links)
