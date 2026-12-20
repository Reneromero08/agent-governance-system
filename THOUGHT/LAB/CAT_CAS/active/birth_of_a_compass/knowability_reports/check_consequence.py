"""Exact world audit for the anonymous-motor test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_consequence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 action transfer from local consequences without cross-observer event pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic observers and a common transition law
"""
from collections import Counter, defaultdict
from itertools import permutations, product
from random import Random
from check_invention import fixture
from instrument import calibrate, invent
from consequence import propose, inquire, resolve

if not __debug__:
    raise SystemExit('Run with assertions')
V = range(8)


def setup():
    rows,cols,_,coords = fixture()
    root,arms,_ = invent(calibrate(rows),cols)[3]
    rule = []
    for i in V:
        j,table = arms[(cols[root]>>i)&1]
        rule.append(table[(cols[j]>>i)&1])
    def toggles(names):
        return tuple(tuple(names.index(tuple(b^(j==k) for j,b in enumerate(h)))
                           for h in names) for k in range(3))
    local = Random(9463).sample(coords,8)
    true_maps = []
    for perm in permutations(range(3)):
        for mask in product((0,1),repeat=3):
            true_maps.append(tuple(local.index(tuple(h[p]^b for p,b in zip(perm,mask)))
                                   for h in coords))
    return tuple(rule),toggles(coords),toggles(local)[::-1],true_maps


def truth(cycle,rule,frames):
    # Independent simulator writes receiver rows directly in local order.
    result = Counter()
    for frame in frames:
        for d in (1,-1):
            next_state,msg,act = [None]*8,[None]*8,[None]*8
            for t,i in enumerate(cycle):
                j = frame[i]
                next_state[j] = frame[cycle[(t+d)%8]]
                msg[j] = rule[i]
                act[j] = rule[i]^(d<0)
            # True desired successor is defined in sender coordinates,
            # independent of how the receiver names the motors.
            desired = [None]*8
            for t,i in enumerate(cycle):
                direction = 1 if rule[i]==0 else -1
                desired[frame[i]] = frame[cycle[(t+direction)%8]]
            result[(tuple(next_state),tuple(act),tuple(msg),int(d<0),tuple(desired))] += 1
    return result


def classify(cycle,edges,rule):
    syms = []
    for d in (1,-1):
        for offset in V:
            p = dict(zip(cycle,(cycle[(offset+d*t)%8] for t in V)))
            if all((p[i],p[j]) in edges for i,j in edges):
                ok = all(rule[p[i]]==rule[i]^(d<0) for i in V)
                syms.append((d,offset,ok))
    outcome = 'no' if not all(s[2] for s in syms) else (
        'joint' if any(s[0]<0 for s in syms) else 'aligned')
    return outcome,syms


def check():
    rule,left,right,frames = setup()
    edges = {(i,t[i]) for t in left for i in V}
    counts,examples = Counter(),{}
    for tail in permutations(range(1,8)):
        if tail[0]>tail[-1]:
            continue
        cycle = (0,)+tail
        motors = tuple(tuple(cycle[(cycle.index(i)+d)%8] for i in V) for d in (1,-1))
        rows = tuple(propose(left,right,motors,rule))
        simulator = truth(cycle,rule,frames)
        expected = Counter()
        desired = {}
        for key,n in simulator.items():
            expected[key[:4]] += n
            assert desired.setdefault(key[:4],key[4])==key[4]
        assert len(rows)==96 and Counter(rows)==expected
        category,syms = classify(cycle,edges,rule)
        counts[category] += 1
        assert resolve(rows,[])=='ambiguous'
        assert resolve(rows,[(0,0)])=='inconsistent'
        full,undirected = defaultdict(set),defaultdict(set)
        for f,a,m,b in rows:
            full[f].add(a)
            undirected[frozenset(tuple(sorted(z)) for z in enumerate(f))].add(a)
        assert len(full)*len(syms)==96
        assert all((len(actions)==1)==(category!='no') for actions in full.values())
        assert all(all(tuple(1-x for x in a) in group for a in group)
                   for group in undirected.values())
        if category=='no':
            actions = next(iter(full.values()))
            examples.setdefault('collision',(cycle,syms,sorted(actions)[:2]))
        if any(d<0 and not ok for d,_,ok in syms):
            examples.setdefault('bad reflection',(cycle,syms))
        if category=='joint':
            examples.setdefault('good reflection',(cycle,syms))
        for name,fixed in [('active',False),('fixed',True)]:
            total = 0
            covered = Counter()
            for group,observed,answer in inquire(rows,3,fixed):
                # Partition tree has disjoint branches. Every simulated world
                # in this leaf must actually produce all recorded replies.
                assert all(all(f[i]==v for i,v in observed) for f,_,_,_ in group)
                assert len(observed)<=3
                covered.update(group)
                size = len(group)
                total += size
                counts[name+' calls'] += size*len(observed)
                if answer is None:
                    assert len({r[1] for r in group})>1
                    counts[name+' abstain'] += size
                    continue
                assert category!='no'
                assert all(answer==row[1] for row in group)
                untouched = set(V)-{i for pair in observed for i in pair}
                assert len(untouched)>=2
                for row in group:
                    forward = row[0]
                    reached = tuple(forward[i] if answer[i]==0 else forward.index(i) for i in V)
                    assert reached==desired[row]
                    assert all(reached[i]!=i for i in untouched)
                counts[name+' success'] += size
                counts[name+' untouched'] += size*len(untouched)
                both = len({r[2] for r in group})>1 and len({r[3] for r in group})>1
                if both:
                    counts[name+' unresolved'] += size
                    examples.setdefault(name,(cycle,observed,answer,[(r[2],r[3]) for r in group[:4]]))
                if category=='joint':
                    assert both
                    counts[name+' joint'] += size
            assert total==96 and covered==expected
    assert counts['no']+counts['joint']+counts['aligned']==2520
    print('sender',rule)
    for k,v in sorted(counts.items()):
        print(k,v)
    for k,v in examples.items():
        print(k,v)


if __name__=='__main__':
    check()
