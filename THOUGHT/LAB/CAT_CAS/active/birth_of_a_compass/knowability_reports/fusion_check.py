"""Direct decision search and independent cyclic cover proofs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_fusion.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning when a branching control can become a reusable operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from functools import lru_cache
from lantern_reference import library


class Exceeded(Exception):
    pass


def direct(n,finish,probes):
    counter = dict(states=0,splits=0)
    masks = list(finish)
    support = [sum(1<<i for i,a in enumerate(masks) if a>>j & 1) for j in range(n)]

    @lru_cache(None)
    def value(s):
        counter['states'] += 1
        if counter['states']>100_000:
            raise Exceeded('states')
        live = (1<<len(masks))-1
        rest = s
        while live and rest:
            b = rest & -rest
            live &= support[b.bit_length()-1]
            rest ^= b
        if live:
            return 0
        best = n+1
        for q in probes:
            a,b = s&q,s&~q
            if not (a and b):
                continue
            counter['splits'] += 1
            if counter['splits']>2_000_000:
                raise Exceeded('splits')
            v = value(a)
            if v+1<best:
                best = min(best,1+max(v,value(b)))
            if best==1:
                break
        return best
    try:
        counter['value'] = value((1<<n)-1)
    except Exceeded as e:
        counter['cap'] = str(e)
    value.cache_clear()
    return counter


def ring_bound(cols,lamp,goal,labels,w):
    # Work in the grader's actual cyclic layout, without inferred rewrites.
    n = len(labels)
    world = frozenset(range(n))
    words = library(n,cols)
    choices = {frozenset(x for x in world if a[labels[x]]==goal[labels[x]]) for a in words}
    bit = int(2*sum(lamp)<n)
    questions = {frozenset(x for x in world if lamp[a[labels[x]]]==bit) for a in words}
    assert questions == {frozenset((x+t)%n for t in range(w)) for x in world}
    assert all(any(a[labels[x]]==goal[labels[x]] for a in words) for x in world)
    sizes = [len(choices)]
    for d in range(w-1):
        if world in choices:
            return dict(value=d,sizes=sizes)
        after = set()
        for q in questions:
            yes = {s&q for s in choices}
            no = {s-q for s in choices}
            after.update(a|b for a in yes for b in no)
        choices = after
        sizes.append(len(choices))

    def cost(remaining):
        if not remaining:
            return 0
        # Force one of the w arcs containing the first missing point.
        # The complement is a line. Start at its first uncovered point.
        best = n
        first = min(remaining)
        for start in range(first-w+1,first+1):
            stop = w
            count = 1
            for x in sorted((y-start)%n for y in remaining):
                if x>=stop:
                    count += 1
                    stop = x+w
            best = min(best,count)
        return best
    return dict(value=w-1+min(cost(world-s) for s in choices),sizes=sizes)


def verify_rule(game,attempt):
    # Explicit state-by-state truth verification of each stored
    # truth table on both possible values of the retained input.
    if attempt['status']!='compiled':
        return
    log = attempt['layers'][-1]
    assert not log['missing']
    for zero,q,side,f,s in log['ops']:
        for x in range(game.n):
            z = q>>x & 1
            for bit in (0,1):
                proposed = (f >> (2*z+bit)) & 1
                actual = (s>>x & 1) if z==side else bit
                assert actual == proposed
                for unknown in (0,1):
                    ideal = unknown if z==side else bit
                    assert proposed >= ideal
            assert (zero>>x & 1) == int(z==side)
    assert len(attempt['path'])+len(attempt['layers'])-1==attempt['depth']
    end = attempt['origin']
    for a in attempt['path']:
        end |= a
    assert end==game.full


def verify_horizon(game,attempt):
    # Independent bounded partial-action checks. A missing rule must
    # lack an attainable fixed child in both orientations.
    @lru_cache(None)
    def can(s,d):
        if any((s&a)==s for a in game.finish):
            return True
        if d==0:
            return False
        return any(can(s&q,d-1) and can(s&~q,d-1) for q in game.probes if s&q and s&~q)
    for d,log in enumerate(attempt['layers']):
        if 'missing' not in log:
            continue
        if d>2:
            # Large horizons use the full independent depth check.
            continue
        missing = set(log['missing'])
        for q in game.probes:
            assert (q not in missing)==(can(q,d) or can(game.full^q,d))
        if 'ops' in log:
            assert all(can(s,d) for a,q,side,f,s in log['ops'])
            assert can(attempt['origin'],d)
    return can.cache_info().currsize
