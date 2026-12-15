"""Reconstruct every comparison and occupied clock cell from the purchased trail alone.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter
from itertools import product
from books43 import require
from phase43 import Phase


def symbol(start,cycle,p,t):
    turns,j = divmod(t-start,len(cycle))
    return cycle[j]*(p if turns%2 else 1)


def reference(xs,program):
    """Slow verifier. No packed words, one visible sign at a time."""
    support,cooldown,depth,inverse = program
    allowed = last = 0
    events,forecasts = [],[]
    pattern = None
    bill = Counter(feed=len(xs))
    for t,x in enumerate(xs):
        if pattern and x:
            start,cycle,p = pattern
            v = symbol(start,cycle,p,t)
            if not v:
                q,j = divmod(t-start,len(cycle))
                cycle[j] = x*(p if q%2 else 1)
                bill["fill"] += 1
            elif v!=x:
                events.append((t,"drop",len(cycle),p))
                bill["drop"] += 1
                pattern = None
        if pattern is None and x*last<0 and t>=allowed:
            allowed = t+cooldown
            for d in range(1,depth+1):
                bill["scan"] += 1
                # These are two partial records at the same phase position.
                if d<support or d+support>t+1:
                    continue
                recent = xs[t+1-d:t+1]
                earlier = [0]*max(0,2*d-t-1)+xs[max(0,t+1-2*d):t+1-d]
                parity = [u*v for u,v in zip(earlier,recent,strict=True) if u and v]
                if len(parity)<support or min(parity)!=max(parity):
                    continue
                p = parity[0]
                if p<0 and not inverse:
                    continue
                pattern = (t-d+1,[r or p*e for e,r in zip(earlier,recent,strict=True)],p)
                bill["write"] += d
                events.append((t,"write",d,p))
                break
        last = x or last
        pred = 0
        if pattern:
            bill["lookup"] += 1
            pred = symbol(*pattern,t+1)
        forecasts.append(pred or last)
    payload = None
    if pattern:
        start,cycle,p = pattern
        payload = [p,[symbol(start,cycle,p,t) for t in range(len(xs),len(xs)+len(cycle))]]
    return forecasts,events,bill,payload


def validate(xs,program):
    f = Phase(program)
    forecasts,events,bill,table = reference(xs,program)
    require([f.feed(x) for x in xs]==forecasts and f.events==events and
            bill==f.work,"clock disagrees with chronological verifier")
    require(f.export()==table,"clock export")
    return events,bill,table


def exhaustive():
    count = 0
    for xs in product((-1,0,1),repeat=8):
        for p in ((2,0,4,1),(2,3,4,0)):
            validate(list(xs),p)
            count += 1
    return count
