"""Post-grade. Find a shortest fixed experiment separating two compatible signed periods.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from math import gcd
from collections import deque
from scalar58 import oracle


def phase(h,p,k,q):
    g = gcd(h,k)
    a,b = k//g,h//g
    if p**a!=q**b:
        return None
    r = p if b%2 else q
    if r**b!=p or r**a!=q:
        raise ValueError("gauge")
    return g,r


def shortest(events,h,p,k,q,dates):
    # Each observed sign pins one vertex on each side. After multiplying
    # x(t) by r^(t//g), a potential shared reading is an equality edge.
    # Any path between opposite pins is impossible to satisfy jointly.
    # Without one, give each connected component its pin or a free sign.
    g,r = phase(h,p,k,q)
    yes,no = set(),set()
    for t,x in events:
        (yes if x*r**(t//g)==1 else no).update((t%h,h+t%k))
    if yes&no:
        raise ValueError("individual law already contradicted")
    if oracle(events,g,r) is not None:
        return None
    # Use lazy adjacency on an interval. Explicit lists for small tests.
    def incident(v):
        rem,width = (v,h) if v<h else (v-h,k)
        if type(dates) is range and dates.step==1:
            return range(dates.start+(rem-dates.start)%width,dates.stop,width)
        return (t for t in dates if t%width==rem)
    queue = deque(sorted(yes))
    previous = dict.fromkeys(yes)
    while queue:
        v = queue.popleft()
        if v in no:
            path = []
            while previous[v]:
                v,t = previous[v]
                path.append(t)
            return sorted(path)
        for t in incident(v):
            u = h+t%k if v<h else t%h
            if u not in previous:
                previous[u] = v,t
                queue.append(u)


def generate(events,h,p,dates):
    # Generate candidate widths by cancelling a factor then growing
    # another, all within the inherited 11-fold and 639 limits.
    options = []
    for b in range(1,12):
        g,d = divmod(h,b)
        if d or g<57:
            continue
        for a in range(1,min(11,639//g)+1):
            if a==b or gcd(a,b)>1:
                continue
            k = a*g
            for q in (1,-1):
                if phase(h,p,k,q):
                    fits = oracle(events,k,q)
                    if fits is not None:
                        trial = shortest(events,h,p,k,q,dates)
                        options.append((fits[0],k,q,trial))
    return sorted(options,key=lambda v:(-v[0],v[1],-v[2]))
