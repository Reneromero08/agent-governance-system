"""Reference replay using first observations, direct signs and explicit classes.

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


def oracle(events,h,p,requested=()):
    # Extend Flash reference. A conflict anywhere should reject the
    # candidate, including when the requested targets miss that class.
    seeds = {}
    hits = 0
    for t,x in events:
        t0,x0 = seeds.setdefault(t%h,(t,x))
        if t0!=t:
            if x0*p**((t-t0)//h)!=x:
                return None
            hits += 1
    values = []
    for t in requested:
        q = seeds.get(t%h)
        values.append(0 if q is None else q[1]*p**((t-q[0])//h%2))
    return hits,values


def explicit(events,level,top):
    rows = []
    for h in range(1,top+1):
        for p in (1,-1):
            answer = oracle(events,h,p)
            if answer and answer[0]>=level:
                rows.append((answer[0],h,p))
    return sorted(rows,key=lambda q:(-q[0],q[1],-q[2]))


def momentary(n,slots):
    # Number of repeat predictions as overlaps of consecutive
    # observations, across any number of intervening erasures.
    return len(slots)-len({v%n for v in slots})
