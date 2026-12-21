"""One self-extending recipe table. No environmental model or grading access.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive construction and reuse of observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic reversible finite tables, no speed claim
"""
from hashlib import sha256


class Limit(Exception):
    pass


def mix(a,b):
    return '+' + a + b


def readout(probe, term):
    return probe.replace('?',term)


def learn(lamp, inherited=(), flat=False, blocked=lambda probe: False):
    # A context is a recipe with one hole. Its children plug a new
    # experiment into that hole. Stocks are the only named preparations.
    cache = {}
    spent = 0
    log = []
    probes = ['?']
    model = None

    def ask(q):
        nonlocal spent
        if q not in cache:
            cost = 2*q.count('+')
            if cost > 256 or len(cache) >= 25000 or spent+cost > 2000000:
                raise Limit
            cache[q] = lamp(q)
            spent += cost
        return cache[q]

    def key(t):
        return tuple(ask(readout(p,t)) for p in probes)

    def close():
        # Discover representatives by solving the current prediction task.
        rows = {}
        frontier = {}
        todo = ['a','b']
        for q in todo:
            sig = key(q)
            if sig not in rows:
                rows[sig] = q
                for other in rows.values():
                    todo.append(mix(other,q))
                    if other != q:
                        todo.append(mix(q,other))
            frontier[q] = rows[sig]
        return list(rows.values()), frontier

    def candidates(frontier):
        if flat:
            for t in ('a','b'):
                yield mix('?',t), 0, False
                yield mix(t,'?'), 0, False
            return
        for p in inherited:
            yield p, None, True
        for i,old in enumerate(probes):
            for t in frontier:
                yield readout(old,mix('?',t)), i, False
                yield readout(old,mix(t,'?')), i, False

    try:
        while True:
            rows, frontier = close()
            aliases = [(a,b) for a,b in frontier.items() if a!=b]
            seen = set(probes)
            found = False
            for p, parent, borrowed in candidates(frontier):
                if p in seen:
                    continue
                seen.add(p)
                if blocked(p):
                    continue
                for a,b in aliases:
                    if ask(readout(p,a)) != ask(readout(p,b)):
                        log.append(dict(probe=p, parent=parent, witness=[a,b],
                                        inherited=borrowed, states=len(rows),
                                        reads=len(cache), operations=spent))
                        probes.append(p)
                        found = True
                        break
                if found:
                    break
            if not found:
                index = {q:i for i,q in enumerate(rows)}
                model = dict(stocks=[index[frontier[t]] for t in 'ab'],
                             lamp=[ask(t) for t in rows],
                             table=[[index[frontier[mix(x,y)]] for y in rows]
                                    for x in rows], samples=rows)
                break
    except Limit:
        pass
    digest = sha256()
    for q,v in cache.items():
        digest.update((q+str(v)+'\n').encode())
    return dict(probes=probes, steps=log, model=model, reads=len(cache),
                operations=spent, query_bytes=sum(map(len,cache)),
                transcript=digest.hexdigest())


class Compass:
    def __init__(self):
        self.library = []

    def enter(self, lamp):
        result = learn(lamp, self.library)
        for probe in result['probes'][1:]:
            if probe not in self.library:
                self.library.append(probe)
        return result
