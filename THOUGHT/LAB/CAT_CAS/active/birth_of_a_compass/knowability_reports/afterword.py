"""Synthesize signed occurrence queries and try their positive replies as proposals.

FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from itertools import combinations, product


def expand(fmt, x, z):
    return ''.join(x if c == 'X' else z for c in fmt)


def words(symbols, bound):
    return [''.join(p) for n in range(1, bound+1) for p in product(symbols, repeat=n)]


def learn():
    steps = words('01', 2)
    # A preparation is a list of moves. Its meter has no state labels.
    worlds = []
    for n in (1, 2):
        for path in product(steps, repeat=n):
            hits = {''.join(path[:i]) for i in range(n+1)}
            worlds.append((hits, ''.join(path)))
    claims = sorted({w for _, w in worlds})
    rows = [(x, hits, x == answer) for x in claims for hits, answer in worlds]
    required = set()
    for (a, x), (b, y) in combinations(worlds, 2):
        if x != y and len(a ^ b) == 1:
            q, = a ^ b
            # On both claims, removing q from the sensor language makes
            # the examples inseparable. Force the true sign on that world.
            required.update(((x, q, q in a), (y, q, q in b)))
    required = sorted(required)
    assert required
    # Evaluate candidate literal families. First eliminate those which
    # cannot be constant on the positive examples of the conjunction.
    pool = []
    rendered = samples = 0
    for fmt in words('XZ', 3):
        probes = {x: tuple(dict.fromkeys(expand(fmt,x,z) for z in steps)) for x in claims}
        rendered += len(steps)*len(claims)
        for agg in (['any','all'] if 'Z' in fmt else ['any']):
            op = any if agg == 'any' else all
            values = [op(q in hits for q in probes[x]) for x, hits, _ in rows]
            samples += len(values)
            signs = {v for v, (_,_,ok) in zip(values, rows) if ok}
            if len(signs) != 1:
                continue
            sign, = signs
            veto = {i for i, v in enumerate(values) if v != sign}
            if not veto:
                continue
            covers = {i for i, (x,q,_) in enumerate(required) if q in probes[x]}
            pool.append(([fmt,agg,int(sign)], covers, veto))
    wrong = {i for i, (_,_,ok) in enumerate(rows) if not ok}
    trials = 0
    for k in range(1, len(pool)+1):
        valid = []
        for chosen in combinations(pool, k):
            trials += 1
            if len(set.union(*(r[1] for r in chosen))) != len(required):
                continue
            if set.union(*(r[2] for r in chosen)) == wrong:
                valid.append([r[0] for r in chosen])
        if valid:
            size = min(sum(len(r[0]) for r in plan) for plan in valid)
            best = sorted(plan for plan in valid if sum(len(r[0]) for r in plan) == size)
            return best, dict(preparations=len(worlds), rows=len(rows), forced=required,
                              rendered=rendered, aggregate_evaluations=samples,
                              surviving_clauses=len(pool), sets_checked=trials)
    raise AssertionError('no separator')


def audit(plan, x, steps, read):
    for fmt, agg, sign in plan:
        op = any if agg == 'any' else all
        if op(read(expand(fmt,x,z)) for z in steps) != sign:
            return False
    return True


def recover(plans, guess, stock, steps, read, cache, reuse=True):
    # No history type or goal projection here. Any paid positive can
    # become the next object, including one which just refuted a claim.
    tried = []
    while True:
        candidates = ([guess] if not tried else [])
        if reuse:
            candidates.extend(sorted((q for q,v in cache.items() if v), key=lambda q:(-len(q),q)))
        candidates.extend(stock)
        options = (q for q in candidates if q not in tried)
        x = next(options, None)
        if x is None:
            return None, tried
        tried.append(x)
        if all(audit(p,x,steps,read) for p in plans):
            return x, tried


def direct(guess, stock, steps, read, cache, warm):
    if warm and read(guess):
        x = guess
    else:
        prior = sorted((q for q,v in cache.items() if v), key=lambda q:(-len(q),q)) if warm else []
        x = next(q for q in prior+stock if read(q))
    while True:
        y = next((x+s for s in steps if read(x+s)), None)
        if y is None:
            return x
        x = y
