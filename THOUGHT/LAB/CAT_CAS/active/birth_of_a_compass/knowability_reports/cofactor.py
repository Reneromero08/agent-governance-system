"""Incremental quotient compiler. Only ask sees the device.

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B audit_cofactor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from fractions import Fraction
from itertools import product


def order(parts, prior, adaptive):
    def key(i):
        size = parts[i][-1][0].bit_count()
        yes, total = prior.get(str(size), (0, 0))
        rate = Fraction(yes + 1, total + 2) if adaptive else 0
        return -rate, -size, i
    return sorted(range(len(parts)), key=key)


def tree(indices, parts, prior, retained, stats):
    # Integer masses for the first hit, conditional on at least one.
    # Each test drops a prefix and keeps all the known hits.
    n = len(indices)
    mass = [0]
    suffix = [0] * (n + 1)
    denom = 1
    data = []
    for i in indices:
        size = parts[i][-1][0].bit_count()
        yes, total = prior.get(str(size), (0, 0))
        data.append((yes + 1, total + 2))
        denom *= total + 2
    for yes, total in data:
        denom //= total
        mass.append(mass[-1] + denom * yes)
        denom *= total - yes
    suffix[n] = 65 + sum(parts[i][-1][1].bit_count() for i in retained)
    for a in reversed(range(n)):
        suffix[a] = suffix[a+1] + parts[indices[a]][-1][1].bit_count()
    value, pivot = {}, {}
    for width in range(1, n + 1):
        for a in range(n + 1 - width):
            b = a + width
            if width == 1:
                value[a,b] = 0
                continue
            stats['splits'] += width - 1
            value[a,b], pivot[a,b] = min(
                (value[a,k] + value[k,b] + (mass[b]-mass[a])*suffix[k], k)
                for k in range(a+1, b))
    return pivot


def identify(parts, prior, probe, mode, stats):
    adaptive = mode not in ('single', 'mid')
    todo = order(parts, prior, adaptive)
    full = probe(todo)
    if full == probe([]):
        return []
    if mode == 'single':
        return [i for i in todo if probe([j for j in todo if j != i]) > full]
    hits = []
    while todo and probe(hits) > full:
        a, b = 0, len(todo)
        pivot = tree(todo, parts, prior, hits, stats) if adaptive else {}
        while b - a > 1:
            k = pivot[a,b] if adaptive else (a + b)//2
            if probe(hits + todo[k:]) > full:
                b = k
            else:
                a = k
        hits.append(todo[a])
        todo = todo[a+1:]
    return hits


def extend(parts, prior, bit, ask, mode, stats):
    # A factor is a table of (closure, generator, value), with top last.
    seen = {}
    def measure(r, v):
        if r not in seen:
            seen[r] = ask(bit | r) - v
        return seen[r]

    def probe(ids):
        return measure(sum(parts[i][-1][1] for i in ids),
                       sum(parts[i][-1][2] for i in ids))

    hits = identify(parts, prior, probe, mode, stats)
    for i, p in enumerate(parts):
        row = prior.setdefault(str(p[-1][0].bit_count()), [0, 0])
        row[0] += int(i in hits)
        row[1] += 1
    outside = [p for i,p in enumerate(parts) if i not in hits]
    domain = sum(parts[i][-1][0] for i in hits)
    # Every full probe can shed every unaffected factor for free.
    known = {}
    for r, d in seen.items():
        assert known.setdefault(r & domain, d) == d
    rows = sorted((tuple(map(sum, zip(*t))) if t else (0, 0, 0)
                   for t in product(*(parts[i] for i in hits))),
                  key=lambda x:(x[2], x[1].bit_count(), x[1]))
    stats['product'] += len(rows)
    stats['peak'] = max(stats['peak'], len(rows))
    n = len(rows)
    low, high = [0]*n, [known[0]]*n

    def fix(j, d):
        assert low[j] <= d <= high[j]
        low[j] = high[j] = d
        if mode == 'direct':
            return
        y, _, w = rows[j]
        for i,(x, _, v) in enumerate(rows):
            if x & y == x:
                low[i] = max(low[i], d)
                high[i] = min(high[i], w + d - v)
            elif x & y == y:
                low[i] = max(low[i], w + d - v)
                high[i] = min(high[i], d)
            assert low[i] <= high[i]

    for i,(_, r, _) in enumerate(rows):
        if r in known:
            fix(i, known[r])
    for i,(_, r, v) in enumerate(rows):
        if r in known:
            continue
        if mode != 'direct' and low[i] == high[i]:
            stats['deduced'] += 1
        else:
            fix(i, measure(r, v))

    table = {}
    def install(c, r, v):
        if c in table:
            old, w = table[c]
            assert v == w
            if (old.bit_count(), old) <= (r.bit_count(), r):
                return
        table[c] = r, v

    for i,(x, r, v) in enumerate(rows):
        install(x | (bit if low[i] == 0 else 0), r, v)
        c = x | bit
        for j,(y, _, w) in enumerate(rows):
            if x & y == x and w + low[j] == v + low[i]:
                c |= y
        install(c, r | bit, v + low[i])
    changed = [(c, *table[c]) for c in sorted(table)]
    assert changed[-1][0] == domain | bit
    return sorted(outside + [changed], key=lambda p:p[-1][0] & -p[-1][0]), changed


def predict(parts, mask):
    return sum(min(v for c,_,v in p if mask & p[-1][0] & ~c == 0)
               for p in parts)


def learn(n, prior, read, mode):
    log, steps, parts = [], [], []
    stats = dict(splits=0, product=0, peak=0, deduced=0)
    visits = 0
    for i in range(n):
        bit = 1 << i
        def ask(x):
            nonlocal visits
            visits += x.bit_count()
            assert bit <= x < 2*bit and len(log) < 32768 and visits <= 8000000
            v = read(x)
            log.append([x, v])
            return v
        parts, changed = extend(parts, prior, bit, ask, mode, stats)
        steps.append([len(log), changed])
    return dict(log=log, steps=steps, stats=stats, calls=len(log),
                visits=visits, total=64*len(log)+visits), parts
