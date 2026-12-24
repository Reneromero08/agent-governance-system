"""Semantic whole-sweep rules and proof rank search on an implicit graph.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_branching
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: proof and finite transfer, no full-core solver
Research-Gate: diagnostic inference closure and complete oracle comparison
CONSTRUCTION INPUTS: public maps, initial facts, candidate rank
VERIFICATION INPUTS: full immutable oracles, dense image families and return snapshots
REPRO: python3 -B global_branching.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong

STEPS = (S5.step_lr, S5.step_rl)


def need(ok):
    if not ok:
        raise ValueError("rank replay failed")


def mixing(step):
    active = {0}
    sizes = [1]
    while len(active) < 120:
        active = {step(q, b)[0] for q in active for b in range(2)}
        sizes.append(len(active))
        need(len(sizes) <= 14)
    rows = []
    for a, b in product(range(2), repeat=2):
        counts = [0]*4
        for q in range(120):
            h, u = step(q, a)
            _, v = step(h, b)
            counts[2*u+v] += 1
        need(min(counts) > 0)
        rows.append(counts)
    return dict(sizes=sizes, pairs=rows)


def sweep(q, bits, d):
    row = list(bits)
    for j in (reversed(range(len(row))) if d else range(len(row))):
        q, row[j] = STEPS[d](q, row[j])
    return q, tuple(row)


def views(q, bits):
    return (q,)+bits+tuple(2*u+v for u, v in zip(bits, bits[1:]))


def antichain(values):
    # Each mask is a set of allowed projection values.
    out = []
    for s in sorted(set(values), key=lambda m: (m.bit_count(), m)):
        need(s != 0)
        if not any(t & s == t for t in out):
            out.append(s)
    return tuple(out)


def advance(previous, lower, pairs, domain):
    # Dense reference. Never intersect two equal-rank premises for free.
    low = list(domain)
    if lower:
        for j, family in enumerate(lower):
            for mask in family:
                low[j] &= mask
    images = [set() for _ in domain]
    context = [(x, y) for x, y in pairs if all(bit & m for bit, m in zip(x, low))]
    need(context)
    for j, family in enumerate(previous):
        for mask in family:
            allowed = [0]*len(domain)
            for x, y in context:
                if x[j] & mask:
                    for i, bit in enumerate(y):
                        allowed[i] |= bit
            for out, m in zip(images, allowed):
                out.add(m)
    return tuple(antichain(ms) for ms in images)


def singletons(v):
    return tuple((1 << a,) for a in v)


def bounds(w):
    domain = ((1 << 120)-1,)+(3,)*w+(15,)*(w-1)
    states = list(product(range(120), product(range(2), repeat=w)))
    def points(v):
        return tuple(1 << a for a in v)
    transitions = [[(points(views(q, b)), points(views(*sweep(q, b, d))))
                    for q, b in states] for d in range(2)]
    census = Counter()
    early = None
    digest = sha256()
    for x in product(range(2), repeat=w):
        q, b = 0, x
        prev = [singletons(views(q, b))]*(w+1)
        for t in range(1, w+1):
            d = (t-1) % 2
            q, b = sweep(q, b, d)
            current = [advance(prev[r], prev[r-1] if r else None, transitions[d], domain)
                       for r in range(t)]
            # At rank t all exact predecessor facts are affordable.
            top = advance(prev[t], prev[t-1], transitions[d], domain)
            need(top == singletons(views(q, b)))
            current += [top]*(w+1-t)
            ranks = []
            for j, a in enumerate(views(q, b)):
                need(all(all(m >> a & 1 for m in fam[j]) for fam in current))
                ranks.append(next(r for r, fam in enumerate(current) if 1 << a in fam[j]))
            first, last = (1, w) if d == 0 else (w, 1)
            if ranks[first] < t and early is None:
                early = dict(x=x, t=t, bit=b[first-1], rank=ranks[first])
            if t == w:
                census[ranks[last]] += 1
            digest.update(bytes(ranks))
            prev = current
        need((q, b) == oracle_balanced_s5_pingpong(x, w))
    return dict(width=w, last=sorted(census.items()), early=early, digest=digest.hexdigest())


def holdout(w, length):
    need(w >= 2*length+1)
    outputs = []
    for bits in [(0,)*w, (1,)*w, tuple(i % 2 for i in range(w)), (0,)*(w-1)+(1,)]:
        q, b = 0, bits
        for t in range(w):
            d = t % 2
            # Free prefix and fixed suffix under a head premise.
            scan = b[::-1] if d else b
            possible = {q}
            for j, val in enumerate(scan):
                if j >= length:
                    need(len(possible) == 120)
                possible = {STEPS[d](h, v)[0] for h in possible
                            for v in ((0, 1) if j < length else (val,))}
            need(len(possible) == 120)
            q, b = sweep(q, b, d)
        need((q, b) == oracle_balanced_s5_pingpong(bits, w))
        outputs.append([q, ''.join(map(str, b))])
    return dict(width=w, outputs=outputs)


def restored_read(seed, datum, broken=False):
    z = seed ^ datum
    value = z ^ seed
    if not broken:
        z ^= value
    return value, z


def graph_search(x, tables, goal, rank, seed, stats):
    # One wire per fact. Public DAG appends a two-input Boolean gate each step.
    # Source -1, literals 2*i+b. Uniformly enumerate midpoints, without caching.
    size = 2*(len(x)+len(tables))

    def leaf(i):
        value, z = restored_read(seed, x[i])
        need(z == seed)
        stats[0] += 1
        return value

    def arc(a, b, r):
        if b < 0:
            return False
        i, v = divmod(b, 2)
        if i < len(x):
            return a == -1 and leaf(i) == v
        l, h, op = tables[i-len(x)]
        if a != -1 and a//2 not in (l, h):
            return False
        for u, w in product((0, 1), repeat=2):
            if l == h and u != w:
                continue
            if (op >> (2*u+w) & 1) == v:
                continue
            if a in (2*l+1-u, 2*h+1-w):
                continue
            if r and (prove(2*l+1-u, r-1) or prove(2*h+1-w, r-1)):
                continue
            return False
        return True

    def path(a, b, steps, r):
        if a == b:
            return True
        if steps == 1:
            return arc(a, b, r)
        half = steps//2
        return any(path(a, m, half, r) and path(m, b, steps-half, r)
                   for m in range(-1, size))

    def prove(b, r):
        # Follow any public projection or negation before midpoint search.
        while b//2 >= len(x):
            l, h, op = tables[b//2-len(x)]
            if op not in (3, 12):
                break
            b = 2*l+((b & 1) ^ (op == 3))
        if b//2 < len(x):
            return leaf(b//2) == (b & 1)
        return path(-1, b, len(tables)+1, r)

    # The empty-premise shortcut recognizes a discarded branch before search.
    i, v = divmod(goal, 2)
    if i >= len(x) and tables[i-len(x)][2] in (0, 15):
        return tables[i-len(x)][2] == 15*v
    return prove(goal, rank)


def circuits():
    # All first gates and all second gates, second sees the first and input 1.
    hist = Counter()
    stats = [0]
    for x, f, g in product(product(range(2), repeat=2), range(16), range(16)):
        v = (f >> (2*x[0]+x[1])) & 1
        out = (g >> (2*v+x[1])) & 1
        for seed in (0, 1):
            def test(b, r):
                return graph_search(x, [(0, 1, f), (2, 1, g)], 6+b, r, seed, stats)
            rank = next(r for r in range(3) if test(out, r))
            need(not test(out ^ 1, rank))
            hist[rank] += 1
    checks = []
    for seed in (0, 1):
        need(restored_read(seed, 1, True) == (1, 1-seed))
        for x in product(range(2), repeat=4):
            gates = [(0, 1, 6), (2, 3, 6), (4, 5, 6)]
            goal = 12+sum(x)%2
            need(not graph_search(x, gates, goal, 1, seed, stats))
            need(graph_search(x, gates, goal, 2, seed, stats))
            checks.append(goal)
        # A rank-zero fixed spine. The second input to each NOT is irrelevant.
        chain = [(i+1, 0, 3) for i in range(128)]
        need(graph_search((0, 1), chain, 2*129+1, 0, seed, stats))
        snapshot = stats[0]
        need(graph_search((0, 1), chain+[(129, 0, 0)], 260, 0, seed, stats))
        need(stats[0] == snapshot)
    return dict(ranks=sorted(hist.items()), reads=stats[0], rank_two=len(checks))


if __name__ == '__main__':
    need(sys.argv[1:] in (['--preview'], ['--record'], ['--check']))
    laws = [mixing(s) for s in STEPS]
    length = max(len(law['sizes'])-1 for law in laws)
    data = dict(source={f.name: sha256(f.read_bytes()).hexdigest() for f in
                        (Path(__file__), CORE/'core_wall2_harness.py')},
                laws=laws, small=[bounds(w) for w in range(1, 6)],
                large=[holdout(w, length) for w in (32, 33)], circuits=circuits())
    result = json.dumps(data, indent=2, sort_keys=True)+'\n'
    out = HERE/'global_branching.json'
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(out.read_text() == result)
    print(data['small'], data['circuits'])
