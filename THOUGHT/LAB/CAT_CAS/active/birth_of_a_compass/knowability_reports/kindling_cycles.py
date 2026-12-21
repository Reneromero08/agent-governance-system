"""Post-score counterexamples to identifying a closed grammar with the board.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kindling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive control from conditional actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter, deque
import json
from math import lcm
from pathlib import Path
from random import Random

import numpy as np

from audit_kindling import plant, train
from kindling import recover
from switchyard import WORD, join


def act(cols, word):
    x = np.arange(cols.shape[1])
    for p in word:
        x = cols[p, x]
    return x


def components(cols, triple):
    # Least equivalence containing the triple and stable under the pulses.
    root = list(range(cols.shape[1]))
    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    a, b, c = triple
    queue = deque([(a, b), (a, c)])
    while queue:
        x, y = queue.popleft()
        u, v = find(x), find(y)
        if u != v:
            root[u] = v
            for col in cols:
                queue.append((col[x], col[y]))
    return sorted(Counter(find(i) for i in range(len(root))).values())


def factors(x):
    d = 2
    while d*d <= x:
        if x % d == 0:
            yield d
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        yield x


def powers(perm):
    seen, cycles = set(), []
    for start in range(len(perm)):
        if start not in seen:
            cyc = []
            i = start
            while i not in seen:
                seen.add(i)
                cyc.append(i)
                i = perm[i]
            cycles.append(cyc)
    order = lcm(*(len(c) for c in cycles))
    primes = {p for c in cycles for p in factors(len(c))}
    for p in sorted(primes):
        e = order//p
        power = np.arange(len(perm))
        for c in cycles:
            for j, x in enumerate(c):
                power[x] = c[(j+e) % len(c)]
        yield e, power


def candidates(cols, trail):
    n, size = cols.shape
    xs = np.arange(size)
    for skip in range(-1, n):
        word = tuple(j for j in range(n) if j != skip)
        for e, p in powers(act(cols, word)):
            supp = np.flatnonzero(p != xs)
            if len(supp) == 3:
                yield len(word)*e, word, e, (), p
                continue
            if len(supp)*2 > size+1:
                continue
            # A commutator with a conjugate meeting the original support
            # at one point cycles exactly three points.
            occupied = p != xs
            y = supp.copy()
            for j, name in enumerate(trail):
                y = cols[name, y]
                if occupied[y].sum() != 1:
                    continue
                prefix = trail[:j+1]
                relabel = act(cols, prefix)
                q = relabel[p[np.argsort(relabel)]]
                comm = np.argsort(q)[np.argsort(p)[q[p]]]
                assert np.count_nonzero(comm != xs) == 3
                yield 4*(len(word)*e+len(prefix)), word, e, prefix, comm
                break


def small_programs(cols, seed, directions):
    # Transport a three-cycle on triples (never enumerate the full group).
    xs = np.arange(cols.shape[1])
    def support(word):
        return tuple(int(x) for x in np.flatnonzero(act(cols, word) != xs))
    first = support(seed)
    assert len(first) == 3
    words = {first: seed}
    queue = deque([first])
    while queue:
        tri = queue.popleft()
        for p, col in enumerate(cols):
            other = tuple(sorted(int(col[x]) for x in tri))
            if other not in words:
                words[other] = join((p,), words[tri], (p,))
                queue.append(other)
    def rotate(a,b,c):
        w = words[tuple(sorted((a,b,c)))]
        return w if act(cols, w)[a] == b else w[::-1]
    programs = []
    for v in directions:
        pairs = [(int(i), int(i ^ v)) for i in xs if i < i ^ v]
        parts = []
        for (a,b), (c,d) in zip(pairs[::2], pairs[1::2], strict=True):
            parts.extend((rotate(a,b,c), rotate(a,d,c)))
        word = join(*parts)
        assert (act(cols, word) == xs ^ v).all()
        programs.append(word)
    return len(words), programs


def reduced_case(row, cols, dirs, image, trail):
    # The two remaining examples have leaf coordinates already solved
    # online. Verify the proposed quotient explicitly on every start.
    if row['i'] == 12:
        keep, seed = [0,1,2], (0,2)*2
    elif row['i'] == 33:
        keep = [0,1,2,4]
        # First 51 recorded walk pulses, ignoring external leaves.
        seed = join(tuple(keep.index(q) for q in trail[:51] if q in keep))*4
    else:
        return None
    n = len(keep)
    low = lambda k: sum(((k >> p) & 1) << j for j,p in enumerate(keep))
    reduced = np.full((n, 1 << n), -1, dtype=np.intp)
    for j, p in enumerate(keep):
        for idx, x in enumerate(image):
            v = int(cols[p, x]) ^ x
            assert v in (0, dirs[p])
            y = low(idx) ^ (int(bool(v)) << j)
            assert reduced[j, low(idx)] in (-1, y)
            reduced[j, low(idx)] = y
    perm = act(reduced, seed)
    triple = np.flatnonzero(perm != np.arange(1 << n))
    assert len(triple) == 3 and components(reduced, triple) == [1 << n]
    count, programs = small_programs(reduced, seed, [1 << j for j in range(n)])
    library = {p: [keep[k] for k in w] for p,w in zip(keep, programs, strict=True)}
    for item in row['recursive']['words']:
        library.setdefault(item['p'], item['word'])
    assert sorted(library) == list(range(row['n']))
    for p, word in library.items():
        assert len(word) <= WORD
        assert (act(cols, word) == (np.arange(len(image)) ^ dirs[p])).all()
    return 'reduced', keep, len(seed), triple.tolist(), count, list(map(len, library.values()))


def prove(row):
    size = 1 << row['n']
    seed = 921174 + row['i']
    table = plant(row['basis'], row['gates'])
    paid, obs = train(table, seed)
    assert paid == row['calibration'] and paid['complete']
    dirs, image, guards = recover(obs)
    cols = np.zeros((len(dirs), size), dtype=np.intp)
    for j, g in enumerate(guards):
        for i, x in enumerate(image):
            cols[j, x] = x ^ (dirs[j] if g >> i & 1 else 0)
    assert (cols == table).all()
    rng = Random(seed)
    trail = tuple(rng.randrange(len(dirs)) for _ in range(paid['reads']))
    for cost, base, e, prefix, perm in sorted(candidates(cols, trail), key=lambda v: v[0]):
        triple = np.flatnonzero(perm != np.arange(size))
        if components(cols, triple) != [size]:
            continue
        built = None
        if size <= 16 and cost <= WORD:
            w = base*e
            if prefix:
                q = prefix[::-1]+w+prefix
                w = w+q+w[::-1]+q[::-1]
            assert (act(cols, w) == perm).all()
            count, programs = small_programs(cols, w, dirs)
            assert max(map(len, programs)) <= WORD
            built = count, list(map(len, programs))
        return base, e, len(prefix), cost, triple.tolist(), built
    return reduced_case(row, cols, dirs, image, trail)


def main():
    path = Path(__file__).with_name('kindling_stream.jsonl')
    rows = list(map(json.loads, path.read_text().splitlines()))[1:]
    assert len(rows) == 72
    for regime in ('affine', 'mixed', 'dense', 'all'):
        cases = [r for r in rows if regime in ('all', r['regime'])]
        fit = [r for r in cases if r['calibration']['complete']]
        print(regime, 'fit, reachable, reads', len(fit),
              sum(r['reach'] == 1 << r['n'] for r in cases),
              sum(r['calibration']['reads'] for r in cases))
        for mode in ('primitive','feedback','recursive'):
            print(mode, 'any, full, algebraic directions, delivered, deployment, unseen pairs',
                  sum(bool(r[mode]['words']) for r in fit),
                  sum(len(r[mode]['words']) == r['n'] for r in fit),
                  sum(len(r[mode]['birth']) for r in fit),
                  sum(len(r[mode]['words']) for r in fit),
                  sum(len(w['word']) for r in fit for w in r[mode]['words']),
                  sum(len(r[mode]['words'])*((1 << r['n'])-r['calibration']['visited']) for r in fit))
    counts = Counter()
    for r in rows:
        if r['reach'] < 1 << r['n']:
            counts['unreachable'] += 1
        elif len(r['recursive']['words']) == r['n']:
            counts['delivered'] += 1
        else:
            result = prove(r)
            assert result is not None
            counts['separate words' if result[-1] else 'existence only'] += 1
            print(r['i'], r['regime'], result)
    print(counts)


if __name__ == '__main__':
    assert __debug__
    main()
