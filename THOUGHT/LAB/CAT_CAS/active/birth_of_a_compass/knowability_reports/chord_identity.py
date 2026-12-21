"""Post-score loop identities, absolute readings and an exact ambiguity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_chord.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing shared constraints from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
from itertools import combinations, product
import json
import sys

from audit_chord import (HERE, KEYS, SLOTS, ALL, Theory, family, signature, matches,
                         mask, admissible, expected, probe, FULL, root)


def loops():
    def along(x, path):
        def edge(a, b):
            val = x[KEYS.index(''.join(sorted((a, b))))]
            return val if a < b else -val
        return sum(edge(a, b) for a, b in zip(path, path[1:]+path[:1])) % 4
    triangles = [''.join(p) for p in combinations('0123', 3)]
    squares = ['0123', '0132', '0213']
    neg, pos = family(2), family(0)
    assert {x for x in ALL if all(along(x, c) == 2 for c in triangles)} == neg
    assert {x for x in ALL if all(along(x, c) == 0 for c in squares)} == neg | pos
    assert len([x for x in ALL if all(along(x, c) % 2 == 0 for c in triangles)]) == 512
    print('triangle sums two, triangle parity, square sums zero', len(neg), 512, len(neg | pos))


def graph(keys):
    color = {}
    parts = 0
    odd = False
    for start in '0123':
        if start in color:
            continue
        parts += 1
        color[start] = 0
        queue = [start]
        for a in queue:
            for edge in keys:
                if a not in edge:
                    continue
                b = edge.replace(a, '')
                if b in color:
                    odd |= color[b] == color[a]
                else:
                    color[b] = 1-color[a]
                    queue.append(b)
    return parts, odd, sum(color.values())


def count_extensions():
    variants = [family(2), family(2) | family(0)]
    safe = {x: admissible(dict(enumerate(x))) for x in variants[1]}
    checked = 0
    for flags in product((False, True), repeat=6):
        used = [j for j in SLOTS if flags[j]]
        parts, odd, split = graph([KEYS[j] for j in used])
        for mixed, space in enumerate(variants):
            groups = {}
            for x in space:
                groups.setdefault(tuple(x[j] for j in used), []).append(x)
            for group in groups.values():
                assert len(group) == 4**(parts-1)*(2 if mixed and not odd else 1)
                portfolio = set(FULL)
                for x in group:
                    portfolio.intersection_update(safe[x])
                if parts > 1:
                    assert not portfolio
                elif mixed and not odd:
                    assert len(portfolio) == (4 if split == 2 else 0)
                else:
                    assert portfolio
                checked += 1
    print('viable partial records checked across both families', checked)


def replay(rows, mixed):
    t = Theory()
    settings = [(d, sign, signature(d, sign)) for sign in ((2, 0) if mixed else (2,))
                for abc in product(range(4), repeat=3) for d in [(0,)+abc]]
    target = mask({x for _, _, x in settings})
    counts, protected, fixed = Counter(), Counter(), []
    wrong = filled = 0
    for i, row in enumerate(rows, 1):
        x = row['arms']['live']
        if x['winner']:
            seen = {int(j): v for j, v in x['row'].items()}
            n, extra = t.infer(seen)
            assert x['before'] == [n, {str(j): z for j, z in extra.items()}]
            filled += len(extra)
            truth = signature(row['d'], row['sign'])
            wrong += sum(truth[j] != z for j, z in extra.items())
            t.observe(seen)
            word, cells = x['word'], row['cells']
            assert word == ''.join(cells)
            # Recover the already purchased ordinary return from the verified
            # plant. The online memory kept ratios only.
            lamp = expected(cells, tuple(row['d']), row['sign'], tuple(word))
            fits = [(d, s, a) for d, s, a in settings if all(a[j] == z for j, z in seen.items())]
            def signal(d, shift=0):
                return root(sum(d[int(b)]+shift for _, b in cells))
            absolute = [(d, s, a) for d, s, a in fits if signal(d) == lamp]
            free = [d for d, _, _ in fits if any(signal(d, k) == lamp for k in range(4))]
            assert len(free) == len(fits) and absolute
            def shared(frames):
                p = set(FULL)
                for _, _, a in frames:
                    p.intersection_update(admissible(dict(enumerate(a))))
                return len(p)
            counts[len(fits), len(absolute)] += 1
            protected[shared(fits), shared(absolute)] += 1
        if t.space == target:
            fixed.append(i)
    assert fixed == list(range(fixed[0], 73))
    print('exact from', fixed[0], 'filled', filled, 'wrong', wrong,
          'frame counts', dict(counts), 'safe counts', dict(protected))


def ambiguity(rows):
    r = rows[39]
    cells = r['cells']
    frames = [((0, 1, 1, 1), 0), ((0, 3, 1, 1), 2)]
    assert all(any(tuple(s['d']) == d and s['sign'] == c for s in rows) for d, c in frames)
    def invariant(d, c):
        x = signature(d, c)
        return [x[KEYS.index(p)] for p in cells], sum(d[int(b)] for _, b in cells) % 4
    assert invariant(*frames[0]) == invariant(*frames[1])
    # An independent direct check of every ordinary word with nonzero support.
    for flips in product((False, True), repeat=len(cells)):
        w = tuple(''.join(c[::-1] if f else c for c, f in zip(cells, flips)))
        a, b = [expected(cells, d, c, w) for d, c in frames]
        assert a == b and a
    future = [{p for p in FULL if expected(KEYS, d, c, probe(p, 12))} for d, c in frames]
    assert not future[0] & future[1] and list(map(len, future)) == [15, 6]
    print('device 40, common invariant', invariant(*frames[0]), 'future program counts', *map(len, future))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    rows = [json.loads(s) for s in (HERE/'chord_stream.jsonl').read_text().splitlines()]
    assert len(rows) == 145
    loops()
    count_extensions()
    replay(rows[:72], False)
    replay(rows[72:144], True)
    ambiguity(rows[72:144])
