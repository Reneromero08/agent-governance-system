"""Independent tuple engine, transform identities and message partitions.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_crossings
CORE_TARGET: balanced_s5_pingpong and a linear-time source
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof audit, no full-core candidate
Research-Gate: diagnostic independent receipt and exact moment checks
CONSTRUCTION INPUTS: explicit tuple laws, field polynomial and public mask indices
VERIFICATION INPUTS: response moments, mask counts and full-tape digests
REPRO: python3 -B global_crossings_audit.py
"""
from hashlib import sha256
from itertools import product, permutations
from collections import Counter
from pathlib import Path
from math import comb
import json

HERE = Path(__file__).resolve().parent
rec = json.loads((HERE/'global_crossings.json').read_text())


def check(ok):
    if not ok:
        raise AssertionError("independent check failed")


def replay():
    group = {p: i for i, p in enumerate(permutations(range(5)))}
    identity = tuple(range(5))
    gens = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)), ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))
    table = []
    for n, info in enumerate(rec['core'], 1):
        digest = sha256()
        for x, y in product(range(1 << n), repeat=2):
            row = [(y if 1 <= j % 20 <= 10 else x) >> (j//20) & 1 for j in range(20*n)]
            p = identity
            for i in range(len(row)):
                d = i % 2
                for j in (reversed(range(len(row))) if d else range(len(row))):
                    g = gens[d][row[j]]
                    p = (p[g[0]], p[g[1]], p[g[2]], p[g[3]], p[g[4]])
                    a, b, c, e, f = p
                    row[j] ^= ((f > e and b != 1) or c == 4) if d else ((a > b and c != 2) or e == 0)
                if i == 0:
                    check(p == identity)
                    if n == 1:
                        table.append(row[1:11])
                    check(sum(bit << j for j, bit in enumerate(row[5::20])) == x & y)
            digest.update(bytes([x, y, x & y, group[p]]+row))
        check(info == dict(blocks=n, cases=4**n, visits=4**n*(20*n)**2, digest=digest.hexdigest()))
    check(len(rec['core']) == 5)
    check(list(map(list, zip(*table))) == rec['gadget']['tables'])
    check([i+1 for i, t in enumerate(zip(*table)) if sum(t) % 2] == rec['gadget']['mixed'])


def parity(v):
    return bin(v).count('1') % 2


def mul(a, b):
    value = 0
    for i in range(4):
        if a >> i & 1:
            value ^= b << i
    while value >= 16:
        value ^= 19 << (value.bit_length()-5)
    return value


def transform():
    # Count roots of each binary test polynomial, then invert the Walsh moments.
    stats = rec['masks']
    n = stats['n']
    words = range(1 << n)
    field = range(16)
    check(all(len({mul(a, b) for b in field}) == 16 for a in range(1, 16)))
    values = []
    for v in words:
        line = []
        for a in field:
            cur = 0
            for j in reversed(range(n)):
                cur = mul(a, cur) ^ (v >> j & 1)
            line.append(cur)
        values.append(line)
    spec = [16*line.count(0) for line in values]
    check(spec == stats['walsh'])
    for k in (1, 2, 4):
        nums = [sum((-1)**parity(v & t)*spec[v]**k for v in words) for t in words]
        check(all(c >= 0 and c % len(words) == 0 for c in nums))
        hist = [c//len(words) for c in nums]
        if k == 1:
            check(hist == stats['counts'])
        else:
            check([sum(c for t, c in enumerate(hist) if t.bit_count() == h)
                   for h in range(n+1)] == stats['weights'][str(k)])
            # Exact generating function at lambda = 1/2.
            lhs = sum(c << (n-t.bit_count()) for t, c in enumerate(hist))
            rhs = sum(spec[v]**k * 3**(n-v.bit_count()) for v in words)
            check(lhs*(1 << n) == rhs)
    # An input partition for each transcript, no use of the mask generator.
    cells = 0
    scores = Counter()
    for d, a, u in product(range(4), field, field):
        i = (a+d) % n
        area = 0
        for first, second, out in product(range(2), repeat=3):
            j = (u+first+d) % n
            b = (j+second+1) % n
            left = [x for x in words if (x >> i & 1) == first and
                    (x >> b & 1) == (out ^ (d >> 1) ^ (first*second))]
            right = [y for y in words if y >> j & 1 == second]
            cells += int(bool(left and right))
            area += len(left)*len(right)
            for x, y in product(left, right):
                scores[x, y, d] += (-1)**(out ^ parity(values[x & y][a] & u))
        check(area == 4**n)
    # The hidden extra sign cancels from every even power and absolute value.
    check([sum(scores[x, y, d]**k for x, y in product(words, repeat=2))
           for k in (2, 4) for d in range(4)] == stats['sums'])
    best = Counter(max(abs(scores[x, y, d]) for d in range(4))
                   for x, y in product(words, repeat=2))
    check(sorted(best.items()) == list(map(tuple, stats['best_absolute'])))
    # For both controls every nonzero product row has 2^(n-1) odd masks.
    check(rec['calls'] == dict(n=n, calls=12*8**n,
          damage_detected=6*(2*4**n-3**n-2**n)*2**(n-1)))
    return cells


if __name__ == '__main__':
    for path in (HERE/'global_crossings.py', HERE.parent/'moonshot_core/core_wall2_harness.py'):
        check(sha256(path.read_bytes()).hexdigest() == rec['source'][path.name])
    print('Nonempty message rectangles', transform(), flush=True)
    replay()
    print('Full tuple runs', sum(c['cases'] for c in rec['core']),
          'steps', sum(c['visits'] for c in rec['core']))
