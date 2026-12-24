"""Independent permutation witnesses and direct polynomial interpolation.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_joint
CORE_TARGET: balanced_s5_pingpong and a uniform multitape transform
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite identities and numerical controls
Research-Gate: diagnostic independent joint proof checks
CONSTRUCTION INPUTS: explicit tuple maps, public cosets and offsets
VERIFICATION INPUTS: turn histograms, complete outputs and row receipts
REPRO: python3 -B global_joint_audit.py
"""
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
from math import comb
import json

HERE = Path(__file__).resolve().parent
rec = json.loads((HERE/'global_joint.json').read_text())
group = list(permutations(range(5)))
gens = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)), ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))


def check(v):
    if not v:
        raise AssertionError("independent audit failed")


def cell(p, x, d):
    p = tuple(p[k] for k in gens[d][x])
    a, b, c, e, f = p
    flip = ((f > e and b != 1) or c == 4) if d else ((a > b and c != 2) or e == 0)
    return p, x ^ flip


def audit_turn(d):
    reach = {group[0]}
    for _ in range(13):
        reach = {cell(p, a, d)[0] for p in reach for a in (0, 1)}
    check(reach == set(group))
    for a, b in product(range(2), repeat=2):
        results = set()
        for p in group:
            h, y = cell(p, a, d)
            results.add((y, cell(h, b, d)[1]))
        check(len(results) == 4)
    digest = sha256()
    tests, least = 0, 120
    for i in range(14):
        for c, a, b in product(range(2), repeat=3):
            counts = [[0]*4 for _ in range(i+15)]
            seen = set()
            for h in group:
                # Forward traversal of the previous suffix. No inverse table.
                h, last = cell(h, b, d)
                h, first = cell(h, a, d)
                for j in range(i):
                    h, _ = cell(h, c if j == 0 else 0, d)
                seen.add(h)
                carry = None
                for j in range(i+16):
                    v = first if j == i else last if j == i+1 else 0
                    h, out = cell(h, v, 1-d)
                    if carry is not None:
                        counts[j-1][2*carry+out] += 1
                    carry = out
            check(len(seen) == 120)
            for row in counts:
                digest.update(bytes(row))
                least = min(least, *row)
                tests += 1
    check(rec['turns'][d] == dict(cases=tests, least=least, digest=digest.hexdigest()))
    check(least > 0)


def full(w):
    for x, expected in zip([(0,)*w, (1,)*w, tuple(j % 2 for j in range(w)),
                            (0,)*(w-1)+(1,)], rec['core'][str(w)], strict=True):
        p, row = group[0], list(x)
        for t in range(w):
            for j in reversed(range(w)) if t % 2 else range(w):
                p, row[j] = cell(p, row[j], t % 2)
        check([group.index(p), ''.join(map(str, row))] == expected)


def arithmetic(case):
    n, modulus = case['n'], case['modulus']
    size = 2*n*n

    def reduce(v, mod):
        while v.bit_length() >= mod.bit_length():
            v ^= mod << (v.bit_length()-mod.bit_length())
        return v

    def times(u, v):
        p = 0
        for j in range(size.bit_length()-1):
            if u >> j & 1:
                p ^= v << j
        return reduce(p, modulus)

    check(size < modulus < 2*size)
    for divisor in range(2, 1 << ((size.bit_length()-1)//2+1)):
        check(reduce(modulus, divisor))
    inv = [None]+[next(j for j in range(1, size) if times(i, j) == 1)
                  for i in range(1, size)]
    check(case['mixed'] == (comb(2*n, n) if n <= 8 else 0))
    # Vandermonde determinants equal products of pair differences.
    if n <= 8:
        for points in combinations(range(2*n), n):
            det = 1
            for i, j in combinations(points, 2):
                det = times(det, i ^ j)
            check(det != 0)

    def weight(start, i, x):
        num = den = 1
        for j in range(start, start+n):
            if i != j:
                num = times(num, j ^ x)
                den = times(den, j ^ i)
        return times(num, inv[den])

    def evaluate(start, values, query):
        acc = 0
        for j, v in enumerate(values):
            acc ^= times(v, weight(start, start+j, query))
        return acc

    adds = [[(13*i+7*t+3*i*t+1) % size for i in range(n)] for t in range(n+1)]
    prev = adds[0]
    check(prev == case['rows'][0])
    plain = prev[0]
    for t in range(1, n+1):
        prev = [evaluate((t-1)*n, prev, t*n+i) ^ c for i, c in enumerate(adds[t])]
        check(prev == case['rows'][t])
        plain ^= adds[t][0]
    check(plain == case['unmixed'] and case['missed_return'] == 2*(prev[0] & 1))
    # The same final observable can be recovered at every boundary.
    suffix = 0
    for t in reversed(range(n+1)):
        check(evaluate(n*t, case['rows'][t], n*n) ^ suffix == prev[0])
        suffix ^= evaluate(n*t, adds[t], n*n)
    # After incorporating row zero the sum includes every injection.
    check(suffix == prev[0])


if __name__ == '__main__':
    for f in (HERE/'global_joint.py', HERE.parent/'moonshot_core/core_wall2_harness.py'):
        check(sha256(f.read_bytes()).hexdigest() == rec['source'][f.name])
    for d in range(2):
        audit_turn(d)
    for w in (70, 71):
        full(w)
    print('Forward tuple witnesses and full oracles passed', flush=True)
    for case in rec['transform']:
        arithmetic(case)
    print('Projection determinants, direct interpolation and every boundary passed')
