"""Check root identities, reachable ambiguity, and two direct alternatives.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: streamed_projection
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: prefix and single-block diagnostics.
REPRO: python3 -B -W error projection_audit.py
"""
from collections import Counter
from itertools import product
from math import isqrt
from random import Random

from projection_check import c, h, packed, Source, Count


def direct(src, s, k, r, j):
    # No transform and no borrowed state. Retain only the requested digit.
    w = len(src)
    if not r:
        value = sum(src[i] << (i % k) for i in range(j*k, min(w, (j+1)*k)))
        return s.id_elem, value
    order = range((w+k-1)//k)
    rev = r % 2 == 0
    start = True
    for u in reversed(order) if rev else order:
        head, block = direct(src, s, k, r-1, u)
        if start:
            q = head
            start = False
        indices = range(min(k, w-u*k))
        if u == j:
            value = 0
        for i in reversed(indices) if rev else indices:
            q, b = (s.step_rl if rev else s.step_lr)(q, block >> i & 1)
            if u == j:
                value |= b << i
    return q, value


def paired(src, s, t):
    # Feed sweep one backwards to sweep two, then finish in place.
    group = h.S5
    inv = [group.mul[g].index(group.id_elem) for g in (group.gL0, group.gL1)]
    q, w = group.id_elem, len(src)
    for i in range(w):
        q, _ = s.step_lr(q, src[i])
    back = q
    row = [0]*w
    for i in reversed(range(w)):
        b = src[i]
        q, row[i] = s.step_rl(q, b ^ group.nlL[back])
        back = group.mul[back][inv[b]]
    assert back == group.id_elem
    for r in range(2, t):
        for i in reversed(range(w)) if r & 1 else range(w):
            q, row[i] = (s.step_rl if r & 1 else s.step_lr)(q, row[i])
    return q, tuple(row)


def setup_work(w):
    k, p, _, size, g, scale = c.setup(w)
    divisions = powers = 0
    for b in range((1 << k)+1, p+1, max(2, size)):
        for i in range(2, isqrt(b)+1):
            divisions += 1
            if b % i == 0:
                assert b < p
                break
        else:
            assert b == p
    for a in range(2, p):
        z = pow(a, (p-1)//size, p)
        powers += 2
        if pow(z, size//2, p) != 1:
            assert z == g
            break
    assert scale*size % p == 1
    print(w, 'setup divisions, powers, inverses', divisions, powers, 1)


def controls():
    rng = Random(531072)
    for w in (4, 8, 16, 32, 64, 128):
        k, p, n, size, g, scale = c.setup(w)
        setup_work(w)
        assert (1 << k) % size == 0 and p > 1 << k
        assert all(p % a for a in range(2, isqrt(p)+1))
        roots = [pow(g, a, p) for a in range(size)]
        assert len(set(roots)) == size and all(pow(z, size, p) == 1 for z in roots)
        for i, j in product(range(n), repeat=2):
            assert scale*sum(pow(z, i-j, p) for z in roots) % p == int(i == j)
        xs = product(range(2), repeat=w) if w <= 8 else [
            tuple(rng.getrandbits(1) for _ in range(w)) for _ in range(8)]
        for x in xs:
            if w <= 8:
                q1 = h.oracle_balanced_s5_pingpong(x, 1)[0]
                for i in range(w):
                    y = x[:i]+(1-x[i],)+x[i+1:]
                    assert h.oracle_balanced_s5_pingpong(y, 1)[0] != q1
            src, s = Source(x), Count()
            assert paired(src, s, w) == h.oracle_balanced_s5_pingpong(x, w)
            assert src.reads == 2*w and s.steps == w*w
            for r in ([1, 2, 4] if w == 4 else [1, 2]):
                q, y = h.oracle_balanced_s5_pingpong(x, r)
                for j in range(n):
                    src, s = Source(x), Count()
                    assert direct(src, s, k, r, j) == (q, packed(y, j, k))
                    assert src.reads == w*n**(r-1)
                    assert s.steps == w*sum(n**i for i in range(r))
    print("Root identity and direct controls passed")


def prefixes(mode):
    # A hypothetical lookup knows q and the entire reachable set for free.
    # Derive the first unambiguous prefix separately for each request.
    k, p, n, size, g, _ = c.setup(8)
    hist = Counter()
    witness = None
    for d in range(1 << k):
        groups = {}
        queries = []
        for x in product(range(2), repeat=8):
            q, y = h.oracle_balanced_s5_pingpong(x, 1)
            digits = [packed(y, i, k) for i in range(n)]
            seq = [q]
            lo = hi = point = d
            for _ in range(size):
                z = pow(g, point % size, p)
                v = sum(a*z**i for i, a in enumerate(digits)) % p
                seq.append(v)
                if mode == 'feedback' and v % 2:
                    lo -= 1
                    point = lo
                else:
                    hi += 1
                    point = hi
            for j, value in enumerate(digits):
                keys = [(j, tuple(seq[:a+1])) for a in range(size+1)]
                queries.append(keys)
                for key in keys:
                    groups.setdefault(key, {})[value] = ''.join(map(str, x))
        for keys in queries:
            a = next(i for i, key in enumerate(keys) if len(groups[key]) == 1)
            hist[a] += 1
            if a > 0 and (witness is None or a > witness[0]):
                witness = (a, d, keys[a-1], groups[keys[a-1]])
    assert sum(hist.values()) == 6144 and max(hist) <= n
    print(mode, sorted(hist.items()), 'last ambiguity', witness)


if __name__ == '__main__':
    controls()
    prefixes('feedback')
    prefixes('fixed')
