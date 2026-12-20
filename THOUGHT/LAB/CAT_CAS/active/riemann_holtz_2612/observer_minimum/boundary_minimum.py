"""Count and rank possible signed changes with a known current count.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B boundary_minimum.py
Inputs are synthetic histograms and public ring sizes from EQUAL.md.
Compare to direct finite traces and the full window theorem in windows.py.
Results and assumptions in BOUNDARY_MINIMUM.md.
"""
from itertools import combinations_with_replacement
from math import comb
from windows import size


def blocks(k, a, b):
    """Block sizes for each possible number of strictly negative entries."""
    for q in range(min(k, a) + 1):
        yield comb(k, q) * comb(a, q) * comb(b + k - q, k - q)


def states(k, a, b):
    return sum(blocks(k, a, b))


def width(n):
    return (n - 1).bit_length()


def rank_subset(xs):
    return sum(comb(x, i) for i, x in enumerate(xs, 1))


def subset(n, q, rank):
    """Invert colex rank by peeling off the largest element."""
    if not 0 <= rank < comb(n, q):
        raise ValueError("invalid subset rank")
    result = []
    for i in range(q, 0, -1):
        n -= 1
        while comb(n, i) > rank:
            n -= 1
        result.append(n)
        rank -= comb(n, i)
    return result[::-1]


def encode(values, a, b):
    k = len(values)
    neg, ends, bars = [], [], []
    x = y = 0
    for i, d in enumerate(values):
        if d < 0:
            neg.append(i)
            x -= d
            ends.append(x - 1)
        else:
            y += d
            bars.append(y + len(bars))
    if x > a or y > b:
        raise ValueError("impossible changes")
    q = len(neg)
    offset = sum(v for i, v in enumerate(blocks(k, a, b)) if i < q)
    pair = rank_subset(neg) * comb(a, q) + rank_subset(ends)
    return offset + pair * comb(b + k - q, k - q) + rank_subset(bars)


def decode(k, a, b, code):
    if code < 0:
        raise ValueError("negative rank")
    for q, count in enumerate(blocks(k, a, b)):
        if code < count:
            break
        code -= count
    else:
        raise ValueError("rank outside codebook")
    pair, bar = divmod(code, comb(b + k - q, k - q))
    pos, end = divmod(pair, comb(a, q))
    neg = set(subset(k, q, pos))
    ends = iter(subset(a, q, end))
    bars = iter(subset(b + k - q, k - q, bar))
    x = y = -1
    result = []
    for i in range(k):
        if i in neg:
            v = next(ends)
            result.append(x - v)
            x = v
        else:
            v = next(bars)
            result.append(v - y - 1)
            y = v
    return tuple(result)


def small():
    cases = panels = checks = 0
    for m in range(1, 6):
        for n in range(8):
            groups = {}
            for hands in combinations_with_replacement(range(2*m), n):
                panels += 1
                a = sum(i < m for i in hands)
                b = n - a
                delta = tuple(hands.count(i+m) - hands.count(i) for i in range(m))
                assert sum(delta) == b - a
                # All reachable positions for horizons 0 through ceil(m/2).
                trace = {p: sum((i-p) % (2*m) < m for i in hands)
                         for p in range(-m, m+1)}
                for h in range((m+1)//2 + 1):
                    indices = list(dict.fromkeys(i % m for i in range(-h, h)))
                    k = min(len(indices), m-1)
                    values = tuple(delta[i] for i in indices[:k])
                    code = encode(values, a, b)
                    assert decode(k, a, b, code) == values
                    if k == m-1:
                        assert b-a-sum(values) == delta[next(i for i in range(m)
                                                            if i not in indices[:k])]
                    future = tuple(trace[p] for p in range(-h, h+1))
                    table = groups.setdefault((h, a), {})
                    assert table.setdefault(code, future) == future
                    checks += 1
            for (h, a), table in groups.items():
                k = min(2*h, m-1)
                count = states(k, a, n-a)
                assert set(table) == set(range(count))
                assert len(set(table.values())) == count
                cases += 1
            for k in range(m):
                counts = [states(k, a, n-a) for a in range(n+1)]
                assert counts[n//2] == max(counts)
                assert sum(counts) == size(2*k+2, k+1, n)
    print(panels, "histograms,", checks, "horizon checks,", cases, "codebooks")


def scale(m):
    n = 4*m
    a = b = n//2
    full = size(2*m, m, n)
    extra = states(m-1, a, b)
    print("slots, joint, balanced, empty", 2*m, width(full), width(extra),
          width(states(m-1, 0, n)))
    for k in (m-1, m//2):
        for c in (0, a, n, 1, n-1):
            length = states(k, c, n-c)
            for rank in (0, 1, length//2, length-1):
                values = decode(k, c, n-c, rank)
                assert encode(values, c, n-c) == rank
                last = n-2*c-sum(values)
                assert sum(map(abs, values)) + abs(last) <= n
    lo, hi = 0, a
    while hi-lo > 1:
        c = (lo+hi)//2
        if width(states(m-1, c, n-c)) <= 4*m:
            lo = c
        else:
            hi = c
    fits = width(states(m-1, lo, n-lo))
    misses = width(states(m-1, hi, n-hi))
    assert fits <= 4*m < misses
    print("last fitting minority count, bits, next", lo, fits, misses)
    for label, count in (("given count", lambda k: states(k, a, b)),
                         ("joint", lambda k: size(2*k+2, k+1, n))):
        lo, hi = 0, m-1
        while hi-lo > 1:
            k = (lo+hi)//2
            if width(count(k)) <= 4*m:
                lo = k
            else:
                hi = k
        assert width(count(lo)) <= 4*m < width(count(hi))
        h = lo//2
        print(label, "k, bits, next", lo, width(count(lo)), width(count(hi)),
              "h, bits, next", h, width(count(2*h)), width(count(min(2*h+2,m-1))))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    small()
    for half in (128, 512):
        scale(half)
