"""Exact, read-only check of the spectral invariant for Compass lap shapes."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
import sys


def orbit(word, n):
    """All rotations of the word and its reflection (least significant site first)."""
    mask = (1 << n) - 1
    reverse = int(format(word, f"0{n}b")[::-1], 2)
    return {((x << j) | (x >> (n - j))) & mask for x in (word, reverse) for j in range(n)}


def profile(word, n):
    """C[d] = number of ordered marked pairs at offset d, including C[0]."""
    return tuple((word & ((word >> d) | (word << (n - d)))).bit_count()
                 for d in range(n // 2 + 1))


def census(n, weight=None):
    words = range(1 << n) if weight is None else (
        sum(1 << i for i in sites) for sites in combinations(range(n), weight))
    seen = set()
    groups = defaultdict(list)
    for word in words:
        if word in seen:
            continue
        members = orbit(word, n)
        seen.update(members)
        groups[profile(word, n)].append(min(members))
    total = 1 << n if weight is None else comb(n, weight)
    if len(seen) != total:
        raise ValueError("Incomplete orbit cover")
    return groups


def verify_laps(groups):
    """Cross-check every mask with the Compass site action and direct pair counts."""
    import numpy as np

    ids = {}
    for h in range(2048):
        x = [(h >> i) & 1 for i in range(11)]
        label = min(sum(x[(j + sign*i) % 11] << i for i in range(11))
                    for j in range(11) for sign in (1, -1))
        counts = tuple(sum(x[i]*x[(i+d) % 11] for i in range(11)) for d in range(6))
        if groups.get(counts) != [label] or profile(h, 11) != counts:
            raise ValueError(f"Shape mismatch at {h}")
        if sum(counts[1:]) != comb(sum(x), 2):
            raise ValueError("Pair total mismatch")
        # A numerical cross-check only. All partitions use exact integer keys.
        power = np.abs(np.fft.fft(x)) ** 2
        if not np.allclose(np.fft.ifft(power)[:6], counts, rtol=0, atol=1e-10):
            raise ValueError(f"FFT mismatch at {h}")
        ids[label] = counts

    for k, expected in enumerate(({12: 1}, {32: 5}, {64: 5, 66: 5},
                                   {100: 5, 102: 5}, {126: 5}, {126: 1})):
        subsets = combinations(range(1, 6), k)
        sizes = Counter(len({tuple(c[i] for i in (0, *lags)) for c in ids.values()})
                        for lags in subsets)
        if sizes != expected:
            raise ValueError((k, sizes))
        print(f"Count + {k} spacings: {dict(sorted(sizes.items()))} (classes: subsets)")
    if ids[17][:4] != ids[33][:4] or len({c[:4] for c in ids.values()}) != 102:
        raise ValueError("Three-spacing control changed")


def forecast():
    """Pool named-lap rows only. Keep all 126 blind outcomes and the same sensor."""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from CAT_CAS._lib.compass_paths import sensor_paths
    sys.path[:0] = sensor_paths("lost_origin")
    from lap_law import REP, joint, table_hash
    from origin_source import read

    cfg = read("design.json")["detected"]["shape"]
    shared, independent, den = joint(12, 3)
    if (len(REP) != 126 or (cfg["r"], cfg["t"]) != (12, 3)
            or table_hash(shared) != cfg["shared"] or table_hash(independent) != cfg["independent"]):
        raise ValueError("Unexpected Compass sensor or joint laws")
    prior = read("transfer.json")
    unit = prior["unit"]
    gains = []
    for k in range(6):
        keys = [profile(h, 11)[:k+1] for h in REP]
        _, ids = np.unique(keys, axis=0, return_inverse=True)
        pool = np.eye(max(ids)+1, dtype=object)[ids].T
        p, q = pool @ shared, pool @ independent
        weights = p.sum(axis=1)
        if sum(weights) != den or not np.array_equal(weights, q.sum(axis=1)):
            raise ValueError("Marginal mismatch")
        lo = sum(unit * sum(v*v for v in row) // (den*w) for row, w in zip(p-q, weights))
        hi = lo + len(p)
        if k in (0, 4, 5):
            left, right = prior["count" if k == 0 else "shape"]
            if lo > right or hi < left:
                raise ValueError("Recorded Brier gain mismatch")
        gains.append(lo)
        print(f"Lags 1..{k}: {len(p)} states, Brier gain [{lo},{hi}] / {unit} = {lo/unit:.10f}")
    if not (all(x < y for x, y in zip(gains[:4], gains[1:])) and gains[4] == gains[5]):
        raise ValueError("Unexpected forecast ordering")


def check():
    for n, weight, expected in ((11, None, {1: 126}), (12, None, {1: 178, 2: 23}),
                                (22, 8, {1: 6255, 2: 540, 3: 35})):
        groups = census(n, weight)
        if Counter(map(len, groups.values())) != expected:
            raise ValueError(f"Unexpected multiplicity at n={n}")
        print(f"{n} sites: {sum(map(len, groups.values()))} shapes, {len(groups)} profiles")
        if n == 11:
            verify_laps(groups)
    x, y = 1751, 9193
    if y in orbit(x, 22) or profile(x, 22) != profile(y, 22) or x.bit_count() != 8:
        raise ValueError("Invalid 22-site collision")
    print("22-site witness:", x, y, profile(x, 22))
    forecast()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
