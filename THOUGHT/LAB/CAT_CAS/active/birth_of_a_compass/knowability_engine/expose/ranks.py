"""Try to break the proposed odd cyclic pair classification with rank-only tests.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from math import gcd
from pathlib import Path
import json
import sys


def ranks(h, k):
    return [min(i*k % h, -i*k % h) for i in range(h//2+1)]


def trap(h, k):
    m = h//2
    if k in (2, m):
        return "parabola"
    if k in (0, 1):
        return "line"
    if gcd(h, k) > 1:
        assert max(Counter(ranks(h, k)).values()) >= 3
        return "repeat"
    j = (h+k//2)//k
    d = abs(h-j*k)
    if j == 3 and d == 1 and k > 3:
        x = ranks(h, k)
        assert x[3] == 1
        # Check the transpose directly.
        assert all(x[r] == t for t, r in enumerate(ranks(h, 3)))
        k, j, d = 3, (h+1)//3, 1
    r = ranks(h, k)
    a = j if d >= 2 else j-1
    assert 0 < a < m
    assert min(r[:a]) < r[a] < max(r[:a])
    assert min(r[a+1:]) < r[a] < max(r[a+1:]), (h, k, a, r)
    return "interior"


if __name__ == "__main__":
    stats = Counter(trap(h, k) for h in range(5, 502, 2) for k in range(1+h//2))
    print(sum(stats.values()), stats)
    target = Path(__file__).with_name("ranks.json")
    text = json.dumps(stats, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--record"]:
        with target.open("x") as f:
            f.write(text)
    elif target.read_text() != text:
        raise ValueError("rank drift")
