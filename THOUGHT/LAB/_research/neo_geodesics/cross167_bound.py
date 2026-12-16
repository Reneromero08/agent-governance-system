"""Retrospective ceiling on joint correctness for a shared monotone scalar readout."""
from pathlib import Path
import sys

import numpy as np


def peak(pairs):
    """Maximum number of open (negative score, positive score) intervals at one cut."""
    events = {}
    for lo, hi in pairs:
        if lo < hi:
            events[lo] = events.get(lo, 0) + 1
            events[hi] = events.get(hi, 0) - 1
    live = best = 0
    for x in sorted(events):
        live += events[x]  # gap immediately above x, so equal endpoints never overlap
        best = max(best, live)
    # Independent enumeration using all possible partitions of the unique scores.
    exhaustive = max((sum(a <= x < b for a, b in pairs)
                      for x in {s for row in pairs for s in row}), default=0)
    if live or exhaustive != best:
        raise ValueError("interval count mismatch")
    return best


def main(root):
    sys.path.insert(0, str(root / "tools/qwen35-small-probe/qtape/holo/paired"))
    import exact as e
    c = e.c
    for name, expected in {
        "neural-out.npz": "68609243f3db740851f5d3c5fdaa80683786cab751e3edde480c6a5483202a9b",
        "taps.npz": "b5248b26d536c6367e2514a6bc7143d6866400f2ac1da09dc148fa0c165e1cae",
        "opening.json": "13984f10bba414d7b522db2e16ed1d2053cd53819d364132374c715a5147c382",
    }.items():
        c.check(c.sha(c.data(c.path(name))) == expected, name)
    c.check(e.execute() == c.read("exact.json"), "primary arithmetic changed")
    key = c.read("opening.json")
    _, labels = c.scenes(bytes.fromhex(key["scene"]))
    seed = bytes.fromhex(key["probe"])
    q = c.rng(seed, b"isotropic").standard_normal((32, 8, 2, 16))
    q /= np.sqrt(np.sum(q*q, axis=3, keepdims=True))
    grid = np.empty(1024)
    bank = c.arrays("neural-out", c.read("neural.json")["output"])
    grid[c.rng(seed, b"neural").permutation(1024)] = bank["score"][:1024]
    scores = grid.reshape(32, 8, 2, 2)
    status = c.arrays("taps", c.read("live.json")["taps"])["status"].reshape(32, 6, 3, 8)
    pairs = []
    total = 0
    for i, (end, action, _, _, query, _) in enumerate(labels):
        for j, origin in enumerate(query):
            x = [e.target(end[int(origin) ^ w], int(action[origin])) for w in (0, 1)]
            for k, probe in enumerate(q[i, j]):
                a, b = [e.dot(v, probe) for v in x]
                if a*b >= 0:
                    continue
                total += 1
                if not status[i, :2, 2, j].any():
                    y, z = scores[i, j, :, k].tolist()
                    pairs.append((y, z) if a < 0 else (z, y))
    c.check(total == 234 and np.isfinite(pairs).all(), "unexpected panel")
    print("discordant", total, "completed", len(pairs))
    for name, s in (("increasing", 1), ("decreasing", -1)):
        oriented = [(s*a, s*b) for a, b in pairs]
        print(name, "shared cut", peak(oriented), "per-pair cuts", sum(a < b for a, b in oriented))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
