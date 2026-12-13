"""TIME-01. Exact replay of two public draw-ten schedules in the 20-draw cube game."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np


WORLDS = list(combinations(range(8), 4))
EDGES = [(a, b) for a, b in combinations(range(8), 2) if (a ^ b).bit_count() == 1]
ALL = (1 << len(WORLDS)) - 1
UPGRADE = [i for i, w in enumerate(WORLDS) if {1, 2, 4} <= set(w)]
YES = sum(1 << i for i in UPGRADE)
WITH = [sum(1 << i for i, w in enumerate(WORLDS) if x in w) for x in range(8)]
COVER = [WITH[a] | WITH[b] for a, b in EDGES]
HORIZON = 20
PATHS = 12**HORIZON
BASE_SHA = "24385c030973563f322980ddabd6e2430f646ec4c299bc1a8553dc8deb8b3b2d"
FIRST_SHA = "e8454eccf732bedb93adf69b61da42c27232cf3c5fc15322864fffd59f8982c6"


def supports():
    pool = {ALL}
    for mask in COVER:
        pool |= {state & mask for state in pool}
    return sorted(pool, reverse=True)


def events(world):
    return [(x, EDGES.index(tuple(sorted((x, x ^ bit))))) for x in world for bit in (1, 2, 4)]


def certified(state):
    return bool(state) and (state & YES) in (0, state)


def relabelings(pool):
    """Map each public (support, edge) table index under all coordinate permutations."""
    index = {r: j for j, r in enumerate(pool)}
    for perm in permutations(range(3)):
        cards = [sum(((x >> i) & 1) << j for i, j in enumerate(perm)) for x in range(8)]

        def rename(values):
            return tuple(sorted(cards[x] for x in values))

        worlds = [WORLDS.index(rename(w)) for w in WORLDS]
        rows = [index[sum(((u >> i) & 1) << j for i, j in enumerate(worlds))] for u in pool]
        edges = [EDGES.index(rename(e)) for e in EDGES]
        yield (12 * np.array(rows)[:, None] + np.array(edges)).ravel()


def flips(pool):
    keys = np.array(list(map(int, Path(__file__).with_name("draw_ten_flips.txt").read_text().split())))
    if (len(keys) != 394 or not np.all(np.diff(keys) > 0)
            or keys.min() < 0 or keys.max() >= 12 * len(pool)):
        raise ValueError("Invalid draw-ten table")
    maps = list(relabelings(pool))
    closed = np.unique(np.concatenate([mapping[keys] for mapping in maps]))
    if any(not np.array_equal(np.sort(mapping[closed]), closed) for mapping in maps):
        raise ValueError("Coordinate closure failed")
    return keys, closed


def backward(pool, changes):
    """Rebuild the reset policy and value each schedule with a fixed hidden world."""
    cells = [(r, i) for r in pool for i in range(70) if (r >> i) & 1]
    lookup = {k: j for j, k in enumerate(cells)}
    index = {r: i for i, r in enumerate(pool)}
    group = np.array([index[r] for r, i in cells])
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    outcomes = [[e for x, e in events(w)] for w in WORLDS]
    edge = np.array([outcomes[i] for r, i in cells])
    dest = np.array([[lookup[r & COVER[e], i] for e in outcomes[i]] for r, i in cells])
    labels = np.array([WORLDS[i] for r, i in cells])
    # 'opened' counts continuations if the current card is revealed.
    opened = np.array([[int(certified(r & WITH[x])) for x in WORLDS[i]] for r, i in cells],
                      dtype=object)
    values = [np.zeros(len(cells), dtype=object) for _ in changes]
    tables = [[] for _ in changes]
    a, b = np.array(EDGES).T
    for remaining in range(1, HORIZON + 1):
        delta = np.zeros((len(cells), 8), dtype=object)
        delta[np.arange(len(cells))[:, None], labels] = opened - values[0][:, None]
        sums = np.add.reduceat(delta, starts, axis=0)
        baseline = sums[:, a] + sums[:, b] >= 0
        take = opened[dest, np.arange(12) // 3]
        for k, keys in enumerate(changes):
            rule = baseline.copy()
            if remaining == 11:
                rule.flat[keys] = ~baseline.flat[keys]
            tables[k].append(rule)
            values[k] = np.where(rule[group[dest], edge], take, values[k][dest]).sum(axis=1)
        if remaining < HORIZON:
            opened = sum(opened[idx] for idx in dest.T)
    return [np.stack(t) for t in tables], [v[:70].tolist() for v in values]


def forward(table, pool):
    """Count ordered histories, tracking unspent and spent certificates separately."""
    index = {r: i for i, r in enumerate(pool)}
    for world in WORLDS:
        outcomes = events(world)
        waiting, spent = {ALL: 1}, {}
        for t, rule in enumerate(reversed(table), 1):
            keep, used = defaultdict(int), defaultdict(int)
            for prior, count in waiting.items():
                for x, edge in outcomes:
                    state = prior & COVER[edge]
                    if rule[index[state], edge]:
                        used[prior & WITH[x]] += count
                    else:
                        keep[state] += count
            for prior, count in spent.items():
                for _, edge in outcomes:
                    used[prior & COVER[edge]] += count
            if sum(keep.values()) + sum(used.values()) != 12**t:
                raise ValueError("Lost path mass")
            waiting, spent = keep, used
        if waiting:
            raise ValueError("Unused purchase")
        yield sum(count for state, count in spent.items() if certified(state))


def run():
    pool = supports()
    changes = [np.array([], dtype=int), *flips(pool)]
    tables, counts = backward(pool, changes)
    hashes = [sha256(t.tobytes()).hexdigest() for t in tables]
    if hashes[:2] != [BASE_SHA, FIRST_SHA] or sum(counts[0]) != 197539370199111429046080:
        raise ValueError("Baseline or original candidate changed")
    for mapping in relabelings(pool):
        flat = tables[2].reshape(HORIZON, -1)
        if not np.array_equal(flat[:, mapping], flat):
            raise ValueError("Schedule depends on coordinate labels")
    results = {}
    for k, name in enumerate(("reset", "draw_ten", "symmetric")):
        values = counts[k]
        if list(forward(tables[k], pool)) != values:
            raise ValueError(f"Forward counts differ for {name}")
        gains = [a - b for a, b in zip(values, counts[0], strict=True)]
        if k and min(gains) <= 0:
            raise ValueError(f"Some population did not improve for {name}")
        results[name] = dict(changes=len(changes[k]), policy_sha256=hashes[k], settled=sum(values),
                             overall=sum(values) / (70 * PATHS), improved=sum(v > 0 for v in gains),
                             upgrade=sum(values[i] for i in UPGRADE) / (len(UPGRADE) * PATHS),
                             minimum_gain_paths=min(gains))
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
