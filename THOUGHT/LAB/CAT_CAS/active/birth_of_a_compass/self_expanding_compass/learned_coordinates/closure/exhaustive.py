"""Reconstruct both readers' view traces using only enumerated subsets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import numpy as np

from origin import BUDGET, WIDTH, check, ident
from discovery.census import trace as audit_parent


def enumerate_all(rows):
    # Gray order changes exactly one button. The oracle never requests a rank,
    # rotates the actor or applies its composition table.
    n = len(rows)
    size = 1 << n
    stable = np.zeros(size, dtype=np.int32)
    prev = effect = 0
    for j in range(1, size):
        m = j ^ (j >> 1)
        effect ^= rows[(prev ^ m).bit_length()-1]
        if not effect:
            stable[m] = 1
        prev = m
    ids = np.flatnonzero(stable).tolist()
    dim = (len(ids)+1).bit_length()-1
    check(1 << dim == len(ids)+1, "Nonbinary kernel")
    # Simultaneously evaluate the true count, support and legal reachability
    # under every possible set of buttons still functioning.
    count = stable.copy()
    support = stable*np.arange(size, dtype=np.int32)
    legal = np.zeros(size, dtype=np.int32)
    legal[[m for m in ids if m.bit_count() <= WIDTH]] = 1
    for j in range(n):
        for col in (count, support, legal):
            block = col.reshape(-1, 2, 1 << j)
            if col is support:
                block[:, 1] |= block[:, 0]
            else:
                block[:, 1] += block[:, 0]
    family = [m for m in ids if count[m] == 1]
    family.sort(key=lambda m: (m.bit_count(), m))
    return ids, dim, family, count, support, legal > 0


def inspect_schedule(n, counts, support, record):
    # Independently derive every child directly from subfamily unions.
    # The verified first aperture visits omissions from high index to low.
    trace, queried, ranks = [], set(), set()

    def read(m):
        queried.add(m)
        ranks.add(m)
        ranks.update(m ^ (1 << j) for j in range(n) if (m >> j) & 1)
        u = int(support[m])
        d = (int(counts[m])+1).bit_length()-1
        trace.append([m, u, d])
        return u, d

    def descend(u, dim, keep):
        for j in range(n-1, -1, -1):
            b = 1 << j
            if b == keep or not b & u:
                continue
            v, d = read(u-b)
            check(d == dim-1 and v & b == 0, "Expected a codimension-one family")
            if not keep or v & keep:
                return v, d, b
        raise ValueError("No parent branch can preserve the required coordinate")

    u, d = read((1 << n)-1)
    todo, leaves = [], []
    while d > 1:
        v, k, b = descend(u, d, 0)
        todo.append((u, d, b))
        u, d = v, k
    if d:
        leaves.append(u)
    while todo:
        u, d, b = todo.pop()
        while d > 1:
            u, d, _ = descend(u, d, b)
        leaves.append(u)
    check(record["seed_hash"] == ident(leaves) and record["seeds"] == len(leaves) and
          record["trace"] == ident(trace) and record["ranks"] == len(ranks) <= BUDGET and
          record["queries"] == len(queried), "Different query or seed schedule")
    return leaves


def audit(rows, records):
    n = len(rows)
    stable, d, family, count, support, possible = enumerate_all(rows)
    audit_parent(n, stable, records["parent"])
    leaves = inspect_schedule(n, count, support, records["active"])
    check(len(leaves) == d and set(leaves).issubset(family), "Seeds not minimal")
    eligible = [m for m in family if m.bit_count() <= WIDTH]
    words = [[i for i in range(n) if m >> i & 1] for m in eligible]
    for name, a in records.items():
        if "dim" in a:
            check(a["dim"] == d, "Nullity drift")
        if a["complete"]:
            check(a["family"] == family and a["words"] == words and
                  a["status"] == ("witness" if words else "absent"), "Incorrect answer "+name)
            if "census" in a:
                check(a["count"] == len(stable) and a["census"] == ident(stable),
                      "Different complete census "+name)
        else:
            check(a["status"] == "unknown" and not a["words"] and not a["family"],
                  "Leaked a partial claim")
    # Recover downstream decisions from actual published words. Compare
    # against every legal stable word, including non-minimal cancellations.
    active = records["active"]
    decisions = good = 0
    if active["complete"]:
        availability = np.arange(1 << n, dtype=np.int32)
        answer = np.zeros(1 << n, dtype=bool)
        for word in active["words"]:
            m = sum(1 << j for j in word)
            answer |= availability & m == m
        check(np.array_equal(answer, possible), "Lost a restriction")
        decisions, good = len(answer), int(answer.sum())
    return dict(dim=d, subsets=(1 << n)-1, stable=len(stable), minimal=len(family),
                recovered=len(active["family"]), legal=len(words), decisions=decisions,
                yes=good, leaf_sample=leaves, complete={k: a["complete"] for k, a in records.items()},
                ranks={k: records[k]["ranks"] for k in ("parent", "direct", "active", "seeds_only")},
                calls={k: records[k]["calls"] for k in ("direct", "active")},
                checks={k: records[k]["checks"] for k in ("direct", "active")},
                withheld=records["parent"].get("withheld", 0))
