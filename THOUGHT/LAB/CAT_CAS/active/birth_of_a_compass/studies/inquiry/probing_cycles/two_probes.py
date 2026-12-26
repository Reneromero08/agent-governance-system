"""Challenge the remaining five-vertex cases with any two exact frequency probes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B two_probes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from random import Random

from question_plan import HERE, Bench, LONG, SHORT, YES, bench, insist, pop
from octets import read_chart
from replay_stock import observed
from sixteen import obstruction

R = range(5)
EDGES = {(i, j) for i, j in permutations(R, 2) if (j-i) % 5 in (1, 2)}


def sources():
    paths = ("two_probes.py", "proof.json", "question_plan.py",
             "../collective_obstruction/octets.py", "../calibration_stock/sixteen.py",
             "../calibration_stock/replay_stock.py")
    return {path: sha256((HERE/path).read_bytes()).hexdigest() for path in paths}


def orbit():
    """Compare the size of the orbit with the committed independent census."""
    rows = {tuple(sorted((p[i], p[j]) for i, j in EDGES)) for p in permutations(R)}
    for arcs in rows:
        cost = min(sum(order[i] > order[j] for i, j in arcs) for order in permutations(R))
        insist(cost == 3, "Unexpected orientation")
    census = json.loads((HERE/"results.json").read_bytes())["data"]["5"]["census"]
    insist(len(rows) == census["prices"]["3"], "Orbit missed a case")
    return len(rows)


def layouts():
    """Small sufficient set of full permutations. Fix index zero on the left."""
    for mask in range(2, 32, 2):
        groups = [tuple(i for i in R if (mask >> i & 1) == bit) for bit in range(2)]
        normal = [(0, 6), (8, 14), (4, 2), (12, 10)]
        for side, group in enumerate(groups):
            other = groups[1-side]
            slots = dict(zip(other, normal[:len(other)], strict=True))
            choices = [group] if len(group) == 1 else [
                (i, j)+tuple(k for k in group if k not in (i, j))
                for i, j in permutations(group, 2)]
            for labels in choices:
                patterns = [normal]
                if len(labels) > 1:
                    patterns.append([(0, 1), (2, 3), (8, 14), (12, 10)])
                    if labels[:2] in EDGES:
                        patterns.extend([[(0, 4), (2, 3), (8, 14), (12, 10)],
                                         [(6, 1), (0, 4), (8, 14), (12, 10)]])
                for pattern in patterns:
                    slots.update(zip(labels, pattern[:len(labels)], strict=True))
                    paired = [slots[i][k]+16*((mask >> i) & 1) for k in range(2) for i in R]
                    yield mask, tuple(paired+sorted(set(range(32))-set(paired)))


def union(rows):
    value = 0
    for item in rows:
        value |= item
    return value


def library(rig):
    """Collect possible letters by root side and set of short partners."""
    pool = {}
    digest, rng = sha256(), Random(12159633)
    seen = set()
    for mask, perm in layouts():
        if perm in seen:
            continue
        seen.add(perm)
        insist(sorted(perm) == list(range(32)), "Address collision")
        t = observed([read_chart(perm, rig, rng, digest)])
        for i in R:
            insist(perm[i]//16 == perm[5+i]//16 == (mask >> i & 1), "Wrong half")
            for j in R:
                value = t[5+i][j]
                if i == j:
                    insist(value in (SHORT, LONG), "Missing partner")
                elif (i, j) not in EDGES:
                    insist(not value & YES, "Off starting transcript")
        short = sum(1 << i for i in R if t[5+i][i] == SHORT)
        rows = pool.setdefault((mask, short), [[0]*5 for _ in range(12)])
        for q, row in enumerate(rows):
            # Last two rows represent all free slots on each respective side.
            slots = [q] if q < 10 else [u for u in range(10, 32) if perm[u]//16 == q-10]
            insist(q < 10 or len(slots) >= 5, "Cannot place all named free probes")
            for i in R:
                row[i] |= union(t[u][i] for u in slots)
    return pool, len(seen), digest.hexdigest()


def canonical(first, second):
    """Keep the identity pattern of free names, never their numeric values."""
    aux = {}
    def index(x):
        return x % 5 if x < 10 else aux.setdefault(x, 5+len(aux))
    return tuple(tuple(index(x) for x in edge) for edge in (first, second))


def certify(pool):
    @lru_cache(None)
    def chart(queries):
        # A partner comparison returns 8. Every other query returns 32.
        require_long = sum(1 << v for v in {i for i, j in queries if i == j})
        across = [(i, j) for i, j in queries if i != j]
        free = max(0, max(i for e in queries for i in e)-4)
        # Include one representative for every uninvolved free receiver.
        table = [[0]*5 for _ in range(11+free)]
        for (mask, short), t in pool.items():
            if short & require_long:
                continue
            for x in range(1 << free):
                color = mask | (x << 5)
                if not all(((color >> i) ^ (color >> j)) & 1 for i, j in across):
                    continue
                # Every involved free name may occupy any of the spare slots
                # in its half. For one witness assign the chosen receiver
                # first, then put the other names in unused slots there.
                for q, row in enumerate(table):
                    if q < 10:
                        src = (q,)
                    elif q == 10+free:
                        src = (10, 11)
                    else:
                        src = (10+((x >> (q-10)) & 1),)
                    for i in R:
                        row[i] |= union(t[u][i] for u in src)
        insist(all(all(row) for row in table), "No consistent wiring")
        for group in combinations(R, 3):
            centers = obstruction(table, group)
            if centers:
                return group, tuple(centers)
        raise ValueError(("No linked triple", queries))

    pairs = tuple(combinations(range(32), 2))
    count = Counter()
    for a, b in product(pairs, repeat=2):
        queries = canonical(a, b)
        chart(queries)
        count[queries] += 1
    records = [(queries, chart(queries), n) for queries, n in sorted(count.items())]
    insist(sum(count.values()) == 496**2, "Pair query census incomplete")
    return dict(ordered_choices=sum(count.values()), classes=len(count),
                triples=sha256(repr(records).encode("ascii")).hexdigest())


def evaluate():
    pinned = sources()
    size = orbit()
    rig = Bench(12159688)
    pool, tested, digest = library(rig)
    checks = certify(pool)
    insist(pinned == sources(), "Inputs changed")
    return dict(sources=pinned, orientations=size, addresses=tested, charts=digest, checks=checks,
                tape=pop.receipt(rig.tape), registration=rig.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"unrestricted.json"), opts.write)
    print(result["orientations"], result["addresses"], result["checks"], result["tape"])
