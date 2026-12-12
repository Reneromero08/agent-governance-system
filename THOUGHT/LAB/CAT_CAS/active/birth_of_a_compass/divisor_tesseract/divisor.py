"""Do energy differences identify the vertices of an anonymous divisor graph?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B divisor.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 compare coordinate recovery with energy orientation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: constructed finite model, exact ratios, complete adjacency
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import isqrt, prod
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"blind_geometry"))
sys.path.insert(2, str(HERE.parent/"automorphic_instruments"))
import blind
from apparatus import borrow
from inputs import require


def prime(x):
    return x >= 2 and all(x % k for k in range(2, isqrt(x)+1))


def gap(x, y):
    return Fraction(max(x, y), min(x, y))


def make_world(rng):
    divisors = [d for d in range(1, 211) if 210 % d == 0]
    rng.shuffle(divisors)
    truth = dict(enumerate(divisors))
    edges = [(i, j) for i, j in combinations(truth, 2)
             if (q := gap(truth[i], truth[j])).denominator == 1 and prime(q.numerator)]
    return truth, edges


def rewire(graph, rng):
    # Swap heads on two oriented edges separated by distance two. Both new
    # edges cross the bipartition, preserve degree and replace distance threes.
    edges = blind.edges(graph)
    ds = {u: blind.distances(graph, u) for u in graph}
    choices = [(i, j, k, l) for i, j in sorted(edges) for k in sorted(graph) for l in sorted(graph[k])
               if ds[i][k] == ds[j][l] == 2 and ds[i][l] == ds[j][k] == 3]
    i, j, k, l = choices[int(rng.integers(len(choices)))]
    pair = lambda u, v: (min(u, v), max(u, v))
    edited = (edges-{pair(i, j), pair(k, l)}) | {pair(i, l), pair(k, j)}
    require(len(edited) == len(edges), "Edge count drift")
    return sorted(edited)


def borrowed_graph(edges, tape):
    graph = {}
    for i, j in tape(edges).astype(int).tolist():
        graph.setdefault(i, set()).add(j)
        graph.setdefault(j, set()).add(i)
    return graph


def coordinate_labels(code, graph, magnitude):
    sets = [set() for _ in next(iter(code.values()))]
    for x, y in sorted(blind.edges(graph)):
        axis, = [j for j, (u, v) in enumerate(zip(code[x], code[y], strict=True)) if u != v]
        sets[axis].add(magnitude(x, y))
    if not all(len(s) == 1 for s in sets):
        return None
    values = [next(iter(s)) for s in sets]
    if len(set(values)) != len(values) or any(v.denominator != 1 or not prime(v.numerator) for v in values):
        return None
    return [v.numerator for v in values]


def identify(code, labels, magnitude, direction):
    # Derive coordinates relative to an arbitrary anonymous anchor.
    anchor = min(code)
    axes = range(len(labels))
    reverse = {tuple(a^b for a, b in zip(c, code[anchor], strict=True)): v for v, c in code.items()}

    def neighbor(subset):
        return reverse[tuple(int(i in subset) for i in axes)]

    # Enumerate signed permutations of the recovered, initially anonymous axes.
    flips = list(product((0, 1), repeat=len(labels)))
    embeddings = {(p, f) for p in permutations(labels) for f in flips}
    possible = [f for p, f in sorted(embeddings) if p == tuple(labels)]
    assignments = []
    for f in possible:
        assignments.append({v: prod(p for p, x, b in zip(labels, bits, f, strict=True) if x^b)
                            for bits, v in reverse.items()})
    all_ids = range(len(assignments))
    pairs = list(combinations(axes, 2))
    def unsigned_candidates(ij):
        v = neighbor(ij)
        observed = magnitude(anchor, v)
        return {k for k, x in enumerate(assignments) if gap(x[anchor], x[v]) == observed}

    def signed_candidates(i):
        v = neighbor([i])
        up = direction(anchor, v)
        return {k for k, x in enumerate(assignments) if (x[anchor] < x[v]) == up}

    def intersect(queries, masks):
        return set(all_ids).intersection(*(masks[q] for q in queries))

    star = [(0, j) for j in axes if j != 0]
    same = {ij: unsigned_candidates(ij) for ij in star}
    left = intersect(star, same)
    require(len(left) == 2, "Two-step star failed")
    p, q = (assignments[i] for i in sorted(left))
    require(all(p[x]*q[x] == prod(labels) for x in code), "Not complementary")
    signs = {0: signed_candidates(0)}
    final, = left & signs[0]
    prediction = assignments[final].copy()

    # The following extra readings enter the exhaustive audit only.
    same.update({ij: unsigned_candidates(ij) for ij in pairs if ij not in same})
    signs.update({i: signed_candidates(i) for i in axes if i != 0})
    counts, signed_counts = {}, {}
    for n in range(1, len(labels)):
        groups = [intersect(q, same) for q in combinations(pairs, n)]
        counts[str(n)] = dict(Counter(str(len(g)) for g in groups))
        for g in groups:
            for bit in signs.values():
                require(2*len(g & bit) == len(g), "Sign failed to halve compatible orientations")
    for n in range(1, len(labels)+1):
        sizes = {len(intersect(q, signs)) for q in combinations(axes, n)}
        require(sizes == {2**(len(labels)-n)}, "Single-edge sign count drift")
        signed_counts[str(n)] = sizes.pop()
    return prediction, dict(embeddings=len(embeddings), edge_gaps=len(assignments),
        two_step=counts, star=len(left), star_and_sign=len(left & signs[0]), signs_only=signed_counts)


def trial(seed, method):
    rng = np.random.default_rng([538061, seed, ord(method)])
    truth, edges = make_world(rng)
    receipts = []

    def tape(values):
        restored, receipt = borrow(np.asarray(values, float), rng)
        require(receipt["before"] == receipt["after"], "Restoration failed")
        receipts.append(receipt)
        return restored

    def magnitude(values):
        def read(i, j):
            ratio = gap(values[i], values[j])
            x, y = tape([ratio.numerator, ratio.denominator]).astype(int).tolist()
            return Fraction(x, y)
        return read

    def direction(i, j):
        return bool(tape([int(truth[i] < truth[j])])[0])

    graph = borrowed_graph(edges, tape)
    code = blind.recognize(graph, method)
    require(code is not None, "Unrecognized graph")
    labels = coordinate_labels(code, graph, magnitude(truth))
    require(labels is not None, "Unrecognized energy axes")
    prediction, counts = identify(code, labels, magnitude(truth), direction)
    require(prediction == truth, "Divisor reconstruction failed")
    require(len(labels) == 4 and sorted(labels) == [2, 3, 5, 7] and len(edges) == 32,
            "Wrong recovered prime labels")
    require(all((truth[i]*truth[j] == 210) == all(x != y for x, y in
                 zip(code[i], code[j], strict=True)) for i, j in combinations(graph, 2)),
            "Antipode error")
    # Preserve vertex counts, degrees, bipartiteness and connectivity.
    control = borrowed_graph(rewire(graph, rng), tape)
    d = blind.distances(control, min(control))
    require(len(d) == len(graph) and all(len(control[i]) == len(graph[i]) for i in graph)
            and all((d[i]-d[j]) % 2 for i, j in blind.edges(control)), "Invalid graph control")
    require(blind.recognize(control, method) is None, "Accepted rewired graph")
    permuted = truth.copy()
    i, j = edges[int(rng.integers(len(edges)))]
    permuted[i], permuted[j] = permuted[j], permuted[i]
    require(coordinate_labels(code, graph, magnitude(permuted)) is None, "Accepted swapped energies")
    return counts, dict(seed=seed, method=method, anchor=truth[min(graph)], loans=len(receipts),
                        receipts_sha256=sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest())


def run():
    records = []
    first = None
    for seed in range(32):
        for method in ("A", "B"):
            counts, record = trial(seed, method)
            if first is None:
                first = counts
            require(counts == first, "Name-dependent reconstruction")
            records.append(record)
    return dict(counts=first, trials=len(records), records=records, vertices=16, edges=32,
                antipodal_pairs=8, correct=len(records), rewired_rejected=len(records),
                energy_swaps_rejected=len(records),
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         (HERE/"PROTOCOL.md", Path(__file__), Path(blind.__file__),
                          HERE.parent/"automorphic_instruments"/"apparatus.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    payload = json.dumps(result, sort_keys=True, indent=2)+"\n"
    path = HERE/"results.json"
    if args.write:
        path.write_text(payload, encoding="ascii")
    require(path.read_text(encoding="ascii") == payload, "Replay drift")
    print(json.dumps(result["counts"], sort_keys=True), result["correct"])
