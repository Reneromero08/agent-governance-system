"""Evaluate derived operations, new-coordinate laws and cross-device dictionaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from collections import Counter
from itertools import combinations, permutations
from math import factorial

import numpy as np

from stride_source import HOME, PANELS, TIMES, check, digest, read, rows, seal, source_hashes
from private_stride import TYPES, hidden
from operations import addition, compatible, dictionary, generate, inverse, vocabulary

PIN = "d4d54a77ae720c5f0fba055083957985fd9949ffd980377854fccaadcc110ee8"
NAMES = range(11)
PAIRS = tuple(permutations(NAMES, 2))


def new_records():
    check(digest("table_lock.json") == PIN, "Changed learned operations")
    inputs = read("table_lock.json")["hashes"]
    check(source_hashes(HOME, inputs) == inputs, "Changed table inputs")
    docs = rows("new_tables.jsonl")
    check([(row["panel"], row["slot"]) for row in docs] ==
          [(p, s) for p in range(PANELS, 2*PANELS) for s in range(5)], "New charts")
    for row in docs:
        p, s = row["panel"], row["slot"]
        check(row["cost"] == TIMES[1]*264 and row["prediction"]["n"] == TIMES[1], "Price")
        kind, left, right = hidden(p, s)
        yield p, kind, left.tolist(), right.tolist(), row


def expected(label):
    where = inverse(label)
    return [[label[6*(where[i]+where[j]) % 11] for j in NAMES] for i in NAMES]


def chart(table, label):
    # Compare before making any use of the underlying chart as a key.
    check(expected(label) == table, "Pointwise midpoint disagreement")
    for zero in NAMES:
        plus = addition(table, zero)
        for x in NAMES:
            check(plus[x][zero] == x and zero in plus[x], "Identity and inverse")
            for y in NAMES:
                check(plus[x][y] == plus[y][x], "Noncommutative")
                check(all(plus[x][plus[y][z]] == plus[plus[x][y]][z] for z in NAMES),
                      "Nonassociative")
    prototype = expected(list(NAMES))
    for i, j in PAIRS:
        path = generate(table, i, j)
        check(compatible(prototype, table, path), "Chart changes the midpoint operation")
    return generate(table, 0, 1)


def distance_profiles(coords, label):
    # Compute lags on the order generated from the anonymous table.
    bits = (np.arange(2048)[:, None] >> np.arange(11)) & 1
    ordered = bits[:, coords]
    counts = np.column_stack([(ordered*np.roll(ordered, j, axis=1)).sum(axis=1)
                              for j in range(6)])
    records = []
    for k in (3, 4):
        sizes = [len(np.unique(counts[:, (0, *ds)], axis=0))
                 for ds in combinations(range(1, 6), k)]
        records.append([k, sorted(Counter(sizes).items())])
    # Check equality of partitions independently with the private order.
    x = bits[:, label]
    codes = [np.roll(r, j, axis=1) @ (1 << np.arange(11))
             for r in (x, x[:, ::-1]) for j in NAMES]
    directed = np.min(codes[:11], axis=0)
    shape = np.min(codes, axis=0)
    view = counts[:, :5]
    n = len(np.unique(shape))
    check(len(np.unique(view, axis=0)) == len(np.unique(np.column_stack((view, shape)), axis=0))
          == n, "Learned spacing classes differ from true shape")
    return dict(directed=len(np.unique(directed)), shapes=n,
                prefix_three=len(np.unique(counts[:, :4], axis=0)), variants=records)


def translate(a, b):
    table, left = a
    other, right = b
    truth = tuple(right[i] for i in inverse(left))
    possible = vocabulary(table, other)
    check(all(compatible(table, other, f) for f in possible), "Invalid translation")
    check(truth in possible, "Physical sites are incompatible")
    lengths = set()
    exact = remaining = 0
    for x, y in PAIRS:
        first, second = (x, truth[x]), (y, truth[y])
        pred = dictionary(table, other, first, second)
        exact += pred == truth
        remaining += sum(pred[j] == truth[j] for j in NAMES if j not in (x, y))
        one = {f for f in possible if f[x] == truth[x]}
        two = {f for f in one if f[y] == truth[y]}
        lengths.add((len(possible), len(one), len(two)))
        check(two == {pred}, "Anchor ambiguity")
    return dict(exact=exact, held_out=remaining, counts=sorted(lengths))


def run(write=False):
    index, checked = {}, {tag: Counter() for tag in TYPES}
    learned = []
    profiles = None
    for p, kind, left, right, row in new_records():
        op = row["operation"]
        key = str(op["order"]) if op["tables"] else "decline"
        checked[kind][key] += 1
        if not op["tables"]:
            continue
        for table, label in zip(op["tables"], (left, right), strict=True):
            coords = chart(table, label)
            result = distance_profiles(coords, label)
            check(profiles is None or result == profiles, "Inconsistent profile")
            profiles = result
        index[p, kind] = op["tables"][0], left
        learned.append([p, kind, row["slot"]])
    links = []
    for p in range(PANELS, 2*PANELS, 2):
        for other in ("Turn", "Flip", "Stride"):
            a, b = index.get((p, "Stride")), index.get((p+1, other))
            score = translate(a, b) if a and b else dict(exact=0, held_out=0, counts=[])
            links.append(dict(start=p, end=p+1, target=other, **score))
    answer = dict(hashes=source_hashes(HOME, ["table_lock.json", "translate_stride.py"]),
                  charts=learned, orders={k: dict(v) for k, v in checked.items()},
                  tables=2*len(learned), profiles=profiles, links=links,
                  planned=len(links)*len(PAIRS), correct=sum(x["exact"] for x in links),
                  held_out=sum(x["held_out"] for x in links), arbitrary=factorial(9))
    seal("translation.json", answer, write)
    return answer
