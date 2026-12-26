"""Three-pass chain and all its cut matrices.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_overlap
CORE_TARGET: overlapping spacetime cuts
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: constructive counterexample, no general solver
Research-Gate: diagnostic affine sweep capacity only with no general solver
CONSTRUCTION INPUTS: block words, dirty register and pass direction
VERIFICATION INPUTS: all pair products and sign row bases
REPRO: python3 -B -W error global_overlap.py --check
"""
import json
import sys
from itertools import combinations, product
from pathlib import Path
from random import Random


def need(ok):
    if not ok:
        raise AssertionError("overlap check")


def dot(x, y):
    return (x & y).bit_count() % 2


def passes(data, bank, broken=False):
    acc = 0
    for a, u, b, v in data:
        acc ^= dot(u, bank)
        bank ^= a
    for a, u, b, v in reversed(data):
        bank ^= a
        acc ^= dot(u, bank)
        bank ^= b
        acc ^= dot(v, bank)
    for a, u, b, v in data:
        acc ^= dot(v, bank)
        if not broken:
            bank ^= b
    return acc, bank


def direct(data, near):
    bank = out = 0
    for a, u, b, v in data:
        out ^= dot(v, bank)
        bank = a if near else bank ^ a
    bank = 0
    for a, u, b, v in reversed(data):
        out ^= dot(u, bank)
        bank = b if near else bank ^ b
    return out


def target(data, near):
    return sum(dot(data[i][1], data[j][2]) + dot(data[i][0], data[j][3])
               for i, j in combinations(range(len(data)), 2)
               if not near or i+1 == j) % 2


def active(m, d):
    return [(i, field, 1 << bit) for i in range(m) for field in range(4)
            if (field < 2 and i < m-1) or (field >= 2 and i > 0)
            for bit in range(d)]


def probes(m, d):
    coords = active(m, d)
    for (i, f, a), (j, g, b) in combinations(coords, 2):
        if i != j:
            row = [[0]*4 for _ in range(m)]
            row[i][f], row[j][g] = a, b
            yield row
    rng = Random(20261226+m)
    for _ in range(32):
        row = [[0]*4 for _ in range(m)]
        for i, f, bit in coords:
            row[i][f] |= bit*rng.randrange(2)
        yield row


def rank_test(w):
    # The signed restriction to each adjacent pair is the same
    # character table, including the constant row.
    words = list(product(range(w), repeat=2))
    rows = []
    for a, u in words:
        row = 0
        for b, v in words:
            row = 2*row+passes([(a, u, 0, 0), (0, 0, b, v)], 0)[0]
        rows.append(row)
    need(all((x ^ y).bit_count()*2 == len(rows) for x, y in combinations(rows, 2)))
    return len(rows)


def gf2(rows):
    basis = {}
    for x in rows:
        while x:
            pivot = x.bit_length()
            if pivot not in basis:
                basis[pivot] = x
                break
            x ^= basis[pivot]
    return len(basis)


def pass_basis(r):
    # Direct bilinear tests in the chronological order matrix K.
    k = (r-1)//2
    matrix = [sum(1 << j for j in range(r) if i < j or (i == j and i % 2 == 0))
              for i in range(r)]
    left = [3 << (2*j) for j in range(k)]
    right = [(1 << (2*k+1)) - (1 << (2*j+1)) for j in range(k)]
    need(gf2(left+right) == 2*k)
    for i, x in enumerate(left+right):
        need(x.bit_count() % 2 == 0)
        for j, y in enumerate(left+right):
            value = sum((row & y).bit_count() for t, row in enumerate(matrix) if x >> t & 1)
            need(value % 2 == int(j-i == k))


def completion(m, d, near):
    # Baseline zero and single-block terms vanish. Build every prescribed
    # block on a spanning set from the actual local interactions.
    coords = active(m, d)
    rows = []
    for i, f, bit in coords:
        row = 0
        for k, (j, g, other) in enumerate(coords):
            if i < j:
                pair = [[0]*4 for _ in range(2)]
                pair[0][f], pair[1][g] = bit, other
                observed = passes(pair, 0)[0] if not near or j == i+1 else 0
                need(observed == (bit == other and f < 2 and f+g == 3 and
                                  (not near or j == i+1)))
                row |= observed << k
        rows.append(row)
    total = 0
    for t in range(m-1):
        mask = sum(1 << k for k, (i, _, _) in enumerate(coords) if i > t)
        cut = gf2(row & mask for row, (i, _, _) in zip(rows, coords) if i <= t)
        gap = gf2(row & mask for row, (i, _, _) in zip(rows, coords) if i < t)
        need(cut == 2*d and gap == 2*d*int(t > 0 and not near))
        total += cut-gap
    need(total == 2*d*(m-1 if near else 1))
    return total


def check(m, d):
    width = 1 << d
    exhaustive = m <= 4
    if exhaustive:
        def cases():
            for data in product(range(width), repeat=4*(m-1)):
                words = (0, 0, 0, 0)
                padded = data[:2]+words[:2]+data[2:-2]+words[2:]+data[-2:]
                yield [padded[i:i+4] for i in range(0, len(padded), 4)]
    else:
        def cases():
            return probes(m, d)
    inputs = missed = damaged = 0
    for data in cases():
        inputs += 1
        goal, near = target(data, False), target(data, True)
        need((direct(data, False), direct(data, True)) == (goal, near))
        missed += goal != near
        for seed in range(width):
            need(passes(data, seed) == (goal, seed))
            damaged += passes(data, seed, True)[1] != seed
    need(damaged > 0 and (missed > 0) == (m > 2))
    if exhaustive:
        need(inputs == width**(4*(m-1)))
    return dict(blocks=m, d=d, exhaustive=exhaustive, inputs=inputs, runs=inputs*width,
                different_bits=missed, omitted_last_pass_undo_failures=damaged,
                adjacent_sign_rank=rank_test(width),
                all_pairs_completion=completion(m, d, False),
                adjacent_completion=completion(m, d, True))


if __name__ == "__main__":
    for count in range(1, 65):
        pass_basis(count)
    results = [check(m, d) for m, d in ((2, 1), (3, 1), (4, 1), (3, 2), (5, 3), (9, 5))]
    out = json.dumps(results, indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--check"]:
        need(Path(__file__).with_suffix(".json").read_text() == out)
        print("PASS", sum(row["runs"] for row in results), "complete bank returns")
    else:
        print(out, end="")
