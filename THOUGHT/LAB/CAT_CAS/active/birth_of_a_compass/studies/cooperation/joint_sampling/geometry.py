"""Enumerate the shared-seed separation, all translated covers and every local first failure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from collections import Counter
from itertools import combinations, permutations, product

from commands import transforms
from local import learn_packet
from search import design
from source import (HOME, TWINS, check, digest, encode, library, misses, projections, seal, source_hashes)
from transfer import catalog


def joint(lost, pair, delta):
    # Count the joint failure bits under independent words or one shared word.
    i, j = pair
    lengths = []
    for pop in TWINS:
        counts = [0]*4
        for row in pop:
            for a in range(8):
                for b in (range(8) if delta is None else [a ^ delta]):
                    u, v = lost[row][i] >> a & 1, lost[row][j] >> b & 1
                    counts[u+2*v] += 1
        lengths.append(counts)
    return lengths


def coupling():
    lost = [loss for _, loss in library()]
    book = {}
    for pair in combinations(range(3), 2):
        independent = joint(lost, pair, None)
        check(independent[0] == independent[1], "Independent view separated the twins")
        shared = [joint(lost, pair, d) for d in range(8)]
        check(all(sum(c) == 32 and c[1]+c[3] == c[2]+c[3] == 4 for step in shared for c in step),
              "The intervention changed a marginal")
        book[str(pair)] = dict(independent=independent, shifted=shared,
                               different=[d for d, (a, b) in enumerate(shared) if a != b])
    check([v["different"] for v in book.values()] == [[], [], [0, 4]], "Different signal")
    return book


def hitting_sets():
    def separates(code, d):
        return all((x in code) != ((x ^ d) in code) for x in range(8))
    def minimizes(code, ds):
        return all(x in code or (x ^ d) in code for d in ds for x in range(8))
    table, all_sets = {}, []
    for size in range(1, 8):
        counts = Counter()
        for ds in combinations(range(1, 8), size):
            packet = next(p for k in range(4, 8) for p in combinations(range(8), k) if minimizes(p, ds))
            if len(packet) == 4:
                check(design(ds) == packet and all(separates(packet, d) for d in ds), "Incomplete cover")
            planes = [w for w in range(1, 8) if all((w & d).bit_count() % 2 for d in ds)]
            odd = [s for k in (3, 5, 7) for s in combinations(ds, k) if xor_sum(s) == 0]
            check((len(packet) == 4) == bool(planes) == (not odd), "Wrong linear obstruction")
            counts[len(packet)] += 1
            all_sets.append(dict(directions=ds, shortest=packet, normals=planes, obstruction=odd[:1]))
        table[size] = counts
    check(len(all_sets) == 127, "Missing direction set")
    return table, all_sets


def xor_sum(bits):
    out = 0
    for x in bits:
        out ^= x
    return out


def directions(losses):
    return {xor_sum(x for x in range(8) if mask >> x & 1) for mask in losses if mask.bit_count() == 2}


def shifted(mask, transform):
    return [tuple(i for i in range(8) if mask >> (shift ^ transform[i]) & 1) for shift in range(8)]


def local_certificates():
    first = projections()[0]
    masks, _ = catalog()
    shapes = Counter()
    for b, loss in masks.items():
        for order in permutations(first):
            row = [misses(order, b, i) for i in range(3)]
            check(directions(row) <= {3, 7} and len(directions(row)) <= 1, "No common direction")
            profile = tuple(sorted(x.bit_count() for x in row))
            check(4 not in profile or profile == (0, 0, 4), "Aligned exception")
        shapes[str(sorted(x.bit_count() for x in loss))] += 1
    count = products = 0
    for transform in transforms():
        variants = {m: shifted(m, transform) for a in masks.values() for m in a}
        for loss in masks.values():
            for i, m in enumerate(loss):
                if not m:
                    continue
                for hits in variants[m]:
                    initial = tuple(x for x in hits if x < 4)
                    packet = set(learn_packet(initial or hits))
                    count += 1
                    for j, other in enumerate(loss):
                        if i == j:
                            continue
                        for bad in variants[other]:
                            check(len(packet.intersection(bad)) == int(other != 0), "Wrong local certificate")
                            products += 1
    return dict(shapes=shapes, first_weak=count, subsequent=products, charts=len(transforms()),
                last_orders=len(masks)*6)


def verify(write=False):
    table, details = hitting_sets()
    record = dict(hashes=source_hashes(HOME, ["local_results.json", "geometry.py"]),
                  shared=coupling(), sizes=table, sets=details, local=local_certificates())
    seal("geometry.json", encode(record), write)
    print("Geometry", digest("geometry.json"), record["local"], flush=True)
    return record
