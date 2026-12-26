"""Count every subset of informative true facts, allowing one violation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from collections import Counter
from hashlib import sha256
import math

import numpy as np

from family_maps import (ADJ, ALL, CORNERS, N, PAIRS, PINS, agreements, channels, check,
                         HOME, seal, source_hashes, step, universe)

WIDTH = 20
LENGTH = 1 << WIDTH


def support_counts(agreement_masks):
    # Histogram of exact agreement masks followed by superset sums.
    clean = np.bincount(agreement_masks, minlength=LENGTH).astype(np.int32)
    for i in range(WIDTH):
        page = clean.reshape((-1, 2, 1 << i))
        page[:, 0] += page[:, 1]
    # Among hypotheses agreeing after dropping one requirement,
    # exact fits occur |S| times. Single failures occur just once.
    robust = clean.copy()
    for i in range(WIDTH):
        page = clean.reshape((-1, 2, 1 << i))
        robust.reshape(page.shape)[:, 1] += page[:, 0]-page[:, 1]
    check((robust >= clean).all() and int(robust.max()) <= len(agreement_masks), "Bad counts")
    return clean, robust


def facts(index):
    table, _ = universe()
    fits = agreements()
    actual = table[index]
    return [(i, j) for i, j in PAIRS if fits[i][j] != ALL and ADJ[actual[i], actual[j]]]


def codes(pairs):
    table, _ = universe()
    masks = np.zeros(N, dtype=np.int32)
    for k, (i, j) in enumerate(pairs):
        masks |= ADJ[table[:, i], table[:, j]].astype(np.int32) << k
    return masks


def select(mask, pairs):
    return [p for k, p in enumerate(pairs) if mask >> k & 1]


def smallest(counts, sizes, pairs, goal=1):
    qualifying = np.flatnonzero(counts == goal)
    hist = np.bincount(sizes[qualifying], minlength=WIDTH+1)
    if not len(qualifying):
        return dict(hist=hist.tolist(), minimum=None, example=None)
    where = int(qualifying[sizes[qualifying].argmin()])
    return dict(hist=hist.tolist(), minimum=int(sizes[where]), example=select(where, pairs))


def by_corner(c, sizes):
    # Relabeling inside the three star and seven free symbols is transitive
    # on the 3! * 7! possible true maps at each fixed target corner.
    table, corners = universe()
    index = int(np.flatnonzero(corners == c)[0])
    check((corners == c).sum() == math.factorial(3)*math.factorial(7), "Orbit size")
    pairs = facts(index)
    check(len(pairs) == WIDTH, "Missing facts")
    masks = codes(pairs)
    clean, robust = support_counts(masks)
    check(clean[0] == N and clean[-1] == 1, "Bad endpoints")
    # Independent enumeration on a fixed spread of subsets plus minima.
    out = dict(corner=c, truth=table[index].tolist(), pairs=pairs)
    probes = [0, LENGTH-1]+list(range(173, LENGTH, 8191))
    for key, a in (("clean", clean), ("one", robust)):
        stats = smallest(a, sizes, pairs)
        stats["sha256"] = sha256(a.astype("<i4").tobytes()).hexdigest()
        out[key] = stats
        if stats["example"] is not None:
            probes.append(sum(1 << pairs.index(p) for p in stats["example"]))
    for mask in probes:
        zero = one = ALL
        for i, j in select(mask, pairs):
            zero, one = step(zero, one, agreements()[i][j])
        check((zero.bit_count(), one.bit_count()) == (clean[mask], robust[mask]), "Subset transform")
    out["checks"] = len(probes)
    out["closest"] = min(WIDTH-int(m).bit_count() for m in masks if m != LENGTH-1)
    return out


def run(write=False):
    design = channels()
    sizes = np.fromiter(map(int.bit_count, range(LENGTH)), dtype=np.uint8, count=LENGTH)
    check(Counter(sizes.tolist()) == {i: math.comb(WIDTH, i) for i in range(WIDTH+1)}, "Subsets")
    results = [by_corner(c, sizes) for c in CORNERS]
    rec = dict(hashes=source_hashes(HOME, [*PINS, "family_maps.py", "certificates.py"]),
               channels=design, orbits=results, subsets_per_orbit=LENGTH)
    seal("certificates.json", rec, write)
    print("Exact minima (clean, tolerate one, distance)",
          [(r["clean"]["minimum"], r["one"]["minimum"], r["closest"]) for r in results],
          flush=True)
    return rec
