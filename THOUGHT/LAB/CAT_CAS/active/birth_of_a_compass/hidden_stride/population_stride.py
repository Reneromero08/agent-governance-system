"""Check the exact incidence geometry, the six-bit witness and a higher-order ambiguity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, lcm, prod

import numpy as np

from stride_source import HOME, check, seal, source_hashes
from relations import ORDERS, refine, subsets, transport, project
from score_stride import TYPES, N, cardinality, maps, verify_lock


def exact_projector(k):
    # Each entry depends only on intersection size. The trace sets
    # the diagonal and lower-incidence orthogonality sets the others.
    m = comb(11, k)
    weights = [F(0)]*k+[F(m-comb(11, k-1), m)]
    for j in reversed(range(k)):
        weights[j] = -weights[j+1]*(k-j)/(11-2*k+1+j)
    den = lcm(*(x.denominator for x in weights))
    ints = [int(den*x) for x in weights]
    sets = list(map(set, subsets(k)))
    p = np.array([[ints[len(s & t)] for t in sets] for s in sets], dtype=np.int64)
    check(np.array_equal(p @ p, den*p) and np.max(abs(p/den-project(k))) < 1e-12,
          "Incidence projector")
    return p, den


def exact_search(kind):
    truth = maps(kind)
    family = "independent" if kind == "Free" else "all"
    records = []
    for k in ORDERS:
        p, den = exact_projector(k)
        m = len(p)
        if isinstance(truth, str):
            a, div = np.ones((m, m), dtype=np.int64), m
        else:
            a, div = np.zeros((m, m), dtype=np.int64), len(truth)
            for f in truth:
                a[np.arange(m), transport(f, k)] += 1
        check(np.array_equal(a @ a, div*a) and np.array_equal(a, a.T), "Orbit averaging")
        b, divisor = p @ a, den*div
        check(np.array_equal(b, a @ p) and np.array_equal(b @ b, b*divisor),
              "Harmonic projector")
        rank, rem = divmod(int(b.trace()), divisor)
        check(rem == 0, "Integral rank")
        candidate, report = refine(family, k, b/divisor, 0.5)
        check(report["rank"] == rank and not report["refusal"], "Population refusal")
        # Check all discrete comparisons with integers, including
        # the numerical polar calculation on the exact projector.
        if rank:
            if family == "all":
                from relations import consistent
                positive = (b > 0) & (4*b*b > np.outer(b.diagonal(), b.diagonal()))
                literal, error = consistent(k, positive)
                check(error is None and literal == candidate, "Exact alignment")
            elif isinstance(family, list):
                literal = [f for f in family
                           if 100*int(b[np.arange(m), transport(f, k)].sum()) >= 82*rank*divisor]
                check(literal == candidate, "Exact trace")
        family = candidate
        records.append(dict(order=k, rank=rank, families=cardinality(family),
                            orbit_sizes=dict(sorted(Counter(np.count_nonzero(a, axis=1).tolist()).items())),
                            true=family == truth))
    return records


def restrictions(kind, sites):
    if kind == "Shuffle":
        return permutations(range(11), len(sites))
    return (tuple(f[x] for x in sites) for f in maps(kind))


def latent(kind, sites):
    # Index the first triple and the inverse image of the second. The
    # groups used here are closed under inversion. The other-component
    # branch is disjoint for all choices of mapping.
    hist = [0]*64
    locations = list(restrictions(kind, sites))
    for target, count in Counter(locations).items():
        for t in (target, tuple(j+11 for j in target)):
            distinct = list(dict.fromkeys(sites+t))
            for bits in product(range(2), repeat=len(distinct)):
                mark = dict(zip(distinct, bits))
                i = sum(mark[y] << j for j, y in enumerate(sites+t))
                hist[i] += count*comb(22-len(distinct), 8-sum(bits))
    scale = 2*N*len(locations)
    check(sum(hist) == scale, "Six-site histogram")
    return hist, scale


def witness(a, b, sites):
    h, u = latent(a, sites)
    g, v = latent(b, sites)
    d = [F(x, u)-F(y, v) for x, y in zip(h, g)]
    check(all(d[j] == (-1)**j.bit_count()*d[63] for j in range(64)), "Lower marginals")
    probs = []
    for kind in (a, b):
        f = list(restrictions(kind, sites))
        probs.append(F(sum(set(x) == set(sites) for x in f), len(f)))
    check(d[63] == (probs[0]-probs[1])*F(comb(16, 5), 2*N), "Six-site overlap")
    excess = d[63]*F(28, 67)**6
    # Independently convolve every latent cell with the original sensor.
    for y in range(64):
        total = sum(d[x]*prod((2+28*(x >> j & 1)) if y >> j & 1 else (65-28*(x >> j & 1))
                              for j in range(6)) for x in range(64))
        check(total == (-1)**y.bit_count()*excess*67**6, "Six noisy bits")
    return dict(laws=[a, b], sites=sites, masses=[h, g], totals=[u, v],
                chance=list(map(str, probs)), latent=str(d[63]), excess=str(excess),
                variation=str(32*abs(excess)))


def parity_maps(parity):
    # Four disjoint switches followed by a random common phase.
    for switches in product(range(2), repeat=4):
        if sum(switches) % 2 == parity:
            for start in range(11):
                yield [(start+(i ^ (switches[i//2] if i < 8 else 0))) % 11 for i in range(11)]


def image_law(family, s, ordered=True):
    def key(f):
        y = [f[i] for i in s]
        return tuple(y if ordered else sorted(y))
    return Counter(key(f) for f in family)


def counterexample():
    even, odd = (list(parity_maps(v)) for v in (0, 1))
    # Forward and inverse restrictions agree as distributions, since
    # inverse cylinder probabilities are forward cylinder probabilities.
    checked = 0
    for k in ORDERS:
        for s in combinations(range(11), k):
            check(image_law(even, s) == image_law(odd, s), "Switch leakage")
            checked += 1
    s = (0, 2, 4, 6)
    u, v = [image_law(g, s, False) for g in (even, odd)]
    diff = sum((u-v).values())
    check(diff > 0, "No separation")
    return dict(restrictions=checked, input=s, size=len(even),
                target_mass=[u[s], v[s]], variation=str(F(diff, len(even))),
                mixed_variation=str(F(diff, 2*len(even))))


def run(write=False):
    verify_lock()
    result = dict(hashes=source_hashes(HOME, ["scores.json", "population_stride.py"]),
                  geometry={kind: exact_search(kind) for kind in TYPES},
                  stride=witness("Stride", "Shuffle", (0, 1, 2)),
                  turn=witness("Turn", "Flip", (0, 1, 3)), ambiguity=counterexample())
    seal("population.json", result, write)
    return result
