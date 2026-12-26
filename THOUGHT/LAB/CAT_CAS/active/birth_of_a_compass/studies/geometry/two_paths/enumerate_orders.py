"""Compare the greedy interval algorithm with independent subset recursion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations

from cover import check, packing


def links(order):
    adj = [0]*len(order)
    for i, j in zip(order, order[1:]):
        adj[i] |= 1 << j
        adj[j] |= 1 << i
    return adj


def component(mask, adj):
    """Flood from the least bit without using either linear ordering."""
    reached = waiting = mask & -mask
    while waiting:
        x = waiting & -waiting
        new = adj[x.bit_length()-1] & mask & ~reached
        reached |= new
        waiting ^= x | new
    return reached


def scan():
    digest, rows, seen = sha256(), [], {}
    for m in range(4, 9):
        left = list(range(m))
        graph = links(left)
        masks = range(1, 1 << m)
        first = [component(mask, graph) for mask in range(1 << m)]
        hist, sizes = Counter(), Counter()
        for right in permutations(left):
            adj = links(right)
            # Subsets in numeric order. Any legal split induces two
            # smaller masks. A separable set stays separable on restriction.
            split = [True]*(1 << m)
            best, smallest = 1, m
            for mask in masks:
                size = mask.bit_count()
                if size == 1:
                    continue
                c = first[mask]
                if c == mask:
                    c = component(mask, adj)
                if c == mask:
                    smallest = min(smallest, size)
                split[mask] = c != mask and split[c] and split[mask ^ c]
                if split[mask]:
                    best = max(best, size)
            gone, blocks, count = packing([left], [right])
            check(m-best == len(gone) == len(blocks), "Packing price")
            check((smallest == m) == (count == 1), "Minimal obstruction")
            check(split[sum(1 << i for i in left if i not in gone)], "Chosen cover")
            hist[str(m-best)] += 1
            sizes[str(smallest)] += 1
            digest.update(bytes([m, *right, best, smallest]))
            if smallest > 2:
                key = f"{m}/{m-best}"
                seen.setdefault(key, list(right))
        rows.append(dict(m=m, orders=sum(hist.values()), by_exclusions=dict(hist),
                         by_smallest=dict(sizes), subsets=sum(hist.values())*len(masks)))
        print("orders", rows[-1], flush=True)
    return dict(rows=rows, no_shared_edge=seen, digest=digest.hexdigest())
