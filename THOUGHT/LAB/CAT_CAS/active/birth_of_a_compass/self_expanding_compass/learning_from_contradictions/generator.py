"""Extend subspaces by whole cosets. No access to the separation oracle.

FRAME: bridge
CONSTRUCTION INPUTS: forbidden words, dimension and a branch order
VERIFICATION INPUTS: none
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from collections import Counter, deque
from itertools import combinations

from cycles import moves, require


def quotient(space):
    """Linear map with kernel exactly space, using its least coset reps."""
    empty = [min(x ^ v for v in space) for x in (1 << i for i in range(16))]
    used = sorted(set(x for x in empty if x and x & (x-1) == 0))
    require(len(space) == (1 << (16-len(used))), "quotient dimension")
    return [sum(1 << i for i, b in enumerate(used) if x & b) for x in empty]


def sections(mask):
    """Every six-space has a two-plane with last slot zero by rank-nullity.
    Partition every admissible such plane by symmetries fixing that slot.
    """
    pool = set(range(1, 4096)) - mask
    planes = {(a, b, a ^ b) for a, b in combinations(sorted(pool), 2)
              if b < (a ^ b) and a ^ b in pool}
    steps = {a: list(moves(a, fix_last=True)) for a in pool}
    unseen = set(planes)
    result = {}
    for triple in sorted(planes):
        if triple not in unseen:
            continue
        unseen.remove(triple)
        todo = deque([triple])
        size = 0
        while todo:
            a, b, c = todo.popleft()
            size += 1
            for row in zip(steps[a], steps[b], steps[c]):
                nxt = tuple(sorted(row))
                require(nxt in planes, "invalid symmetry")
                if nxt in unseen:
                    unseen.remove(nxt)
                    todo.append(nxt)
        result[triple] = size
    require(not unseen and sum(result.values()) == len(planes), "plane coverage")
    return result


def lifts(plane, mask):
    # Binary least representatives form a linear complement, by clearing
    # the leading bit of each pivot in descending order.
    buckets = [set() for _ in range(16)]
    for w in range(1, 65536):
        if w not in mask and all(w < (w ^ p) and (w ^ p) not in mask for p in plane):
            buckets[w >> 12].add(w)
    return buckets


def projections():
    """One fixed basis for each possible image of the last coordinate."""
    bases = {frozenset({0}): ()}
    for x in range(1, 16):
        for span, bs in list(bases.items()):
            if x not in span:
                bases.setdefault(span | {y ^ x for y in span}, bs + (x,))
    return list(bases.items())


def solve_plane(plane, mask, total=6, scanner=None, limit=None):
    """Enumerate extensions exactly. The projection basis fixes all
    remaining choices up to shifts by the zero-coordinate section.
    """
    views = projections()
    count = Counter()
    solutions = []
    initial = lifts(plane, mask)
    count["lift_candidates"] = 65535
    count["viable_lifts"] = sum(map(len, initial))
    if scanner is not None:
        initial[0] = scanner(initial[0])

    class Stop(Exception):
        pass

    def choose(bs, buckets, ordered, basis, shifts):
        count["visited"] += 1
        if not basis:
            solutions.append(list(plane[:2]) + bs)
            if limit and len(solutions) >= limit:
                raise Stop
            return
        h, *rest = basis
        for x in ordered[h]:
            count["trials"] += 1
            for y in shifts[1:]:
                if (x ^ y) not in buckets[h ^ (y >> 12)]:
                    break
            else:
                choose(bs+[x], buckets, ordered, rest, shifts + [x ^ y for y in shifts])

    def extend(bs, buckets):
        count["sections"] += 1
        rank = total - 2 - len(bs)
        for x in (sorted(buckets[0]) if rank else []):
            # Select increasing leading bits and clear each newly
            # selected pivot in all future representatives.
            high = 1 << (x.bit_length()-1)
            count["section_visits"] += sum(map(len, buckets))
            rest = [{y for y in pool if not (y & high) and (h or y > x)
                     and (y ^ x) in pool} for h, pool in enumerate(buckets)]
            extend(bs + [x], rest)
        ordered = [sorted(bucket) for bucket in buckets]
        for span, basis in views:
            if len(basis) == rank and all(buckets[h] for h in span if h):
                count["images"] += 1
                choose(bs, buckets, ordered, basis, [0])

    try:
        extend([], initial)
    except Stop:
        pass
    return solutions, dict(count)
