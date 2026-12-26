"""Enumerate every single-generator closure and every unordered pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from world import MAPS, ORIGIN, act, require
from atlas import IDS, tails

VERTICES = ((0, 0, 0), (1, F(1, 4), F(1, 4)), (1, 1, 0), (1, 1, 1))


def vertex_bits(hist):
    p = tails(hist)
    return (1 << VERTICES.index(p)) if p in VERTICES else 0


def generated(table, keys):
    visited = {IDS[ORIGIN]}
    queue = [IDS[ORIGIN]]
    for x in queue:
        for k in keys:
            y = table[k][x]
            if y not in visited:
                visited.add(y)
                queue.append(y)
    return tuple(queue)


def census(atlas):
    table = [[IDS[act(a, b)] for b in MAPS] for a in MAPS]
    profiles = [vertex_bits(atlas[a].hist) for a in MAPS]
    def mask(closure):
        m = 0
        for x in closure:
            m |= profiles[x]
        return m
    # Different generators of one cyclic subgroup are interchangeable
    # for reachability. Count every original pair, including equal closures.
    cyclic = [tuple(sorted(generated(table, (i,)))) for i in range(len(MAPS))]
    single = [mask(s) for s in cyclic]
    records = Counter()
    scope, joint, pooled = Counter(), Counter(), Counter()
    cache = {}
    for i, j in combinations(range(len(MAPS)), 2):
        key = tuple(sorted((cyclic[i], cyclic[j])))
        if key not in cache:
            group = generated(table, (i, j))
            cache[key] = (len(group), mask(group))
        size, together = cache[key]
        union = single[i] | single[j]
        require(union | together == together, "Lost a reachable vertex")
        scope[size] += 1
        joint[together.bit_count()] += 1
        pooled[union.bit_count()] += 1
        records["pairs"] += 1
        records["full_group"] += int(size == len(MAPS))
        records["full_hull"] += int(together == 15)
        records["full_hull_by_pooling"] += int(union == 15)
        records["gained_vertex"] += int(together != union)
        records["new_certainty"] += int(bool((together & ~union) & 8))
        records["full_hull_via_new_certainty"] += int(union == 7 and together == 15)
    require(sum(scope.values()) == sum(joint.values()) == sum(pooled.values()) == 73536,
            "Incomplete pair enumeration")
    return dict(records, generator_count=len(cyclic),
                strongest_single_scope=max(map(len, cyclic)),
                strongest_single_vertices=max(m.bit_count() for m in single),
                single_sizes=dict(Counter(map(len, cyclic))),
                single_masks=dict(Counter(single)), pair_sizes=dict(scope),
                pair_vertices=dict(joint), pooled_vertices=dict(pooled))
