"""Select which settings will share a decision and construct error-correcting reports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from itertools import combinations, product
from typing import NamedTuple


class Plan(NamedTuple):
    probes: tuple
    words: tuple
    answers: tuple
    shared: tuple
    additions: tuple


def masks(letters):
    for size in range(1, len(letters)+1):
        for part in combinations(sorted(letters), size):
            yield sum(1 << k for k in part)


def local(geometry, block, yes):
    rows, sites = block.tokens, block.families
    table = geometry.symbols
    shared = [(x, y) for x, y in combinations(rows, 2) if yes[x] & yes[y]]
    # A single pair can always be distinguished by one predicate.
    # For a quartet, attempt to merge exactly one compatible pair.
    target = shared[0] if len(sites) == 2 and shared else None
    slots = sites + (sites[:1] if len(sites) == 2 and not target else ())
    options = [list(masks({table[x][p] for x in rows})) for p in slots]
    for scheme in product(*options):
        probes = tuple(zip(slots, scheme, strict=True))
        words = {x: tuple((mask >> table[x][p]) & 1 for p, mask in probes) for x in rows}
        if len(sites) == 2 and not all(any(word) for word in words.values()):
            continue
        ties = [(x, y) for x, y in combinations(rows, 2) if words[x] == words[y]]
        if ties == ([target] if target else []):
            return probes, target
    raise ValueError("Unsupported local partition")


def first_bit(mask):
    if mask <= 0:
        raise ValueError("No witnessed action")
    return (mask & -mask).bit_length()-1


def compile_plan(geometry, yes, faults=1):
    if len(yes) != len(geometry.symbols) or not all(yes) or faults < 0:
        raise ValueError("Missing reward record or invalid budget")
    base, claims, added = [], [], []
    answers = [first_bit(mask) for mask in yes]
    for block in geometry.blocks:
        probes, pair = local(geometry, block, yes)
        base.extend(probes)
        if pair:
            x, y = pair
            answers[x] = answers[y] = first_bit(yes[x] & yes[y])
            claims.append(pair)
        if len(probes) > len(block.families):
            added.append(block.families[0])

    # Each extra layer contributes one private indicator per token.
    markers = [(p, 1 << geometry.symbols[x][p]) for p, pair in enumerate(geometry.pairs)
               for x in pair]
    probes = []
    used = Counter()
    for p, mask in base + markers*faults:
        probes.append((p, used[p], mask))
        used[p] += 1
    words = tuple(sum(((mask >> row[p]) & 1) << i
                      for i, (p, _, mask) in enumerate(probes)) for row in geometry.symbols)
    return Plan(tuple(probes), words, tuple(answers), tuple(claims), tuple(added))


def decoder(plan, faults=1):
    """Every possible received word must have a single assigned answer."""
    if faults not in (0, 1):
        raise ValueError("Use the distance certificate for larger budgets")
    table = {}
    for x, word in enumerate(plan.words):
        for bit in range(-1, len(plan.probes) if faults else 0):
            address = word if bit < 0 else word ^ (1 << bit)
            if table.setdefault(address, plan.answers[x]) != plan.answers[x]:
                raise ValueError("Incompatible answers for the same observation")
    return table


def verify_distance(plan, yes, faults):
    # Check the stronger assertion about the exact pairs still confusable.
    twins = set()
    for x, word in enumerate(plan.words):
        if not (yes[x] >> plan.answers[x]) & 1:
            raise ValueError("Unwitnessed decision")
        for y in range(x):
            if (word ^ plan.words[y]).bit_count() <= 2*faults:
                if plan.answers[x] != plan.answers[y]:
                    raise ValueError("Insufficient separation")
                twins.add(frozenset((x, y)))
    if twins != set(map(frozenset, plan.shared)):
        raise ValueError("Unexpected residual ambiguity")
