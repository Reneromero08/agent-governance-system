"""Select disjoint supports and screen every other peer before using the pivot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from functools import cache
from itertools import combinations

from capacity import Policy, check, design, execute


def disjoint(row, indices):
    """Exact maximum packing via branching on a support and its conflicts."""
    # Equal nonempty supports cannot both occur. Branch on one representative.
    indices = tuple({row[i]: i for i in indices}.values())
    conflicts = {i: sum(1 << j for j in indices if row[i] & row[j]) for i in indices}

    # Identical closed neighborhoods also make two vertices interchangeable.
    # This removes the exponential repetition on many disjoint cliques.
    indices = tuple({conflicts[i]: i for i in indices}.values())

    @cache
    def choose(mask):
        if not mask:
            return ()
        active = [i for i in indices if mask >> i & 1]
        i = max(active, key=lambda j: (mask & conflicts[j]).bit_count())
        if (mask & conflicts[i]).bit_count() == 1:
            return tuple(active)
        take = (i,)+choose(mask & ~conflicts[i])
        drop = choose(mask ^ (1 << i))
        return take if len(take) > len(drop) else drop
    result = choose(sum(1 << i for i in indices))
    choose.cache_clear()
    return result


def inspect(table):
    n = len(table)
    check(n >= 2, "Need a peer")
    pivots = []
    for p, row in enumerate(table):
        check(len(row) == n, "Incomplete table")
        common = -1
        for i, mask in enumerate(row):
            if i == p:
                check(mask == 3, "Bad private choices")
            else:
                check(mask > 0 and not mask & 3, "Bad exterior")
                common &= mask
        if not common:
            peers = [i for i in range(n) if i != p]
            if any(not row[i] & row[j] for i, j in combinations(peers, 2)):
                pivots.append(p)
    if len(pivots) > 1:
        return None
    q = pivots[0] if pivots else 0
    return (q,)+disjoint(table[q], [i for i in range(n) if i != q])


@dataclass(frozen=True)
class Packed:
    ids: tuple     # first is the pivot, the rest are peers on minimum stock
    screens: tuple
    core: Policy
    stock: tuple


def compile_plan(table, f, loan):
    ids = inspect(table)
    if ids is None:
        return None
    screens = tuple(i for i in range(len(table)) if i not in ids)
    # The inner protocol asks the pivot its exact masks. At the other
    # receivers it uses only private predicates. Collapse all their
    # exterior letters to a placeholder in this construction copy.
    reduced = [[3 if i == p else table[ids[0]][i] if p == ids[0] else 4
                for i in ids] for p in ids]
    core = design(reduced, f)
    check(core and core.q == 0, "Missing inner code")
    ids, screens = map(tuple, loan.carry([ids, screens]))
    core = loan.policy(core)
    bank = [2*f+2]*len(table)
    for i, c in zip(ids, core.stock, strict=True):
        bank[i] = c
    return Packed(ids, screens, core, tuple(bank))


def positive(plan, j, prior_no):
    """First yes at position j after prior_no negative membership replies here."""
    f = plan.core.f
    owner = plan.screens[j]
    remaining = plan.ids+plan.screens[j:]
    return owner, tuple((i, f-prior_no if i == owner else f-1)
                        for i in remaining if f or i == owner)


def respond(plan, answer, stage):
    """Answer is supplied by the apparatus. No target or geometry enters this code."""
    for j, owner in enumerate(plan.screens):
        for r in range(plan.core.f+1):
            if not answer(owner, 3):
                continue
            _, active = positive(plan, j, r)
            # A strict majority of all positive markers identifies the
            # unique target with at least one inversion still possible.
            total = 0
            largest, label = 0, None
            for i, e in active:
                for x in (0, 1):
                    hits = sum(answer(i, 1 << x) for _ in range(e))
                    total += hits
                    if hits > largest:
                        largest, label = hits, 2*i+x
            if 2*largest > total:
                return label
            for i, _ in active:
                if i != owner and answer(i, 3):
                    return 2*i+answer(i, 2)
            return 2*owner+answer(owner, 2)
    label = execute(plan.core, stage, lambda i, test: answer(plan.ids[i], test))
    return 2*plan.ids[label//2]+label % 2
