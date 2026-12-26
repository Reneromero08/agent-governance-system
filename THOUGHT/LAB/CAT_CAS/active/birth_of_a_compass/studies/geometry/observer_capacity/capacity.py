"""Recognize a shared observer, buy copies and synthesize the response protocol.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from math import comb


def check(ok, message):
    if not ok:
        raise ValueError(message)


def discover(table):
    """No geometry, correspondence across alphabets, or pivot supplied."""
    n = len(table)
    check(n >= 2, "Need a peer")
    distinct = []
    for p, row in enumerate(table):
        check(len(row) == n and row[p] == 3, "Private choices are locally named 0 and 1")
        common = -1
        for i, cell in enumerate(row):
            if i != p:
                check(cell > 0 and not cell & 3, "Bad external support")
                common &= cell
        if not common:
            distinct.append(p)
    if len(distinct) > 1:
        return None
    q = distinct[0] if distinct else 0
    remaining = set(range(n)) - {q}
    groups = []
    while remaining:
        first = min(remaining)
        block = tuple(sorted(i for i in remaining if table[q][first] & table[q][i]))
        remaining.difference_update(block)
        if any(not table[q][i] & table[q][j] for i in block for j in block):
            return None
        if any(table[q][i] & table[q][j] for i in block for j in remaining):
            return None
        groups.append(block)
    return q, tuple(groups)


def capacity(c, f):
    check(c >= 2*f+1, "Insufficient copies for the two private settings")
    return (1 << c) - 2*sum(comb(c, i) for i in range(f+1))


@dataclass(frozen=True)
class Policy:
    f: int
    q: int
    stock: tuple
    tests: tuple
    words: tuple  # two codes per family, including both private settings


def design(table, f):
    found = discover(table)
    if found is None:
        return None
    q, groups = found
    c = 2*f+1
    while capacity(c, f) < len(groups):
        c += 1
    stock = [2*f+2]*len(table)
    stock[q] = c
    wide = (1 << c)-1
    words = [None]*(2*len(table))
    words[2*q:2*q+2] = [0, wide]
    # Bit one in the local mask selects the second private setting.
    tests = [2]*c
    choices = (w for w in range(1, wide) if f < w.bit_count() < c-f)
    for group in groups:
        code = next(choices)
        stock[group[0]] -= 1
        for i in group:
            words[2*i:2*i+2] = [code, code]
            for bit in range(c):
                if code >> bit & 1:
                    tests[bit] |= table[q][i]
    return Policy(f, q, tuple(stock), tuple(tests), tuple(words))


@dataclass(frozen=True)
class Stage:
    live: tuple       # possible target labels after the pivot replies
    margins: tuple    # remaining inversions for each possible target
    markers: tuple    # number of exact private indicator queries per label
    scan: tuple       # membership checks followed by a private choice
    default: int      # family left for last


def continue_after(plan, y):
    """Spend checks according to the remaining error budget of each target."""
    q = plan.q
    margins = tuple(plan.f-(w ^ y).bit_count() for w in plan.words)
    live = tuple(i for i, e in enumerate(margins) if e >= 0)
    if not live:
        return None
    own = tuple(i for i in live if i//2 == q)
    delta = margins[own[0]] if own else 0
    markers = tuple(e+delta if i//2 != q and e >= 0 else 0 for i, e in enumerate(margins))
    others = [i//2 for i in live if i % 2 == 0 and i//2 != q]
    # A still possible setting at q is already unique there. Otherwise
    # the one peer with just a private question left must go last.
    default = q if own else min(others, key=lambda i: plan.stock[i]-2*markers[2*i])
    return Stage(live, margins, markers, tuple(i for i in others if i != default), default)


def decide(stage, ones):
    """One positive margin certifies a label. Ties have no inversions left."""
    total = sum(ones)
    for i in stage.live:
        used = total+stage.markers[i]-2*ones[i]
        if used < stage.margins[i]:
            return i
    return None


def execute(plan, stage_of, answer):
    """Request predicates from numbered receivers. Hidden labels stay at the caller."""
    y = sum(answer(plan.q, test) << k for k, test in enumerate(plan.tests))
    stage = stage_of(y)
    check(stage is not None, "Impossible first word")
    ones = [0]*len(stage.markers)
    for i, count in enumerate(stage.markers):
        for _ in range(count):
            ones[i] += answer(i//2, 1 << (i % 2))
    label = decide(stage, ones)
    if label is not None:
        return label
    for peer in stage.scan:
        if answer(peer, 3):
            return 2*peer+answer(peer, 2)
    if stage.default == plan.q:
        return next(i for i in stage.live if i//2 == plan.q)
    return 2*stage.default+answer(stage.default, 2)
