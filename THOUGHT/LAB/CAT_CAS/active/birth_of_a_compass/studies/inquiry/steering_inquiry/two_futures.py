"""Construct a shared three-question prefix with incompatible optimal first sites.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from functools import cache
from random import Random

from audit_routes import gaps, tasks, route
from bank import HOME, digest, encode, lines, public, seal, source_hashes
from learner import ALL, SITES, Tables, check
from shared import select


def example_history(selected):
    """Synthetic comparisons, with paired opposites and one missing monotone label."""
    start = {0: 1, 2: 2, 4: 4, 6: 16, 10: 992, 12: 40, 14: 72, 16: 136, 18: 264, 20: 520}
    history = []
    for i in range(28):
        col = 0
        for h in range(0, 96, 2):
            w = start.get(h, 0)
            if i < 10:
                b = (w >> (9-i)) & 1
            else:
                b = int((i == 10 and w in (1, 2, 4)) or (i == 27 and h in selected))
            col |= 1 << (h+1-b)
        history.append(col)
    return history


def board(row):
    words = public(row)
    check(len(set(words)) == 96, "No separating measurement")
    return tuple(sum(((word >> j) & 1) << h for h, word in enumerate(words)) for j in SITES)


def search(first, candidates):
    """Reproduce the finite search that found this witness. No fit or test score depends on it."""
    draw = Random(81234)
    for i in range(5000):
        chosen = sorted(2*h for h in draw.sample(range(48), 8))
        mask = sum(1 << h for h in chosen)
        halves = {min(mask & c, mask & ~c) for c in first if (mask & c).bit_count() == 4}
        if len(halves) != 2:
            continue
        found = {}
        for s, cols in candidates.items():
            good = [a for a in sorted(halves) if all(any((u & c).bit_count() == 2 for c in cols)
                                                       for u in (a, mask ^ a))]
            if len(good) == 1:
                found.setdefault(good[0], s)
        if len(found) == 2:
            return i+1, chosen, [found[a] for a in sorted(halves)]
    raise ValueError("No incompatibility witness")


def by_route(needs, columns):
    @cache
    def continuation(i, remaining):
        if remaining is None:
            return 1 << (3-i)
        if not remaining:
            return 0
        return max(sum(continuation(i+1, route(remaining, c ^ polarity)) for polarity in (0, ALL))
                   for c in columns[i])
    return [sum(continuation(1, route(needs, c ^ polarity)) for polarity in (0, ALL)) for c in columns[0]]


def by_sets(selected, columns):
    # Each branch requires three agreements. On the final panel
    # distinct rows can always be split, so 0/1/2+ rows cover 0/1/2 signs.
    def finish(group):
        return max(sum(min(2, (group & (c ^ polarity)).bit_count()) for polarity in (0, ALL))
                   for c in columns[1])
    mask = sum(1 << h for h in selected)
    return [finish(mask & c)+finish(mask & ~c) for c in columns[0]]


def verify(write=False):
    candidates = {}
    for row in lines("fresh.jsonl"):
        if row["s"] == 3400 and row["i"] == 92:
            first = board(row)
        if row["i"] == 93:
            candidates[row["s"]] = board(row)
        if row["s"] == 3400 and row["i"] == 94:
            last = board(row)
    draws, chosen, worlds = search(first, candidates)
    past = example_history(chosen)
    memory = Tables()
    for i, bad in enumerate(past):
        approvals = ALL
        for b in past[max(i-4, 0):i+1]:
            approvals &= ~b
        missing = memory.update(bad, approvals if i >= 9 else None)
    check(missing == 1 << 8 and gaps(past, [31], True)[1][31] == [8], "Wrong calibration")
    needs = tasks(past, 8, 3)
    check(needs == tuple((h, (0, 0, 0)) for h in chosen), "Wrong demands")
    values = []
    for s in worlds:
        columns = (first, candidates[s], last)
        score = by_route(needs, columns)
        check(score == by_sets(chosen, columns), "Independent value mismatch")
        values.append(score)
    winners = [[i for i, x in enumerate(v) if x == max(v)] for v in values]
    opt = sum(map(max, values))
    causal = max(map(sum, zip(*values, strict=True)))
    site, upper, totals = select(past[-10:], 8, 3, first)
    check(opt == 16 and causal == 15 and winners == [[11], [4]], "No strict gap")
    check(all(x <= u for v in values for x, u in zip(v, totals, strict=True)), "Wrong upper bound")
    hashes = source_hashes(HOME, ["relaxation.json", "two_futures.py"])
    result = dict(hashes=hashes, draws=draws, chosen=chosen, worlds=worlds, synthetic_history=past,
                  middle_values=values, optimal_first=winners, full=opt, causal=causal, paths=16,
                  relaxed=totals, selected=site, upper=upper)
    seal("two_futures.json", encode(result), write)
    print("Two futures", worlds, winners, opt, causal, digest("two_futures.json"), flush=True)
