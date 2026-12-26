"""Check a changing-wiring obstruction independently across every calibration strategy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations

from wire import Calibration, bits, insist


def separated(p, worlds, low):
    """Some outside receiver must have disjoint letter sets for each low pair."""
    def possible(i, q):
        return {p.tables[w][p.index[i, q]] for w in bits(worlds)}

    return all(any(possible(i, q).isdisjoint(possible(j, q)) for q in p.names if q not in (i, j))
               for i, j in combinations(low, 2))


class Necessary(Calibration):
    def __init__(self, p):
        # Use the earlier quartet bound inside each fixed top split.
        super().__init__(p, "split")

    def terminal(self, worlds):
        return any(separated(self.panel, worlds, low)
                   for low in self.panel.placements(worlds, True))


def mobile_bound(p, leaves):
    solver = Necessary(p)
    insist(solver.search(p.all, 8) is None, "Check for a new switching policy")
    count = Counter()
    # Independent check with 70 bits, one for each four-family low set.
    banks = list(combinations(p.names, 4))
    avoid = [sum(1 << b for b, low in enumerate(banks) if i not in low or j not in low)
             for i, j in p.edges]
    edges = {pair: e for e, pair in enumerate(p.edges)}
    edges.update({(j, i): e for (i, j), e in list(edges.items())})
    probes = [[(edges[i, q], edges[j, q]) for q in p.names if q not in (i, j)]
              for i, j in p.edges]
    levels = [[sum(1 << w for w, table in enumerate(p.tables) if table[e] == level)
               for level in range(1, 4)] for e in range(len(p.edges))]
    unions = [[sum(row[h] for h in bits(code)) for code in range(8)] for row in levels]
    groups = {}
    for j, row in enumerate(p.tables):
        top = tuple(i for i, h in enumerate(row) if h == 3)
        groups[top] = groups.get(top, 0) | (1 << j)
    insist(len(groups) == 35 and all(w.bit_count() == 9 for w in groups.values()), "Top splits")

    @lru_cache(None)
    def allowed(worlds):
        support = [sum(1 << h for h, mask in enumerate(row) if mask & worlds) for row in levels]
        candidates = (1 << len(banks))-1
        for e, pairs in enumerate(probes):
            if all(support[i] & support[j] for i, j in pairs):
                candidates &= avoid[e]
                if not candidates:
                    break
        return candidates

    # Any two distinct wirings under a fixed top split rule out every bank.
    # Thus 2^d remaining leaves cannot accommodate more than 2^d per split.
    for group in groups.values():
        for i, j in combinations(bits(group), 2):
            insist(not allowed((1 << i) | (1 << j)), "Top shortcut unsound")
            count["top_pairs"] += 1

    @lru_cache(None)
    def key(w):
        signature, order = p.signature(w)
        insist(sorted(order) == list(p.names), "Invalid renaming")
        inverse = p.all
        for (i, j), code in zip(p.edges, signature, strict=True):
            inverse &= unions[edges[order[i], order[j]]][code]
        insist(w == inverse, "Renaming failed to reconstruct the exact set")
        return signature

    def lost(w, d):
        if not d:
            return not allowed(w)
        if d < 4 and any((w & group).bit_count() > (1 << d) for group in groups.values()):
            return True
        return (d, key(w)) in solver.failures

    for (d, code), w in sorted(solver.failures.items()):
        insist(1 <= d <= 8 and key(w) == code and not allowed(w), "Invalid losing node")
        count["nodes"] += 1
        for row in levels:
            for mask in row:
                yes, no = w & mask, w & ~mask
                if yes and no:
                    insist(lost(yes, d-1) or lost(no, d-1), "Unrefuted calibration question")
                    count["questions"] += 1
    insist(lost(p.all, 8), "Missing root")
    count.update(checked_keys=key.cache_info().currsize, excluded=8)
    failed = []
    for w, _ in leaves:
        legal = [l for l in p.placements(w, True) if separated(p, w, l)]
        insist(legal == [banks[k] for k in bits(allowed(w))], "Bank disagreement")
        if not legal:
            failed.append(list(bits(w)))
    return dict(calibration=count, failed_original=failed)
