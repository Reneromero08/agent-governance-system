"""Check every ideal cost using explicit compatible families and arbitrary queried subsets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from collections import Counter
from functools import cache

from cadence_source import HOME, POP, check, read, seal, source_hashes
import mode_cost


@cache
def solve(family):
    # Bit zero carries the label, bits one and up the unobserved answers.
    # Delete each proposed column and recurse on the two literal subsets.
    if all((x ^ family[0]) % 2 == 0 for x in family):
        return 0, 0
    size = len(family)
    candidates = []
    for j in range(1, max(family).bit_length()):
        b = 1 << j
        left, right = [], []
        for x in family:
            reduced = (x % b)+((x >> (j+1)) << j)
            (right if x & b else left).append(reduced)
        if not left or not right:
            continue
        a, c = solve(tuple(left)), solve(tuple(right))
        candidates.append((size+a[0]+c[0], 1+max(a[1], c[1])))
    check(candidates, "Opposite labels identical")
    return min(c[0] for c in candidates), min(c[1] for c in candidates)


def unclassified(family, mask):
    # The label is hidden. Each cell contains all words giving the
    # selected answers. Count worlds in mixed cells, not just the cells.
    yes = {x & mask for x, v in family if v}
    no = {x & mask for x, v in family if not v}
    mixed = yes & no
    return sum((x & mask) in mixed for x, v in family)


def all_orders(family):
    # Full subset lattice without exchangeability compression.
    table = [(0, 0)]*2048
    for mask in range(2046, -1, -1):
        open_count = unclassified(family, mask)
        if open_count:
            more = [table[mask | (1 << i)] for i in range(11) if not (mask >> i) & 1]
            table[mask] = open_count+min(t[0] for t in more), 1+min(t[1] for t in more)
    return table[0]


def routes(family, weights, n, r):
    # Execute the declared tie-breaking policy on the entire support.
    dist = Counter()
    pending = [(family, n, r, 3, tuple(range(11)))]
    while pending:
        live, rem, high, need, left = pending.pop()
        size, _, w = mode_cost.adaptive(rem, high, need)
        if size == 0:
            check(len({label for _, label in live}) == 1, "Unresolved release")
            dist[11-len(left)] += len(live)
            continue
        i = next(i for i in left if weights[i] == w)
        for bit in (0, 1):
            child = [(x, y) for x, y in live if x >> i & 1 == bit]
            check(child, "Vacuous query")
            pending.append((child, mode_cost.add(rem, w, -1), high-bit, need-bit*w,
                            tuple(j for j in left if j != i)))
    return dist


def run(write=False):
    check(source_hashes(HOME, ["ideal.json"])["ideal.json"] ==
          "479c692f0290e60f56011da48b6d81b9e408b4aab49829e5b5f03d8155615dd0", "Cost pin")
    ideal = read("ideal.json")
    hist, truth, blind = Counter(), 0, 0
    for row in ideal["profiles"]:
        n, r = tuple(row["weights"]), row["odd_high"]
        weights = [i for i, count in enumerate(n) for _ in range(count)]
        family = [(x, sum(w for i, w in enumerate(weights) if x >> i & 1) >= 3)
                  for x in range(2048) if x.bit_count() == r]
        check(len(family) == row["each"], "Family size")
        root = tuple(2*x+label for x, label in family)
        adaptive = solve(root)
        check(list(adaptive) == row["adaptive"][:2], "Adaptive solver")
        check(list(all_orders(family)) == row["planned"][:2], "Subset solver")
        d = routes(family, weights, n, r)
        check(sum(k*v for k, v in d.items()) == adaptive[0], "Adaptive execution")
        for k, v in d.items():
            hist[k] += v*row["patterns"]
        truth += sum(y for _, y in family)*row["patterns"]
        blind += unclassified(family, 0)*row["patterns"]
        # A chronological full reconstruction stops as soon as all
        # remaining unknowns have the same bit, independent of order.
        full = [next(i for i in range(12) if x >> i in (0, (1 << (11-i))-1))
                for x, _ in family]
        check([sum(full), max(full)] == row["full"], "Full reconstruction")
    check(sum(hist.values()) == POP and blind == ideal["totals"]["blind_worlds"], "Coverage")
    summary = dict(hashes=source_hashes(HOME, ["ideal.json", "verify_cost.py"]),
                   chronological_subsets_per_profile=2048, profiles=len(ideal["profiles"]),
                   favorable=truth, blind=blind, adaptive_histogram={str(k): v for k, v in hist.items()})
    seal("cost_check.json", summary, write)
    print("Explicit family solvers", truth, hist)
    return summary
