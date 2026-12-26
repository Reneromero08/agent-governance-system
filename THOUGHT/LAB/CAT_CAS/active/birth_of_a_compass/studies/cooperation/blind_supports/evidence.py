"""Build lower and upper support graphs from a stream of possibly bad symbols.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import dataclass
from functools import cache, reduce
from itertools import combinations, product
from operator import or_
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"two_paths"))
from witness import sample, verify
from cover import Purchase, check, paths, respond
from coordinate_cases import Loan, bench

SYMBOLS = 64
EXTERIOR = ((1 << SYMBOLS)-1) << 2
LIMIT = 128


def rank(hist):
    """Minimum substitutions, runner-up count and third count."""
    a, b, c = (sorted(hist.values(), reverse=True)+[0]*3)[:3]
    return sum(hist.values())-a-b, b, c


def bounds(hist, b, c, slack, full=EXTERIOR):
    must = sum(4 << j for j, count in hist.items() if count > c+slack)
    may = full if b <= slack else sum(4 << j for j, count in hist.items()
                                       if count+slack >= b)
    return must, may


class Ledger:
    """Only addresses, fault budget and calibration replies enter this state."""
    def __init__(self, m, errors):
        check(m >= 2 and errors >= 0, "Interface")
        self.peers = list(range(2, m+2))
        self.cells = {(p, i): Counter() for p in (0, 1) for i in self.peers}
        self.slack = errors
        self.envelope = {k: (0, EXTERIOR) for k in self.cells}
        self.calls = []

    def add(self, p, i, symbol):
        check(0 <= symbol < SYMBOLS, "Alphabet")
        hist = self.cells[p, i]
        check(hist.total() < LIMIT, "Channel limit")
        self.calls.append((p, i, symbol))
        old = rank(hist)[0]
        hist[symbol] += 1
        cost, b, c = rank(hist)
        if old == cost:
            self.envelope[p, i] = bounds(hist, b, c, self.slack)
            return
        self.slack -= cost-old
        check(self.slack >= 0, "Corruption allowance exceeded")
        # A proved substitution anywhere changes the slack everywhere.
        for k, counts in self.cells.items():
            _, b, c = rank(counts)
            self.envelope[k] = bounds(counts, b, c, self.slack)

    def unresolved(self, p):
        return [i for i in self.peers
                if self.envelope[p, i][0] != self.envelope[p, i][1]]

    def table(self, side):
        n = len(self.peers)+2
        table = [[3 if i == p else 4 for i in range(n)] for p in range(n)]
        for p in range(2):
            table[p][1-p] = EXTERIOR
            for i in self.peers:
                table[p][i] = self.envelope[p, i][side]
        return table


def intervals(lines):
    """Order the intervals of the resolved row by earliest ending position."""
    return [(line[a:b+1], a, b, k) for k, line in enumerate(lines)
            for b in range(1, len(line)) for a in range(b-1, -1, -1)]


def parts(row, group):
    """Components of a support-intersection graph, including isolated vertices."""
    components = []
    for i in group:
        mask, members = row[i], [i]
        for j in reversed(range(len(components))):
            shared, joined = components[j]
            if shared & mask:
                mask |= shared
                members.extend(joined)
                components.pop(j)
        components.append((mask, members))
    return [m for _, m in components]


def packed(row, spans):
    """Return a disjoint packing and the corresponding minimum hitting set."""
    last, blocks = {}, []
    for group, a, b, k in spans:
        if last.get(k, -1) >= a:
            continue
        if len(parts(row, group)) == 1:
            blocks.append(group)
            last[k] = b
    return blocks


def tree(table, kept, d):
    """Only selected, live peers need constant replies after screening."""
    @cache
    def fit(group, widths):
        if len(group) == 1:
            return ["peer", group[0]]
        if len(group) > 1 << sum(widths):
            return None
        for p in sorted((0, 1), key=lambda j: -widths[j]):
            if not widths[p]:
                continue
            sets = parts(table[p], group)
            if len(sets) <= 1:
                continue
            left = tuple(w-(p == i) for i, w in enumerate(widths))
            for size in sorted(range(1, len(sets)), key=lambda k: abs(2*k-len(sets))):
                for chosen in combinations(sets[1:], size):
                    yes = tuple(sorted(i for part in chosen for i in part))
                    no = tuple(i for i in group if i not in yes)
                    zero = fit(no, left)
                    if zero is None:
                        continue
                    one = fit(yes, left)
                    if one is not None:
                        return [p, reduce(or_, (table[p][i] for i in yes)), zero, one]
        return None
    t = fit(tuple(kept), (d, d))
    fit.cache_clear()
    return t


def certificate(state, f, upper, lower, loan):
    """A plan on possible supports and a matching lower bound on forced overlaps."""
    table = state.table(1)
    # A minimum purchase hits each forced block once. Start with
    # the greedy upper endpoints, then try the other minimum choices.
    ends = [group[-1] for group in upper]
    order = [[i for i in block if i in ends]+[i for i in block if i not in ends]
             for block in lower]
    for paid in product(*order):
        if any(not set(paid).intersection(group) for group in upper):
            continue
        low = sorted(set(state.peers)-set(paid))
        t = tree(table, low, f+1)
        if t is None:
            continue
        high = list(paid)+[0, 1]
        stock = [2*f+1+int(i in high) for i in range(len(table))]
        signals = [[table[p][i] for i in low] if p < 2 else [] for p in range(len(table))]
        plan = Purchase(*loan.carry((f, stock, 0, 1, high, low, t, signals)))
        return plan, dict(disjoint=lower, excluded=list(paid))
    return None


@dataclass
class Result:
    ledger: Ledger
    reason: str
    plan: Purchase = None
    proof: dict = None


def collect(m, e, f, policy, draw, loan):
    check(policy in ("all", "cycle", "focus") and f >= 0, "Policy")
    state = Ledger(m, e)
    cursors = [1, 1]
    spans, key, pressure = None, None, Counter()
    while True:
        if state.unresolved(0):
            p = 0
        else:
            p = 1
            if spans is None:
                try:
                    lines = paths(state.table(0), 0, state.peers)
                except ValueError:
                    return Result(state, "first row outside path forests")
                spans = intervals(lines)
        pending = state.unresolved(p)
        if p == 1 and (policy != "all" or not pending):
            now = tuple(state.envelope[p, i] for i in state.peers)
            if now != key:
                key = now
                sure = [0, 0]+[a for a, _ in now]
                possible = [0, 0]+[b for _, b in now]
                lower, upper = packed(sure, spans), packed(possible, spans)
                check(len(lower) <= len(upper), "Inverted bounds")
                if len(lower) == len(upper):
                    win = certificate(state, f, upper, lower, loan)
                    if win:
                        return Result(state, "certified", *win)
                pressure = Counter()
                if policy == "focus":
                    # A block in the current disjoint packing whose connectivity
                    # is unproved must be resolved or replaced to close the gap.
                    for group in upper:
                        if len(parts(sure, group)) > 1:
                            pressure.update(group)
        if not pending:
            return Result(state, "no tree at the lower bound")
        options = [i for i in pending if state.cells[p, i].total() < LIMIT]
        if not options:
            return Result(state, "insufficient evidence")
        i = min(options, key=lambda j: (-pressure[j], (j-cursors[p]-1) % m))
        cursors[p] = i
        state.add(p, i, draw(p, i))
