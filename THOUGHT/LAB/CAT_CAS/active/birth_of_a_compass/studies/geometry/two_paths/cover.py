"""Read path forests from anonymous supports and buy a certified interval cover.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from functools import cache, reduce
from itertools import combinations, product
from operator import or_
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ambiguous_peers"))
from resolve import check, roles, respond


def paths(table, p, peers):
    """Orient and concatenate the components, preserving breaks explicitly."""
    row = table[p]
    neighbors = {i: sorted(j for j in peers if j != i and row[i] & row[j]) for i in peers}
    check(all(len(js) <= 2 for js in neighbors.values()), "Branch in a row")
    seen, result = set(), []
    for i in peers:
        if i in seen or len(neighbors[i]) == 2:
            continue
        part = []
        while True:
            seen.add(i)
            part.append(i)
            j = next((j for j in neighbors[i] if j not in seen), None)
            if j is None:
                break
            i = j
        result.append(part)
    check(len(seen) == len(peers), "Cycle in a row")
    return result


def packing(left, right):
    """List common intervals by increasing right endpoint in the first row.

    For the second row, leave an unused position at every component break.
    Endpoint selection simultaneously gives a hitting set and a disjoint
    packing. The witnesses are the corresponding first-row segments.
    """
    index, start = {}, 0
    for line in right:
        index.update((i, start+j) for j, i in enumerate(line))
        start += len(line)+1
    selected, blocks, total = [], [], 0
    for line in left:
        last = -1
        for b, i in enumerate(line):
            lo = hi = index[i]
            for a in range(b-1, -1, -1):
                y = index[line[a]]
                lo, hi = min(lo, y), max(hi, y)
                if hi-lo == b-a:
                    total += 1
                    if a > last:
                        selected.append(i)
                        blocks.append(line[a:b+1])
                        last = b
    return selected, blocks, total


def channel_tree(table, axes, retained, budget):
    """Fit a pure peer tree after both observers have been screened."""
    def code(group, a, widths):
        # A sees distinct letters. Name a residue of the position in
        # B's path order. Equal residues cannot be adjacent at B.
        p, q = axes[a], axes[1-a]
        order = [i for part in paths(table, q, group) for i in part]
        d = widths[a]
        rank = {i: j for j, i in enumerate(order)}

        def ask(ids, bit):
            if len(ids) == 1:
                return ["peer", ids[0]]
            check(bit < sum(widths), "Code overflow")
            row = p if bit < d else q
            yes = [i for i in ids if rank[i] >> bit & 1]
            no = [i for i in ids if not rank[i] >> bit & 1]
            if not yes or not no:
                return ask(ids, bit+1)
            mask = reduce(or_, (table[row][i] for i in yes))
            return [row, mask, ask(no, bit+1), ask(yes, bit+1)]

        return ask(order, 0)

    @cache
    def build(group, widths):
        if len(group) == 1:
            return ["peer", group[0]]
        if len(group) > 1 << sum(widths):
            return None
        choices = []
        for a, p in enumerate(axes):
            if widths[a] == 0:
                continue
            parts = paths(table, p, group)
            if len(parts) < 2:
                continue
            if len(parts) == len(group):
                return code(group, a, widths)
            choices.append((len(parts), a, p, parts))
        for _, a, p, parts in sorted(choices):
            rest = tuple(w-(a == j) for j, w in enumerate(widths))
            sizes = sorted(range(1, len(parts)), key=lambda k: abs(2*k-len(parts)))
            for size in sizes:
                for chosen in combinations(parts[1:], size):
                    yes = tuple(sorted(i for part in chosen for i in part))
                    no = tuple(i for i in group if i not in yes)
                    zero = build(no, rest)
                    if zero is None:
                        continue
                    one = build(yes, rest)
                    if one is not None:
                        return [p, reduce(or_, (table[p][i] for i in yes)), zero, one]
        return None

    t = build(tuple(retained), (budget, budget))
    build.cache_clear()
    return t


@dataclass
class Purchase:
    f: int
    stock: list
    first: int
    second: int
    screened: list
    low: list
    tree: list
    letters: list


def buy(table, f, loan):
    """Return a certified minimum when the selected cover fits this budget."""
    axes, peers = roles(table)
    check(f >= 0 and len(axes) == 2 and peers, "Need two observers")
    p, q = axes
    for a, b in ((p, q), (q, p)):
        check(all(table[a][i] & table[a][b] == table[a][i] for i in peers),
              "Reciprocal support")
    high, blocks, count = packing(paths(table, p, peers), paths(table, q, peers))
    low = sorted(set(peers)-set(high))
    greedy = high
    tree = None
    attempts = 0
    if len(low) <= 1 << (2*(f+1)):
        tree = channel_tree(table, axes, low, f+1)
        attempts += 1
        if tree is None:
            # In tight budgets two minimum hitting sets can have different
            # heights. The packing forces exactly one hit in each block.
            for picks in product(*blocks):
                if list(picks) == greedy:
                    continue
                attempts += 1
                low = sorted(set(peers)-set(picks))
                tree = channel_tree(table, axes, low, f+1)
                if tree is not None:
                    high = list(picks)
                    break
    cert = dict(greedy=greedy, excluded=high if tree else None, disjoint=blocks,
                intervals=count, attempts=attempts)
    if tree is None:
        return None, cert
    # The guarded responder checks every listed family, including
    # both observers, before the first ordinary split.
    screened = high+axes
    stock = [2*f+1+int(i in screened) for i in range(len(table))]
    cells = [[] for _ in table]
    for a in axes:
        cells[a] = [table[a][i] for i in low]
    return Purchase(*loan.carry((f, stock, p, q, screened, low, tree, cells))), cert
