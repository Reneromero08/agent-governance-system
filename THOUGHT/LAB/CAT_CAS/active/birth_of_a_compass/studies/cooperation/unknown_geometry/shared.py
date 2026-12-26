"""Verify deeper policies and ask what one shared calibration token can reveal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B holdout.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from itertools import combinations

from rejections import demand


def check_policy(tree, matrix, chart, depth):
    stock = [3+int(p in chart.extras) for p in range(len(chart.columns))]
    counts = Counter()
    # Propagate only actual readouts, independently of the compiler's masks.
    # Flipping a copy that the clean run never used leaves that run unchanged.
    for x, row in enumerate(matrix):
        agenda = [None]
        for bad in agenda:
            node, used = tree, set()
            while not isinstance(node, int):
                p, j, code, lo, hi = node
                demand(0 <= j < stock[p] and (p, j) not in used and 0 < code < 255, "Bad peer")
                used.add((p, j))
                if bad is None:
                    agenda.append((p, j))
                bit = (code >> row[p] & 1) ^ ((p, j) == bad)
                node = hi if bit else lo
            demand(node == x and len(used) <= depth and (bad is None or bad in used), "Bad path")
            counts[len(used)] += 1
    demand(max(counts) == depth, "Wrong optimum")
    return Counter(paths=sum(counts.values()), assignments=(sum(stock)+1)*len(matrix))


def signals(matrix):
    """A source selects one private token. The recipient returns the size of its cell."""
    cols = list(zip(*matrix))
    counts = [Counter(c) for c in cols]
    types = [tuple(sorted(c.values())) for c in counts]
    individual, all_others = defaultdict(set), defaultdict(set)
    for i, col in enumerate(cols):
        signatures = []
        for x, letter in enumerate(col):
            if counts[i][letter] != 1:
                continue
            view = []
            for j, other in enumerate(cols):
                if i == j:
                    continue
                size = counts[j][other[x]]
                individual[types[i], types[j]].add(size)
                view.append((types[j], size))
            signatures.append(tuple(sorted(view)))
        demand(len(signatures) == 2 and signatures[0] == signatures[1], "Private token leak")
        all_others[types[i]].add(signatures[0])
    return individual, all_others


def separation(left, right):
    demand(left.keys() == right.keys(), "Mismatched anonymous profiles")
    return next((k for k in sorted(left) if left[k].isdisjoint(right[k])), None)


def compare(groups, prices, observations):
    tally, pairs, example = Counter(), [], None
    for shapes in groups.values():
        if len(shapes) < 2:
            continue
        tests = {s: signals(observations[s]) for s in shapes}
        for x, y in combinations(sorted(shapes), 2):
            a, u = tests[x]
            b, v = tests[y]
            single, wide = separation(a, b), separation(u, v)
            distinct = prices[x] != prices[y]
            tally.update(pairs=1, single=int(single is not None), broadcast=int(wide is not None),
                         different_cost=int(distinct), single_cost=int(distinct and single is not None),
                         broadcast_cost=int(distinct and wide is not None))
            if distinct:
                pairs.append(dict(x=x, y=y, single=single, broadcast=wide))
                if single and example is None:
                    example = dict(x=x, y=y, costs=[prices[x], prices[y]], source=single[0],
                                   recipient=single[1], x_sizes=sorted(a[single]), y_sizes=sorted(b[single]))
    return dict(totals=tally, differing_pairs=pairs, example=example)
