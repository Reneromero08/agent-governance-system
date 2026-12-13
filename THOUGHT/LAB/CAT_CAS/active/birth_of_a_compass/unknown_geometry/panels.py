"""Generate concealed panels and independently score measurements and recovered structure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random
import sys
from typing import NamedTuple

from rejections import demand

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"task_equivalence"))
from apparatus_tasks import Bench, bench, pop


def catalog():
    """A generating function over labeled subsets of the 31 registered pivots."""
    def count(slots):
        if len(slots) == 1:
            vals = {"": (1, ())}
            if slots[0] < 31:
                vals["."] = 1, (slots[0],)
            return vals
        groups = {}
        other = count(slots[1::2])
        for a, (u, left) in count(slots[::2]).items():
            for b, (v, right) in other.items():
                key = "+"+min(a, b)+max(a, b) if a and b else a+b
                n, example = groups.get(key, (0, left+right))
                groups[key] = n+u*v, example
        return groups

    items = count(range(32))
    sizes = Counter()
    for key, (k, pivots) in items.items():
        demand(key.count(".") == len(pivots), "Wrong panel size")
        sizes[len(pivots)] += k
    demand(all(sizes[n] == comb(31, n) for n in range(32)), "Missing labeled subsets")
    return sorted(((s, n, p) for s, (n, p) in items.items() if s), key=lambda x: (len(x[0]), x[0]))


class Panel(NamedTuple):
    matrix: tuple
    columns: tuple
    tokens: tuple
    labels: tuple

    def request(self, p, mask):
        return self.columns[p], sum(1 << i for i, z in enumerate(self.labels[p]) if mask >> z & 1)


def conceal(rig, archive, pivots, index):
    rng = Random(2981001+index)
    columns = [rig.columns.index(p-15) for p in pivots]
    raw = [x for x, (d, _) in enumerate(rig.worlds) if d+15 in pivots]
    rng.shuffle(columns)
    rng.shuffle(raw)
    labels = tuple(tuple(rng.sample(range(7), 7)) for _ in columns)
    matrix = tuple(bytes(code[archive[x][p]] for code, p in zip(labels, columns)) for x in raw)
    return Panel(matrix, tuple(columns), tuple(raw), labels)


def check_chart(rig, panel, chart, shape):
    demand(chart.shape == shape, "Wrong geometry")
    expected = []
    for p, x, y in zip(chart.columns, chart.tokens[::2], chart.tokens[1::2], strict=True):
        t = rig.columns[panel.columns[p]]
        expected.append(t)
        demand({rig.worlds[panel.tokens[j]] for j in (x, y)} == {(t, 0), (t, 32)},
               "Mislabeled private pair")
    # Find adjacent leaves by a separate arithmetic test. Only those
    # two pivot families distinguish the two pairs of settings.
    extras = set()
    for i, j in combinations(range(len(expected)), 2):
        step = (expected[i]-expected[j]) & (expected[j]-expected[i])
        if sum((t-expected[i]) % step == 0 for t in expected) == 2:
            extras.add(chart.columns[i])
    demand(set(chart.extras) == extras and len(chart.extras) == len(extras), "Bad expansion")
    for p, column in enumerate(zip(*panel.matrix)):
        for x, letter in enumerate(column):
            q, code = panel.request(p, 1 << letter)
            demand(rig.reference(panel.tokens[x], q, code), "Wrong letter translation")


def flatten(rig, panel, tree, chart):
    """Verify all paths, using fresh arithmetic masks in place of learned letters."""
    ids = {(p, k): 4*p+k for p in chart.columns for k in range(3+int(p in chart.extras))}
    bits, nodes = {}, []
    counts = [0]*len(chart.columns)

    def visit(node):
        if isinstance(node, int):
            return -node-1
        p, k, mask, low, high = node
        demand((p, k) in ids and counts[p] == k and 0 < mask < 127, "Bad request")
        if (p, mask) not in bits:
            q, raw = panel.request(p, mask)
            bits[p, mask] = sum(rig.reference(x, q, raw) << j for j, x in enumerate(panel.tokens))
        counts[p] += 1
        row = ids[p, k], bits[p, mask], visit(low), visit(high)
        counts[p] -= 1
        nodes.append(row)
        return len(nodes)-1

    root = visit(tree)
    return nodes, root, sorted(ids.values())


def score(rig, panel, tree, chart, depth):
    nodes, root, ids = flatten(rig, panel, tree, chart)
    max_depth, clean, paths, reached = 0, 0, 0, set()
    for x in range(len(panel.tokens)):
        for bad in [-1]+ids:
            k, j, affected = 0, root, False
            while j >= 0:
                who, bits, lo, hi = nodes[j]
                flip = who == bad
                affected |= flip
                k += 1
                last = j
                bit = (bits >> x & 1) ^ flip
                j = hi if bit else lo
            demand(j == -x-1, "Wrong answer")
            if bad == -1:
                clean += k
            if affected or bad == -1:
                reached.add((last, bit))
                paths += 1
            max_depth = max(max_depth, k)
    demand(max_depth == depth and len(reached) == paths == len(nodes)+1, "Depth or leaf mismatch")
    return Counter(assignments=len(panel.tokens)*(len(ids)+1), clean_replies=clean, paths=paths)


def replay(rig, panel, chart, tree, index):
    members, setup = rig.install(tuple(panel.columns[p] for p in chart.extras), 2984000+index)
    rng, totals = Random(2985000+index), [Counter(), Counter()]
    paths = 0
    for x, actual in enumerate(panel.tokens):
        agenda = [None]
        for bad in agenda:
            node = tree
            while not isinstance(node, int):
                p, k, mask, low, high = node
                if bad is None:
                    agenda.append((p, k))
                q, code = panel.request(p, mask)
                flip = bad == (p, k)
                readings = rig.fire(members, actual, q, k, code, rng, totals, flip)
                demand(readings[0] == (mask >> panel.matrix[x][p] & 1) and
                       (not flip or readings[0] != readings[1]), "Pulse mismatch")
                node = high if readings[-1] else low
            demand(node == x, "Pulse policy failed")
            paths += 1
    demand(totals[1]["replies"] == paths-len(panel.tokens), "Wrong fault count")
    return dict(registered=setup, paths=paths, readings=totals[0], inverted=totals[1])
