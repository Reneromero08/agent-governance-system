"""Compile measurements to certify a minimal list across competing explanations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_bundle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certifying transfer with the least new evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from chord import ALL, FULL, KEYS, Theory, admissible


def learned():
    # Only the acquired comparisons, never the plant labels or grader's tests.
    histories = [[], []]
    path = Path(__file__).with_name('chord_stream.jsonl')
    for i, line in enumerate(path.read_text().splitlines()[:144]):
        live = json.loads(line)['arms']['live']
        if 'row' in live:
            histories[i//72].append({int(j): v for j, v in live['row'].items()})
    for history in histories:
        theory = Theory()
        for observation in history:
            theory.observe(observation)
        yield tuple(x for i, x in enumerate(ALL) if theory.space >> i & 1)


def subsets(s):
    return [q for k in range(1, len(s)+1) for q in combinations(s, k)]


def positions(bits):
    while bits:
        b = bits & -bits
        yield b.bit_length()-1
        bits -= b


class Compiler:
    def __init__(self, family):
        self.family = family
        self.all = (1 << len(family))-1
        self.hits = dict.fromkeys(FULL, 0)
        for i, x in enumerate(family):
            for p in admissible(dict(enumerate(x))):
                self.hits[p] |= 1 << i
        self.by_state = [tuple(p for p in FULL if self.hits[p] >> i & 1)
                         for i in range(len(family))]
        self.parts = {}
        for q in subsets(range(len(KEYS))):
            cells = [0]*4
            for i, x in enumerate(family):
                cells[sum(x[j] for j in q) % 4] |= 1 << i
            self.parts[q] = cells
        self.covers = 0

    @lru_cache(None)
    def cover(self, remaining, k):
        self.covers += 1
        if not remaining:
            return ()
        if not k or max((v & remaining).bit_count() for v in self.hits.values())*k < remaining.bit_count():
            return None
        pivot = min(positions(remaining), key=lambda i: len(self.by_state[i]))
        for p in self.by_state[pivot]:
            tail = self.cover(remaining & ~self.hits[p], k-1)
            if tail is not None:
                return (p,)+tail
        return None

    def group(self, support):
        result = {}
        for i, x in enumerate(self.family):
            key = tuple(x[j] for j in support)
            result[key] = result.get(key, 0) | (1 << i)
        return result

    def compile(self, support, mode):
        groups = self.group(support)
        costs = {}
        for cell in groups.values():
            k = next((k for k in range(1, 5) if self.cover(cell, k)), None)
            if k is None:
                return None
            costs[k] = costs.get(k, 0) | cell
        candidates = [q for q in subsets(support) if mode != 'single' or len(q) == 1]
        visits = 0

        @lru_cache(None)
        def solve(worlds, depth):
            nonlocal visits
            visits += 1
            for k, same in costs.items():
                if worlds & ~same:
                    continue
                if mode == 'identify' and any(worlds & c and worlds != c for c in groups.values()):
                    break
                handoff = self.cover(worlds, k)
                if handoff:
                    return dict(send=handoff, survivors=worlds.bit_count())
                break
            if not depth:
                return None
            if mode == 'identify' and sum(bool(worlds & c) for c in groups.values()) > 4**depth:
                return None
            seen = set()
            for q in candidates:
                children = [(z, worlds & c) for z, c in enumerate(self.parts[q]) if c & worlds]
                split = frozenset(c for _, c in children)
                if len(split) < 2 or split in seen:
                    continue
                seen.add(split)
                branches = {}
                for z, c in children:
                    child = solve(c, depth-1)
                    if child is None:
                        break
                    branches[z] = child
                else:
                    return dict(ask=q, branch=branches)
            return None

        for depth in range(len(support)+1):
            root = solve(self.all, depth)
            if root is not None:
                return dict(depth=depth, tree=root, visits=visits, classes=len(groups))
        raise AssertionError('individual measurements must suffice')
