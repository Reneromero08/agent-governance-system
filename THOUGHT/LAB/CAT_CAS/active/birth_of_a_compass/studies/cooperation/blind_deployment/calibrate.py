"""Synthesize calibration trees and preserve every obstruction for separate verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter

from groups import insist


class Calibration:
    def __init__(self, panel, target, links=None):
        self.panel, self.target = panel, target
        self.failures, self.stats = {}, Counter()
        self.links = links
        self.splits = ()
        if target in ("split", "combined"):
            groups = {}
            for j, row in enumerate(panel.tables):
                key = tuple(v == 3 for v in row)
                groups[key] = groups.get(key, 0) | (1 << j)
            self.splits = tuple(groups.values())

    def impossible(self, worlds, d):
        if self.target == "tree":
            return worlds.bit_count() > (1 << d)
        if self.target == "matching":
            return self.panel.matching_count(worlds) > (1 << d)
        if self.target == "combined" and d == 0:
            return worlds.bit_count() > 1 and worlds not in self.links
        if self.target in ("split", "combined"):
            return d < 4 and any((mask & worlds).bit_count() > 1 << d for mask in self.splits)
        if self.target == "speed":
            return worlds.bit_count() > 2 << d
        return worlds.bit_count() > (2 if self.panel.n == 4 else 72) << d

    def terminal(self, worlds):
        if self.target in ("split", "combined"):
            return all((mask & worlds).bit_count() <= 1 for mask in self.splits)
        if self.target == "speed":
            return worlds.bit_count() == 1 or worlds in self.links
        return self.panel.done(worlds, self.target)

    def search(self, worlds, d):
        self.stats["visits"] += 1
        if self.impossible(worlds, d):
            return None
        if self.terminal(worlds):
            return ()
        if d == 0:
            return None
        key, _ = self.panel.signature(worlds)
        if (d, key) in self.failures:
            return None
        moves = {}
        for j, yes in enumerate(self.panel.answers):
            x, y = worlds & yes, worlds & ~yes
            if x and y:
                moves.setdefault((min(x, y), max(x, y)), j)
        for a, b in sorted(moves, key=lambda ab: max(z.bit_count() for z in ab)):
            j = moves[a, b]
            if self.impossible(a, d-1) or self.impossible(b, d-1):
                continue
            x, y = sorted((a, b), key=int.bit_count, reverse=True)
            left = self.search(x, d-1)
            if left is None:
                continue
            right = self.search(y, d-1)
            if right is not None:
                return (j, left, right) if not x & self.panel.answers[j] else (j, right, left)
        self.failures[d, key] = worlds
        return None

    def construct(self, depth):
        policy = self.search(self.panel.all, depth)
        insist(policy is not None, "No constructive strategy")
        return policy
