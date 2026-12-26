"""Exercise the card-only decoder, anonymous answers and false correspondences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blocks.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter
from itertools import combinations, product
import json
import unittest

from blind import design, galleries, possibilities, question
from decoder import candidates, quote, resolve
from deeper import HERE, shapes
from relay_world import instrument, observe


class Relay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((HERE/"relay.json").read_bytes())
        cls.old = json.loads((HERE/"holdout.json").read_bytes())
        cls.prices = cls.old["depths"] | cls.record["primary"]["depths"]

    def test_inverse(self):
        # Independent top-down decoding of every ambiguous gallery, including
        # all groups larger than two, plus a sample of sole survivors.
        catalog, _ = design(7)
        residual, mixed = 0, []
        for group, ((probe, rest),) in catalog:
            cards, _ = possibilities(group[0])
            self.assertEqual(candidates(cards[::-1]), group)
            if len({t.count("+..") for t in group}) > 1:
                mixed.append(group[0].count("."))
            for bit in (False, True):
                calls = []
                def accept(a, b, sizes):
                    calls.append((a, b, sizes))
                    return bit
                outcome = resolve(cards, accept)
                if probe:
                    self.assertEqual(calls, [probe[:3]])
                    self.assertEqual(outcome, tuple(g for g, mask in zip(group, probe[-1])
                                                    if mask & (1 << bit)))
                else:
                    self.assertFalse(calls)
                    self.assertEqual(outcome, group)
                if len(outcome) > 1:
                    self.assertEqual(len({(t.count("+.."), self.prices[t]) for t in outcome}), 1)
            residual += len(rest)
        self.assertEqual(residual, 94)
        self.assertEqual(mixed, [24, 25])

    def test_singles(self):
        for n in range(1, 26):
            # Join deterministic choices of two smaller shapes, including
            # unbalanced roots with repeating sibling sizes.
            left = shapes(max(1, n//2), 6)
            right = shapes(max(1, n-n//2), 6)
            for a, b in product((left[0], left[-1]), (right[0], right[-1])):
                t = "." if n == 1 else "+"+min(a[0], b[0])+max(a[0], b[0])
                cards, _, _ = observe(instrument(t, 8371124+n))
                self.assertIn(t, candidates(cards))
        with self.assertRaises(ValueError):
            candidates([(1, 1, 1, 1)]*2)
        with self.assertRaises(ValueError):
            candidates([(1, 1, 2, 4)]*3+[(1, 1, 6)])

    def test_broken_link(self):
        for group in self.old["frequency"]["disagreements"]:
            for k, t in enumerate(group):
                matrix = instrument(t, 8333301+k)
                cards, seen, _ = observe(matrix)
                calls = []
                def member(a, b, sizes):
                    calls.append((a, b))
                    answers = {x in sizes for x in seen[a, b]}
                    self.assertEqual(len(answers), 1)
                    return answers.pop()
                good = quote(cards, member, self.prices.__getitem__)
                self.assertEqual(good, (t.count(".")*3+t.count("+.."), self.prices[t]))
                self.assertEqual(len(calls), 1)
                # Give the receiver a token in the opposite class, leaving
                # the entire reported deck unchanged.
                def wrong(a, b, sizes):
                    bit = member(a, b, sizes)
                    cols = list(zip(*matrix))
                    profiles = [tuple(sorted(Counter(col).values())) for col in cols]
                    i = profiles.index(a)
                    j = next(j for j, w in enumerate(profiles) if w == b and i != j)
                    first = next(k for k, letter in enumerate(cols[i]) if cols[i].count(letter) == 1)
                    size = [cols[j].count(letter) for letter in cols[j]]
                    self.assertEqual(size[first] in sizes, bit)
                    other = next(k for k, v in enumerate(size) if v > 1 and (v in sizes) != bit)
                    self.assertNotEqual(first, other)
                    return size[other] in sizes
                self.assertNotEqual(quote(cards, wrong, self.prices.__getitem__)[1], good[1])

    def test_oracle_check(self):
        # Search all subsets of sizes on small panels without any tie,
        # disjointness or complement pruning. Compare optimal residues.
        for n in (14, 18, 20):
            for group in galleries(n, 7):
                bounds = [observe(instrument(t, 8384400+i))[1] for i, t in enumerate(group)]
                edges = list(combinations(range(len(group)), 2))
                best = len(edges)
                for src, dst in bounds[0]:
                    for switches in product((0, 1), repeat=len(set(dst))):
                        yes = {x for x, b in zip(sorted(set(dst)), switches) if b}
                        answers = [{z in yes for z in obs[src, dst]} for obs in bounds]
                        best = min(best, sum(bool(answers[i] & answers[j]) for i, j in edges))
                self.assertEqual(len(question(group)[1]), best)


if __name__ == "__main__":
    unittest.main()
