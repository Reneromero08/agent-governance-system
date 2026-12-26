"""Test the deeper census with independent counts and corrupted correspondence.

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
from functools import cache
from itertools import combinations
import json
import unittest

from deeper import HERE, cut, histogram, recover, sample, selection
from shared import check_policy, separation, signals


@cache
def count(n, h):
    if n == 1:
        return 1
    if not h:
        return 0
    ways = sum(count(k, h-1)*count(n-k, h-1) for k in range(1, (n+1)//2))
    if n % 2 == 0:
        a = count(n//2, h-1)
        ways += a*(a+1)//2
    return ways


class Holdout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((HERE/"holdout.json").read_bytes())
        cls.prices = cls.record["depths"]

    def test_domain(self):
        survey, totals = selection()
        self.assertEqual(totals, {n: count(n, 6) for n in range(1, 26)})
        self.assertEqual(sum(totals.values()), 111460)
        self.assertEqual(len(survey), 2166)
        self.assertEqual(set(survey), set(self.prices))
        self.assertEqual(sum(1 for t in survey if t.count(".") <= 14), 1324)

    def test_relabel(self):
        bags = defaultdict(list)
        for j, t in enumerate(self.prices):
            matrix = sample(t, 4996000+j)
            self.assertEqual(recover(matrix).shape, t)
            bags[histogram(matrix)].append(t)
        results = Counter()
        for group in bags.values():
            if len(group) == 1:
                continue
            readings = {t: signals(sample(t, 5996000+i)) for i, t in enumerate(group)}
            for x, y in combinations(group, 2):
                a, u = readings[x]
                b, v = readings[y]
                self.assertIsNotNone(separation(u, v))
                same_price = self.prices[x] == self.prices[y]
                same_cut = cut(x) == cut(y)
                possible = separation(a, b) is not None
                results[same_price, possible] += 1
                if not same_price and same_cut:
                    results["double"] += 1
        self.assertEqual(results, {(True, True): 402, (True, False): 15,
                                   (False, True): 18, "double": 5})

    def test_shallow(self):
        groups = defaultdict(set)
        for shape, d in self.prices.items():
            groups[shape.count("."), cut(shape)].add(d)
        self.assertEqual(Counter(n for (n, _), ds in groups.items() if len(ds) > 1),
                         {14: 11, 24: 6, 25: 5})

    def test_corrupted_link(self):
        ex = self.record["shared"]["example"]
        matrix = sample(ex["x"], 6996000)
        cols = list(zip(*matrix))
        p = next(j for j, col in enumerate(cols)
                 if sorted(Counter(col).values()) == ex["recipient"])
        col = cols[p]
        x = next(i for i, v in enumerate(col) if col.count(v) == 8)
        y = next(i for i, v in enumerate(col) if col.count(v) == 24)
        damaged = [bytearray(row) for row in matrix]
        damaged[x][p], damaged[y][p] = damaged[y][p], damaged[x][p]
        self.assertEqual(histogram(matrix), histogram(damaged))
        with self.assertRaises(ValueError):
            recover(damaged)
        with self.assertRaises(ValueError):
            signals(damaged)

    def test_missing_inversion(self):
        matrix = sample(".", 99)
        chart = recover(matrix)
        code = 1 << matrix[1][0]
        # A one-read policy answers both clean settings correctly.
        with self.assertRaisesRegex(ValueError, "Bad path"):
            check_policy((0, 0, code, 0, 1), matrix, chart, 1)


if __name__ == "__main__":
    unittest.main()
