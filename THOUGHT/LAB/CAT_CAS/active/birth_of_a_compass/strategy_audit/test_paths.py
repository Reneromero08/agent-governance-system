"""Check the post-hoc explanation of the first disagreement in the sparse-audit control.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_paths
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
import json
import unittest

from strategy import RECORDS, RESULT
from beliefs import BASE, mix, predict, translations, update, vote
from arena import count, view


class Paths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.journal = list(map(json.loads, RECORDS.read_bytes().splitlines()))
        cls.data = json.loads(RESULT.read_bytes())
        cls.sparse = cls.data["methods"].index("p06")

    def test_first_mismatch(self):
        counts = Counter()
        for stream in self.data["streams"]:
            start = stream["plan"]["start"]
            off = 96*(stream["s"]-400)
            deviations = []
            for row in self.journal[off+16:off+96]:
                j, _, audit, _, target = row["calls"][3][self.sparse]
                a, twin = row["truth"][0], row["truth"][3]
                if (a ^ twin) >> j & 1:
                    if audit:
                        counts["uniform"] += 1
                    else:
                        self.assertTrue(deviations)
                        self.assertNotEqual(row["ref"], j)
                        counts["targeted"] += 1
                        counts["last_before_shift"] += max(deviations) < start
                    break
                if audit and j != target:
                    deviations.append(row["i"])
        self.assertEqual(counts, dict(uniform=7, targeted=17, last_before_shift=13))

    def test_one_deviation(self):
        # Rerun two policy histories differing by a single decision rule
        # at sensor 20. All remaining post-warmup decisions are targeted.
        states = [BASE, BASE]
        for row in self.journal[96:96+40]:
            i = row["i"]
            rules = translations(view(row))
            for h in range(2):
                w = states[h]
                if i < 16:
                    j = row["warm"][0]
                else:
                    w = mix(w)
                    j = 11 if h and i == 20 else predict(w, rules).dispute()
                    self.assertEqual(j, row["calls"][3][self.sparse if h else 0][0])
                n = count(row, row["truth"][3], j)
                states[h] = update(w, rules, j, vote(n))
                if i == 39:
                    self.assertEqual((j, n, count(row, row["truth"][0], j)),
                                     (6, 176, 80) if h else (7, 191, 191))

    def test_same_budget(self):
        primary = self.data["scores"]["primary"]
        self.assertEqual(primary["learned"], primary["rate"])
        self.assertEqual(primary["learned"], primary["uniform"])
        self.assertEqual({c["devices"] for c in primary.values()}, {7680})
        for row in self.journal:
            if row["i"] >= 16:
                self.assertEqual(len(row["calls"]), 5)
                for panel in row["calls"]:
                    self.assertEqual(len(panel), 11)


if __name__ == "__main__":
    unittest.main()
