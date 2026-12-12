"""Cross-check inference, experimental isolation and exact recovery.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_knowability
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from random import Random
import unittest

from atlas import (INPUTS, MAPS, act, combine, cover, enumerate_all, extremal,
                   integrate, moments, pilot, tails)
from experience import conjugate, split
from geometry import check_facet, hull, weights
from learner import Observer, import_lessons, infer, rank, signature
from scoring import menu, score_menu


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas = enumerate_all()

    def test_complete_catalogue(self):
        counts = Counter(tails(x.hist) for x in self.atlas.values())
        q = F(1, 4)
        self.assertEqual(counts, {(0, 0, 0): 224, (1, q, q): 64, (1, 1, 0): 32,
                                  (1, 1, 1): 12, (q,)*3: 32, (2*q,)*3: 20})
        for block in split()[:2]:
            self.assertEqual(hull([self.atlas[a].hist for a in block]),
                             hull([p.hist for p in self.atlas.values()]))

    def test_random_mixture_inverse(self):
        rng = Random(214)
        for _ in range(48):
            p = combine(self.atlas, Counter({a: rng.randrange(1, 13)
                                             for a in rng.sample(MAPS, 11)}))
            check_facet(p.hist)
            self.assertEqual(integrate(p.hist), moments(p.hist))
            a, b, c, d = weights(p.hist)
            self.assertEqual(tails(p.hist), (1-a, b/4+c+d, b/4+d))

    def test_matched_plans_and_reversals(self):
        for routes, n, df in ((pilot, 24, 6), (extremal, 12, 3)):
            a, b = (combine(self.atlas, ticket) for ticket in routes())
            self.assertEqual(moments(a.hist), moments(b.hist))
            self.assertEqual(a.score, b.score)
            self.assertEqual((a.df, b.df), (df, df))
            self.assertEqual([n*(i-j) for i, j in zip(tails(a.hist), tails(b.hist), strict=True)],
                             [2, -7, 1])
            self.assertTrue(a.hist != b.hist)

    def test_dimension_needs_other_questions(self):
        p, q = (self.atlas[x] for x in ((2, 1, 4, 3), (3, 4, 2, 1)))
        self.assertEqual(p.hist, q.hist)
        self.assertEqual({p.df, q.df}, {1, 2})
        self.assertNotEqual(p.score, q.score)

    def test_oracle_from_profiles(self):
        rng = Random(774)
        test = split()[-1]
        predictions = {"complete": [self.atlas[r].hist for r in test]}
        for _ in range(32):
            plans = menu(rng, 96)
            self.assertEqual(len({i for p in plans for i, _ in p}), 6)
            _, choices = score_menu(plans, test, predictions, self.atlas)
            self.assertEqual(choices["complete"], choices["oracle"])


class LearningTests(unittest.TestCase):
    def test_disjoint_vocabularies(self):
        blocks = split()
        self.assertEqual({len(b) for b in blocks}, {96})
        self.assertEqual(Counter(a for b in blocks for a in b), Counter(MAPS))

    def test_tie_and_inclusive_threshold(self):
        h = infer([(0, True), (0, False), (1, True), (1, True), (1, False)])
        self.assertEqual(cover(h, F(2, 3)), F(3, 5))
        self.assertEqual(cover(h, F(3, 4)), 0)
        self.assertEqual(rank([h, h], F(2, 3)), 2)

    def test_public_traces_under_recoding(self):
        h = (-4, 2, -1, 3)
        pair = tuple(abs(i)-1 for i in h[:2])
        for a in MAPS[::13]:
            recoded = conjugate(a, h)
            for mode in ("A", "B", "blind"):
                self.assertEqual(signature(tuple(act(a, s) for s in INPUTS), (0, 1), mode),
                                 signature(tuple(act(recoded, s) for s in INPUTS), pair, mode))

    def test_transfer_depends_on_pairing(self):
        h, j = ((F(1), F(1)),), ((F(1, 2), F(1)),)
        teacher = Observer([(1, h), (2, j)])
        student = import_lessons(("a", "b"), [teacher.predict(k) for k in (2, 1)])
        self.assertEqual(student.predict("a"), j)
        self.assertEqual(student.predict("b"), h)
        self.assertEqual(cover(student.predict("unseen"), F(1)), F(1, 2))


if __name__ == "__main__":
    unittest.main()
