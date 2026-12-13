"""Check coupled responses, replacement isolation, sharpness and reference rejection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_204.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import unittest
from fractions import Fraction as Q

import numpy as np

from band204 import check
from compare204 import combine
from exact204 import endpoints
from score67 import crossover
from shape204 import CHOICES, criteria, gram, select
from weights204 import reference


class Design(unittest.TestCase):
    def test_order_reversal(self):
        strong = criteria([10, 9, 10, 10])
        orthogonal = criteria([4, 0, 4, 4])
        self.assertLess(strong[2], orthogonal[2])
        self.assertGreater(strong[0], orthogonal[0])
        self.assertEqual(strong[0], Q(10, 19))
        self.assertIsNone(criteria([1, 1, 1, 1]))

    def test_degeneracy_and_ties(self):
        rows = [[1., 0., 1., 2.]]*len(CHOICES)
        rows[0] = [1, 1, 1, 1]
        best, excluded = select(rows)
        self.assertEqual(excluded, 1)
        self.assertEqual(best["worst"], CHOICES[1])
        with self.assertRaisesRegex(ValueError, "No positive"):
            select([rows[0]]*len(CHOICES))

    def test_profile_removes_other_six(self):
        m = np.eye(10, 8)
        m[:6, 6:] = np.arange(12).reshape(6, 2)
        m[7, 6] = 2
        np.testing.assert_allclose(gram(m, np.eye(10))[:3], [5, 2, 1], atol=1e-13)

    def test_crossover(self):
        z = crossover(dict(base=1., floor=9.), dict(base=3., floor=1.))
        self.assertTrue(z["fixed_at_zero"])
        self.assertFalse(z["fixed_at_one"])
        self.assertEqual(z["equal"], .5)

    def test_interval(self):
        self.assertEqual(endpoints(*map(Q, [7, 13, 2, 5, 1, 2])), (2, 1))
        self.assertEqual(endpoints(*map(Q, [13, 7, 5, 2, 2, 1])), (2, 1))
        with self.assertRaisesRegex(ValueError, "Unbounded"):
            endpoints(*map(Q, [7, 7, 1, 1, 0, 0]))


class Panel(unittest.TestCase):
    def test_only_original_blanks(self):
        main, extra = check("predictions.json"), check("rescue.json")
        rows = main["rows"]["fixed"]
        runner = combine(main, extra)["rows"]["runner"]
        self.assertEqual([i for i, v in enumerate(rows) if v["abstained"]], [13, 31])
        self.assertEqual([i for i, v in enumerate(rows) if v != runner[i]], [13, 31])
        with self.assertRaisesRegex(ValueError, "membership"):
            combine(main, dict(extra, ids=[13, 30]))

    def test_bad_grid(self):
        q = check("grids.json")["rows"][0]
        f = check("catalogue.json")["forms"][0]
        self.assertFalse(reference(f, q)["faults"])
        q["first"]["primes"]["53"] += .01
        q["second"]["rank"] -= 1
        self.assertEqual(set(reference(f, q)["faults"]), {"53", "second"})

    def test_separate_replication(self):
        old = check("score67.json")
        new = check("verify67.json")
        self.assertEqual(sorted(old["faults"]), list(range(1, 33)))
        self.assertEqual(new["faults"], [])
        self.assertTrue(all(v["replication"] for v in new["summary"].values()))
        self.assertEqual(sum(not v["diagnostic"] for v in old["rows"]), 30)


if __name__ == "__main__":
    unittest.main()
