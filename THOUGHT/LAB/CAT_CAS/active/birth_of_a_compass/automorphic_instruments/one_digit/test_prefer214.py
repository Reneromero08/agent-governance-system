"""Exhaust every three-cutoff status pattern and check the shorter-prefix witness cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_prefer214
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from itertools import product
import unittest

from band214 import check
from prefer214 import prefer, record


class PrefixPolicy(unittest.TestCase):
    def test_exhaustive(self):
        for state in product(range(3),repeat=3):
            # 0 means a miss, 1 a pass without certificate, 2 a certified pass.
            inside = [i for i,v in enumerate(state) if v==2]
            passed = [i for i,v in enumerate(state) if v]
            for errors in product((False,True),repeat=3):
                bad = [j for j,v in enumerate(errors) if v]
                for proposal in range(3):
                    choice = prefer(proposal,inside)
                    r = record(0,proposal,inside,passed,bad)
                    self.assertLessEqual(choice,proposal)
                    if proposal in passed:
                        self.assertIn(choice,passed)
                    if proposal in r["joint"]:
                        self.assertIn(choice,r["joint"])

    def test_original_is_shorter(self):
        self.assertEqual(prefer(109,[127,157]),109)
        self.assertEqual(prefer(163,[]),163)
        self.assertEqual(prefer(163,[157,109]),109)

    def test_distinct_goals(self):
        data = check("prefer.json")
        a = data["rows"]["site"][33]
        self.assertEqual(a["passed"],[163])
        self.assertEqual(a["joint"],[])
        b = data["rows"]["site"][10]
        self.assertEqual((b["original"],b["chosen"]),(163,113))
        self.assertEqual(data["rows"]["uniform"][10]["chosen"],163)
        self.assertEqual(data["rows"]["site"][24]["passed"],[])


if __name__=="__main__":
    unittest.main()
