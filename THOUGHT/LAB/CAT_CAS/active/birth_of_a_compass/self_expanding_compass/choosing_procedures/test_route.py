"""Verify matched inputs, guard orientation, the payload format and record integrity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
import unittest

from matched import pair
from routing import Builder,WORDS,check,decide,dispatch,menu,tag
from growth import encode,expression
from use_route import profiles,independent_choice


class RouteTests(unittest.TestCase):
    def test_marginals(self):
        for i in range(4):
            evidence = []
            for w in pair(320791+i):
                d = menu(w)
                evidence.append([p for p in profiles(d.roles,d.questions) if p[0]==1])
            self.assertEqual(*evidence)

    def test_tags(self):
        for j in range(108):
            for k in range(65):
                for reverse in range(2):
                    value = tag((j,k,reverse))
                    self.assertEqual(expression(encode(value)),value)
        with self.assertRaises(ValueError):
            tag((1,65,0))

    def test_selection(self):
        for w in pair(351647):
            d = menu(w)
            b = Builder(d,((1,1,1,1),))
            obs = profiles(d.roles,d.questions)
            for j in range(len(WORDS)):
                for k in (0,8,16,25,64):
                    for flip in (0,1):
                        rule = j,k,flip
                        self.assertEqual(dispatch(b,rule)[0],independent_choice(rule,obs))

    def test_ties(self):
        for t in (-5,0,5):
            self.assertEqual(decide((3,16,0),(t,t)),0)
            self.assertEqual(decide((3,16,1),(t,t)),1)


if __name__=="__main__":
    unittest.main(verbosity=2)
