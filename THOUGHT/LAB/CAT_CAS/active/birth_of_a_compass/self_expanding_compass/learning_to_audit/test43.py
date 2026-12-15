"""Adversarial checks on attribution, withheld decisions, erased words and sign changes.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from itertools import product
import unittest

from clean43 import fit, clean
from books43 import Only, require, historical, halves, metered, peers
from witness43 import validate, reference
from worlds43 import PRIMARY, STRESS
from practice43 import train


class Boundaries(unittest.TestCase):
    def test_context(self):
        row = (1,2,3,16,3,84)
        other = (1,2,3,17,3,84)
        self.assertEqual(fit([row,other])[0],(3,1,84))
        for j in range(3):
            moved = list(other)
            moved[j] += 1
            self.assertEqual(fit([row,moved])[0],(0,0,0))
        with self.assertRaises(ValueError):
            fit([row,row])
        self.assertEqual(clean((3,1,84),17,3,84),0)
        self.assertEqual(clean((3,1,84),17,3,83),-1)

    def test_unseen_arm(self):
        lock = []
        vals = Only({16:1,17:0},lock)
        self.assertEqual(vals[16],1)
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            _ = vals[17]

    def test_unidentified(self):
        for xs in ([0]*64,[1]*64,[1,0,-1]):
            self.assertIsNone(validate(xs,(4,16,56,1))[2])

    def test_changes(self):
        for x in ([1,-1,1,0]*24,[1,-1,1,-1]*24,[1]*13+[-1]*9):
            validate(x+x[::-1],(3,0,56,1))
            validate(x+x[::-1],(3,16,56,0))

    def test_signed(self):
        def carrier(d):
            pattern = [1]+[-1]*(d-1)
            return pattern+[-v for v in pattern]
        for d in (6,19,37,56):
            xs = carrier(d)*4
            for t in range(1,len(xs),23):
                xs[t] = 0
            validate(xs,(4,0,56,1))

    def test_collapse(self):
        for p in ((2,0,4,1),(2,3,4,0)):
            for xs in product((-1,0,1),repeat=6):
                validate(list(xs),p)


if __name__=="__main__":
    unittest.main()
