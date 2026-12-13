"""Check subset coding, conflict triggers, native precision and ordered scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations
from random import Random
import unittest

from learn_order import Scores,TOTAL,conflict_groups,expression
from order_weights import digits,encode,unpack,certificate
from offer_order import SIMPLE
from prior_menus import installation,rotation
from bound_value import counts


def recount(w,group):
    _,one,two = counts(w)
    edges = list(combinations(range(len(one)),2))
    def score(a,b):
        return sum(x*y for x,y in zip(a,b,strict=True))
    def gap(idx):
        tie,x,y,reverse = expression(idx)
        single = [score(x,row) for row in one]
        joint = [score(y,row) for row in two]
        order = list(range(len(single)))
        if tie=="last":
            order.reverse()
        k = next(i for i in order if single[i]==max(single))
        best = max(v for edge,v in zip(edges,joint,strict=True) if k in edge)
        return int(best<max(joint))^reverse
    return [gap(i) for i in group]


class Tests(unittest.TestCase):
    def test_codes(self):
        rng = Random(839822)
        for k in [0,1,6,72,78,TOTAL//2,TOTAL-1,TOTAL]:
            group = sorted(rng.sample(range(TOTAL),k))
            bits = encode(group)
            self.assertEqual(unpack(bits),group)
            for width in range(1,9):
                values = digits(bits,width)
                raw = [v>>j&1 for v in values for j in range(width)]
                self.assertEqual(bits,raw[:len(bits)])
                self.assertFalse(any(raw[len(bits):]))
            with self.assertRaises(ValueError):
                unpack(bits+[1])
        with self.assertRaises(ValueError):
            encode([13,13])

    def test_collision(self):
        row = dict(actions=[[0,[3,1,5]],[0,[1,3,5]]],features=[[1],[1]],
                   outcomes=[dict(won=[0,1]),dict(won=[1,1])])
        self.assertEqual(conflict_groups([row])[1][0]["target"],0)
        row["actions"][1][0] = 1
        self.assertFalse(conflict_groups([row])[1])
        row["actions"][1][0] = 0
        row["outcomes"][1]["won"] = [0,1]
        self.assertFalse(conflict_groups([row])[1])

    def test_rotations(self):
        self.assertEqual(expression(SIMPLE),("first",[0,1,-1],[0,1,-1],0))
        w = installation(840100100,4,"mixed")
        model = Scores(w)
        for i in range(model.n):
            self.assertEqual(model.predictions(i).tolist(),
                             recount(rotation(w,i),range(TOTAL)))

    def test_cert(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
