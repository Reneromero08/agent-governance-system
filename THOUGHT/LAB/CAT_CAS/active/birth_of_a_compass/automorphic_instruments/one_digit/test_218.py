"""Test strict guard boundaries, packet choices and separation of evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_218
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest
from unittest.mock import patch

import band218
from rules218 import select, synthetic
from strategy218 import location, policies, vertex
from test_216 import triple


class Proposal(unittest.TestCase):
    def test_two_directions(self):
        for d in (Q(1,100),-Q(1,100)):
            for h in (Q(1,20),Q(1,2),Q(8),Q(17,2),Q(8899,1000),Q(89,10),Q(10)):
                z = triple(h,d)
                a,b = [location(z,k) for k in ("midpoint","vertex")]
                self.assertEqual(a is not None,10*h<89)
                self.assertEqual(b is not None,h<=8)
                if b:
                    self.assertEqual(b["center"],vertex(z)["center"])
                if a:
                    l,r = sorted([100+d*max(Q(0),(10*h-1)/11),100+d*(10*h+1)/9])
                    self.assertEqual((Q(a["low"]),Q(a["high"])),(l,r))
                    self.assertEqual(a["center"],float((l+r)/2))

    def test_rounding_guard(self):
        # Just below the step bound, a longer physical step makes the open window fail.
        self.assertIsNone(location(triple(Q(8899999,1000000),Q(100001,10**7)),"midpoint"))

    def test_bad_geometry(self):
        t = triple(Q(1))
        t[0]["fit"]["global_r"] += Q(1,20)
        for field in ("midpoint","vertex"):
            self.assertIsNone(location(t,field))
            self.assertIsNone(location(triple(Q(-1)),field))
            with patch("strategy218.CEILING",100):
                self.assertIsNone(location(triple(Q(1)),field))


class Selection(unittest.TestCase):
    def test_order(self):
        self.assertEqual(select(157,[113],{}),157)
        self.assertEqual(select(163,[],{}),163)
        self.assertEqual(select(163,[151,139,149],{"139":"3/4","149":"1/4","151":"1/4"}),149)
        self.assertEqual(synthetic()["passing_at_target"],[139])

    def test_arms(self):
        q = dict(policy=dict(rows=[dict(packet=0,abstained=True)]))
        arms = dict(midpoint=dict(additions=[dict(packet=0,policy=dict(packet=0,abstained=False))]),
                    vertex=dict(additions=[]))
        for k in ("queue","vertex","midpoint","queue"):
            self.assertEqual(policies(q,arms,k)[0]["abstained"],k!="midpoint")

    def test_namespace(self):
        self.assertEqual(band218.path("weights.json"),"t218_weights.json")
        self.assertEqual(band218.path("t208_integrals.jsonl"),"t218_integrals.jsonl")
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            band218.path("t216_weights.json")

if __name__=="__main__":
    unittest.main()
