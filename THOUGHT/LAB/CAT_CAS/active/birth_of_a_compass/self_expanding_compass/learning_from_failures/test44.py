"""Regression tests for information boundaries, the forecast origin and the carrier.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from itertools import product
import random
import unittest

from evidence44 import training, checksum, previous
from grade44 import expand, paired
from induct44 import data, decode, encode, transform, evaluate, TEST
from trial44 import additions
from witness43 import reference, symbol
from run44 import fetch

OLD = (16,96,56,1)


class Reader44(unittest.TestCase):
    def test_origin(self):
        self.assertEqual(expand([-1,[1]], 6), [-1,1,-1,1,-1,1])
        self.assertEqual(expand([-1,[1,-1,0]], 8), [-1,0,-1,1,0,1,-1,0])
        for p in (-1,1):
            for d in range(1,6):
                for seq in product((-1,0,1),repeat=d):
                    self.assertEqual(expand([p,list(seq)]),
                                     [symbol(0,seq,p,t) for t in range(1,129)])
        for bad in ([True,[1]], [1,[2]], [1,[]], [1,[False]]):
            with self.assertRaises(ValueError):
                expand(bad)

    def test_discarded_last_job(self):
        trail = [(16,1,21)]*639
        program = (4,1027,2085)
        self.assertEqual(additions(trail+[(17,3,84)], None, program, 1, OLD),
                         additions(trail+[None], None, program, 1, OLD))
        with self.assertRaises(ValueError):
            data(trail+[(17,3,84)])

    def test_paired(self):
        rows = [dict(a=3,b=0),dict(a=0,b=1)]
        self.assertEqual(paired(rows,"a","b"),dict(delta=2,lo=-2,hi=6,gains=1,losses=1))

    def test_abi(self):
        p = (4,1027,2085)
        self.assertEqual(decode(encode(p,1),OLD),(p,1))
        for raw in ([2,1,4], [1,1], [4,0], [False,1], [2,1,4,3,20,3]):
            with self.assertRaises(ValueError):
                decode(raw,OLD)

    def test_against_slow_reader(self):
        report, _ = fetch("search44")
        records, _ = training(OLD)
        self.assertEqual(checksum(records),"27c58e2c5a0840269d58bf53550dd2dc7569d2d3781dd77ad0cd7a3d1487831d")
        program, gate = decode(report["fit"]["code"], OLD)
        self.assertEqual((program,gate), ((4,1027,2085),1))
        for trail in records:
            stream = data(trail)
            xs = [transform(r,program[1:]) for r in stream]
            for x, (a,s,bill) in zip(xs,trail,strict=True):
                expected = 0 if s not in (1,2) or bill == 37 else 2*a-33
                self.assertEqual(x, expected)
            param = (program[0],*OLD[1:])
            _, _, _, start = reference(xs[:-TEST],param)
            _, events, _, end = reference(xs,param)
            drops = [t for t,k,*_ in events if k=="drop" and t>=len(xs)-TEST]
            score = 0 if not start else sum(symbol(0,start[1],start[0],j)*row[0]
                            for j,row in enumerate(stream[-TEST:]))
            valid = bool(start and end and 0 not in end[1] and not drops)
            self.assertEqual(evaluate(stream,program,OLD)[:3],(score,valid,end))


if __name__=="__main__":
    unittest.main()
