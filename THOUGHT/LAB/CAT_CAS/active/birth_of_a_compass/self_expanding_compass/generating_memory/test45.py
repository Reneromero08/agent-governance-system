"""Exhaustive small signed clocks, fork soundness and purchase boundaries.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from random import Random
import unittest

from fork45 import inquire, witness, reconstruct, table
from memory45 import SPAN, read, packet, project, decode


def literal(xs,d,p,depth,cut):
    start = len(xs)
    for _ in range(SPAN[depth] or len(xs)):
        if start == 0:
            break
        old = max(0,start-d)
        if reconstruct(xs,old,d,p) is None:
            if cut:
                break
            return None
        start = old
    cycle,hits = reconstruct(xs,start,d,p)
    a = sum(1<<i for i,x in enumerate(cycle) if x>0)
    b = sum(1<<i for i,x in enumerate(cycle) if x<0)
    return start,a,b,hits


class Memory(unittest.TestCase):
    def test_packed(self):
        for xs in product((-1,0,1),repeat=6):
            bits = packet(xs)
            for d,p,h,c in product(range(1,8),(-1,1),(0,6),(0,1)):
                self.assertEqual(read(bits,d,p,h,c,Counter()),literal(xs,d,p,h,c))
        r = Random(4557)
        for d,p,h,c in product(range(1,57),(-1,1),range(7),(0,1)):
            xs = r.choices([-1,0,1],weights=[1,4,1],k=r.randint(2,644))
            self.assertEqual(read(packet(xs),d,p,h,c,Counter()),literal(xs,d,p,h,c))

    def test_negative(self):
        self.assertEqual(reconstruct([1],0,56,1),([0]*55+[1],0))
        self.assertEqual(reconstruct([1,-1],0,1,-1),([1],1))
        self.assertIsNone(reconstruct([1,1],0,1,-1))
        self.assertEqual(witness([0,1,-1],-1),([1,1,-1],[-1,1,-1],3))

    def test_forks(self):
        for d in range(1,8):
            for pattern,p in product(product((-1,0,1),repeat=d),(-1,1)):
                fork = witness(pattern,p)
                if not fork:
                    self.assertNotIn(0,pattern)
                    continue
                a,b,k = fork
                self.assertEqual(sum(u!=v for u,v in zip(a,b)),1)
                self.assertTrue(1<=k<=d)
                for t in range(-d*3,d+1):
                    u,v = [project(dict(cycle=z,p=p),t) for z in (a,b)]
                    if pattern[t%d] or 0<t<k:
                        self.assertEqual(u,v)
                    if t==k:
                        self.assertEqual(u,-v)

    def test_only_paid(self):
        for p in (-1,1):
            r = dict(cycle=[1,0,-1],p=p)
            expected = dict(cycle=[1,-1,-1],p=p)
            seen = []
            def oracle(t,a):
                seen.append(t)
                return project(expected,t)
            new,stats = inquire(r,80,20,6,"separate",oracle)
            self.assertEqual(seen,[1]+list(range(74,80)))
            self.assertEqual(stats["used"],len(seen))
            self.assertEqual(table(new,80),[p,[project(expected,k) for k in (80,81,82)]])
            self.assertEqual(r["cycle"],[1,0,-1])
            y,z = inquire(expected,80,20,6,"separate",lambda t,a:-project(expected,t))
            self.assertIsNone(y)
            self.assertEqual(z["conflict"],1)

    def test_invalid_program(self):
        for xs in ([1],[0,0,0,1,0,0],[7,1,1,1,0,1],[True,1,1,0,0,1]):
            with self.assertRaises(ValueError):
                decode(xs)


if __name__=="__main__":
    unittest.main()
