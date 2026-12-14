"""Exercise projection, matching, counting and the two boundaries of a 497-bit message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_238
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations,combinations_with_replacement,product
from math import prod
from random import Random
import unittest

from ask238 import prefix_only
from bound235 import load
from capacity238 import multisets,table,lower
from codec238 import Codec
from expose238 import counts,fractions,simplify
from predict238 import P,margin
from peel227 import digest
from pilot238 import compact
from colour238 import CODE
from rank237 import update


def matches(x,y,out):
    return any(all(out[j]>>y[t]&1 for j,t in zip(x,p)) for p in P)


def points(boxes):
    return {z for b in boxes for z in product(*(range(l,h+1) for l,h in b))}


class TestProjection(unittest.TestCase):
    def test_nested_margin(self):
        a,b = ((0,2),)*3,((-2,4),)*3
        self.assertEqual(margin({1:[a],2:[b]}),-4)

    def test_all_permutations(self):
        rng = Random(238)
        for _ in range(180):
            def draw():
                return tuple(tuple(sorted((rng.randrange(-12,13),rng.randrange(-12,13))))
                             for j in range(3))
            g = {i:[draw() for _ in range(4)] for i in (1,2,3)}
            val = min(max(max(x[i][0]-y[t][1],y[t][0]-x[i][1]) for i,t in enumerate(p))
                      for s,t in combinations(g.values(),2) for x in s for y in t for p in P)
            self.assertEqual(margin(g),val)

    def test_union(self):
        rng = Random(337)
        for _ in range(35):
            def group():
                v = [tuple(tuple(sorted((rng.randrange(6),rng.randrange(6))))
                           for j in range(3)) for _ in range(3)]
                raw = [tuple(b[i] for i in p) for p in P for b in v]
                a = simplify(v)
                self.assertEqual(points(raw),points(a))
                return a
            a,b = group(),group()
            s,t = points(a),points(b)
            self.assertEqual(counts(a,b),(len(s),len(t),len(s&t)))

    def test_useless(self):
        a,b = [((-1,1),)],[((0,2),)]
        clean,reply = fractions(a,b,1)
        self.assertEqual(clean,(0,0))
        self.assertEqual(tuple(3*v for v in reply),(1,1))
        self.assertEqual(fractions(a,a,1)[1],(0,0))
        self.assertEqual(fractions(a,[((2,4),)],1)[1],(1,1))

    def test_procedure(self):
        data = load("pilot238.json")
        self.assertEqual(load("bank238.json")["inputs"]["pilot238.json"],digest(compact(data)))
        self.assertEqual(data["seed"],load("repair238.json")["inputs"]["register238.json"])
        self.assertEqual([len(v) for v in data["rows"].values()],[96,96,220,96])
        for k,rows in data["rows"].items():
            for row in rows:
                self.assertEqual(len(row[3]),2)
                self.assertEqual([len(v) for v in row[3]],[3,3])
        with self.assertRaises(ValueError):
            prefix_only(([],[],[],[1,2,3]),[],[],(0,5),False,False)

    def test_triangle(self):
        d = load("colour238.json")
        for entry in d["stats"].values():
            g = [(tuple(u),tuple(v)) for u,v,_ in entry["edges"]]
            self.assertEqual(len(g),14)
            self.assertTrue(all(CODE[a[0]]!=CODE[b[0]] for a,b in g))
            vs = sorted({v for pair in g for v in pair})
            self.assertFalse(any(all(t[vs.index(a)]!=t[vs.index(b)] for a,b in g)
                                 for t in product((0,1),repeat=len(vs))))


class TestCapacity(unittest.TestCase):
    def test_burnside(self):
        for out in product(range(8),repeat=3):
            expected = sum(matches(range(3),y,out) for y in combinations_with_replacement(range(3),3))
            self.assertEqual(multisets(*out),expected)

    def test_cells(self):
        for n in (4,6,8):
            unit,p,q,errors = model = (11,7,31,(2,4))
            codec = Codec(n,model)
            trip = list(combinations_with_replacement(range(n),3))
            idx = 0
            for x,y in product(trip,repeat=2):
                rank = codec.index(x,y)
                if matches(x,y,codec.outer):
                    self.assertEqual(rank,idx)
                    self.assertEqual(codec.inverse(idx),(x,y))
                    idx += 1
                else:
                    self.assertIsNone(rank)
            self.assertEqual(idx*codec.block,codec.stop)

    def test_lower_small(self):
        for n in (6,8,9):
            _,w,inside,_ = table(n,11,7,31,(2,4))
            count,dx,dy = lower(inside,w,(2,4))
            def spaced(d):
                return [t for t in combinations(range(n),3) if t[0]+d<=t[1]<=t[2]-d]
            brute = sum(all(inside[i]>>j&1 for i,j in zip(x,reversed(y)))
                        for x in spaced(dx) for y in spaced(dy))
            self.assertEqual(count,brute)

    def test_memory(self):
        rng = Random(238)
        codec = Codec(8,(7,4,15,(2,3)))
        for _ in range(100):
            # Integer physical coordinates times the two rational slopes.
            points = [(rng.randint(-4,4),rng.randint(-4,4)) for _ in range(3)]
            state,code = (None,None),None
            for _ in range(4):
                obs = [[7*y+c*x+rng.randint(-e,e) for x,y in points] for c,e in ((-4,2),(15,3))]
                code = codec.advance(code,obs)
                state = tuple(update(s,r) for s,r in zip(state,obs))
                self.assertEqual(codec.unpack(code),state)
        self.assertEqual(codec.advance(code,([100]*3,[100]*3)),codec.stop)
        self.assertIsNone(codec.unpack(codec.stop))

    def test_integer_limits(self):
        d = load("capacity238.json")
        self.assertEqual(d["block"],(prod(d["widths"])*prod(2*e+1 for e in d["errors"]))**3)
        self.assertEqual(d["lower"],d["cells"][0]*d["block"])
        self.assertEqual(d["upper"],d["cells"][1]*d["block"]+1)
        self.assertLess(2**496,d["lower"])
        self.assertLessEqual(d["lower"],d["upper"])
        self.assertLessEqual(d["upper"],2**497)


if __name__=="__main__":
    unittest.main()
