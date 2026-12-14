"""Test the streaming Compass policy at boundaries, on adversarial inputs and sealed panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_window
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from functools import lru_cache
from itertools import combinations,product
from math import comb
from random import Random
from unittest import TestCase

from bound235 import load
from compass_window import COST,ORDERS,compatible,degree,from_rows,scan,windows
from read235 import UNIT
from replay_window import blocks,rank


def reference(intervals,s):
    return {t for t in combinations(range(len(intervals)),3)
            if (s==0 or t[0]<s<=t[2]) and
            max(intervals[j][0] for j in t)<=min(intervals[j][1] for j in t)}


class WindowTests(TestCase):
    def test_closed_and_unequal(self):
        # A unit of one tick beyond the shared endpoint must eliminate the triple.
        self.assertEqual(list(windows([(2,3),(1,2),(2,5)])),[(0,1,2)])
        self.assertEqual(list(windows([(2,3),(1,2),(3,5)])),[])
        rng = Random(242)
        for n in range(3,16):
            for _ in range(10):
                boxes = [tuple(sorted([rng.randint(-13,13),rng.randint(-13,13)])) for _ in range(n)]
                for split in (0,1,n//2,n-1):
                    result = list(windows(boxes,split))
                    self.assertEqual(len(result),len(set(result)))
                    self.assertEqual(set(result),reference(boxes,split))

    def test_overlapping_and_empty(self):
        self.assertEqual(list(windows([(0,0)]*10+[(1,1)]*20,10)),[])
        for split in (0,1,12,18):
            t = sorted(windows([(-2,8)]*19,split))
            expect = [p for p in combinations(range(19),3) if not split or p[0]<split<=p[-1]]
            self.assertEqual(t,expect)
            self.assertEqual([rank(p,19,split) for p in t],list(range(len(t))))
        self.assertEqual(len(t),comb(18,2))

    def test_all_graphs(self):
        valid = 0
        for edges in product((False,True),repeat=9):
            m = [edges[i:i+3] for i in (0,3,6)]
            permitted = [p for p in ORDERS if all(m[i][j] for i,j in enumerate(p))]
            parities = [sum(p[i]>p[j] for i,j in combinations(range(3),2))%2 for p in permitted]
            self.assertEqual(degree(m),len(parities)>len(set(parities)))
            valid += degree(m)
        self.assertEqual(valid,34)

    def test_ideal_gaps_and_wrong_order(self):
        xs = [(-1,1),(1,3),(3,5)]
        ys = [(0,0),(10,10),(100,100)]
        # The compatible pilot assignment is deliberately unsorted.
        self.assertTrue(compatible(xs,ys,[104,0,12],UNIT,1))
        self.assertFalse(compatible(xs,ys,[104,0,12],UNIT,0))
        # A noisy collision outside the tempting ideal two-gap gate.
        # Sorted x centers 0, 3, 4 have max gap 3 > h+r=2.
        self.assertTrue(compatible([(-1,1),(2,4),(3,5)],ys,[1,12,104],UNIT,1))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            list(windows([(9,0)]))
        with self.assertRaises(ValueError):
            scan(3,lambda i,k:[0,0])
        with self.assertRaises(ValueError):
            scan(3,from_rows([[0]*24]*3))
        with self.assertRaises(ValueError):
            scan(3,lambda i,k:[True,0])

    def test_no_extra_readings(self):
        old,rows,*_ = blocks()
        def reader(i,kind):
            self.assertEqual(kind,"x")
            return rows[i][8:10]
        r = scan(len(rows),reader)
        self.assertEqual((r["window"],r["full"],r["scalars"]),(0,0,64))

    def test_held_out_shared_cache(self):
        a,b,c,new = blocks()
        rows = a+b+c+new
        begin = len(rows)-len(new)
        actual = load("window242.json")
        expected = actual["usage"]["nominal"]
        source = from_rows(rows)
        log = {key:[] for key in COST}

        @lru_cache(None)
        def read(i,kind):
            log[kind].append(i)
            return source(i,kind)
        res = scan(len(new),lambda i,k:read(begin+i,k))
        mixed = scan(len(rows),read,split=begin)
        for name,out in (("new",res),("mixed",mixed)):
            self.assertEqual(out["alarms"],actual["panels"]["242_"+name]["alarms"])
        for key in COST:
            self.assertEqual(sorted(log[key]),expected["accessed"][key])
        self.assertEqual(sum(len(v)*COST[k] for k,v in log.items()),expected["scalars"])

    def test_priorities_never_veto(self):
        a,b,c,new = blocks()
        rows = a+b+c+new
        source = from_rows(rows)
        sent = []
        # Synthetic wave order deliberately unrelated to physics.
        wave = [[i**3,42,-i,0] for i in range(len(rows))]
        result = scan(len(rows),source,split=len(a+b+c),samples=wave,on_alarm=sent.append)
        self.assertEqual(result["warnings"],sent)
        expected = load("screen242.json")["results"]["mixed"]["details"]
        self.assertEqual({x["triple"] for x in sent},{tuple(r["triple"]) for r in expected.values()})
