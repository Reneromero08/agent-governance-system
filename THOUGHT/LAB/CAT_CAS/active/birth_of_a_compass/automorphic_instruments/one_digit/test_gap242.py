"""Try to remove a scalar after the optimal walk and tamper with its proof.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_gap242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from copy import deepcopy
from itertools import accumulate,product
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from bound235 import load
from check_gap242 import check_lower,components,layouts,read_rows,variants
from compass_lazy import borrow
from compass_priority import Priority
from gap242 import walk
from partial242 import Archive, ORDER
from test_lazy242 import truth


class TestGap(TestCase):
    @classmethod
    def setUpClass(cls):
        with Archive() as a:
            cls.rows = read_rows(a)
        cls.proof = load("gap_witness242.json")
        cls.report = load("gap242.json")

    def test_cold_no_reference(self):
        def forbidden(*_):
            raise AssertionError("Reference or extra file used during a walk")
        with Archive() as a,patch.object(Path,"read_bytes",forbidden):
            for seed in range(a.n):
                steps,calls = walk(a,"balanced",seed)
                self.assertEqual(len(calls),94)
                self.assertEqual(len(set(calls)),94)
                self.assertEqual(Counter(steps[-1][0]),{1:67,2:2,3:5,4:2})
                self.assertEqual(len(steps),23)

    def test_priorities_do_not_decide_membership(self):
        cases = 0
        for n in range(1,6):
            for gaps in product(range(3),repeat=n-1):
                points = list(accumulate(gaps,initial=0))
                xs = points[::2]+points[1::2][::-1]
                for flags in product((0,1),repeat=n):
                    def probe(i,k):
                        return xs[i]-(4-k),xs[i]+(4-k)
                    expected,_ = truth(xs,flags,range(n))
                    column = bytearray(flags)
                    with borrow(column):
                        w = Priority(column,2,probe)
                        route = list(w.hop(cases%n))
                        self.assertCountEqual(route,[g for j,g in expected.items() if j==min(g)])
                        self.assertEqual(route[0],expected[cases%n])
                    self.assertEqual(tuple(column),flags)
                    cases += 1
        self.assertEqual(cases,3110)

    def test_remove_any_observation(self):
        # Verify every one-deletion alternative via a pair matrix, independent
        # of the sorted scalar oracle that checked all layouts.
        schedules = {tuple(depths) for depths in self.report["schedule"]["balanced"]}
        self.assertEqual(len(schedules),2)
        xs = [r.x for r in self.rows]
        def close(values):
            return components([(x,x) for x in values],False)
        correct = close(xs)
        for depths in schedules:
            trials = 0
            for i,d in enumerate(depths):
                for omit in ORDER[:d]:
                    test = xs.copy()
                    if d==1:
                        test[i] = self.rows[i].project(self.proof["unseen"][i])
                    else:
                        p = next(z for z in self.proof["final"] if i in z["ids"])
                        for j,key in zip(p["ids"],("left","right")):
                            mask = sum(1<<s for s in ORDER[:depths[j]] if (j,s)!=(i,omit))
                            test[j] = variants(self.rows[j],p[key])[mask]
                    self.assertNotEqual(close(test),correct)
                    trials += 1
            self.assertEqual(trials,94)

    def test_subsets_and_time_order(self):
        counts = []
        for arm in ("final","extra"):
            n = 0
            for entry in self.proof[arm]:
                k = entry["need"]
                options = list(layouts(k))
                n += len(options)
                for a,b in product(range(1,16),repeat=2):
                    if a.bit_count()+b.bit_count()<k:
                        self.assertTrue(any(a&x==a and b&y==b for x,y in options))
            counts.append(n)
        self.assertEqual(counts,[204,128])
        bound = check_lower(self.rows,self.proof)
        self.assertEqual(bound["final"]["lower_bound"],94)
        self.assertEqual(bound["extra"]["lower_bound"],109)

    def test_bad_proofs_fail(self):
        bad = deepcopy(self.proof)
        bad["final"][0]["left"][0][1][0] += 1
        with self.assertRaisesRegex(ValueError,"read value"):
            check_lower(self.rows,bad)
        bad = deepcopy(self.proof)
        bad["final"][0]["left"][0][2][2] = 500000
        with self.assertRaisesRegex(ValueError,"Quantization"):
            check_lower(self.rows,bad)
        bad = deepcopy(self.proof)
        bad["extra"].append(bad["final"][0])
        with self.assertRaisesRegex(ValueError,"Double charge"):
            check_lower(self.rows,bad)
        bad = deepcopy(self.proof)
        bad["extra"][0]["at"] = 76
        with self.assertRaisesRegex(ValueError,"No change"):
            check_lower(self.rows,bad)
        with self.assertRaisesRegex(ValueError,"residual"):
            self.rows[0].realize([1,100000,1,1],[0]*4)
