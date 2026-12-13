"""Check the instrumented search, response measures, split rule and previous parameters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations
from math import comb
import unittest

from instruments import (ATOMS,Instrument,diagnose,hypotheses,parent,posterior,
                         predicate,realize)
from comparison_sources import panel
from comparison_controls import conditional
from comparison_memory import certificate,decode
from check_bank import words,reconstruct
from ceiling import analyze


class Tests(unittest.TestCase):
    def test_trigger(self):
        ties = diagnose()
        self.assertTrue(ties["trigger"])
        self.assertEqual(len(ties["family"]),6)
        self.assertEqual(len(set(ties["trace"].values())),1)

    def test_space(self):
        rows = [(4,4,0,4,3,2),(8,7,0,2,1,7),(5,6,0,6,6,6),(3,3,9,3,3,3)]
        groups = hypotheses(rows)
        self.assertEqual(sum(map(len,groups.values())),sum(comb(len(ATOMS),j) for j in range(4)))
        for key,terms in groups.items():
            for f in terms[::103]:
                self.assertEqual([predicate(f,r) for r in rows],[bool(key>>i&1) for i in range(4)])
        for labels in range(16):
            masks,terms,err = posterior(groups,15,labels)
            self.assertEqual(err,min((y^labels).bit_count() for y in groups))
            self.assertEqual(set(masks),{m for m in groups if (m^labels).bit_count()==err})
            self.assertTrue(terms)

    def test_before_match(self):
        for kind,cap in enumerate((3,5,7,10,10)):
            w = panel((890130004+kind,kind,6,cap,False),0)
            t = Instrument(w,cap)
            meta = [t.describe(j) for j in range(96)]
            self.assertFalse(t.reader.memo)
            for j in diagnose()["family"]:
                p = t.launch(j)
                self.assertEqual(meta[j][1],p["distinct"])
                self.assertLessEqual(len(p.get("bank",[])),cap)

    def test_independent(self):
        for kind in (0,1,2,4):
            case = 890710032+kind,kind,12,10,False
            w = panel(case,0)
            pick = conditional(Instrument(w,10))
            sources = [words(w)]
            for i in (1,2):
                z = panel(case,i)
                sources.append(words(z))
                result,_ = realize(z,pick,True)
                self.assertEqual(words(result),reconstruct(z,pick))
                self.assertEqual(analyze(result)([0,1,2])[1],[1,0])
            for x,y in combinations(sources,2):
                self.assertTrue(set(x).isdisjoint(y))

    def test_rollback(self):
        self.assertIsNone(decode(parent()[0]["weights"]))

    def test_kernel(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
