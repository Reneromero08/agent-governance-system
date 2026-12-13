"""Check equivalence, the obstruction certificate, restoration and rejected updates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
import unittest
from itertools import product

from growth import WORDS,encode,expression,ancestor,ident
from grow_planner import Builder,adapt,menu
from new_worlds import mixed
from plan_inquiry import Planner
from audit_inquiry import dictionary
from verify_growth import rebuild

PATTERNS = ((1,1,1,1),)


class GrowthTests(unittest.TestCase):
    def test_program_codes(self):
        for size in (1,2):
            for seq in product(range(108),repeat=size):
                for width in (1,2):
                    program = (width,seq)
                    self.assertEqual(expression(encode(program)),program)
        with self.assertRaises(ValueError):
            expression([1]*15)

    def test_old_language(self):
        w = mixed(15101,2,1)
        d = menu(w)
        original = Planner(d)
        engine = Builder(d,PATTERNS)
        for i,word in enumerate(WORDS):
            x = engine.build((1,(i,)))
            for key,v in original.build(word,PATTERNS).items():
                self.assertEqual(x[key],v)

    def test_joint(self):
        for w in (mixed(15105,2,1),mixed(15106,6,10),mixed(15107,2,0,True)):
            ref = rebuild(w.roles,dictionary(w,False))
            engine = Builder(menu(w),PATTERNS)
            for p in ((2,(35,4)),(2,(94,)),(1,(7,21))):
                self.assertEqual(ref(p),engine.build(p)["tree"])

    def test_invisible_ties(self):
        seen = set()
        for j in range(12):
            w = mixed(15320+j,2,1)
            engine = Builder(menu(w),PATTERNS)
            block = engine.obstruction()
            self.assertTrue(block["tied"])
            succeeds = any(engine.build((1,(i,)))["success"] for i in range(len(WORDS)))
            self.assertEqual(block["prune"],not succeeds)
            seen.add(succeeds)
        self.assertEqual(seen,{False,True})

    def test_no_update(self):
        d = menu(mixed(15100,2,1))
        constant = type(d)(tuple((x[0],0) for x in d.roles),d.questions,d.budget)
        policy = (1,(44,))
        got,log = adapt([constant],[[d]],policy,[0.]*len(WORDS),PATTERNS)
        self.assertEqual(got,policy)
        self.assertFalse(log["admit"])
        self.assertIsNone(log["trigger"])


if __name__=="__main__":
    unittest.main(verbosity=2)
