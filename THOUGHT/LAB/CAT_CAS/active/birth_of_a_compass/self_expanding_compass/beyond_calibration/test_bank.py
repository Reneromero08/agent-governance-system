"""Exercise gate algebra, blind extrapolation, menu ambiguity and native rollback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import unittest

from reader_bank import Search,compose,inputs,previous,programs,realize,words_for
from new_panels import panel,raw_pair
from bank_memory import certificate,decode
from width_source import facts
from ceiling import analyze


class Tests(unittest.TestCase):
    def test_products(self):
        w = panel(880203914,1,4,0)
        r = Search(w)
        r.enumerate()
        self.assertEqual(len(r.table),1023)
        for m,key,ok in r.table[::37]:
            z,log = compose(w,[m],True)
            self.assertEqual(log["checks"],len(w.roles))
            self.assertEqual(log["inputs"],len(w.roles)*m.bit_count())
            col = inputs(z)[0].tolist()
            self.assertEqual(key,sum((x^col[0])<<i for i,x in enumerate(col)))
            self.assertEqual(ok,sum(facts(w,col)[j]<<j for j in r.laws))

    def test_disjoint(self):
        for kind in range(5):
            panels = [panel(880391000+kind,kind,4,i) for i in range(3)]
            a,b,c = map(lambda z:set(words_for(z)),panels)
            self.assertFalse(a&b or a&c)
            self.assertTrue(b==c if kind==4 else b.isdisjoint(c))
            self.assertFalse(any(raw_pair(w) for w in panels))

    def test_competing(self):
        w = panel(880301733,4,4,0)
        selector = Search(w)
        self.assertEqual(selector.try_program(programs()[-1])["reason"],"ambiguous")
        x,y = (panel(880301733,4,4,j) for j in (1,2))
        self.assertEqual(x.decks,y.decks)
        self.assertEqual(len(set(zip(x.roles,y.roles,strict=True))),48)

    def test_circuit(self):
        w = panel(880301500,2,4,0)
        r = Search(w)
        p = r.try_program(programs()[-1])
        self.assertEqual(p["kind"],"mask")
        for part in (1,2):
            z,_ = realize(panel(880301500,2,4,part),p,True)
            self.assertEqual(analyze(z)([0,1,2])[1],[1,0])

    def test_formal(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")

    def test_parent(self):
        self.assertIsNone(decode(previous()[0]["weights"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
