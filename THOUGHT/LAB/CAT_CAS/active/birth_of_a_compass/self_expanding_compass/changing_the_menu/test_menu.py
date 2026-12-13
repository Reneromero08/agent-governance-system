"""Exercise shape symmetries, realized controls, silent sources and inherited fields.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import product
import unittest

from menu_shapes import PARENT,affine,locked,patterns,prior,signature
from menu_operations import content,match,prepare,primitives,purchase,value
from search_menu import controls,geometry,infer
from memory_menu import certificate,code,decode
from ceiling import analyze
from prior_menus import inspect
from port_reader import retained


class Tests(unittest.TestCase):
    def test_symmetry(self):
        w = affine(870090040,4)
        cols = [a[2] for a in content(w) if signature(w,[a[2]])]
        self.assertTrue(len(cols)>2)
        for i in range(3):
            changed = list(cols[:3])
            changed[i] = bytes(x^1 for x in changed[i])
            self.assertEqual(signature(w,cols[:3]),signature(w,changed))

    def test_language(self):
        kinds = primitives()
        tables = [tuple(value(k,x,y) for x,y in product((0,1),repeat=2)) for k in kinds]
        self.assertEqual(len(kinds),6)
        self.assertEqual(len({tuple(x^t[0] for x in t) for t in tables}),6)
        self.assertEqual([sum(t)%2 for t in tables],[0,0,1,1,1,1])
        self.assertEqual(len({code(i,a) for i in range(6)
                              for a in product(range(2),repeat=5)}),192)

    def test_probe(self):
        anchors = [r["anchor"] for r in patterns()["shapes"]]
        for k,w in enumerate((locked(870200301,4),affine(870200303,4))):
            pool = content(w)
            geo = geometry(w,pool)
            found = match(w,k,pool,2,anchors)
            self.assertEqual(found["kind"],"mask")
            for p in (found,*controls(w,k,pool)):
                if p["kind"]=="defer":
                    continue
                z,bill = prepare(w,p,True)
                ids = [[a[1] for a in pool].index(key) for key in p["action"]]
                predicted = list(infer(geo,ids))
                self.assertEqual(analyze(z)([0,1,2])[1],predicted)
                self.assertEqual(purchase(w,p,PARENT)["outcome"]["won"],predicted)
                self.assertEqual(bill["checks"],3*len(w.roles))
                if p is found:
                    ob = inspect(z)
                    for h in (0,1):
                        reply = predicted[::-1] if h else predicted
                        self.assertEqual([a for a,m in retained(ob,p["anchor"],reply)],[h])

    def test_silent(self):
        w = affine(870200201,8,True)
        pool = content(w)
        self.assertEqual(len(pool),1)
        self.assertEqual(match(w,1,pool,2,[])["kind"],"defer")

    def test_proof_and_rollback(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")
        self.assertIsNone(decode(prior()[0]["weights"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
