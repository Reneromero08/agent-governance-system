"""Check induction, program encoding, calibration and unanimous deployment on small abstract cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from itertools import product
import unittest

from build_questions import Model,evaluate
from learn_probes import STRATEGIES,discover,predict
from probe_memory import certificate,decode,encode_policy,parse,previous
from bind_probes import decide,proposals


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = discover()

    def test_admission(self):
        self.assertTrue(self.study["accepted"])
        self.assertEqual(len(self.study["checks"]),3)
        self.assertTrue(all(d["verified"] for d in self.study["checks"]))

    def test_codec(self):
        for i in range(len(STRATEGIES)):
            for f in self.study["law"]["exact"]:
                instruction = [i,4,f]
                self.assertEqual(parse(encode_policy(instruction)),instruction)
        with self.assertRaises(ValueError):
            parse(0)

    def test_old(self):
        self.assertIsNone(decode(previous()[0]["weights"]))

    def test_calibration(self):
        i,c,expr = self.study["chosen"]
        model = Model(3,predict(3,expr))
        graphs,_ = proposals(model,STRATEGIES[i])
        for arm in ("active","analytic"):
            final = [k for k in graphs[arm]["nodes"] if "request" not in k]
            self.assertEqual(len(final),model.classes())
            self.assertEqual(sorted(sum([k["live"] for k in final],[])),list(range(64)))
        self.assertEqual(len(graphs["affine"]["nodes"][-1]["live"]),64)

    def test_choice(self):
        self.assertIsNone(decide([0,1],[0,1]))
        for costs in product(range(2),repeat=4):
            for group in ((0,1),(0,2),(1,3),(1,)):
                a = decide(costs,group)
                optimal = [j for j in range(4) if all(costs[j^w]==min(costs) for w in group)]
                if not optimal:
                    self.assertIsNone(a)
                else:
                    self.assertIn(a[0],optimal)

    def test_term(self):
        self.assertEqual(evaluate(1,[(2,0,1)]).tolist(),[0,0,0,1])

    def test_lean(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
