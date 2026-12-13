"""Check projection completeness on small spaces, sign compilation and field rollback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import product
from random import Random
import unittest

from width_memory import certificate,decode,parent
from width_source import LAWS,facts,inputs,scaled
from project_signs import equations,projected,table,words_for
from switch_width import circuit,confirm,run_gate


class Tests(unittest.TestCase):
    def test_projection(self):
        w = scaled(860820200,4,True)
        words = words_for(w)
        for support in ([0],[1,4],[1,3,7]):
            sig = [sum((x>>a&1)<<j for j,a in enumerate(support)) for x in words]
            for laws in ([],[1],[0,5],[2,4,7],[1,3,6],[5,6]):
                found,_,complete = projected(sig,equations(w,laws),Random(0),10000)
                ref = set()
                for values in product((0,1),repeat=2**len(support)):
                    col = bytes(values[s] for s in sig)
                    if col[0] and 0 in col and all(facts(w,col)[j] for j in laws):
                        ref.add(col)
                self.assertTrue(complete)
                self.assertEqual(set(found),ref)

    def test_switch(self):
        w = scaled(860901700,4,True)
        words = words_for(w)
        q = table(words,list(range(10)),inputs(w)[0].tolist())
        compiled = circuit(q)
        lookup = dict(q["table"])
        self.assertTrue(all(run_gate(compiled,x)==lookup.get(x) for x in range(1024)))
        z,log = confirm(w,q)
        self.assertEqual(log["inputs"],320)
        self.assertEqual(inputs(z)[0].tolist(),inputs(w)[0].tolist())
        with self.assertRaises(ValueError):
            table([0,2],[0],[0,1])

    def test_proof(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")

    def test_parent(self):
        self.assertIsNone(decode(parent()[0]["weights"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
