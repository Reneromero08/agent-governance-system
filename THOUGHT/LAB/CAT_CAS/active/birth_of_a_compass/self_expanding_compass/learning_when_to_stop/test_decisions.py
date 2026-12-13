"""Check the reader, candidate learning, stop and continuation from a fresh small pilot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from itertools import permutations
import unittest

from decision_memory import certificate,decode,previous
from decision_tasks import (analyze,coordinates,direct,natural,outputs,request,resume,signed,
                            stop,span)
from introspect_cost import learn,plan,prediction,pullback
from continuation_device import public,coordinates as calibrate


class Tests(unittest.TestCase):
    def test_rule(self):
        data = learn(previous()[1])
        self.assertEqual(data["selected"],"all")
        self.assertEqual(len(data["ties"]),1)
        self.assertEqual(data["stoppers"][3][0],0)

    def test_affine(self):
        self.assertIsNone(analyze([1,2,0,3])[1])
        self.assertIsNotNone(analyze([1,1,0,1])[1])

    def test_price(self):
        r = 2
        program = learn(previous()[1])["winner"]
        for m in range(16):
            basis,_ = coordinates(program,r,[m])
            gain = prediction(program,r,pullback(r,[m],basis))
            best = max(prediction(program,r,pullback(r,[m],list(b)))
                       for b in permutations(range(1,4),2))
            self.assertEqual(gain,best)
            self.assertEqual(sorted(span(direct(r,[m]))),list(range(4)))

    def test_resume(self):
        seed,r = 912810019,2
        spec = calibrate(public(seed,r))
        full = plan(r,previous()[1])
        small = outputs(spec,request(seed,spec,1))
        big = outputs(spec,request(seed,spec,-1))
        bill = stop(full,signed(small,1,natural(r)),"all")
        recall = resume(full,bill["leaves"],signed(big,5,natural(r)))
        self.assertEqual(len(set(y for i,y in recall["answers"])),32)
        self.assertEqual(bill["paid"]+recall["paid"],full["total"])
        self.assertIsNotNone(analyze(outputs(spec,request(seed,spec,0)))[1])

    def test_rollback(self):
        self.assertIsNone(decode(previous()[0]["weights"]))

    def test_proof(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
