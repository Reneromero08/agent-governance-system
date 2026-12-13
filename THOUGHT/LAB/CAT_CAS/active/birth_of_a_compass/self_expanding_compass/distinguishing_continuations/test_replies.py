"""Verify abstract indexing, census, compilation, pilot plans and native ancestry.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import unittest

from continuation_device import coordinates,extension,previous,public
from tree_memory import certificate,decode
from plan_replies import actions,allowance,dictionary,fixed,plan
from truth_census import independent
from switch_width import circuit,run_gate


class Tests(unittest.TestCase):
    def test_census(self):
        self.assertEqual(independent()["ordered"],127*126*125)

    def test_partition(self):
        for rank in (1,2):
            full = (1<<(2*4**rank))-1
            for a,parts in actions(rank,31):
                self.assertEqual(sum((full&p).bit_count() for p in parts),full.bit_count())
                self.assertEqual(parts[0]|parts[1]|parts[2]|parts[3],-1)

    def test_compile(self):
        for entry in dictionary()["entries"]:
            for t in entry["tables"]:
                q = dict(support=[0,1,2],table=[[x,t>>x&1] for x in range(8)])
                compiled = circuit(q)
                self.assertEqual([run_gate(compiled,x) for x in range(8)],[t>>x&1 for x in range(8)])

    def test_pilot(self):
        for rank in (1,2):
            n = 4**rank
            w = public(900850821+rank,rank)
            spec = coordinates(w)
            self.assertEqual(spec["rank"],rank)
            self.assertEqual(len({extension(spec,j) for j in range(n)}),n)
            self.assertEqual(len(fixed(rank,allowance(n))),allowance(n))
            self.assertEqual(plan(rank,(31,0))["missed"],0)

    def test_parent(self):
        self.assertIsNone(decode(previous()[0]["weights"]))

    def test_formal(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
