"""Preflight private decisions, symbol conflicts and read limits on synthetic tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
import unittest

from transfer_base import decode, pack, CAPS
from encode_sender import exercise, paint
from use_sender import Runtime


class SenderChecks(unittest.TestCase):
    def test_conflict_triangle(self):
        triangle = [{"a":0,"b":1},{"a":1,"c":1},{"b":0,"c":0}]
        self.assertIsNone(paint(triangle,2)[0])
        colors,_,edges = paint(triangle,3)
        self.assertEqual((len(set(colors)),edges),(3,3))

    def test_private_context_and_multivalued_question(self):
        rows = [((x, y), g, (x+g)%3) for x in range(3) for y in range(2) for g in range(2)]
        # Only borrow the ceilings. All examples are made here.
        item = exercise(0,"clock_0",rows,dict(test=(0,1,-1,1)))
        self.assertEqual(decode(pack(item)),item)
        prog = item["canonical"]["test"]["program"]
        sender = Runtime(prog,*CAPS["clock_0"],"a")
        for x,g,y in rows:
            message = sender.send(x.__getitem__)
            self.assertEqual(sender.receive(message,g),y)
        self.assertEqual(sender.worst,1)
        with self.assertRaisesRegex(ValueError,"alphabet"):
            Runtime(prog,1,1,"a")
        with self.assertRaisesRegex(ValueError,"Excessive"):
            Runtime(prog,0,3,"a").send((0,0).__getitem__)

    def test_inconsistent_duplicate(self):
        item=exercise(0,"clock_0",[((0,),1,2),((0,),1,3)],dict(test=(1,0,0,0)))
        self.assertFalse(item["canonical"]["test"]["readable"])

    def test_coincident_outputs(self):
        rows=[((0,),0,1),((0,),1,2)]
        item=exercise(0,"clock_0",rows,dict(test=(1,0,0,0)))
        sender=Runtime(item["canonical"]["test"]["program"],0,1,"b")
        for x,g,y in rows:
            self.assertEqual(sender.receive(sender.send(x.__getitem__),g),y)


if __name__=="__main__":
    unittest.main()
