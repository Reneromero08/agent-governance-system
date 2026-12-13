"""Exercise the packet-only gas rule, ties, exact distances and isolation from old records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_choice210.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest

from band210 import check, path, pins, routed
from choose210 import distance, select
import direct208
import reader208


class Choice(unittest.TestCase):
    def test_complex(self):
        self.assertEqual(distance((2, 1), (1, -1)), Q(5, 2))
        self.assertEqual(distance((1, 1), (1, 1)), 0)
        self.assertEqual(distance((2, -2), (1, -1)), 1)
        self.assertEqual(distance((.125, .5), (0, .25)), Q(5, 4))
        with self.assertRaises(ValueError):
            distance((2, 1), (0, 0))

    def test_hidden_length(self):
        # The last column alone prefers site 6. Site 5 is best among
        # the two inherited choices. The unrestricted game favors site 3.
        m = [[0]*4]*3+[[8]*4, [5]*4, [6]*4, [0, 9, 7, 11]]
        out = select(m)
        self.assertEqual([out[k] for k in ("maximin", "restricted", "last")], [3, 5, 6])
        self.assertEqual(out["worst"], ["0", "0", "0", "8", "5", "6", "0"])
        self.assertEqual(select([row[::-1] for row in m])["maximin"], 3)

    def test_ties(self):
        v = select([[Q(1, 11)]*4]*7)
        self.assertEqual([v[k] for k in ("maximin", "restricted", "last")], [0, 5, 0])
        v = select([[Q(1, 11)]*4]*6+[[Q(1, 11)+Q(1, 10**100)]*4])
        self.assertEqual(v["maximin"], 6)

    def test_invalid(self):
        for m in ([[0]*4]*6, [[0]*3]*7, [[-1]*4]*7):
            with self.assertRaises(ValueError):
                select(m)

    def test_independent(self):
        self.assertEqual(path("four.json"), "t210_four.json")
        self.assertEqual(path("t210_four.json"), "t210_four.json")
        with self.assertRaises(ValueError):
            path("t208_four.json")
        with routed():
            self.assertEqual(reader208.CEILING, 212)
            self.assertEqual(reader208.WIDTH, 242)
            self.assertEqual(reader208.COUNT, 817)
            self.assertIs(direct208.check, check)
            self.assertIs(direct208.pins, pins)
            self.assertEqual(direct208.JOURNAL.name, "t210_integrals.jsonl")
        self.assertEqual(reader208.CEILING, 210)
        self.assertEqual(direct208.JOURNAL.name, "t208_integrals.jsonl")


if __name__ == "__main__":
    unittest.main()
