"""Independent controls for the blind interface and its finite certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_247
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from itertools import product
import unittest

from grade247 import assess, properties, remap
from learn247 import actual, simulate, sockets, WORLDS, WIDTH, sample
from limits247 import inspect
from grade246 import saved


def monotone(row):
    return all(not a or row[i | j] for i, a in enumerate(row) for j in range(len(row)))


class Instrument(unittest.TestCase):
    def test_wires(self):
        for name, j, s in product(WORLDS, (0, 1), range(16)):
            self.assertEqual(remap(name, j)[s], actual(name, s, j))
            self.assertLess(actual(name, s, j), 8)
        for name in ("priority", "interior", "inhibitor"):
            self.assertTrue(all(actual(name, s, 0) == s % 8 for s in (0, 1, 2, 4, 8)))
        self.assertEqual(remap("interior", 0)[15], 7)
        self.assertEqual(remap("priority", 0)[15], 6)

    def test_mechanisms(self):
        row = tuple(bool(s & 1) for s in range(8))
        for w in WORLDS:
            profile = tuple(row[s] for s in remap(w, 1))
            self.assertEqual(properties(profile)["reversal"], not monotone(profile))
            self.assertEqual(monotone(profile), w in ("clean", "swap", "crossover"))

    def test_unsupported_witnesses(self):
        layout = list(range(WIDTH))
        for forged in (dict(actions=[4]), dict(reversal=[0, 0, 1]),
                       dict(crossing=[0, 0, 1, 2]), dict(trace=[[0, 1, 1]])):
            def bad_reader(_, initial, ask):
                result = dict(actions=[], reversal=None, crossing=None, trace=[], tree={})
                result.update(forged)
                return result
            with self.assertRaises((ValueError, KeyError)):
                simulate("clean", [(False,)*8], layout, bad_reader)

    def test_remedy_cost(self):
        pos = sockets(list(range(WIDTH)))
        row = tuple(bool(s & 1) for s in range(16))
        for q, status in [(None, "missed"), (1, "failed"), (16, "optimal"), (17, "wasteful")]:
            self.assertEqual(assess({"recommend": q}, pos, row)[0], status)
        self.assertEqual(assess({"recommend": None}, pos, (False,)*16)[0], "unavailable")

    def test_teaching_dual_small(self):
        # Enumerate every table on two inputs, one spare. Among completions
        # agreeing on all non-boundary replies and baseline, none can reverse.
        for tiny in ((0, 0), (0, 1), (1, 1)):
            clean = tiny * 2
            essential = set()
            for s in (1, 2, 3):
                twin = list(clean)
                twin[s] ^= 1
                if not monotone(twin):
                    essential.add(s)
            for candidate in product((0, 1), repeat=4):
                if all(candidate[s] == clean[s] for s in essential | {0}):
                    self.assertTrue(monotone(candidate))

    def test_invisible_twins(self):
        truth, layout, _, _ = sample()
        d = inspect(truth, layout, saved()["sessions"]["full14"])
        self.assertEqual(d["unchecked"], 5422366)
        self.assertEqual(d["teaching"] + d["monotonicity_from_scratch"], d["possible_nonempty"])
        self.assertEqual(d["unchecked_warnings"], 1015339)
        self.assertTrue(all(w["identical_trace"] for w in d["witnesses"].values()))


if __name__ == "__main__":
    unittest.main()
