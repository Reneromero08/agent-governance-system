"""Check the timing trigger, counterfactual accounting, replay integrity and controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_timing
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import copy
import json
import unittest

from timing import COIN, FALLBACK, HOME, UNIFORM, modes, objective
from decisions import decide
from redacted import frozen, stripped
from train_timing import select
from sensors import release
from fresh_tape import records
from acquire import schedule
from CAT_CAS.active.birth_of_a_compass.timing_inquiry.verify import witness


class TimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HOME / "results.json").read_bytes())

    def test_before_standby(self):
        for code in range(10):
            for coin in (False, True):
                self.assertEqual(objective(code, -1, coin), "uniform")

    def test_switch_and_wait_differ_only_at_four(self):
        different = [n for n in range(-1, 150) if objective(4, n, True) != objective(5, n, True)]
        self.assertEqual(different, [4])
        self.assertEqual([objective(4, r, False) for r in (3, 4, 5, 0)],
                         ["split", "challenge", "challenge", "split"])
        self.assertEqual(objective(3, 3, False), "challenge")

    def test_controls(self):
        for r in range(81):
            self.assertEqual(objective(6, r, True), "split")
            self.assertEqual(objective(0, r, False), "challenge")
            self.assertEqual(objective(UNIFORM, r, True), "uniform")
            self.assertEqual(objective(FALLBACK, r, False), "uniform" if r < 4 else "challenge")
            self.assertEqual(objective(COIN, r, True), "challenge")
            self.assertEqual(objective(COIN, r, False), "split")

    def test_fitting_and_ties(self):
        self.assertEqual(select([dict(w=1)]*7, "w"), 6)
        costs = json.loads((HOME / "training.json").read_bytes())["totals"]
        self.assertEqual([select(costs, k) for k in ("plain", "weighted")], [2, 3])
        self.assertEqual(frozen()[0]["fitted"], 3)
        self.assertEqual(modes(4)[1], "switch")
        self.assertEqual(modes(5)[1], "wait")
        self.assertEqual(modes(0)[1], "challenge")
        with self.assertRaises(ValueError):
            modes(7)

    def test_single_use(self):
        row, log = next(records()), []
        _, q, _, buy = release(row, schedule(row["s"]), 8, True, log)
        self.assertEqual(log, [])
        self.assertEqual(len(buy([q]*32)), 32)
        with self.assertRaises(ValueError):
            buy([q]*32)
        self.assertEqual(len(log), 1)

    def test_unpaid_or_corrupt_answer(self):
        for raw in (b"[9,4,true,[[2,1]]]", b"[9,4,true,[[4,3]]]"):
            _, _, _, pay = next(stripped(raw))
            with self.assertRaises(ValueError):
                pay([4])

    def test_trace(self):
        e = witness(self.data)
        self.assertEqual((e["split"], e["test"], e["difference"]), ([12, 0], [5, 0], 5))

    def test_criteria_are_separate(self):
        s, pairs, events = (copy.deepcopy(self.data[k]) for k in ("summary", "paired", "events"))
        def result():
            return decide("switch", s, pairs, events)
        self.assertTrue(result()["combined"])
        s["third"]["switch"]["uses"] = s["third"]["split"]["uses"]
        self.assertFalse(result()["protect"]["third"])
        self.assertTrue(result()["learn"]["third"])
        s["novel"]["switch"]["at80"] = s["novel"]["challenge"]["at80"]
        self.assertFalse(result()["learn"]["novel"])
        events["switch"]["prompt"] = events["uniform"]["prompt"]-4
        self.assertFalse(result()["preserve"])

    def test_split_comparison(self):
        for counts in self.data["matched"].values():
            self.assertEqual(counts["challenge"]-counts["split"],
                             counts["only_challenge"]-counts["only_split"])
            self.assertLessEqual(counts["only_challenge"]+counts["only_split"], counts["different"])

    def test_fit_uses_old_ids(self):
        previous = json.loads((HOME.parent / "challenge_memory/tape.json").read_bytes())
        fresh = json.loads((HOME / "tape.json").read_bytes())
        self.assertTrue(set(previous["streams"]).isdisjoint(fresh["streams"]))
        self.assertLessEqual(previous["first_seed"]+96*previous["stride"], fresh["first_seed"])


if __name__ == "__main__":
    unittest.main()
