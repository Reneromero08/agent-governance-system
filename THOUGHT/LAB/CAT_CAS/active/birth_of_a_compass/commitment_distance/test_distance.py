"""Exercise query timing, shared counterfactual paths and evidence integrity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_distance
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import copy
import json
import unittest

from paths import DEN, HOME, NEVER, PRIOR, TEST, TRAIN, Draft, rollout, testing
from catalog import canonical, catalog, routes
from fit_distance import GRID, best, cutoff
from measure_distance import records
from paid_paths import stripped
from sensors import observations
from questions import Observer, frozen_policy
from CAT_CAS.active.birth_of_a_compass.commitment_distance.verify import witness


class TransferTest(unittest.TestCase):
    def test_distinct_threshold_sets_and_ids(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        old, new = [json.loads((p / "tape.json").read_bytes()) for p in (PRIOR, HOME)]
        self.assertFalse(set(old["streams"]) & set(new["streams"]))
        self.assertLessEqual(old["first_seed"]+96*old["stride"], new["first_seed"])

    def test_no_challenge_before_standby(self):
        for k in range(12):
            self.assertFalse(testing(-1, k))
        self.assertTrue(testing(0, 0))
        self.assertTrue(testing(12, 10))
        self.assertFalse(testing(80, NEVER))

    def test_lead_is_available(self):
        self.assertIn((4, 16), GRID)
        self.assertEqual([cutoff((4, 16), t) for t in range(3, 10)], list(range(2, 9)))

    def test_rounding_and_clipping(self):
        self.assertEqual(cutoff((1, 0), 7), 1)
        self.assertEqual(cutoff((8, 0), 3), 0)
        self.assertEqual(cutoff((8, 40), 9), 10)
        self.assertEqual(cutoff((0, 44), 9), NEVER)

    def test_ties_do_not_favor_relative_timing(self):
        tied = {str(t): [1]*12 for t in TRAIN}
        self.assertEqual(best(tied)["line"], (0, 44))
        self.assertEqual(len(best(tied)["ties"]), 698)

    def test_commitment_changes_prediction_only(self):
        d = Draft((DEN//2,)*16, 1, 13, 5, 3, 8, 2)
        j = d.query(("random", 4), 10)
        self.assertEqual(d.probability(3, 0), DEN)
        self.assertEqual(d.probability(7, 0), DEN//2)
        self.assertEqual(j, d.query(("random", 4), 10))

    def test_aliases(self):
        self.assertEqual(len(routes()), len(set(routes())))
        self.assertEqual(canonical("split", 0), canonical("random", 0))
        self.assertEqual(catalog()[7]["learned"], catalog()[7]["wait"])
        self.assertTrue(all(catalog()[t]["wrong_before"] != t-1 for t in TEST))

    def test_wrong_sites_or_corrupt_observations(self):
        for raw in (b"[9,2,[[3,0]]]", b"[9,2,[[2,9]]]"):
            _, _, _, buy = next(stripped(raw))
            with self.assertRaises(ValueError):
                buy([2])

    def test_cannot_change_measured_table(self):
        table = json.loads((HOME / "fit.json").read_bytes())["weighted"]
        witness(table)
        altered = copy.deepcopy(table)
        altered["loss"]["6"][3] += 1
        with self.assertRaises(ValueError):
            witness(altered)

    def test_path_sharing_matches_separate_observers(self):
        # Independently replay the first full test stream with the older single-path readers.
        routes_to_check = [("random", NEVER), ("random", 0), ("split", NEVER)]
        policies = ("uniform", "challenge", "split")
        people = [Observer(p, frozen_policy()) for _ in range(4) for p in policies]
        paid = []
        common = rollout(routes_to_check, observations(records(), 3, log=paid))
        for i in range(16, 96):
            ds, js = next(common)
            if i == 16:
                for x, q, _, pairs in paid[:16]:
                    for person, (j, y) in zip(people, pairs, strict=True):
                        person.live.send((x, j, y))
            x, q, _, pairs = paid[i]
            for person, (j, y), d, site in zip(people, pairs, ds, js, strict=True):
                obj = person.choose(x, q)
                self.assertEqual((obj.site, obj.parent, obj.state[1], obj.state[2]), (site, d.parent, d.h, d.run))
                self.assertEqual(tuple(d.probability(5, k) for k in range(16)), obj.forecast)
                person.update(x, obj, y)


if __name__ == "__main__":
    unittest.main()
