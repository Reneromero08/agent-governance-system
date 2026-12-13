"""Test the trigger, table, composition, release guard, input boundary and proof rejection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from itertools import product
from unittest.mock import patch
import unittest

from origin import HERE, PARENT_PIN, decode, digest, validate
from closure.ask import PIN
from compose import active, combine, finish
from exhaustive import enumerate_all
from native import Aperture
from reflect import reflect
from succession import KIND, encode, open_record, prove, reopen
from successor import infer


class ClosureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (HERE/"successor.holo").read_bytes()
        cls.data = open_record(cls.raw, PIN, KIND)
        cls.code = Aperture.reopen(cls.data["child"]["weights"]).emit()
        cls.pattern = decode(cls.data["parent"])["geometry"]["coordinates"]["skill"]["program"]

    def test_own_answers_dont_start_a_fit(self):
        surveys = [dict(lines=5, response=[1, 2, 3, 4, 5, 8])]*4
        with patch("reflect.train", side_effect=AssertionError("Spurious training")):
            self.assertEqual(reflect(surveys, self.pattern)["trained"], 0)

    def test_law_on_all_input_addresses(self):
        self.assertEqual(self.code, 0x6666)
        for x, y in product(range(4), repeat=2):
            self.assertEqual(combine(self.code, x, y, 2), x ^ y)

    def test_interactive_example_is_bound_to_repair(self):
        markup = (HERE/"example.html").read_text()
        block = markup.split('<script id="trace" type="application/json">')[1].split('</script>')[0]
        example = decode(block)
        self.assertEqual(example, decode((HERE/"repairs.json").read_bytes())["example"])
        self.assertEqual(example["rule"], self.code)
        self.assertEqual(example["states"][example["start"]], 2)
        masks = example["results"]
        self.assertEqual(len(set(masks)), 64)
        for i, m in enumerate(masks):
            for j, delta in enumerate(example["seeds"]):
                self.assertEqual(masks[i ^ (1 << j)], combine(self.code, m, delta, 16))

    def test_small_kernels_including_repeated_buttons(self):
        count = 0
        for n in range(1, 7):
            for rows in product([1, 2, 3], repeat=n):
                a = active(rows, self.pattern, self.code)
                stable, d, expected, *_ = enumerate_all(rows)
                self.assertTrue(a["complete"])
                self.assertEqual((d, len(stable), expected), (a["seeds"], a["count"], a["family"]))
                count += 1
        self.assertEqual(count, 1092)

    def test_largest_supported_nullity(self):
        a = active([1]*16, self.pattern, self.code)
        self.assertTrue(a["complete"])
        self.assertEqual((a["dim"], a["seeds"], a["count"], len(a["family"])),
                         (15, 15, 32767, 120))

    def test_unknown_when_search_has_no_leaf(self):
        a = active([1, 2, 3, 4, 5], self.pattern, self.code, budget=6)
        self.assertEqual((a["status"], a["ranks"], a["words"]), ("unknown", 6, []))

    def test_duplicate_or_dependent_seeds_cannot_earn_a_certificate(self):
        # Repeated inputs give the same law, with too few distinct results.
        r = finish([1]*4, 3, [3, 5, 6, 3], self.code)
        self.assertEqual((r["count"], r["status"], r["family"]), (3, "unknown", []))

    def test_wrong_or_unstable_rules(self):
        with self.assertRaisesRegex(ValueError, "No valid proof"):
            prove(65535)
        with self.assertRaisesRegex(ValueError, "Invalid derived word"):
            finish([1, 2, 3, 4, 5], 2, [7, 25], 65535)
        r = finish([1, 2, 3, 4, 5], 2, [7, 25], 0)
        self.assertEqual(r["status"], "unknown")

    def test_two_kinds_of_absence(self):
        for rows, expected in (([1, 2, 4], 0), ([1 << j for j in range(8)]+[255], 1)):
            r = active(rows, self.pattern, self.code)
            self.assertEqual((r["status"], len(r["family"]), r["words"]), ("absent", expected, []))

    def test_corruption_and_foreign_parent(self):
        bad = self.raw+b" "
        with self.assertRaisesRegex(ValueError, "Wrong external pin"):
            reopen(bad, PIN)
        self.assertEqual(digest(self.data["parent"].encode()), PARENT_PIN)
        forged = encode(dict(self.data, parent=self.data["parent"]+" "))
        with self.assertRaisesRegex(ValueError, "Wrong external pin"):
            reopen(forged, digest(forged))

    def test_side_channel_rejection(self):
        with self.assertRaisesRegex(ValueError, "Unrequested channel"):
            infer(dict(packet="", pin=PIN, surveys=[], history=[]))
        for obs in [dict(lines=4, response=[1], secret=0), dict(lines=4, response=[False]),
                    dict(lines=4, response=[16]), dict(lines=4, response=[1]*17)]:
            with self.assertRaises(ValueError):
                validate(obs)


if __name__ == "__main__":
    unittest.main()
