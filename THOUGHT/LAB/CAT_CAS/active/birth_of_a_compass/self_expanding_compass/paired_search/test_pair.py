"""Check abstention, mutation veto, composition and counterexamples to release.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
import unittest
from unittest.mock import patch

from bridge import HOME, check, decode, digest, ident
from blind_joint import train
from census_joint import cover, trace
from hunter import ask, columns, recover
from plastic import priors
from receipt import restore
from deck import measure, pattern


class CheckJoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.file = (HOME/"generation3.holo").read_bytes()
        cls.payload = decode(cls.file)["geometry"]["coordinates"]

    def test_complete_environment_is_quiet(self):
        # With unbiased weights, the first query is zero. Identity at
        # cues 0 and 1 makes the first legal second probe succeed too.
        obs = {"explore": [[0, 1]]*48, "validate": [[0, 1]]*32}
        payload = dict(self.payload, layers=[], updates=[], evidence=[])
        with patch("blind_joint.receive", return_value=obs), \
                patch("blind_joint.fit", side_effect=AssertionError("Unexpected fit")), \
                patch("blind_joint.restore", return_value=(None, [[1]*384])), \
                patch("blind_joint.buy", side_effect=lambda label, i, j, q: 128 if q == j else 0):
            result = train(payload, [[1]*384], "quiet")
        new = decode(result["packet"])["geometry"]["coordinates"]
        self.assertEqual(list(result["log"]), ["prior"])
        self.assertEqual(new["weights"], payload["weights"])
        self.assertIsNone(new["updates"][0]["cause"])

    def test_joint_sensor_and_inherited_translation(self):
        self.assertEqual(cover()["paired"], 8192)
        for cue in range(64):
            col = columns(self.payload["code"], cue)
            self.assertEqual(col, tuple(pattern(cue, r, b) for r in range(6) for b in range(64)))
        for sign in (0, 1):
            w = dict(axis=0, shift=0, cues=[6, 7], signs=[sign, sign], seed=11, absent=False)
            for q in range(64):
                value, (n, before, after) = measure(w, 0, q)
                self.assertEqual((value, n, before), ((128-256*sign) if q == 6 else 0, 128, after))

    def test_one_hit_or_no_hit_must_withhold(self):
        for response in (0, 128):
            rec = ask([0, 1], 26214, [1]*384, lambda i, q: response, allowance=1)
            self.assertIsNone(rec["rule"])
            with self.assertRaisesRegex(ValueError, "Underdetermined"):
                recover(26214, rec, 12)
        with self.assertRaisesRegex(ValueError, "context"):
            ask([0, 3], 26214, [1]*384, lambda i, q: 0)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            ask([0, 1], 26214, [1]*384, lambda i, q: 1)

    def test_corrupted_generation_and_old_output(self):
        with self.assertRaisesRegex(ValueError, "external commitment"):
            restore(self.file+b" ", digest(self.file))
        c = self.payload
        old = c["layers"].copy()
        j = next((i for i, v in enumerate(old) if v["key"] is not None), None)
        if j is not None:
            old[j] = dict(old[j], output=ident([]))
            with self.assertRaisesRegex(ValueError, "Changed earlier"):
                priors(c["weights"], old, c["code"], c["pilot"])

    def test_no_forged_answer(self):
        w = dict(axis=0, shift=0, cues=[0, 1], signs=[1, 0], absent=False, seed=5)
        entry = dict(rule=0, work=768, path=[0], remaining=ident([0]))
        with self.assertRaisesRegex(ValueError, "Invalid release"):
            trace(w, 0, entry, 1, [])


if __name__ == "__main__":
    unittest.main()
