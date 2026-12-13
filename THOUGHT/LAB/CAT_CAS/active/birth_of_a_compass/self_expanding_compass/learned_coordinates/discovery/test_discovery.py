"""Reject broken proposals, leaked metadata, false closures and detached measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import unittest

import learn as learner
from common import HOME, decode, digest, read, residual
from admit import TRAINED, certify, encode, reopen
from chain import FILES, RETURN, SCORES
from cold import PIN, infer, publish
from formalgen import assemble_domain_chain_proof
from formalgen.loader import mechanism_from_json
from native import Aperture
from search import explore
from views import FULL, bits


class TestDiscovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (HOME/"aperture.holo").read_bytes()
        cls.c = decode(cls.raw)["geometry"]["coordinates"]
        cls.program = Aperture.reopen(cls.c["skill"]["weights"]).emit()

    def test_no_conflict_no_training(self):
        view = dict(lines=4, response=[1, 2, 3, 4], stream=3, queue=[[0, 1, 2]])
        with patch.object(learner, "train", side_effect=AssertionError):
            state = learner.discover([view]*4)
        self.assertFalse(state["triggered"])
        self.assertEqual(state["trained"], 0)

    def test_reject_privileged_input(self):
        with self.assertRaisesRegex(ValueError, "Unexpected feedback"):
            learner.collisions([dict(seed=1, oracle=True)])
        with self.assertRaisesRegex(ValueError, "Side channel"):
            infer(dict(packet="", surveys=[], target=3))

    def test_actual_network(self):
        log = read("discovery.json", TRAINED)
        self.assertEqual(log["best"]["program"], self.program)
        self.assertEqual(self.program, self.c["certificate"]["emitted"])
        self.assertEqual(log["best"]["weights"], self.c["skill"]["weights"])
        self.assertTrue(all(run["best"] > run["trained"][0]["score"] for run in log["runs"]))
        self.assertEqual(Aperture.reopen(log["best"]["weights"]).emit(erase=True), FULL)

    def test_bad_bytes_and_resealed_lie(self):
        with self.assertRaisesRegex(ValueError, "Wrong external pin"):
            reopen(self.raw+b" ", PIN)
        skill = dict(self.c["skill"], program=self.program ^ 1)
        lie = encode(dict(self.c, skill=skill))
        with self.assertRaisesRegex(ValueError, "neural reproduction"):
            reopen(lie, digest(lie))

    def test_wrong_proof_or_proposal(self):
        src = (HOME/"Aperture.lean").read_text()
        with self.assertRaisesRegex(ValueError, "Unproved"):
            certify(src, self.program ^ 1)
        with self.assertRaisesRegex(ValueError, "Changed statements"):
            certify(src.replace("width x", "width y"), self.program)

    def test_incomplete_is_unknown(self):
        rows = [1, 2, 3, 4, 5, 6, 7]
        for r in (explore(rows, self.program, budget=8), explore(rows, FULL),
                  explore(rows, self.program, limit=1)):
            output = publish(r)
            self.assertEqual((output["complete"], output["status"], output["words"]),
                             (False, "unknown", []))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            explore([1]*17, self.program)

    def test_every_small_binary_survey(self):
        for n in range(1, 6):
            for rows in product((1, 2, 3), repeat=n):
                stable = [m for m in range(1, 1 << n) if not residual(rows, bits(m))]
                minimal = {m for m in stable if not any(v != m and v & m == v for v in stable)}
                result = explore(rows, self.program)
                self.assertTrue(result["complete"])
                self.assertEqual(set(result["family"]), minimal)

    def test_original_hard_pair(self):
        basis = [1 << j for j in range(12)]
        states = []
        for start in (4, 3):
            rows = basis+[sum(basis[:9]), sum(basis[start:])]
            states.append(explore(rows, self.program)["status"])
        self.assertEqual(states, ["absent", "witness"])

    def test_matched_comparisons(self):
        r = read("scores.json", SCORES)
        self.assertTrue(all(r["tests"].values()))
        self.assertEqual(r["controls"]["budget_matched"], 120)
        self.assertEqual(r["groups"]["stress"]["status"]["unknown"], 3)
        self.assertEqual(r["groups"]["core"]["recovered"], r["groups"]["core"]["expected"])
        self.assertEqual(len(read("revisit.json", RETURN)["resolved"]), 14)

    def test_chain_rejects_mutation(self):
        models = [mechanism_from_json(p) for p in FILES]
        self.assertEqual(assemble_domain_chain_proof(models).scope, "equation_witness")
        original = Path.read_bytes
        for name in ("aperture.holo", "Aperture.lean", "proposals.json", "learned.holo",
                     "scores.json", "evidence_compass_requery.json"):
            def changed(p):
                return original(p)+(b" " if p == HOME/name else b"")
            with self.subTest(name=name), patch.object(Path, "read_bytes", changed):
                with self.assertRaisesRegex(ValueError, "Changed Compass artifact"):
                    assemble_domain_chain_proof(models)


if __name__ == "__main__":
    unittest.main()
