"""Force rejection of invalid interventions, memory edits and unsupported claims.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from copy import deepcopy
from random import Random
import unittest

from geometry import (FAMILY, POLICY, export_memory, import_memory, import_policy, inspect_episode,
                      inspect_trust, schema)
from ledger import HERE, add_reading, check, decode, digest, filehash, ident, legal, pack, residual
from loop import cases, Gate, training
from panel import Panel
from pointer import Pointer, scores
from reader import POLICY_PIN, prioritize
from verifier import (description, effect, exhaustive, kernel, shifts, source, statement,
                      verify_repair_preserves_lock)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = decode((HERE/"decisions.json").read_bytes())
        cls.audit = cls.rec["modes"]["learned"]
        cls.raw = (HERE/"retained.holo").read_bytes()
        cls.episodes = import_memory(cls.raw, cls.audit["final"])
        cls.states = list(map(inspect_episode, cls.episodes))
        cls.index = next(i for i, e in enumerate(cls.states) if len(e["instruments"]) >= 2)

    def test_policy_round_trip(self):
        training()
        raw = (HERE/"pointer.holo").read_bytes()
        model = import_policy(raw, POLICY_PIN)
        self.assertEqual(scores(model), training()["table"])
        self.assertGreater(len(set(scores(model))), 1)
        self.assertEqual(len(set(scores(model, True))), 1)
        with self.assertRaisesRegex(ValueError, "producer"):
            import_policy(self.raw, self.audit["final"])
        self.assertTrue(inspect_trust((HERE.parent/"autonomous_trust/trust.holo").read_bytes())["passed"])

    def test_no_shape_confusion(self):
        data = decode((HERE/"pointer.holo").read_bytes())["geometry"]["coordinates"]
        key = next(iter(data))
        with self.assertRaisesRegex(ValueError, "Weight size"):
            Pointer.load({**data, key: data[key]+"00"})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            Pointer.load({**data, "answer": "00"})

    def test_pinned_and_resealed_substitution(self):
        obj = decode(self.raw)
        state = obj["geometry"]["coordinates"][self.index]
        state["relation"]["labels"] = state["observations"]["survey"]["public"]
        raw = pack(schema.seal_holo_object(obj))
        with self.assertRaisesRegex(ValueError, "external pin"):
            import_memory(raw, self.audit["final"])
        with self.assertRaisesRegex(ValueError, "Unreplayable family"):
            import_memory(raw, digest(raw))

    def test_forbidden_and_extra_payloads(self):
        ep = deepcopy(self.episodes[0])
        ep["survey"]["oracle"] = 2
        with self.assertRaisesRegex(ValueError, "calibration"):
            export_memory([ep])
        obj = decode(self.raw)
        obj["geometry"]["cached_answer"] = 2
        raw = pack(schema.seal_holo_object(obj))
        with self.assertRaisesRegex(ValueError, "Invalid .holo"):
            import_memory(raw, digest(raw))

    def test_legal_words(self):
        for w in ([], [1, 1], [0, 9], [True], [2, -1], list(range(9))):
            with self.assertRaises(ValueError):
                legal(w, 9)

    def test_calibration_contains_no_signal_term(self):
        a = Panel(6, 55, 2)
        b = Panel(6, 55, 2)
        b.wires = [(m ^ 15, n) for m, n in b.wires]
        self.assertEqual(a.survey(), b.survey())

    def test_missing_inverse_and_forged_reading(self):
        i = self.index
        device = Panel(**cases()[i])
        trial = next(t for t in self.episodes[i]["trials"] if t["proof"])
        with self.assertRaisesRegex(ValueError, "Inverse failed"):
            exhaustive(device, [], trial["word"], trial["bits"], omit=True)
        with self.assertRaisesRegex(ValueError, "splice"):
            exhaustive(device, [], trial["word"], trial["bits"] ^ 1)
        with self.assertRaisesRegex(ValueError, "refinement"):
            exhaustive(device, [trial["word"]], trial["word"], trial["bits"])

    def test_bad_symbolic_claim_rejected_by_lean(self):
        device = Panel(**cases()[self.index])
        p = description(device)
        ok = statement(p, [], self.states[self.index]["instruments"][0])
        bad = statement(p, [], [0])
        self.assertFalse(verify_repair_preserves_lock(source([ok]), source([bad]))[0])
        with self.assertRaisesRegex(ValueError, "Proof rejected"):
            kernel([bad])

    def test_no_promotion_after_fault(self):
        device = Panel(**cases()[self.index])
        ep = dict(survey=device.survey(), trials=[])
        trial = dict(word=[0], bits=1, proof=None)
        gate = Gate()
        with self.assertRaises(ValueError):
            gate.install([(device, ep, trial)])
        self.assertFalse(gate.installed or ep["trials"] or trial["proof"])

    def test_sealed_obstructions_and_successors(self):
        for ep, state, args in zip(self.episodes, self.states, cases(), strict=True):
            if args["sealed"]:
                self.assertFalse(state["instruments"])
                self.assertTrue(shifts(description(Panel(**args)), []))
            if state["untested_dimension"]:
                self.assertNotEqual(state["status"], "span exhausted")
        self.assertGreater(sum(self.audit["reorders"]), 0)

    def test_held_out_and_cost(self):
        s = decode((HERE/"results.json").read_bytes())["scores"]
        for mode in s.values():
            self.assertEqual(mode["open"]["false_splits"], 0)
            self.assertEqual(mode["sealed"]["split"], 0)
            self.assertEqual(mode["open"]["copies"], 96)
        a = s["learned"]["open"]
        self.assertGreater(a["split"], s["matched"]["open"]["split"])
        self.assertGreater(a["split"], a["latest_only"])
        self.assertEqual(s["learned"]["cost"]["acquisition"], s["matched"]["cost"]["acquisition"])


if __name__ == "__main__":
    unittest.main()
