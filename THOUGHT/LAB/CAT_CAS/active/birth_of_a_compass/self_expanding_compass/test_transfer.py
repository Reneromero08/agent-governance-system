"""Exercise the stored policy, coordinate repair and verified restart.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
import unittest

from frames import search, sparse
from geometry import import_memory, inspect_episode
from ledger import HERE, decode, residual
from live import restore, status
from reframe import cycle, device
from relearn import MEMORY, examples

RELAY = "4eedfef9bbf55997b91a4c1399b0243ed272fdca430cade27a105c4086fa9cd0"
NEXT = "8cfca16f1bc48ce31f13d4a027a8ed64925763121b22b48b474fda388a5da9c8"


class Transfer(unittest.TestCase):
    def test_only_carried_lessons(self):
        raw = (HERE/"retained.holo").read_bytes()
        student = decode((HERE/"student.json").read_bytes())
        x, y, fingerprint = examples(raw)
        self.assertEqual((len(x), len(y), student["sensor_trials"]), (2592, 2592, 0))
        self.assertEqual(fingerprint, student["training_digest"])
        with self.assertRaises(ValueError):
            examples(raw+b" ")

    def test_alarm_is_selective_on_earlier_panels(self):
        # Retrospective diagnostic only. This bank taught the second reader.
        episodes = import_memory((HERE/"retained.holo").read_bytes(), MEMORY)
        student = decode((HERE/"student.json").read_bytes())["learned"]
        alarms = 0
        for i, ep in enumerate(episodes):
            obs = ep["survey"]
            q, info = search(student, i, obs)
            alarms += info["alarm"]
            self.assertEqual(info["enumerated"] > 0, info["alarm"])
            if not info["alarm"]:
                self.assertEqual((q, info), search(student, i, obs, False))
        self.assertEqual((alarms, len(episodes)), (3, 36))

    def test_all_button_subsets_preserve_cancellation(self):
        d = device(dict(size=7, seed=1913100, public_bits=1, sealed=False))
        obs = d.survey()
        new, work = sparse(obs)
        self.assertEqual(work, 63)
        self.assertNotEqual(obs["response"], new["response"])
        for mask in range(1 << len(d.wires)):
            word = [j for j in range(len(d.wires)) if mask >> j & 1]
            self.assertEqual(bool(residual(obs["response"], word)),
                             bool(residual(new["response"], word)))

    def test_reject_unbound_restart(self):
        with self.assertRaisesRegex(ValueError, "Incorrect receipt pin"):
            restore("relay", NEXT)
        with self.assertRaisesRegex(ValueError, "session name"):
            restore("../relay", RELAY)

    def test_replay_across_restart(self):
        d, ep, gate, m = restore("relay", RELAY)
        self.assertEqual(status(ep), "4 classes, 13 unresolved pilot pairs")
        self.assertEqual(d.receipt()["shots"], 0)
        while m["queue"] and inspect_episode(ep)["status"] == "continue":
            cycle([d], [ep], [m["queue"]], gate)
        self.assertEqual(status(ep), "8 classes, 4 unresolved pilot pairs")
        self.assertEqual(inspect_episode(ep)["status"], "span exhausted")
        gate.complete([d], [ep])
        m["charges"].append(d.receipt())
        _, saved, verified, previous = restore("continuation", NEXT)
        self.assertEqual((ep, gate.receipt(), m), (saved, verified.receipt(), previous))
        self.assertEqual(sum(x["shots"] for x in m["charges"]), 276)

    def test_sealed_and_budget_limits(self):
        results = decode((HERE/"frame_results.json").read_bytes())["scores"]
        s = results["student"]
        self.assertEqual(s["sealed"]["installed"], 0)
        self.assertEqual(s["sealed"]["terminal"], {"span exhausted": 12})
        self.assertEqual(s["open"]["terminal"]["proposal queue spent"], 2)
        self.assertEqual(s["open"]["false_splits"]+s["sealed"]["false_splits"], 0)
        self.assertEqual([results[k]["open"]["split"] for k in ("fixed", "student", "algebra")],
                         [252, 976, 984])


if __name__ == "__main__":
    unittest.main()
