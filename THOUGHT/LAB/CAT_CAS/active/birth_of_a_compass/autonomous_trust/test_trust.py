"""Stress the forecast lock, anonymous routing, score accounting and .holo boundary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from hashlib import sha256
import unittest

import numpy as np

from trust_source import HOME, digest, encode, read, rows
from audit_trust import incoming
from freeze_trust import POLICY, route
import memory_trust as m
from receiver import Recipient
from run_study import OBS, HANDOFF, SCORES
from run_trust import LOCK
from phase_code import alphabet
import continuation as c


class TrustTests(unittest.TestCase):
    def test_locks(self):
        for name, key in (("lock.json", LOCK), ("scores.json", SCORES),
                          ("observable.json", OBS), ("handoff.json", HANDOFF)):
            self.assertEqual(digest(name), key)

    def test_exchange_preserves_every_time_histogram(self):
        sent = rows("decisions.jsonl")[0]["broadcasts"]
        delivered = incoming(sent)
        self.assertEqual(delivered, route(sent))
        self.assertEqual(route(delivered), sent)
        x, y = (np.array(a).reshape(16, 2, 96) for a in (sent, delivered))
        self.assertTrue(np.array_equal(np.sort(x, axis=1), np.sort(y, axis=1)))
        self.assertGreater((x != y).sum(), 0)

    def test_updates_only_after_issue(self):
        words, ids = alphabet()
        r = Recipient(words.astype(float), np.eye(11, dtype=int), read(POLICY))
        x = np.zeros((32, len(ids)))
        x[2:, ids == 0] = .20
        _, first = r.act(x, 0)
        self.assertTrue(np.allclose(first[:3], .5))
        _, second = r.act(np.zeros_like(x), 0)
        self.assertGreater(second[0], .5)
        self.assertGreater(second[1], second[0])
        self.assertAlmostEqual(second[2], .5)
        self.assertAlmostEqual(second[0], m.project(m.evolve(m.UNIFORM, first[3])))
        with self.assertRaises(ValueError):
            r.act(np.zeros((40, len(ids))), 0)

    def test_pair_accounting(self):
        b = read("scores.json")["groups"]
        p = rows("pairs.jsonl")
        self.assertEqual(sum(x["correct"] for x in p), b["all"]["received_correct"])
        for a, data in b["all"]["arms"].items():
            self.assertEqual(data["numerator"], sum(x["gains"][a] for x in p))
            self.assertEqual(data["harmful"], sum(x["harm"][a] for x in p))
            for key in ("harmful", "numerator", "unchanged", "ties"):
                self.assertEqual(data[key], sum(b[k]["arms"][a][key] for k in ("connected", "swapped")))
        for x in p:
            g = x["gains"]
            self.assertGreater(g["online"], g["half"])
            self.assertEqual(g["online"] < g["equal"], x["starts_swapped"])

    def test_exact_witness(self):
        a, b = m.counterexample()
        self.assertEqual(a["mean"], b["mean"])
        self.assertNotEqual(a["after_three"], b["after_three"])
        self.assertEqual([a, b], read("handoff.json")["witness"])

    def test_tampering_and_resealing(self):
        raw = (HOME/"trust.holo").read_bytes()
        key = read("handoff.json")["hashes"]["trust.holo"]
        w = m.restore(raw, key)
        self.assertEqual(w.shape, (21,))
        obj = read("trust.holo")
        obj["geometry"]["coordinates"].reverse()
        with self.assertRaisesRegex(ValueError, "Bad envelope"):
            m.restore(encode(obj), key)
        forged = encode(m.hs.seal_holo_object(obj))
        with self.assertRaisesRegex(ValueError, "external pin"):
            m.restore(forged, key)
        with self.assertRaisesRegex(ValueError, "Bad step"):
            m.restore(forged, sha256(forged).hexdigest())

    def test_reject_extra_fields_even_with_new_digest(self):
        for field in ("cached_answer", "switch_flag", "target"):
            obj = read("trust.holo")
            obj["geometry"][field] = 0
            raw = encode(m.hs.seal_holo_object(obj))
            with self.assertRaises(ValueError):
                m.restore(raw, sha256(raw).hexdigest())

    def test_no_nonpositive_evidence(self):
        for r in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                m.evolve(m.UNIFORM, r)

    def test_uninformative_evidence(self):
        ratios = [c.F(1)]*19
        with self.assertRaisesRegex(ValueError, "Uninformative"):
            c.recover(c.responses(c.U, ratios), ratios)

    def test_short_projection_is_ambiguous(self):
        ratios = [c.F(3)]*19
        a, b = (c.responses(c.parity(i), ratios) for i in (0, 1))
        self.assertEqual(a[:-1], b[:-1])
        self.assertNotEqual(a[-1], b[-1])
        self.assertEqual([round(float(x), 12) for x in a], [round(float(x), 12) for x in b])
        with self.assertRaisesRegex(ValueError, "twenty priors"):
            c.recover(a[:-1], ratios[:-1])
        self.assertEqual(c.recover(a, ratios), c.parity(0))


if __name__ == "__main__":
    unittest.main()
