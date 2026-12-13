"""Controls for selecting a probe without reading its answer or the true map."""
import json
from math import log2
import unittest
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import decision_probe as probe
else:
    import decision_probe as probe


class SelectionTests(unittest.TestCase):
    def test_collision_scores_against_literal_pairs(self):
        # Two groups of buyers and waiters with overlapping predictions.
        masks = [0b01111, 0b10101, 0b10010]
        for live in range(1, 32):
            for buy in range(32):
                ids = [i for i in range(5) if live >> i & 1]
                cross = total = 0
                for x in ids:
                    for y in ids:
                        overlap = sum((m >> x & 1) * (m >> y & 1) for m in masks)
                        total += overlap
                        if (buy >> x & 1) and not (buy >> y & 1):
                            cross += overlap
                self.assertEqual(probe.score(live, buy, masks), (cross, total))

    def test_buy_split_can_outweigh_geometry(self):
        groups = [(0b0011, 0b1100), (0b0001, 0b1110)]
        # Isolate the single buyer versus balancing the population in half.
        for arm, expected in (("first", 0), ("geometry", 0), ("action", 1)):
            self.assertEqual(probe.choose(arm, [0, 1], 15, 1, groups), expected)
        self.assertEqual(probe.choose("action", [1, 0], 15, 1, groups[::-1]), 0)

    def test_paid_read_is_after_prediction_and_stops_at_agreement(self):
        calls = []

        class Reader:
            def __init__(self, public):
                self.alive, self.buy, self.record, self.step = 3, 1, {}, 0

            def predict(self, u, z):
                calls.append(("predict", u, z))

            def see(self, v):
                self.step += 1
                self.record["move"] = [1, True, 2]
                calls.append(("see", v))

        def answer(t, u):
            calls.append(("pay", t, u))
            return 4

        result, paid, _ = probe.run_arm(SimpleNamespace(packed=int), SimpleNamespace(Reader=Reader),
                                       {}, "first", [([3, 5], 1)] * 2, answer, [])
        self.assertEqual(calls, [("predict", 3, 1), ("pay", 0, 3), ("see", 4)])
        self.assertEqual((result, paid), ([1, True, 2], 1))

    def test_oracle_and_noisy_receipts(self):
        data = json.loads(probe.RECEIPT.read_bytes())
        self.assertEqual([r["seed"] for r in data["runs"]], list(probe.SEEDS))
        self.assertEqual(data["inputs"], probe.PINS)
        for arm in probe.ARMS:
            for k, v in data["aggregate"][arm].items():
                self.assertEqual(v, sum(row["noisy"][arm][k] for row in data["runs"]))
        for rec in data["oracle"].values():
            self.assertEqual(sum(rec["counts"].values()), data["cases"])
            self.assertEqual(sum(int(k)*v for k, v in rec["counts"].items()), rec["paid"])

    def test_reachable_local_scores_against_direct_group_sums(self):
        _, wagers = probe.frozen()
        flags, charts, _ = wagers.neighborhoods()
        lookup, _ = wagers.weights()
        ratios = set()
        tested = 0
        for ids in charts:
            ix = np.unique(ids)
            # Enumerate only patterns possible at this first symbol.
            local = flags[ix].astype(np.int32)
            for mode, (high, low) in enumerate(((1, 9), (15, 1))):
                q = np.where(local, high, low)
                for slot in range(11):
                    groups = local == local[:, slot, None]
                    num = q[:, slot, None] * groups.sum(axis=1)
                    den = q @ groups.T
                    expected = np.floor(4096 * np.log2(num / den)).astype(np.int32)
                    actual = lookup[mode, :, slot, :][np.ix_(ix, ix)]
                    np.testing.assert_array_equal(expected, actual)
                    tested += expected.size
                    # Certify the suggested float floors independently using integers.
                    for code in np.unique(num * 128 + den):
                        ratios.add(divmod(int(code), 128))
        for a, b in ratios:
            k = int(np.floor(4096 * log2(a / b)))
            x = a**4096 << max(0, -k)
            y = b**4096 << max(0, k)
            self.assertTrue(y <= x < 2*y)
        self.assertEqual(tested, 9231288)
        self.assertEqual(len({wagers.lower(a, b) for a, b in ratios}), 25)
