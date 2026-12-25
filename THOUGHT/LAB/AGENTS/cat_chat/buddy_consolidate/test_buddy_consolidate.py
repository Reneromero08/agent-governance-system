"""Offline Zero-PyTorch unit tests for buddy_consolidate (Milestones 4-5)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from THOUGHT.LAB.AGENTS.cat_chat.buddy_consolidate.incidents import (  # noqa: E402
    build_walsh_basis,
    evaluate_shortcut_controls,
    true_multifactor_label,
)
from THOUGHT.LAB.AGENTS.cat_chat.buddy_consolidate.swarm_v5 import (  # noqa: E402
    catalytic_q16_sl2_roundtrip,
    run_milestone5_jspace_transfer,
)

CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


class TestBuddyConsolidate(unittest.TestCase):
    def test_zero_torch_in_sys_modules(self) -> None:
        self.assertNotIn("torch", sys.modules)

    def test_1factor_and_2factor_shortcuts_defeated(self) -> None:
        bits = np.indices((2,) * 8, dtype=np.int64).reshape(8, -1).T
        phi, orders, _ = build_walsh_basis(bits, max_order=4)
        y = true_multifactor_label(bits)
        rng = np.random.default_rng(1)
        perm = rng.permutation(256)
        sc = evaluate_shortcut_controls(phi, bits, orders, y, perm[:128], perm[128:])
        self.assertLessEqual(sc["best_1factor_rule"]["heldout_acc"], 0.65)
        self.assertLessEqual(sc["pairwise_2factor_logreg"]["heldout_acc"], 0.65)
        self.assertEqual(sc["uncapped_oracle_ceiling_3_4factor"]["heldout_acc"], 1.0)

    def test_q16_sl2_exact_restore_and_kill(self) -> None:
        rng = np.random.default_rng(42)
        w0 = np.round(rng.uniform(-32.0, 32.0, size=(32,)) * 65536.0) / 65536.0
        key = rng.uniform(-2.0, 2.0, size=(16,))
        rec, err = catalytic_q16_sl2_roundtrip(w0, key, skip_uncompute=False)
        self.assertEqual(err, 0.0)
        self.assertTrue(np.array_equal(rec, w0))
        dirty, kerr = catalytic_q16_sl2_roundtrip(w0, key, skip_uncompute=True)
        self.assertGreater(kerr, 0.0)
        self.assertFalse(np.array_equal(dirty, w0))

    def test_procrustes_jspace_transfer_beats_unaligned_and_random(self) -> None:
        bits = np.indices((2,) * 8, dtype=np.int64).reshape(8, -1).T
        y = true_multifactor_label(bits)
        rng = np.random.default_rng(20261225)
        perm = rng.permutation(256)
        res = run_milestone5_jspace_transfer(bits, y, np.sort(perm[:128]), np.sort(perm[128:]), seed=9401, cfg=CFG)
        self.assertGreaterEqual(res["frozen_jspace_aligned_acc"], 0.85)
        self.assertGreater(res["frozen_jspace_aligned_acc"], res["unaligned_jspace_acc"] + 0.15)
        self.assertGreater(res["frozen_jspace_aligned_acc"], res["random_orthogonal_acc"] + 0.15)
        self.assertGreater(res["swap_flip_rate"], 0.70)
        self.assertEqual(res["restore_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
