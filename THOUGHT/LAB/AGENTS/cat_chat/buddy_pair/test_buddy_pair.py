"""Offline unit tests for two-Buddy NEO3000 PoC (buddy_pair)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from THOUGHT.LAB.AGENTS.cat_chat.buddy_pair.pair_models import (  # noqa: E402
    CAP_BYTES,
    J_DIM,
    PairedEigenBuddies,
    cap_j_vector,
    q16_tapes,
    raw_bytes_to_vec,
    tape_sha256_q16,
)
from THOUGHT.LAB.AGENTS.cat_chat.buddy_pair.real_incidents import load_op222_cmake_readonly  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


class TestBuddyPair(unittest.TestCase):
    def test_channel_cap_and_phase_write_read_parity(self) -> None:
        torch.manual_seed(7)
        m = PairedEigenBuddies(CFG)
        m.eval()
        d = m.d_total
        wa = q16_tapes(2, d, 32.0, seed=1)
        wb = q16_tapes(2, d, 32.0, seed=2)
        fa = torch.randn(2, 6, dtype=torch.float64)
        al = torch.tensor([1.0, 0.0], dtype=torch.float64)
        ar = torch.tensor([0.0, 1.0], dtype=torch.float64)

        with torch.no_grad():
            full = m.forward_train(wa, wb, fa, al, ar, run_uncompute=True)
            msg = full["msg"]
            self.assertEqual(msg.shape, (2, J_DIM))
            self.assertEqual(msg.shape[-1] * 8, CAP_BYTES)
            cap_j_vector(msg)
            # Phase-1 write + Phase-2 read (no replay!) matches flat 2-step catalytic_2pass bit-for-bit!
            w1_b, w2_b, _ = m.phase1_write_b(wb, al, msg)
            logits_2step = m.phase2_read_b(w1_b, w2_b, ar)
            self.assertTrue(torch.equal(logits_2step, full["logits"]))
            # Exact 0.0 Q16 restore on 8x OOD tapes.
            self.assertEqual(float((full["res_a"]["w_rec2"] - wa).abs().max().item()), 0.0)
            self.assertEqual(float((full["res_b"]["w_rec2"] - wb).abs().max().item()), 0.0)
            self.assertEqual(tape_sha256_q16(full["res_a"]["w_rec2"]), tape_sha256_q16(wa))
            self.assertEqual(tape_sha256_q16(full["res_b"]["w_rec2"]), tape_sha256_q16(wb))

    def test_raw_bytes_cap(self) -> None:
        v = raw_bytes_to_vec(b"A" * 1000)
        self.assertEqual(v.shape, (CAP_BYTES,))
        self.assertTrue((v > 0).all())

    def test_op222_readonly_evidence_loads(self) -> None:
        info = load_op222_cmake_readonly()
        self.assertTrue(info["available"])
        self.assertEqual(info["n_faults"], 4)


if __name__ == "__main__":
    unittest.main()
