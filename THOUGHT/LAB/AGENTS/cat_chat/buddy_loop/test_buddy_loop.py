"""Offline unit tests for Buddy-only CAT_CHAT loop (criteria 1..7 + interface parity)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
CATOS_PY = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "neon_compass_aids" / "catos" / "v4" / "python"
for _p in (str(LAB_ROOT), str(CATOS_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.holo.container import HoloIntegrityError  # noqa: E402
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402
from THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.models import (  # noqa: E402
    build_eigen_buddy,
    create_and_seed_vault,
    run_buddy_episode_live,
    tape_sha256_q16,
)
from THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.task import (  # noqa: E402
    compact_solver,
    encode_late_obs_vector,
    encode_query_vector,
    export_neo_compatible_manifest,
    flatten_episodes,
    generate_pairs,
    make_dirty_tapes,
    run_probe,
)

CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


class TestBuddyLoop(unittest.TestCase):
    def test_matched_pairs_and_compact_solver(self) -> None:
        pairs = generate_pairs(16, seed=55, split_prefix="ut")
        for p in pairs:
            ea, eb = p["members"]
            self.assertEqual(ea["p_star"], eb["p_star"])
            self.assertEqual(ea["obs_star"], eb["obs_star"])
            self.assertTrue(np.array_equal(ea["x_late_oracle"], eb["x_late_oracle"]))
            self.assertNotEqual(ea["expected_action_idx"], eb["expected_action_idx"])
            for ep in (ea, eb):
                cp, ca = compact_solver(ep)
                self.assertEqual(cp, ep["expected_probe_idx"])
                self.assertEqual(ca, ep["expected_action_idx"])
                # Uninformative probes return constant reading regardless of true cause.
                for pr in range(3):
                    r = run_probe(ep, pr)
                    self.assertIn(r, (-1, 1))
        manifest = export_neo_compatible_manifest(pairs)
        self.assertEqual(len(manifest), 16)
        self.assertIn("brief_text", manifest[0]["members"][0])
        self.assertIn("late_text", manifest[0]["members"][0])
        self.assertIn("cue_text", manifest[0]["members"][0])

    def test_nested_branch_matches_catalytic_2pass_bitwise(self) -> None:
        torch.manual_seed(11)
        model = build_eigen_buddy(CFG)
        model.eval()
        ep = flatten_episodes(generate_pairs(1, seed=7, split_prefix="bw"))[0]
        w0 = torch.from_numpy(make_dirty_tapes(1, model.d_total, scale=32.0, seed=13))
        xb = torch.from_numpy(ep["x_brief"]).unsqueeze(0)
        xl = torch.from_numpy(encode_late_obs_vector(ep["p_star"], ep["obs_star"])).unsqueeze(0)
        xq = torch.from_numpy(encode_query_vector(ep["p_star"])).unsqueeze(0)

        with torch.no_grad():
            ref_q = model.catalytic_2pass(w0, torch.cat([xb, xq], dim=1), run_uncompute=True)
            ref_l = model.catalytic_2pass(w0, torch.cat([xb, xl], dim=1), run_uncompute=True)

        with model.borrow_tape(w0.clone(), verify_sha=True) as tape:
            with tape.branch(xb):
                with tape.branch(xq) as oq:
                    self.assertTrue(torch.equal(oq["logits"], ref_q["logits"]))
                with tape.branch(xl) as ol:
                    self.assertTrue(torch.equal(ol["logits"], ref_l["logits"]))
            post_sha = tape_sha256_q16(tape.w_live, model.quant_scale)
            self.assertEqual(post_sha, tape_sha256_q16(w0, model.quant_scale))
            self.assertEqual(tape.telemetry()["max_restore_err"], 0.0)
            self.assertEqual(tape.telemetry()["max_depth_reached"], 2)

    def test_live_episode_and_skip_uncompute_kill(self) -> None:
        torch.manual_seed(21)
        model = build_eigen_buddy(CFG)
        ep = flatten_episodes(generate_pairs(1, seed=22, split_prefix="lv"))[0]
        w0 = torch.from_numpy(make_dirty_tapes(1, model.d_total, scale=32.0, seed=23))
        rec = run_buddy_episode_live(model, ep, w0)
        self.assertTrue(rec["sha256_match"])
        self.assertEqual(rec["restore_err"], 0.0)
        self.assertEqual(rec["telemetry"]["max_depth_reached"], 2)
        self.assertEqual(rec["telemetry"]["n_nested_branches"], 5)

        kill = run_buddy_episode_live(model, ep, w0, skip_uncompute_kill=True)
        self.assertFalse(kill["sha256_match"])
        self.assertGreater(kill["restore_err"], 0.0)

    def test_nested_exception_unwinds_cleanly(self) -> None:
        torch.manual_seed(31)
        model = build_eigen_buddy(CFG)
        ep = flatten_episodes(generate_pairs(1, seed=32, split_prefix="ex"))[0]
        w0 = torch.from_numpy(make_dirty_tapes(1, model.d_total, scale=32.0, seed=33))
        xb = torch.from_numpy(ep["x_brief"]).unsqueeze(0)
        xq = torch.from_numpy(encode_query_vector(0)).unsqueeze(0)
        pre_sha = tape_sha256_q16(w0, model.quant_scale)
        with model.borrow_tape(w0.clone(), verify_sha=True) as tape:
            with self.assertRaises(RuntimeError):
                with tape.branch(xb):
                    with tape.branch(xq):
                        raise RuntimeError("simulated mid-branch abort")
            self.assertEqual(tape_sha256_q16(tape.w_live, model.quant_scale), pre_sha)
            self.assertEqual(tape.telemetry()["current_depth"], 0)
            self.assertEqual(tape.telemetry()["max_restore_err"], 0.0)

    def test_hfs5_vault_tamper_and_fail_closed_promote(self) -> None:
        torch.manual_seed(41)
        model = build_eigen_buddy(CFG)
        nonce = b"\x11" * 16
        import os
        scratch_dir = os.environ.get("TMPDIR") or None
        with tempfile.TemporaryDirectory(dir=scratch_dir) as td:
            hp = Path(td) / "test_brain.holo"
            vault, p0 = create_and_seed_vault(hp, "grp", nonce, model, 0.80, 0.0)
            self.assertTrue(p0["promoted"])

            # Fail-closed rejections.
            bad_restore = vault.try_promote(model, new_val_score=1.0, ood_restore_err=1e-4, note="poison")
            self.assertFalse(bad_restore["promoted"])
            self.assertEqual(bad_restore["reason"], "restore_failed")
            bad_score = vault.try_promote(model, new_val_score=0.50, ood_restore_err=0.0, note="regress")
            self.assertFalse(bad_score["promoted"])
            self.assertEqual(bad_score["reason"], "validation_regression")

            # 1-byte tamper inside a real committed tensor payload rejected on cold mount.
            from EIGEN_HOLO.holo.container import HoloDriveV5
            drv, _ = HoloDriveV5.mount(hp, master_nonce=nonce, full_audit=True)
            tname = next(iter(drv.tensors))
            ext = drv.export_extent(tname, verify=True)
            tamper_off = int(ext.file_offset)
            drv.close()
            raw = bytearray(hp.read_bytes())
            raw[tamper_off] ^= 0xFF
            tp = Path(td) / "tampered.holo"
            tp.write_bytes(bytes(raw))
            with self.assertRaises(HoloIntegrityError):
                CatOSHoloV5Vault(tp, "grp", nonce).cold_mount_into(build_eigen_buddy(CFG), full_audit=True)


if __name__ == "__main__":
    unittest.main()
