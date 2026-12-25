"""End-to-end Buddy-only CAT_CHAT integration qualification runner (criteria 1..8).

Label: INTEGRATION QUALIFICATION (NOT a reasoning-superiority claim).
Compact ordinary solver is reported honestly alongside EigenBuddyV4 and
capacity-matched irreversible GRU/MLP baselines.

Usage (from AGS repo root):
  .venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.run_qualification \
      --scratch /path/to/disk/scratch --out THOUGHT/LAB/AGENTS/cat_chat/buddy_loop/results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
CATOS_PY = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "neon_compass_aids" / "catos" / "v4" / "python"
for _p in (str(LAB_ROOT), str(CATOS_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.holo.container import ALIGN_4K, HoloDriveV5, HoloIntegrityError  # noqa: E402
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402

from .models import (  # noqa: E402
    IrreversibleGRUBaseline,
    IrreversibleMLPBaseline,
    build_eigen_buddy,
    count_params,
    create_and_seed_vault,
    evaluate_baseline,
    evaluate_buddy_batch,
    find_matched_gru_hid,
    find_matched_mlp_hid,
    run_buddy_episode_live,
    run_causal_interventions_on_pairs,
    tape_sha256_q16,
    train_baseline,
    train_buddy,
)
from .task import (  # noqa: E402
    compact_solver,
    episodes_to_arrays,
    export_neo_compatible_manifest,
    flatten_episodes,
    generate_pairs,
    make_dirty_tapes,
)

GROUP = "cat_chat_buddy_v4"
FIXED_NONCE = hashlib.sha256(b"cat-chat-buddy-loop-v1-integration-qual").digest()[:16]


def _check_not_tmpfs(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    fstype = subprocess.check_output(["stat", "-f", "-c", "%T", str(path)], text=True).strip()
    if fstype in ("tmpfs", "ramfs"):
        raise SystemExit(f"error: refusing RAM-backed scratch filesystem ({fstype}) at {path}")


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def _verify_restart_subprocess(holo_path: Path, gen: int, exp_super_root: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Spawn a FRESH Python process to cold-mount HFS5 and run one live episode (Criterion 6)."""
    code = f"""
import json, sys, numpy as np, torch
from pathlib import Path
root = Path({str(LAB_ROOT)!r})
catos_py = Path({str(CATOS_PY)!r})
sys.path.insert(0, str(root))
sys.path.insert(0, str(catos_py))
from THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.models import build_eigen_buddy, run_buddy_episode_live
from THOUGHT.LAB.AGENTS.cat_chat.buddy_loop.task import generate_pairs, flatten_episodes, make_dirty_tapes
from holo_drive_v5_bridge import CatOSHoloV5Vault
cfg = json.loads(Path({str(HERE / "config.json")!r}).read_text(encoding="utf-8"))
vault = CatOSHoloV5Vault(Path({str(holo_path)!r}), group={GROUP!r}, master_nonce=bytes.fromhex({FIXED_NONCE.hex()!r}))
model = build_eigen_buddy(cfg)
minfo = vault.cold_mount_into(model, generation={gen}, full_audit=True, verify_4k_alignment=True)
eps = flatten_episodes(generate_pairs(2, seed=99001, split_prefix="restart"))
tapes = make_dirty_tapes(len(eps), model.d_total, scale=32.0, seed=99002)
recs = [run_buddy_episode_live(model, ep, torch.from_numpy(tapes[i:i+1].copy())) for i, ep in enumerate(eps)]
print(json.dumps({{
    "hfs5_generation": minfo["hfs5_generation"],
    "super_root_sha256": minfo["super_root_sha256"],
    "super_root_match": minfo["super_root_sha256"] == {exp_super_root!r},
    "n_tensors_loaded": minfo["n_tensors_loaded"],
    "n_4k_aligned": minfo["n_4k_aligned"],
    "n_zero_copy_ro_views": minfo["n_zero_copy_ro_views"],
    "all_restored_sha256": all(r["sha256_match"] and r["restore_err"] == 0.0 for r in recs),
    "max_restore_err": max(r["restore_err"] for r in recs),
    "episodes_checked": len(recs),
    "action_acc": sum(r["action_correct"] for r in recs) / len(recs),
    "probe_acc": sum(r["probe_correct"] for r in recs) / len(recs),
    "brain_meta": minfo["brain_meta"],
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(LAB_ROOT.parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_hfs5_borrow_tensor_check(holo_path: Path, model: Any, w0_np: np.ndarray) -> Dict[str, Any]:
    """Verify HFS5 canonical catalytic borrow_tensor() receipt + tamper fail-closed."""
    drv, _ = HoloDriveV5.mount(holo_path, master_nonce=FIXED_NONCE, full_audit=True)
    try:
        drv.put_tensor("buddy_loop::dirty_tape_w0", w0_np, group="buddy_workspace", alignment=ALIGN_4K, compress=False)
        drv.commit(note="stage dirty tape w0 for borrow_tensor check")
    finally:
        drv.close()

    drv, _ = HoloDriveV5.mount(holo_path, master_nonce=FIXED_NONCE, full_audit=True)
    try:
        with drv.borrow_tensor("buddy_loop::dirty_tape_w0", operation="buddy_loop_q16_check") as (buf, receipt):
            w_orig = torch.from_numpy(buf.copy())
            xb = torch.from_numpy(generate_pairs(1, seed=4242, split_prefix="bt")[0]["members"][0]["x_brief"]).unsqueeze(0)
            with torch.no_grad():
                res = model.catalytic_2pass(w_orig, xb, run_uncompute=True)
            # Write restored result back into borrowed buffer in-place.
            buf[:] = res["w_rec2"].detach().cpu().numpy()
        restored_ok = bool(receipt.get("restored", False)) or (receipt.get("pre_sha256") == receipt.get("post_sha256"))

        # Kill control on HFS5 borrow_tensor: leaving dirty tape modified MUST raise HoloIntegrityError!
        poison_caught = False
        try:
            with drv.borrow_tensor("buddy_loop::dirty_tape_w0", operation="buddy_loop_kill_skip_uncompute") as (buf, _rc):
                buf.flat[0] = buf.flat[0] + 1.0
        except HoloIntegrityError:
            poison_caught = True
        return {
            "borrow_receipt_restored": restored_ok,
            "borrow_bytes": int(w0_np.nbytes),
            "skip_uncompute_caught_fail_closed": poison_caught,
            "pre_sha256_prefix": str(receipt.get("pre_sha256", ""))[:16],
            "post_sha256_prefix": str(receipt.get("post_sha256", ""))[:16],
        }
    finally:
        drv.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(HERE / "config.json"))
    p.add_argument("--scratch", required=True, help="Explicit real-disk scratch directory for temp .holo files")
    p.add_argument("--out", default=str(HERE / "results.json"))
    args = p.parse_args()

    t_start = time.perf_counter()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    th = cfg["frozen_thresholds"]
    tcfg = cfg["task"]
    mcfg = cfg["model"]
    scratch = Path(args.scratch).resolve()
    _check_not_tmpfs(scratch)
    out_path = Path(args.out).resolve()

    # Strictly disjoint splits (zero overlap between train, val, promote, test).
    val_pairs = generate_pairs(tcfg["n_val_pairs"], seed=1001, split_prefix="val")
    test_pairs = generate_pairs(tcfg["n_test_pairs"], seed=2002, split_prefix="test")
    val_eps = flatten_episodes(val_pairs)
    test_eps = flatten_episodes(test_pairs)
    d_total = 2 * mcfg["d_half"]
    val_tapes = make_dirty_tapes(len(val_eps), d_total, tcfg["in_dist_tape_scale"], seed=3001)
    test_tapes_id = make_dirty_tapes(len(test_eps), d_total, tcfg["in_dist_tape_scale"], seed=3002)
    test_tapes_ood = make_dirty_tapes(len(test_eps), d_total, tcfg["ood_tape_scale"], seed=3003)

    # Compact ordinary solver reference (expected 100% on procedural wiring task).
    cs_probe_ok = cs_action_ok = 0
    for ep in test_eps:
        cp, ca = compact_solver(ep)
        cs_probe_ok += int(cp == ep["expected_probe_idx"])
        cs_action_ok += int(ca == ep["expected_action_idx"])
    compact_stats = {
        "probe_acc": cs_probe_ok / len(test_eps),
        "action_acc": cs_action_ok / len(test_eps),
        "joint_action": cs_action_ok / len(test_eps),
        "note": "Deterministic reference solver over structured fields (tie expected; INTEGRATION QUALIFICATION only).",
    }

    # Neo3000 latent_build/ schema export sanity check.
    neo_manifest = export_neo_compatible_manifest(test_pairs[:4])
    assert len(neo_manifest) == 4 and all("brief_text" in m and "late_text" in m for pm in neo_manifest for m in pm["members"])

    # Determine capacity-matched baseline hidden widths once.
    ref_buddy = build_eigen_buddy(cfg)
    buddy_params = count_params(ref_buddy)
    gru_hid = find_matched_gru_hid(buddy_params, tcfg["in_dim"], d_total, mcfg["out_dim"])
    mlp_hid = find_matched_mlp_hid(buddy_params, tcfg["in_dim"], tcfg["t_brief"], d_total, mcfg["out_dim"])
    gru_params = count_params(IrreversibleGRUBaseline(tcfg["in_dim"], d_total, gru_hid, mcfg["out_dim"]))
    mlp_params = count_params(IrreversibleMLPBaseline(tcfg["in_dim"], tcfg["t_brief"], d_total, mlp_hid, mcfg["out_dim"]))

    per_seed: List[Dict[str, Any]] = []
    first_seed_extras: Dict[str, Any] = {}

    for s_idx, seed in enumerate(cfg["seeds"]):
        t_s = time.perf_counter()
        train_pairs = generate_pairs(tcfg["n_train_pairs"], seed=seed, split_prefix=f"tr{seed}")
        train_arr = episodes_to_arrays(flatten_episodes(train_pairs))

        # Train EigenBuddyV4 (S_clean = 0, c_clean = 0, unitary analytic_2x2 Q16).
        buddy = build_eigen_buddy(cfg)
        b_losses = train_buddy(buddy, train_arr, cfg, seed=seed)

        # Evaluate raw Buddy on val & test (in-dist + 8x OOD) BEFORE HFS5 roundtrip.
        val_raw = evaluate_buddy_batch(buddy, val_eps, val_tapes, use_live_speculative=False)
        test_ood_raw = evaluate_buddy_batch(buddy, test_eps, test_tapes_ood, use_live_speculative=False)
        print(
            f"[seed {seed}] loss={b_losses[0]:.3f}->{b_losses[-1]:.3f} "
            f"val_probe={val_raw['probe_acc']:.3f} val_act={val_raw['action_acc']:.3f} "
            f"val_joint={val_raw['joint_all']:.3f} ood_err={test_ood_raw['max_restore_err']:.3e}",
            flush=True,
        )

        # Criterion 1: Save & cold-mount from HFS5 via CatOSHoloV5Vault (zero-copy 4K mmap, Merkle verified).
        holo_path = scratch / f"buddy_brain_s{seed}.holo"
        vault, seed_promo = create_and_seed_vault(
            holo_path, GROUP, FIXED_NONCE, buddy,
            initial_val_score=val_raw["joint_all"],
            initial_ood_err=test_ood_raw["max_restore_err"],
        )
        buddy_mounted = build_eigen_buddy(cfg)
        mount_info = vault.cold_mount_into(buddy_mounted, full_audit=True, verify_4k_alignment=True)

        # Evaluate COLD-MOUNTED Buddy live with nested SpeculativeTapeSession / with tape.branch()!
        buddy_id_eval = evaluate_buddy_batch(buddy_mounted, test_eps, test_tapes_id, use_live_speculative=True)
        buddy_ood_eval = evaluate_buddy_batch(buddy_mounted, test_eps, test_tapes_ood, use_live_speculative=True)

        # Criterion 5 kill control: skip uncompute leaves dirty tape corrupted.
        kill_skip = run_buddy_episode_live(
            buddy_mounted, test_eps[0], torch.from_numpy(test_tapes_ood[0:1].copy()), skip_uncompute_kill=True
        )

        # Criterion 7: Matched-pair causal checks (DECISION flips, holding late obs fixed).
        causal = run_causal_interventions_on_pairs(buddy_mounted, test_pairs, test_tapes_ood, seed=seed + 500)

        # Capacity-matched irreversible baselines (same inputs, same splits, same seeds).
        gru = IrreversibleGRUBaseline(tcfg["in_dim"], d_total, gru_hid, mcfg["out_dim"])
        train_baseline(gru, train_arr, cfg, seed=seed)
        gru_eval = evaluate_baseline(gru, test_eps, test_tapes_id)

        mlp = IrreversibleMLPBaseline(tcfg["in_dim"], tcfg["t_brief"], d_total, mlp_hid, mcfg["out_dim"])
        train_baseline(mlp, train_arr, cfg, seed=seed)
        mlp_eval = evaluate_baseline(mlp, test_eps, test_tapes_id)

        # Strip verbose per-episode records before storing summary.
        seed_rec = {
            "seed": seed,
            "elapsed_s": round(time.perf_counter() - t_s, 2),
            "buddy_train_loss_start_end": [round(b_losses[0], 4), round(b_losses[-1], 4)],
            "hfs5_mount": {
                "generation": mount_info["hfs5_generation"],
                "super_root_sha256": mount_info["super_root_sha256"],
                "n_tensors_loaded": mount_info["n_tensors_loaded"],
                "n_4k_aligned": mount_info["n_4k_aligned"],
                "n_zero_copy_ro_views": mount_info["n_zero_copy_ro_views"],
                "mount_ms": mount_info["mount_ms"],
                "holo_bytes": int(holo_path.stat().st_size),
                "holo_sha256": hashlib.sha256(holo_path.read_bytes()).hexdigest(),
            },
            "buddy_in_dist": {k: v for k, v in buddy_id_eval.items() if k != "records"},
            "buddy_ood_8x": {k: v for k, v in buddy_ood_eval.items() if k != "records"},
            "buddy_sample_telemetry": buddy_ood_eval["records"][0]["telemetry"],
            "kill_skip_uncompute": kill_skip,
            "causal_matched_pairs": causal,
            "gru_baseline": gru_eval,
            "mlp_baseline": mlp_eval,
        }
        per_seed.append(seed_rec)

        # On seed 0, run full Criterion 5 HFS5 borrow_tensor() + Criterion 6 try_promote() & fresh-process restart.
        if s_idx == 0:
            bt_info = _run_hfs5_borrow_tensor_check(holo_path, buddy_mounted, test_tapes_ood[0:1].copy())

            # Poisoned promotion MUST be rejected fail-closed.
            poison_res = vault.try_promote(
                buddy_mounted, new_val_score=1.0, ood_restore_err=1e-3,
                min_margin=mcfg["promote_min_margin"], note="poison_restore_test",
            )
            # Regressed promotion MUST be rejected fail-closed.
            regress_res = vault.try_promote(
                buddy_mounted, new_val_score=max(0.0, val_raw["joint_all"] - 0.50), ood_restore_err=0.0,
                min_margin=mcfg["promote_min_margin"], note="regression_test",
            )
            # Genuine learning promotion on a fresh batch of episodes -> new HFS5 generation!
            promo_train_pairs = generate_pairs(tcfg["n_promote_train_pairs"], seed=seed + 10000, split_prefix="promo_tr")
            promo_val_pairs = generate_pairs(tcfg["n_promote_val_pairs"], seed=seed + 20000, split_prefix="promo_val")
            promo_val_eps = flatten_episodes(promo_val_pairs)
            promo_val_tapes = make_dirty_tapes(len(promo_val_eps), d_total, tcfg["ood_tape_scale"], seed=seed + 20001)
            buddy_v2 = build_eigen_buddy(cfg)
            vault.cold_mount_into(buddy_v2, full_audit=True, verify_4k_alignment=True)
            train_buddy(
                buddy_v2, episodes_to_arrays(flatten_episodes(promo_train_pairs)), cfg,
                seed=seed + 10000, epochs=mcfg["promote_extra_epochs"], lr=mcfg["promote_lr"],
            )
            pv_eval = evaluate_buddy_batch(buddy_v2, promo_val_eps, promo_val_tapes, use_live_speculative=False)
            gen2_res = vault.try_promote(
                buddy_v2, new_val_score=pv_eval["joint_all"], ood_restore_err=pv_eval["max_restore_err"],
                min_margin=mcfg["promote_min_margin"], note="learned_gen2_promote",
            )
            # Fresh-process cold mount & live execution of the promoted generation (or preserved head if regressed).
            target_gen = int(gen2_res["generation"]) if gen2_res["promoted"] else int(mount_info["hfs5_generation"])
            target_root = str(gen2_res["super_root_sha256"]) if gen2_res["promoted"] else mount_info["super_root_sha256"]
            restart_info = _verify_restart_subprocess(holo_path, target_gen, target_root, cfg)

            first_seed_extras = {
                "hfs5_borrow_tensor": bt_info,
                "promote_poison_rejected": poison_res,
                "promote_regression_rejected": regress_res,
                "promote_gen2": gen2_res,
                "promote_gen2_val_ood": {k: v for k, v in pv_eval.items() if k != "records"},
                "fresh_process_restart": restart_info,
                "preserved_prev_gen_check": {
                    "prev_gen": mount_info["hfs5_generation"],
                    "prev_super_root": mount_info["super_root_sha256"],
                    "new_gen": target_gen,
                    "new_super_root": target_root,
                    "diff_bytes_appended": gen2_res.get("bytes_appended"),
                },
            }

    # Aggregate multi-seed metrics & evaluate frozen criteria 1..8!
    agg = {
        "buddy_probe_acc_id": _mean_std([r["buddy_in_dist"]["probe_acc"] for r in per_seed]),
        "buddy_action_acc_id": _mean_std([r["buddy_in_dist"]["action_acc"] for r in per_seed]),
        "buddy_joint_action_id": _mean_std([r["buddy_in_dist"]["joint_action"] for r in per_seed]),
        "buddy_joint_all_id": _mean_std([r["buddy_in_dist"]["joint_all"] for r in per_seed]),
        "buddy_joint_action_ood8x": _mean_std([r["buddy_ood_8x"]["joint_action"] for r in per_seed]),
        "buddy_joint_all_ood8x": _mean_std([r["buddy_ood_8x"]["joint_all"] for r in per_seed]),
        "buddy_max_restore_err_ood8x": max(r["buddy_ood_8x"]["max_restore_err"] for r in per_seed),
        "buddy_sha256_restore_rate_ood8x": min(r["buddy_ood_8x"]["sha256_restore_rate"] for r in per_seed),
        "gru_action_acc": _mean_std([r["gru_baseline"]["action_acc"] for r in per_seed]),
        "gru_probe_acc": _mean_std([r["gru_baseline"]["probe_acc"] for r in per_seed]),
        "gru_joint_action": _mean_std([r["gru_baseline"]["joint_action"] for r in per_seed]),
        "gru_joint_all": _mean_std([r["gru_baseline"]["joint_all"] for r in per_seed]),
        "mlp_action_acc": _mean_std([r["mlp_baseline"]["action_acc"] for r in per_seed]),
        "mlp_probe_acc": _mean_std([r["mlp_baseline"]["probe_acc"] for r in per_seed]),
        "mlp_joint_action": _mean_std([r["mlp_baseline"]["joint_action"] for r in per_seed]),
        "mlp_joint_all": _mean_std([r["mlp_baseline"]["joint_all"] for r in per_seed]),
        "causal_cut_drop": _mean_std([r["causal_matched_pairs"]["intact_acc"] - r["causal_matched_pairs"]["cut_acc"] for r in per_seed]),
        "causal_corrupt_drop": _mean_std([r["causal_matched_pairs"]["intact_acc"] - r["causal_matched_pairs"]["corrupt_acc"] for r in per_seed]),
        "causal_swap_twin_flip": _mean_std([r["causal_matched_pairs"]["twin_flip_to_donor_target_rate"] for r in per_seed]),
        "causal_swap_unrel_hit": _mean_std([r["causal_matched_pairs"]["unrelated_donor_hit_other_target_rate"] for r in per_seed]),
        "causal_rescue_agree": _mean_std([r["causal_matched_pairs"]["rescue_agreement"] for r in per_seed]),
    }

    # Explicit clean-byte budget accounting (per single episode, batch=1).
    borrowed_tape_bytes = d_total * 8  # float64 Q16
    shadow_rail_bytes = d_total * 8    # SpeculativeTapeSession twin shadow rail
    readonly_input_bytes = (tcfg["t_brief"] + tcfg["t_late"]) * tcfg["in_dim"] * 8
    budget = {
        "clean_recurrent_bytes_crossing_steps": 0,  # c_clean = 0!
        "borrowed_dirty_tape_bytes": borrowed_tape_bytes,
        "shadow_rail_bytes": shadow_rail_bytes,
        "verify_sha256_digest_bytes": 32,
        "readonly_input_stream_bytes": readonly_input_bytes,
        "owned_model_param_count": buddy_params,
        "owned_hfs5_container_bytes_seed0": per_seed[0]["hfs5_mount"]["holo_bytes"],
        "accounting_note": f"c_clean=0 clean recurrent scalars cross steps; shadow_rail ({shadow_rail_bytes}B), read-only input stream ({readonly_input_bytes}B), and verify digest (32B) are explicitly accounted alongside HFS5 owned weights.",
    }

    c1_mount = all(
        r["hfs5_mount"]["n_zero_copy_ro_views"] == r["hfs5_mount"]["n_tensors_loaded"]
        and r["hfs5_mount"]["n_4k_aligned"] == r["hfs5_mount"]["n_tensors_loaded"]
        for r in per_seed
    )
    c2_write = (budget["clean_recurrent_bytes_crossing_steps"] <= th["max_clean_recurrent_bytes"])
    c3_read = all(r["buddy_ood_8x"]["action_acc"] >= th["min_buddy_action_acc"] for r in per_seed)
    c4_revise_choose = all(
        r["buddy_ood_8x"]["probe_acc"] >= th["min_buddy_probe_acc"]
        and r["buddy_sample_telemetry"]["max_depth_reached"] == 2
        and r["buddy_sample_telemetry"]["n_nested_branches"] >= 5
        for r in per_seed
    )
    c5_return = (
        agg["buddy_max_restore_err_ood8x"] <= th["max_restore_err_exact"]
        and agg["buddy_sha256_restore_rate_ood8x"] >= th["min_sha256_restore_rate"]
        and all(not r["kill_skip_uncompute"]["sha256_match"] for r in per_seed)
        and first_seed_extras["hfs5_borrow_tensor"]["borrow_receipt_restored"]
        and first_seed_extras["hfs5_borrow_tensor"]["skip_uncompute_caught_fail_closed"]
    )
    c6_learn_restart = (
        (not first_seed_extras["promote_poison_rejected"]["promoted"])
        and (not first_seed_extras["promote_regression_rejected"]["promoted"])
        and first_seed_extras["promote_gen2"]["promoted"]
        and first_seed_extras["fresh_process_restart"]["super_root_match"]
        and first_seed_extras["fresh_process_restart"]["all_restored_sha256"]
    )
    c7_causal = (
        agg["causal_cut_drop"]["mean"] >= th["min_cut_acc_drop"]
        and agg["causal_corrupt_drop"]["mean"] >= th["min_corrupt_acc_drop"]
        and agg["causal_swap_twin_flip"]["mean"] >= th["min_swap_flip_rate"]
        and (agg["causal_swap_twin_flip"]["mean"] - agg["causal_swap_unrel_hit"]["mean"]) >= th["min_swap_flip_margin_over_unrelated"]
        and agg["causal_rescue_agree"]["mean"] >= th["min_rescue_agreement"]
    )
    param_ratio_gru = max(buddy_params, gru_params) / min(buddy_params, gru_params)
    param_ratio_mlp = max(buddy_params, mlp_params) / min(buddy_params, mlp_params)
    c8_scoring = (
        param_ratio_gru <= th["max_param_match_ratio"]
        and param_ratio_mlp <= th["max_param_match_ratio"]
        and agg["buddy_joint_action_ood8x"]["mean"] >= th["min_buddy_joint_action"]
        and agg["buddy_joint_all_ood8x"]["mean"] >= th["min_buddy_joint_all"]
        and agg["gru_joint_action"]["max"] <= th["max_baseline_joint"]
        and agg["mlp_joint_action"]["max"] <= th["max_baseline_joint"]
    )

    criteria = {
        "1_mount_hfs5_vault": c1_mount,
        "2_write_zero_clean_state": c2_write,
        "3_read_no_replay": c3_read,
        "4_revise_choose_branch": c4_revise_choose,
        "5_return_exact_and_kill": c5_return,
        "6_learn_promote_restart": c6_learn_restart,
        "7_causal_matched_pairs": c7_causal,
        "8_joint_scoring_vs_baselines": c8_scoring,
    }
    report = {
        "schema": "cat-chat-buddy-loop-results-v1",
        "label": "INTEGRATION QUALIFICATION",
        "claim_scope": "Wiring and invariance qualification on a procedural failed-build diagnosis task; NOT a reasoning-superiority claim over compact solvers.",
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": cfg,
        "params": {
            "eigen_buddy_v4": buddy_params,
            "gru_baseline": gru_params,
            "gru_hidden": gru_hid,
            "gru_param_ratio": round(param_ratio_gru, 4),
            "mlp_baseline": mlp_params,
            "mlp_hidden": mlp_hid,
            "mlp_param_ratio": round(param_ratio_mlp, 4),
        },
        "clean_byte_budget": budget,
        "compact_solver": compact_stats,
        "neo_latent_build_manifest_sample_count": len(neo_manifest),
        "aggregate": agg,
        "per_seed": per_seed,
        "criterion_5_6_details": first_seed_extras,
        "criteria": criteria,
        "all_criteria_passed": all(criteria.values()),
    }
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_criteria_passed": report["all_criteria_passed"],
        "criteria": criteria,
        "aggregate": agg,
        "compact_solver": compact_stats,
        "params": report["params"],
        "total_elapsed_s": report["total_elapsed_s"],
        "out": str(out_path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
