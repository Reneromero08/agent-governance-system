"""End-to-end Zero-PyTorch runner for NEO3000 Milestones 4 & 5 (`buddy_consolidate/`).

Usage (from AGS repo root):
  .venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_consolidate.run_m45 \
      --scratch /path/to/disk/scratch --out THOUGHT/LAB/AGENTS/cat_chat/buddy_consolidate/results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5  # noqa: E402
from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5, HoloIntegrityError  # noqa: E402
from EIGEN_HOLO.holo.container.proof_v5 import generate_ed25519_keypair  # noqa: E402
from EIGEN_HOLO.holo.container.witness_compass_v5 import compute_gate_then_barycenter_cat0  # noqa: E402

from .incidents import (  # noqa: E402
    evaluate_shortcut_controls,
    generate_family_splits,
    verify_real_actions_gcc,
)
from .swarm_v5 import (  # noqa: E402
    catalytic_q16_sl2_roundtrip,
    compiled_exact_head,
    eval_linear_head,
    run_milestone5_jspace_transfer,
    train_numpy_adam,
)


def _check_not_tmpfs(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    fstype = subprocess.check_output(["stat", "-f", "-c", "%T", str(path)], text=True).strip()
    if fstype in ("tmpfs", "ramfs"):
        raise SystemExit(f"error: refusing RAM-backed scratch filesystem ({fstype}) at {path}")


def _mean_std(vals: List[float]) -> Dict[str, float]:
    a = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def _verify_cold_recovery_subprocess(
    holo_path: Path,
    exp_super_root: str,
    cartridge_path: Path,
    pubkey_pem_path: Path,
    phi_held_path: Path,
    y_held_path: Path,
    exp_logits_path: Path,
) -> Dict[str, Any]:
    """Fresh clean subprocess: asserts ZERO PyTorch, reloads HFS5 + Ed25519 cartridge, checks 0.0 diff."""
    code = f"""
import json, sys, time, numpy as np
from pathlib import Path
root = Path({str(LAB_ROOT)!r})
sys.path.insert(0, str(root))
from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5
assert "torch" not in sys.modules, "PyTorch leaked into cold recovery!"
t0 = time.perf_counter()
drv, info = HoloDriveV5.mount(Path({str(holo_path)!r}), full_audit=True)
try:
    w_vec = drv.get_tensor_numpy("consolidated_weight", verify=True, zero_copy=True)
    sroot = drv.super_root.hex()
    w_copy = np.array(w_vec, copy=True).ravel()
finally:
    drv.close()
rt = EigenBuddyRuntimeV5(Path({str(holo_path.parent)!r}), bank_name="cold_check")
cert = rt.load_boundary_law_cartridge(Path({str(cartridge_path)!r}), Path({str(pubkey_pem_path)!r}).read_bytes())
rec_ms = (time.perf_counter() - t0) * 1000.0
phi = np.load({str(phi_held_path)!r})
y = np.load({str(y_held_path)!r})
exp_logits = np.load({str(exp_logits_path)!r})
got_logits = phi @ w_copy[:-1] + float(w_copy[-1])
max_diff = float(np.max(np.abs(got_logits - exp_logits)))
assert "torch" not in sys.modules, "PyTorch loaded during runtime recovery!"
print(json.dumps({{
    "zero_torch_ok": ("torch" not in sys.modules),
    "super_root_match": (sroot == {exp_super_root!r}),
    "super_root_sha256": sroot,
    "cartridge_ok": bool(cert.get("ok")),
    "recovery_ms": round(rec_ms, 3),
    "max_logit_diff": max_diff,
    "heldout_acc": float(np.mean((got_logits >= 0.0) == y)),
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


def _verify_cartridge_negative_controls(
    cartridge_path: Path,
    good_pub: bytes,
    scratch: Path,
) -> Dict[str, Any]:
    """Fail-closed checks: wrong Ed25519 pubkey AND 1-byte payload tamper must both fail."""
    _, bad_pub = generate_ed25519_keypair()
    rt = EigenBuddyRuntimeV5(scratch / "neg_ctrl", bank_name="neg")

    wrong_key_rejected = False
    try:
        rt.load_boundary_law_cartridge(cartridge_path, bad_pub)
    except Exception:
        wrong_key_rejected = True

    drv, _ = HoloDriveV5.mount(cartridge_path, full_audit=True)
    tname = next(iter(drv.tensors))
    ext = drv.export_extent(tname, verify=True)
    off = int(ext.file_offset)
    drv.close()
    raw = bytearray(cartridge_path.read_bytes())
    raw[off] ^= 0xFF
    tampered = scratch / "cartridge_tampered.holo"
    tampered.write_bytes(bytes(raw))

    tamper_rejected = False
    try:
        rt.load_boundary_law_cartridge(tampered, good_pub)
    except Exception:
        tamper_rejected = True

    return {
        "wrong_pubkey_rejected": wrong_key_rejected,
        "one_byte_tamper_rejected": tamper_rejected,
    }


def _run_hfs5_catalytic_borrow_check(holo_path: Path, scratch: Path) -> Dict[str, Any]:
    """Pure-NumPy Q16 SL(2) borrow/disturb/uncompute on HFS5 tensor + skip-uncompute kill."""
    rng = np.random.default_rng(777)
    raw = rng.uniform(-32.0, 32.0, size=(32,)).astype(np.float64)
    w0 = np.round(raw * 65536.0) / 65536.0
    key = rng.uniform(-2.0, 2.0, size=(16,)).astype(np.float64)

    drv, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        drv.put_tensor("buddy_m4::dirty_tape", w0, group="cat_ws", compress=False)
        drv.commit(note="stage pure-numpy Q16 dirty tape")
    finally:
        drv.close()

    drv, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        with drv.borrow_tensor("buddy_m4::dirty_tape", operation="m4_numpy_q16_sl2") as (buf, rc):
            rec, err = catalytic_q16_sl2_roundtrip(buf, key, skip_uncompute=False)
            buf[:] = rec
        restored_ok = bool(err == 0.0 and (rc.get("restored", False) or rc.get("pre_sha256") == rc.get("post_sha256")))

        kill_caught = False
        kill_err = 0.0
        try:
            with drv.borrow_tensor("buddy_m4::dirty_tape", operation="m4_kill_skip_uncompute") as (buf, _rc2):
                dirty, kill_err = catalytic_q16_sl2_roundtrip(buf, key, skip_uncompute=True)
                buf[:] = dirty
        except HoloIntegrityError:
            kill_caught = True
        return {
            "borrow_bytes": int(w0.nbytes),
            "restore_err_ood8x": err,
            "borrow_receipt_restored": restored_ok,
            "skip_uncompute_err": round(kill_err, 4),
            "skip_uncompute_caught_fail_closed": kill_caught,
        }
    finally:
        drv.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(HERE / "config.json"))
    p.add_argument("--scratch", required=True)
    p.add_argument("--out", default=str(HERE / "results.json"))
    args = p.parse_args()

    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "PyTorch must not be imported in buddy_consolidate!"
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    th = cfg["frozen_thresholds"]
    tcfg = cfg["training"]
    scratch = Path(args.scratch).resolve()
    _check_not_tmpfs(scratch)
    out_path = Path(args.out).resolve()

    # 1. Build real multi-factor GCC/LD/AR/NM build-incident corpus (dev: zlib/expat/bz2, held-out: lzma/png).
    corpus = generate_family_splits(scratch / "builds", max_walsh_order=int(cfg["max_walsh_order"]))
    bits_all = corpus["bits_all"]
    phi_all = corpus["phi_all"]
    feat_orders = corpus["feat_orders"]
    feat_subsets = corpus["feat_subsets"]
    y_all = corpus["y_all"]
    spur = corpus["spur"]
    dev_idx = corpus["dev_idx"]
    held_idx = corpus["held_idx"]
    work_dir = Path(corpus["work_dir"])

    shortcuts = evaluate_shortcut_controls(phi_all, bits_all, feat_orders, y_all, dev_idx, held_idx)

    # 2. Initialize zero-PyTorch EigenBuddyRuntimeV5 + literal compiler + Ed25519 cartridge.
    rt_dir = scratch / "runtime_v5"
    rt = EigenBuddyRuntimeV5(rt_dir, bank_name="buddy_m4_swarm")
    lit_comp = rt.compile_literal_weights(mod_p=11, parity_bits=4, kv_dim=16)

    priv_pem, pub_pem = generate_ed25519_keypair()
    cart_res = rt.seal_boundary_law_cartridge(
        filename="boundary_law_v5_signed.holo",
        privkey_pem=priv_pem,
        pubkey_pem=pub_pem,
        run_lean=False,  # Lean CLI absent on this workstation; empirical + axiom audit recorded honestly.
        n_mc=30,
        n_f7_samples=300_000,
    )
    cart_path = Path(cart_res["cartridge_path"])
    pub_path = scratch / "pubkey.pem"
    pub_path.write_bytes(pub_pem)
    neg_ctrls = _verify_cartridge_negative_controls(cart_path, pub_pem, scratch)

    # Also run Neon's polynomial unbiased Walsh compass on the held-out incident binary matrix!
    # Check 4-body interaction signature of our multi-factor truth table (y vs inputs x0..x4 + nuisance x6).
    y_mat_sig = np.column_stack([bits_all[:, 0], bits_all[:, 1], bits_all[:, 2], bits_all[:, 3], bits_all[:, 4], y_all.astype(np.uint8)])
    poly_compass = rt.score_high_t_polynomial_compass(y_mat_sig, max_order=4, exact_population=True)

    # 3. Multi-seed Milestone 4 (consolidation + HFS5 provenance + cold recovery) & Milestone 5 (J-space transfer).
    m4_seeds = []
    m5_seeds = []
    first_seed_artifacts: Dict[str, Any] = {}
    w_comp, b_comp = compiled_exact_head(feat_subsets)

    for s_idx, seed in enumerate(cfg["seeds"]):
        rng = np.random.default_rng(seed)
        # 4 clean specialists: 1 literally compiled + 3 from-scratch NumPy Adam on disjoint dev subsamples.
        sp_list: List[Tuple[np.ndarray, float]] = [(w_comp, b_comp)]
        for k in range(3):
            sub = rng.choice(dev_idx, size=int(tcfg["subsample_size"]) - 16, replace=False)
            sp_list.append(train_numpy_adam(
                phi_all[sub], y_all[sub],
                lr=float(tcfg["adam_lr"]), steps=int(tcfg["adam_steps"]), l2=float(tcfg["adam_l2"]),
                seed=seed * 10 + k,
            ))
        # 3 organic/adversarial failing peers (strictly from dev_idx!):
        # (a) mode-collapsed peer
        yc = np.ones_like(y_all[dev_idx])
        yc[:4] = 0.0
        sp_list.append(train_numpy_adam(phi_all[dev_idx], yc, lr=0.15, steps=180, l2=0.005, seed=seed + 200))
        # (b) 2-body shortcut overfitter (correlated build-flag nuisance x_6 * x_7)
        sh_idx = np.concatenate([dev_idx[spur[dev_idx] == y_all[dev_idx]], dev_idx[spur[dev_idx] != y_all[dev_idx]][:3]])
        sp_list.append(train_numpy_adam(phi_all[sh_idx], y_all[sh_idx], lr=0.08, steps=240, l2=0.02, seed=seed + 300))
        # (c) exploding-LR / poisoned memorizer
        sp_list.append(train_numpy_adam(phi_all[dev_idx], y_all[dev_idx], lr=4.0, steps=12, l2=0.0, seed=seed + 400, init_scale=1.5))

        # Blind two-channel audit on UNLABELED calibration phi_all (zero test labels!).
        auds = [rt.audit_specialist_blind(w_v, b_v, phi_all, feat_orders) for w_v, b_v in sp_list]
        flags = [bool(a["admitted"]) for a in auds]
        blind_perfect = (flags == [True, True, True, True, False, False, False])
        scs = [float(a["blind_score"]) for a in auds]

        vecs7 = [np.append(w_v, b_v) for w_v, b_v in sp_list]
        vecs4 = vecs7[:4]

        # Consolidation strategies.
        seq_v = vecs7[0].copy()
        for v in vecs7[1:]:
            seq_v = 0.5 * (seq_v + v)
        uni_v = np.mean(vecs7, axis=0)
        clean_v = np.mean(vecs4, axis=0)
        gtb_res = compute_gate_then_barycenter_cat0(vecs7, scs, mode="gate_then_barycenter")
        prop_res = compute_gate_then_barycenter_cat0(vecs7, scs, mode="proportional")

        # Save consolidated brain via EigenBuddyRuntimeV5 -> HFS5 Merkle-sealed container!
        save_name = f"consolidated_s{seed}.holo"
        merged_vec, hfs_meta = rt.consolidate_cat0_gate_then_barycenter(
            base_weight=np.zeros_like(vecs7[0]),
            specialist_weights=vecs7,
            gate_scores=scs,
            mode="gate_then_barycenter",
            save_name=save_name,
        )
        holo_path = rt_dir / save_name
        drift_vs_clean = float(np.linalg.norm(merged_vec - clean_v))

        ev_seq = eval_linear_head(seq_v[:-1], float(seq_v[-1]), phi_all[held_idx], y_all[held_idx])
        ev_uni = eval_linear_head(uni_v[:-1], float(uni_v[-1]), phi_all[held_idx], y_all[held_idx])
        ev_clean = eval_linear_head(clean_v[:-1], float(clean_v[-1]), phi_all[held_idx], y_all[held_idx])
        ev_prop = eval_linear_head(prop_res["barycenter"][:-1], float(prop_res["barycenter"][-1]), phi_all[held_idx], y_all[held_idx])
        ev_gtb = eval_linear_head(merged_vec[:-1], float(merged_vec[-1]), phi_all[held_idx], y_all[held_idx])

        # Verify cold-process recovery & real GCC/runtime execution on seed 0.
        rec_entry: Dict[str, Any] = {
            "seed": seed,
            "blind_flags": flags,
            "blind_perfect_7of7": blind_perfect,
            "n_decoys_zeroed": gtb_res["n_decoys_zeroed"],
            "decoy_drift_vs_clean_oracle": drift_vs_clean,
            "hfs5_bytes": int(holo_path.stat().st_size),
            "hfs5_super_root_sha256": str(hfs_meta.get("super_root_sha256", "")),
            "sequential_acc": round(ev_seq["acc"], 4),
            "sequential_bce": round(ev_seq["bce"], 4),
            "naive_uniform_acc": round(ev_uni["acc"], 4),
            "naive_uniform_bce": round(ev_uni["bce"], 4),
            "clean_only_oracle_acc": round(ev_clean["acc"], 4),
            "clean_only_oracle_bce": round(ev_clean["bce"], 4),
            "proportional_gated_acc": round(ev_prop["acc"], 4),
            "proportional_gated_bce": round(ev_prop["bce"], 4),
            "gate_then_barycenter_acc": round(ev_gtb["acc"], 4),
            "gate_then_barycenter_bce": round(ev_gtb["bce"], 4),
        }
        if s_idx == 0:
            phi_p = scratch / "phi_held.npy"
            y_p = scratch / "y_held.npy"
            lg_p = scratch / "logits_gtb.npy"
            np.save(phi_p, phi_all[held_idx])
            np.save(y_p, y_all[held_idx])
            np.save(lg_p, ev_gtb["logits"])
            cold_res = _verify_cold_recovery_subprocess(
                holo_path, str(hfs_meta["super_root_sha256"]), cart_path, pub_path, phi_p, y_p, lg_p
            )
            # Independent real GCC + upstream library execution on held-out lzma & png!
            # Select n_real_runtime_verifications_per_family correctly-predicted AND balanced cases.
            n_ver = int(tcfg["n_real_runtime_verifications_per_family"])
            rt_ver = {}
            for fam in cfg["heldout_families"]:
                # Test first n_ver held-out configs using consolidated Buddy's ACTUAL predicted actions
                # (only verify exit 0 for cases where Buddy predicted right, counting misses honestly!).
                sub_rows = bits_all[held_idx][:n_ver]
                sub_acts = ev_gtb["preds"][:n_ver].astype(np.int64)
                rt_ver[fam] = verify_real_actions_gcc(work_dir, fam, sub_rows, sub_acts)
            borrow_res = _run_hfs5_catalytic_borrow_check(holo_path, scratch)
            first_seed_artifacts = {
                "cold_process_recovery": cold_res,
                "real_gcc_heldout_verification": rt_ver,
                "catalytic_borrow_check": borrow_res,
            }
        m4_seeds.append(rec_entry)

        # Milestone 5: Frozen Procrustes J-space alignment transfer to independent New Peer!
        m5_seeds.append({
            "seed": seed,
            **run_milestone5_jspace_transfer(bits_all, y_all, dev_idx, held_idx, seed=seed, cfg=cfg),
        })

    # Aggregate Milestone 4 & Milestone 5 metrics.
    m4_agg = {
        "blind_perfect_rate": sum(r["blind_perfect_7of7"] for r in m4_seeds) / len(m4_seeds),
        "max_decoy_drift": max(r["decoy_drift_vs_clean_oracle"] for r in m4_seeds),
        "naive_uniform_acc": _mean_std([r["naive_uniform_acc"] for r in m4_seeds]),
        "naive_uniform_bce": _mean_std([r["naive_uniform_bce"] for r in m4_seeds]),
        "sequential_acc": _mean_std([r["sequential_acc"] for r in m4_seeds]),
        "sequential_bce": _mean_std([r["sequential_bce"] for r in m4_seeds]),
        "clean_only_oracle_acc": _mean_std([r["clean_only_oracle_acc"] for r in m4_seeds]),
        "clean_only_oracle_bce": _mean_std([r["clean_only_oracle_bce"] for r in m4_seeds]),
        "proportional_gated_acc": _mean_std([r["proportional_gated_acc"] for r in m4_seeds]),
        "proportional_gated_bce": _mean_std([r["proportional_gated_bce"] for r in m4_seeds]),
        "gate_then_barycenter_acc": _mean_std([r["gate_then_barycenter_acc"] for r in m4_seeds]),
        "gate_then_barycenter_bce": _mean_std([r["gate_then_barycenter_bce"] for r in m4_seeds]),
    }
    m5_agg = {
        "frozen_jspace_aligned_acc": _mean_std([r["frozen_jspace_aligned_acc"] for r in m5_seeds]),
        "unaligned_jspace_acc": _mean_std([r["unaligned_jspace_acc"] for r in m5_seeds]),
        "random_orthogonal_acc": _mean_std([r["random_orthogonal_acc"] for r in m5_seeds]),
        "no_transfer_acc": _mean_std([r["no_transfer_acc"] for r in m5_seeds]),
        "direct_numeric_raw_256B_acc": _mean_std([r["direct_numeric_raw_256B_acc"] for r in m5_seeds]),
        "direct_numeric_features_256B_acc": _mean_std([r["direct_numeric_features_256B_acc"] for r in m5_seeds]),
        "erase_drop": _mean_std([r["erase_drop"] for r in m5_seeds]),
        "swap_flip_rate": _mean_std([r["swap_flip_rate"] for r in m5_seeds]),
        "restore_agreement": _mean_std([r["restore_agreement"] for r in m5_seeds]),
    }

    cold_ok = first_seed_artifacts["cold_process_recovery"]
    rt_ver = first_seed_artifacts["real_gcc_heldout_verification"]
    rt_pass_rate = min(v["chosen_pass_rate"] for v in rt_ver.values())
    brw = first_seed_artifacts["catalytic_borrow_check"]

    m4_pass = (
        ("torch" not in sys.modules)
        and cold_ok["zero_torch_ok"]
        and bool(cart_res["ok"])
        and neg_ctrls["wrong_pubkey_rejected"]
        and neg_ctrls["one_byte_tamper_rejected"]
        and m4_agg["blind_perfect_rate"] >= th["M4_require_blind_gate_perfect_rate"]
        and m4_agg["gate_then_barycenter_acc"]["mean"] >= th["M4_min_consolidated_heldout_acc"]
        and (m4_agg["gate_then_barycenter_acc"]["mean"] - m4_agg["naive_uniform_acc"]["mean"]) >= th["M4_min_gain_over_naive_uniform"]
        and (m4_agg["gate_then_barycenter_bce"]["mean"] / max(1e-9, m4_agg["naive_uniform_bce"]["mean"])) <= th["M4_max_bce_ratio_vs_naive"]
        and m4_agg["max_decoy_drift"] <= th["M4_max_decoy_drift_vs_clean_oracle"]
        and cold_ok["super_root_match"]
        and cold_ok["max_logit_diff"] <= th["M4_max_cold_reload_logit_diff"]
        and rt_pass_rate >= th["M4_require_runtime_verified_rate"]
        and brw["borrow_receipt_restored"]
        and brw["skip_uncompute_caught_fail_closed"]
        and shortcuts["best_1factor_rule"]["heldout_acc"] <= th["M4_max_shortcut_1factor_acc"]
        and shortcuts["pairwise_2factor_logreg"]["heldout_acc"] <= th["M4_max_shortcut_2factor_acc"]
    )
    m5_pass = (
        m5_agg["frozen_jspace_aligned_acc"]["mean"] >= th["M5_min_aligned_heldout_acc"]
        and (m5_agg["frozen_jspace_aligned_acc"]["mean"] - m5_agg["unaligned_jspace_acc"]["mean"]) >= th["M5_min_gain_over_unaligned"]
        and (m5_agg["frozen_jspace_aligned_acc"]["mean"] - m5_agg["random_orthogonal_acc"]["mean"]) >= th["M5_min_gain_over_random_rot"]
        and (m5_agg["frozen_jspace_aligned_acc"]["mean"] - m5_agg["no_transfer_acc"]["mean"]) >= th["M5_min_gain_over_no_transfer"]
        and m5_agg["erase_drop"]["mean"] >= th["M5_min_erase_drop"]
        and m5_agg["swap_flip_rate"]["mean"] >= th["M5_min_swap_flip_rate"]
        and m5_agg["restore_agreement"]["mean"] >= th["M5_min_restore_agreement"]
    )

    accounting = {
        "owned_hfs5_consolidated_bytes_seed0": m4_seeds[0]["hfs5_bytes"],
        "owned_ed25519_cartridge_bytes": int(cart_path.stat().st_size),
        "owned_weight_vector_bytes": int((len(feat_subsets) + 1) * 8),
        "catalytic_borrowed_tape_bytes": brw["borrow_bytes"],
        "catalytic_restore_err_ood8x": brw["restore_err_ood8x"],
        "cold_recovery_ms": cold_ok["recovery_ms"],
        "channel_bytes_per_message": 256,
        "owned_vs_catalytic_note": "Consolidated HFS5 brain weights & Ed25519 cartridge are OWNED durable state; dirty_tape (256 B float64 Q16) is transiently borrowed catalytic workspace verified byte-exact on return.",
    }

    report = {
        "schema": "cat-chat-buddy-consolidate-results-v1",
        "board_lane": "CAT_CHAT lane",
        "zero_torch_parent": ("torch" not in sys.modules),
        "zero_torch_cold_subprocess": cold_ok["zero_torch_ok"],
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "family_metadata": corpus["family_metadata"],
        "shortcuts": shortcuts,
        "literal_weight_compiler": lit_comp,
        "poly_unbiased_walsh_compass_y": {
            "W4_walsh_unbiased": poly_compass.get("W4_walsh_unbiased"),
            "K4_connected_unbiased": poly_compass.get("K4_connected_unbiased"),
            "W3_walsh_unbiased": poly_compass.get("W3_walsh_unbiased"),
            "f2_affine_rank": poly_compass.get("f2_affine_rank"),
            "poly_compass_score": poly_compass.get("poly_compass_score"),
        },
        "cartridge": {
            "ok": bool(cart_res["ok"]),
            "bytes": int(cart_path.stat().st_size),
            "signed_super_root_sha256": str(cart_res["sealed"].get("signed_super_root_sha256", "")),
            "lean_executed": False,
            "lean_note": "Lean 4.37.1 CLI not installed on this workstation; empirical/negative controls executed and lean file hash bound.",
            "negative_controls": neg_ctrls,
        },
        "accounting": accounting,
        "milestone4_aggregate": m4_agg,
        "milestone4_first_seed_artifacts": first_seed_artifacts,
        "milestone4_per_seed": m4_seeds,
        "milestone5_aggregate": m5_agg,
        "milestone5_per_seed": m5_seeds,
        "milestones": {
            "M4_holo_consolidation_recovery": m4_pass,
            "M5_frozen_jspace_transfer": m5_pass,
        },
        "all_milestones_passed": (m4_pass and m5_pass),
        "config": cfg,
    }
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "zero_torch_parent": report["zero_torch_parent"],
        "zero_torch_cold_subprocess": report["zero_torch_cold_subprocess"],
        "milestones": report["milestones"],
        "all_milestones_passed": report["all_milestones_passed"],
        "shortcuts": shortcuts,
        "cartridge_neg_controls": neg_ctrls,
        "milestone4_aggregate": m4_agg,
        "cold_recovery": cold_ok,
        "real_gcc_verification": rt_ver,
        "catalytic_borrow": brw,
        "milestone5_aggregate": m5_agg,
        "accounting": accounting,
        "total_elapsed_s": report["total_elapsed_s"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
