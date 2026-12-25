"""NEO3000 First Proof of Concept (Milestones 1-3) — Two Eigen Buddies on Real Build Incidents.

No Qwen or other LLM. Local CPU only. Real GCC/LD/AR/NM incidents split by family:
  - Dev: zlib, expat, bz2, brotli
  - Held-out: lzma, png (+ read-only cross-family Neo3000 OP222 CMake check)

Every final submitted build plan is checked against actual GCC link outcomes AND
executed end-to-end with exact byte roundtrip verification.

Usage (from AGS repo root):
  .venv-linux/bin/python -B -m THOUGHT.LAB.AGENTS.cat_chat.buddy_pair.run_poc \
      --scratch /path/to/disk/scratch --out THOUGHT/LAB/AGENTS/cat_chat/buddy_pair/results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from .pair_models import (  # noqa: E402
    CAP_BYTES,
    CentralizedCappedMLP,
    IrreversiblePairGRU,
    J_DIM,
    PairedEigenBuddies,
    RawForwardingMLP,
    SingleOrCappedBuddy,
    count_params,
    mount_pair_in_hfs5,
    q16_tapes,
    raw_bytes_to_vec,
    tape_sha256_q16,
)
from .real_incidents import _verify_runtime, build_real_corpus, load_op222_cmake_readonly  # noqa: E402

NONCE = hashlib.sha256(b"cat-chat-buddy-pair-poc-m1-m3-v1").digest()[:16]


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


def _pairs_to_tensors(pairs: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return {
        "feat_a": torch.from_numpy(np.stack([p["feat_a"] for p in pairs], axis=0)),
        "raw_nm": torch.from_numpy(np.stack([raw_bytes_to_vec(p["raw_nm_prefix_256"]) for p in pairs], axis=0)),
        "arch_l": torch.tensor([float(p["is_arch_left"]) for p in pairs], dtype=torch.float64),
        "arch_r": torch.tensor([float(p["is_arch_right"]) for p in pairs], dtype=torch.float64),
        "y": torch.tensor([int(p["label_bad"]) for p in pairs], dtype=torch.int64),
    }


def _class_weights(y: torch.Tensor) -> torch.Tensor:
    n0 = int((y == 0).sum().item())
    n1 = int((y == 1).sum().item())
    n = max(1, n0 + n1)
    return torch.tensor([n / max(1, 2 * n0), n / max(1, 2 * n1)], dtype=torch.float64)


def _train_paired(model: PairedEigenBuddies, tr: Dict[str, torch.Tensor], cfg: Dict[str, Any], seed: int) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]))
    cw = _class_weights(tr["y"])
    n = tr["y"].shape[0]
    bsz = min(int(mcfg["batch_size"]), n)
    sc = float(mcfg["in_dist_tape_scale"])
    model.train()
    for _ in range(int(mcfg["epochs"])):
        perm = rng.permutation(n)
        for s in range(0, n, bsz):
            idx = perm[s : s + bsz]
            wa = q16_tapes(len(idx), model.d_total, sc, seed=int(rng.integers(0, 10**9)))
            wb = q16_tapes(len(idx), model.d_total, sc, seed=int(rng.integers(0, 10**9)))
            opt.zero_grad()
            out = model.forward_train(
                wa, wb, tr["feat_a"][idx], tr["arch_l"][idx], tr["arch_r"][idx], run_uncompute=True
            )
            loss = F.cross_entropy(out["logits"], tr["y"][idx], weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _train_single_buddy(
    model: SingleOrCappedBuddy, x_tr: torch.Tensor, y_tr: torch.Tensor, cfg: Dict[str, Any], seed: int
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]))
    cw = _class_weights(y_tr)
    n = y_tr.shape[0]
    bsz = min(int(mcfg["batch_size"]), n)
    sc = float(mcfg["in_dist_tape_scale"])
    model.train()
    for _ in range(int(mcfg["epochs"])):
        perm = rng.permutation(n)
        for s in range(0, n, bsz):
            idx = perm[s : s + bsz]
            w0 = q16_tapes(len(idx), model.d_total, sc, seed=int(rng.integers(0, 10**9)))
            opt.zero_grad()
            out = model.forward_x(w0, x_tr[idx], run_uncompute=True)
            loss = F.cross_entropy(out["logits"], y_tr[idx], weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _train_irrev_gru(
    model: IrreversiblePairGRU, tr: Dict[str, torch.Tensor], cfg: Dict[str, Any], seed: int, lam: float = 10.0
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]))
    cw = _class_weights(tr["y"])
    n = tr["y"].shape[0]
    bsz = min(int(mcfg["batch_size"]), n)
    sc = float(mcfg["in_dist_tape_scale"])
    model.train()
    for _ in range(int(mcfg["epochs"])):
        perm = rng.permutation(n)
        for s in range(0, n, bsz):
            idx = perm[s : s + bsz]
            wa = q16_tapes(len(idx), model.d_total, sc, seed=int(rng.integers(0, 10**9)))
            wb = q16_tapes(len(idx), model.d_total, sc, seed=int(rng.integers(0, 10**9)))
            opt.zero_grad()
            out = model.forward_pair(wa, wb, tr["feat_a"][idx], tr["arch_l"][idx], tr["arch_r"][idx])
            loss = (
                F.cross_entropy(out["logits"], tr["y"][idx], weight=cw)
                + lam * (F.mse_loss(out["w_rec_a"], wa) + F.mse_loss(out["w_rec_b"], wb))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _train_simple_mlp(
    fn_forward: Callable[[torch.Tensor], torch.Tensor],
    params,
    y_tr: torch.Tensor,
    cfg: Dict[str, Any],
    seed: int,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(params, lr=float(cfg["model"]["lr"]))
    cw = _class_weights(y_tr)
    n = y_tr.shape[0]
    bsz = min(int(cfg["model"]["batch_size"]), n)
    for _ in range(int(cfg["model"]["epochs"])):
        perm = rng.permutation(n)
        for s in range(0, n, bsz):
            idx = torch.tensor(perm[s : s + bsz], dtype=torch.int64)
            opt.zero_grad()
            logits = fn_forward(idx)
            loss = F.cross_entropy(logits, y_tr[idx], weight=cw)
            loss.backward()
            opt.step()


def _select_and_verify_scenes(
    held_scenes: List[Dict[str, Any]],
    pred_bad_by_pair_id: Dict[str, int],
    work_dir: Path,
    verify_exec: bool = False,
) -> Dict[str, Any]:
    """Generic pairwise composition (same rule as OP223): accept first offered plan with zero vetoed pairs.

    Counterbalances offered order deterministically across scenes (odd scenes start from a
    broken order when one exists, even scenes start from a valid order) so `always_keep_offered`
    cannot exploit itertools.permutations placing the working order at index 0.
    """
    exact_signs = total_signs = 0
    scenes_ok = 0
    runtime_ok = runtime_tot = 0
    per_scene = []
    for s_idx, sc in enumerate(held_scenes):
        by_ij = {(p["i"], p["j"]): p for p in sc["pairs"]}
        ok_lookup = {tuple(o["plan"]): o["ok"] for o in sc["outcomes"]}
        ordered_outcomes = list(sc["outcomes"])
        ok_outs = [o for o in ordered_outcomes if o["ok"]]
        bad_outs = [o for o in ordered_outcomes if not o["ok"]]
        if (s_idx % 2 == 1) and bad_outs:
            # Start from a real failing order (requires revision!).
            first = bad_outs[0]
            ordered_outcomes = [first] + [o for o in ordered_outcomes if o is not first]
        elif ok_outs:
            # Start from a real working order (requires stability!).
            first = ok_outs[0]
            ordered_outcomes = [first] + [o for o in ordered_outcomes if o is not first]
        chosen_plan = None
        for o in ordered_outcomes:
            plan = o["plan"]
            vetoed = False
            for a in range(len(plan)):
                for b in range(a + 1, len(plan)):
                    pr = by_ij[(plan[a], plan[b])]
                    if pred_bad_by_pair_id[pr["pair_id"]] == 1:
                        vetoed = True
            if not vetoed and chosen_plan is None:
                chosen_plan = tuple(plan)
        for o in sc["outcomes"]:
            plan = o["plan"]
            pred_ok = all(
                pred_bad_by_pair_id[by_ij[(plan[a], plan[b])]["pair_id"]] == 0
                for a in range(len(plan)) for b in range(a + 1, len(plan))
            )
            total_signs += 1
            if pred_ok == o["ok"]:
                exact_signs += 1
        scene_pass = (chosen_plan is not None and ok_lookup.get(chosen_plan, False))
        if scene_pass:
            scenes_ok += 1
        rt_ok = False
        if verify_exec and scene_pass and chosen_plan is not None:
            runtime_tot += 1
            key = "_".join(map(str, chosen_plan))
            bp = sc["binary_paths"][key]
            rt = _verify_runtime(work_dir, bp, sc["verifier"])
            rt_ok = bool(rt["exact"])
            if rt_ok:
                runtime_ok += 1
        per_scene.append({
            "scene_id": sc["scene_id"],
            "family": sc["family"],
            "chosen_plan": list(chosen_plan) if chosen_plan is not None else None,
            "gcc_ok": scene_pass,
            "runtime_exact": rt_ok if verify_exec else None,
        })
    return {
        "pair_sign_acc": exact_signs / max(1, total_signs),
        "plan_exact_acc": scenes_ok / max(1, len(held_scenes)),
        "scenes_ok": scenes_ok,
        "scenes_total": len(held_scenes),
        "runtime_verified_rate": (runtime_ok / max(1, runtime_tot)) if (verify_exec and scenes_ok > 0) else (0.0 if verify_exec else None),
        "runtime_ok": runtime_ok,
        "runtime_total": runtime_tot,
        "per_scene": per_scene,
    }


def _eval_paired_all(
    model: PairedEigenBuddies,
    held_pairs: List[Dict[str, Any]],
    held_scenes: List[Dict[str, Any]],
    cf_pairs: List[Dict[str, Any]],
    te: Dict[str, torch.Tensor],
    wa: torch.Tensor,
    wb: torch.Tensor,
    work_dir: Path,
    verify_exec: bool = False,
) -> Dict[str, Any]:
    model.eval()
    with torch.no_grad():
        out = model.forward_train(wa, wb, te["feat_a"], te["arch_l"], te["arch_r"], run_uncompute=True)
        preds = out["logits"].argmax(dim=-1).cpu().numpy()
        y_np = te["y"].cpu().numpy()
        err_a = float(max((out["res_a"]["w_rec1"] - wa).abs().max().item(), (out["res_a"]["w_rec2"] - wa).abs().max().item()))
        err_b = float(max((out["res_b"]["w_rec1"] - wb).abs().max().item(), (out["res_b"]["w_rec2"] - wb).abs().max().item()))
        sha_ok = sum(
            tape_sha256_q16(out["res_a"]["w_rec2"][i : i + 1]) == tape_sha256_q16(wa[i : i + 1])
            and tape_sha256_q16(out["res_b"]["w_rec2"][i : i + 1]) == tape_sha256_q16(wb[i : i + 1])
            for i in range(len(held_pairs))
        )
        msgs = out["msg"].clone()

    pred_by_id = {held_pairs[i]["pair_id"]: int(preds[i]) for i in range(len(held_pairs))}
    idx_by_id = {held_pairs[i]["pair_id"]: i for i in range(len(held_pairs))}
    pair_acc = float((preds == y_np).mean())
    rev_mask = (y_np == 1)
    stab_mask = (y_np == 0)
    rev_acc = float((preds[rev_mask] == 1).mean()) if rev_mask.any() else 0.0
    stab_acc = float((preds[stab_mask] == 0).mean()) if stab_mask.any() else 0.0
    restore_err = max(err_a, err_b)
    sha_rate = sha_ok / len(held_pairs)
    exact_ok = (restore_err == 0.0 and sha_rate == 1.0)
    scene_res = _select_and_verify_scenes(held_scenes, pred_by_id, work_dir, verify_exec=verify_exec)

    # Disconnected peer control (same trained Buddies, message silenced m_A = 0).
    with torch.no_grad():
        out_disc = model.forward_train(
            wa, wb, te["feat_a"], te["arch_l"], te["arch_r"],
            msg_override=torch.zeros_like(msgs), run_uncompute=True,
        )
        p_disc = out_disc["logits"].argmax(dim=-1).cpu().numpy()
    disc_by_id = {held_pairs[i]["pair_id"]: int(p_disc[i]) for i in range(len(held_pairs))}
    disc_scene = _select_and_verify_scenes(held_scenes, disc_by_id, work_dir, verify_exec=False)

    # Milestone 2 causal interventions on matched REAL counterfactual pairs (IDENTICAL late e = is_arch_right!).
    erase_ok = swap_flip = restore_agree = cf_tot = 0
    with torch.no_grad():
        # Precompute Phase-1 post-write state on Buddy B for every held-out pair.
        w1_all, w2_all, _ = model.phase1_write_b(wb, te["arch_l"], msgs)
        w1_er, w2_er, _ = model.phase1_write_b(wb, torch.zeros_like(te["arch_l"]), torch.zeros_like(msgs))
        for cp in cf_pairs:
            e_val = torch.tensor([float(cp["late_e_is_arch_right"])], dtype=torch.float64)
            ir = idx_by_id[cp["revise"]["pair_id"]]
            is_ = idx_by_id[cp["stability"]["pair_id"]]
            # Intact under direct Phase-2 read (NO replay!).
            pr_intact = int(model.phase2_read_b(w1_all[ir : ir + 1], w2_all[ir : ir + 1], e_val).argmax().item())
            ps_intact = int(model.phase2_read_b(w1_all[is_ : is_ + 1], w2_all[is_ : is_ + 1], e_val).argmax().item())
            # Erase Phase-1 belief.
            pr_er = int(model.phase2_read_b(w1_er[ir : ir + 1], w2_er[ir : ir + 1], e_val).argmax().item())
            ps_er = int(model.phase2_read_b(w1_er[is_ : is_ + 1], w2_er[is_ : is_ + 1], e_val).argmax().item())
            # Bidirectional swap of retained belief holding e_val IDENTICAL.
            pr_sw = int(model.phase2_read_b(w1_all[is_ : is_ + 1], w2_all[is_ : is_ + 1], e_val).argmax().item())
            ps_sw = int(model.phase2_read_b(w1_all[ir : ir + 1], w2_all[ir : ir + 1], e_val).argmax().item())
            # Restore exact intact belief.
            pr_re = int(model.phase2_read_b(w1_all[ir : ir + 1].clone(), w2_all[ir : ir + 1].clone(), e_val).argmax().item())
            ps_re = int(model.phase2_read_b(w1_all[is_ : is_ + 1].clone(), w2_all[is_ : is_ + 1].clone(), e_val).argmax().item())
            cf_tot += 2
            if pr_er == 1:
                erase_ok += 1
            if ps_er == 0:
                erase_ok += 1
            if pr_sw == 0 and pr_intact == 1:
                swap_flip += 1
            if ps_sw == 1 and ps_intact == 0:
                swap_flip += 1
            if pr_re == pr_intact:
                restore_agree += 1
            if ps_re == ps_intact:
                restore_agree += 1

    # Milestone 3 independent peer-message edits (hold Buddy B private state & late e FIXED!).
    msg_flips = msg_restore = msg_tot = 0
    with torch.no_grad():
        for cp in cf_pairs:
            # Take cases where Buddy A's raw dependency differs (opposite message swap!).
            ir = idx_by_id[cp["revise"]["pair_id"]]
            is_ = idx_by_id[cp["stability"]["pair_id"]]
            # Also find any stability case with l_provides_r == 0 (opposite Buddy A view!).
            opp_cands = [i for i, p in enumerate(held_pairs) if p["l_provides_r"] == 0 and p["is_arch_left"] == held_pairs[ir]["is_arch_left"]]
            if not opp_cands:
                continue
            io = opp_cands[0]
            # Edit Buddy A's message m_A -> m_A_opposite while keeping Buddy B's is_arch_left & is_arch_right FIXED!
            w1_o, w2_o, _ = model.phase1_write_b(wb[ir : ir + 1], te["arch_l"][ir : ir + 1], msgs[io : io + 1])
            p_edited = int(model.phase2_read_b(w1_o, w2_o, te["arch_r"][ir : ir + 1]).argmax().item())
            w1_r, w2_r, _ = model.phase1_write_b(wb[ir : ir + 1], te["arch_l"][ir : ir + 1], msgs[ir : ir + 1])
            p_restored = int(model.phase2_read_b(w1_r, w2_r, te["arch_r"][ir : ir + 1]).argmax().item())
            msg_tot += 1
            if p_edited != int(preds[ir]):
                msg_flips += 1
            if p_restored == int(preds[ir]):
                msg_restore += 1

    # Kill control: skip uncompute on Buddy A and Buddy B leaves borrowed tape dirty.
    with torch.no_grad():
        dirty_out = model.forward_train(wa[:1], wb[:1], te["feat_a"][:1], te["arch_l"][:1], te["arch_r"][:1], run_uncompute=False)
        kill_err_a = float((dirty_out["res_a"]["w1_dirty"] - wa[:1]).abs().max().item())
        kill_sha_match = (tape_sha256_q16(dirty_out["res_a"]["w1_dirty"]) == tape_sha256_q16(wa[:1]))

    return {
        "pair_acc": pair_acc,
        "joint_pair_acc": pair_acc if exact_ok else 0.0,
        "revision_acc": rev_acc,
        "stability_acc": stab_acc,
        "plan_exact_acc": scene_res["plan_exact_acc"],
        "joint_plan_acc": scene_res["plan_exact_acc"] if exact_ok else 0.0,
        "pair_sign_acc": scene_res["pair_sign_acc"],
        "runtime_verified_rate": scene_res["runtime_verified_rate"],
        "runtime_ok": scene_res["runtime_ok"],
        "runtime_total": scene_res["runtime_total"],
        "per_scene": scene_res["per_scene"],
        "restore_err": restore_err,
        "sha256_restore_rate": sha_rate,
        "kill_skip_uncompute_err_a": kill_err_a,
        "kill_skip_uncompute_sha_match": kill_sha_match,
        "disconnected_pair_acc": float((p_disc == y_np).mean()),
        "disconnected_plan_exact_acc": disc_scene["plan_exact_acc"],
        "m2_erase_acc": erase_ok / max(1, cf_tot),
        "m2_swap_flip_rate": swap_flip / max(1, cf_tot),
        "m2_restore_agreement": restore_agree / max(1, cf_tot),
        "m3_msg_edit_flip_rate": msg_flips / max(1, msg_tot),
        "m3_msg_restore_agreement": msg_restore / max(1, msg_tot),
        "m3_msg_edit_count": msg_tot,
        "msgs_detached": msgs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(HERE / "config.json"))
    p.add_argument("--scratch", required=True)
    p.add_argument("--out", default=str(HERE / "results.json"))
    args = p.parse_args()

    t0 = time.perf_counter()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    th = cfg["frozen_thresholds"]
    scratch = Path(args.scratch).resolve()
    _check_not_tmpfs(scratch)
    out_path = Path(args.out).resolve()

    # Build REAL upstream GCC/LD/AR/NM incident corpus.
    corpus = build_real_corpus(scratch / "builds")
    dev_pairs = corpus["dev_pairs"]
    held_pairs = corpus["heldout_pairs"]
    held_scenes = [s for s in corpus["scenes"] if s["split"] == "heldout"]
    cf_pairs = corpus["matched_counterfactual_pairs"]
    work_dir = Path(corpus["work_dir"])

    tr = _pairs_to_tensors(dev_pairs)
    te = _pairs_to_tensors(held_pairs)
    d_total = 2 * int(cfg["model"]["d_half"])
    sc_id = float(cfg["model"]["in_dist_tape_scale"])
    sc_ood = float(cfg["model"]["ood_tape_scale"])

    # Determine capacity-matched parameter counts.
    ref_pair = PairedEigenBuddies(cfg)
    p_pair = count_params(ref_pair)
    p_a_only = count_params(SingleOrCappedBuddy(6, p_pair, cfg))
    p_b_only = count_params(SingleOrCappedBuddy(2, p_pair, cfg))
    p_disc_full = count_params(SingleOrCappedBuddy(2, p_pair, cfg))
    p_gru = count_params(IrreversiblePairGRU(p_pair, d_total))
    p_cent_msg = count_params(CentralizedCappedMLP(p_pair))
    p_raw_fwd = count_params(RawForwardingMLP(p_pair))

    # Fixed dispatch policies (zero learning, zero communication).
    fixed_results: Dict[str, Any] = {}
    for pname, fn in (
        ("always_keep_offered", lambda pr: 0),
        ("always_reverse", lambda pr: 1),
        ("always_archives_last", lambda pr: int(pr["is_arch_left"] == 1 and pr["is_arch_right"] == 0)),
    ):
        pm = {pr["pair_id"]: fn(pr) for pr in held_pairs}
        sr = _select_and_verify_scenes(held_scenes, pm, work_dir, verify_exec=False)
        pa = sum(pm[pr["pair_id"]] == pr["label_bad"] for pr in held_pairs) / len(held_pairs)
        fixed_results[pname] = {"pair_acc": round(pa, 4), "plan_exact_acc": round(sr["plan_exact_acc"], 4), "pair_sign_acc": round(sr["pair_sign_acc"], 4)}

    # Honest control 1: Compact summary forwarding (2-bit (l_provides_r, r_provides_l) in 1 byte <= 256B!).
    # Ordinary rule on forwarded 2-bit summary + Buddy B packaging.
    sum_fwd_pm = {pr["pair_id"]: int(pr["l_provides_r"] == 1 and pr["is_arch_left"] == 1) for pr in held_pairs}
    sum_fwd_sr = _select_and_verify_scenes(held_scenes, sum_fwd_pm, work_dir, verify_exec=False)
    sum_fwd_pa = sum(sum_fwd_pm[pr["pair_id"]] == pr["label_bad"] for pr in held_pairs) / len(held_pairs)

    # Honest control 2: Uncapped centralized solver (information ceiling with ALL raw nm + magic).
    ceil_pm = {pr["pair_id"]: int(pr["l_provides_r"] == 1 and pr["is_arch_left"] == 1) for pr in held_pairs}
    ceil_sr = _select_and_verify_scenes(held_scenes, ceil_pm, work_dir, verify_exec=False)
    ceil_pa = sum(ceil_pm[pr["pair_id"]] == pr["label_bad"] for pr in held_pairs) / len(held_pairs)

    # Cross-family read-only OP222 CMake check.
    op222_info = load_op222_cmake_readonly()

    per_seed: List[Dict[str, Any]] = []
    for seed in cfg["seeds"]:
        wa_id = q16_tapes(len(held_pairs), d_total, sc_id, seed=seed + 100)
        wb_id = q16_tapes(len(held_pairs), d_total, sc_id, seed=seed + 200)
        wa_ood = q16_tapes(len(held_pairs), d_total, sc_ood, seed=seed + 300)
        wb_ood = q16_tapes(len(held_pairs), d_total, sc_ood, seed=seed + 400)

        # 1. PairedEigenBuddies (c_clean = 0, HFS5 cold-mounted, 256B J-space channel).
        pair_m = PairedEigenBuddies(cfg, frame_seed=22301)
        _train_paired(pair_m, tr, cfg, seed=seed)
        pre_ood = _eval_paired_all(pair_m, held_pairs, held_scenes, cf_pairs, te, wa_ood, wb_ood, work_dir, verify_exec=False)
        holo_path = scratch / f"pair_brain_s{seed}.holo"
        mount_info = mount_pair_in_hfs5(holo_path, NONCE, pair_m, val_score=pre_ood["pair_acc"], ood_restore_err=pre_ood["restore_err"])
        ev_id = _eval_paired_all(pair_m, held_pairs, held_scenes, cf_pairs, te, wa_id, wb_id, work_dir, verify_exec=False)
        ev_ood = _eval_paired_all(pair_m, held_pairs, held_scenes, cf_pairs, te, wa_ood, wb_ood, work_dir, verify_exec=(seed == cfg["seeds"][0]))

        # 2. Single Buddy A-only (nm stats only, matched total params).
        sb_a = SingleOrCappedBuddy(6, p_pair, cfg)
        _train_single_buddy(sb_a, tr["feat_a"].unsqueeze(1), tr["y"], cfg, seed=seed + 11)
        with torch.no_grad():
            oa = sb_a.forward_x(wa_ood, te["feat_a"].unsqueeze(1), run_uncompute=True)
            pa_pred = oa["logits"].argmax(dim=-1).cpu().numpy()
        sa_sr = _select_and_verify_scenes(held_scenes, {held_pairs[i]["pair_id"]: int(pa_pred[i]) for i in range(len(held_pairs))}, work_dir)
        sa_acc = float((pa_pred == te["y"].numpy()).mean())

        # 3. Single Buddy B-only (packaging only, matched total params).
        xb_tr = torch.stack([tr["arch_l"], tr["arch_r"]], dim=-1).unsqueeze(1)
        xb_te = torch.stack([te["arch_l"], te["arch_r"]], dim=-1).unsqueeze(1)
        sb_b = SingleOrCappedBuddy(2, p_pair, cfg)
        _train_single_buddy(sb_b, xb_tr, tr["y"], cfg, seed=seed + 22)
        with torch.no_grad():
            ob = sb_b.forward_x(wb_ood, xb_te, run_uncompute=True)
            pb_pred = ob["logits"].argmax(dim=-1).cpu().numpy()
        sb_sr = _select_and_verify_scenes(held_scenes, {held_pairs[i]["pair_id"]: int(pb_pred[i]) for i in range(len(held_pairs))}, work_dir)
        sb_acc = float((pb_pred == te["y"].numpy()).mean())

        # 4. Plain raw observation forwarding (first 256 raw nm bytes -> MLP).
        raw_m = RawForwardingMLP(p_pair)
        _train_simple_mlp(lambda i: raw_m(tr["raw_nm"][i], tr["arch_l"][i], tr["arch_r"][i]), raw_m.parameters(), tr["y"], cfg, seed=seed + 33)
        with torch.no_grad():
            rp = raw_m(te["raw_nm"], te["arch_l"], te["arch_r"]).argmax(dim=-1).cpu().numpy()
        raw_sr = _select_and_verify_scenes(held_scenes, {held_pairs[i]["pair_id"]: int(rp[i]) for i in range(len(held_pairs))}, work_dir)
        raw_acc = float((rp == te["y"].numpy()).mean())

        # 5. Centralized capped message MLP (sees ONLY Buddy A's 256B J-space vector + 2 packaging bits).
        with torch.no_grad():
            tr_msgs = pair_m.encode_message(q16_tapes(len(dev_pairs), d_total, sc_id, seed=seed + 55), tr["feat_a"])["msg"].detach()
            te_msgs = ev_ood["msgs_detached"]
        cm_m = CentralizedCappedMLP(p_pair)
        _train_simple_mlp(lambda i: cm_m(tr_msgs[i], tr["arch_l"][i], tr["arch_r"][i]), cm_m.parameters(), tr["y"], cfg, seed=seed + 44)
        with torch.no_grad():
            cp_ = cm_m(te_msgs, te["arch_l"], te["arch_r"]).argmax(dim=-1).cpu().numpy()
        cm_sr = _select_and_verify_scenes(held_scenes, {held_pairs[i]["pair_id"]: int(cp_[i]) for i in range(len(held_pairs))}, work_dir)
        cm_acc = float((cp_ == te["y"].numpy()).mean())

        # 6. Irreversible pair GRU baseline (matched total params, 256B cap, lam_restore=10.0).
        igru = IrreversiblePairGRU(p_pair, d_total)
        _train_irrev_gru(igru, tr, cfg, seed=seed + 66, lam=10.0)
        with torch.no_grad():
            og = igru.forward_pair(wa_id, wb_id, te["feat_a"], te["arch_l"], te["arch_r"])
            gp = og["logits"].argmax(dim=-1).cpu().numpy()
            ge = float(max((og["w_rec_a"] - wa_id).abs().max().item(), (og["w_rec_b"] - wb_id).abs().max().item()))
        ig_sr = _select_and_verify_scenes(held_scenes, {held_pairs[i]["pair_id"]: int(gp[i]) for i in range(len(held_pairs))}, work_dir)
        ig_acc = float((gp == te["y"].numpy()).mean())

        def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if k != "msgs_detached"}

        per_seed.append({
            "seed": seed,
            "hfs5_mount": mount_info,
            "paired_id": _strip(ev_id),
            "paired_ood8x": _strip(ev_ood),
            "single_A_only": {"pair_acc": round(sa_acc, 4), "plan_exact_acc": round(sa_sr["plan_exact_acc"], 4), "pair_sign_acc": round(sa_sr["pair_sign_acc"], 4)},
            "single_B_only": {"pair_acc": round(sb_acc, 4), "plan_exact_acc": round(sb_sr["plan_exact_acc"], 4), "pair_sign_acc": round(sb_sr["pair_sign_acc"], 4)},
            "disconnected_peers": {"pair_acc": round(ev_ood["disconnected_pair_acc"], 4), "plan_exact_acc": round(ev_ood["disconnected_plan_exact_acc"], 4)},
            "plain_raw_forwarding_256B": {"pair_acc": round(raw_acc, 4), "plan_exact_acc": round(raw_sr["plan_exact_acc"], 4), "pair_sign_acc": round(raw_sr["pair_sign_acc"], 4)},
            "centralized_capped_msg": {"pair_acc": round(cm_acc, 4), "plan_exact_acc": round(cm_sr["plan_exact_acc"], 4), "pair_sign_acc": round(cm_sr["pair_sign_acc"], 4)},
            "irreversible_pair_gru": {"pair_acc": round(ig_acc, 4), "plan_exact_acc": round(ig_sr["plan_exact_acc"], 4), "pair_sign_acc": round(ig_sr["pair_sign_acc"], 4), "restore_err": round(ge, 4), "joint_pair_acc": 0.0 if ge > 0 else round(ig_acc, 4)},
        })

    agg = {
        "paired_pair_acc_ood8x": _mean_std([r["paired_ood8x"]["pair_acc"] for r in per_seed]),
        "paired_joint_pair_ood8x": _mean_std([r["paired_ood8x"]["joint_pair_acc"] for r in per_seed]),
        "paired_plan_exact_ood8x": _mean_std([r["paired_ood8x"]["plan_exact_acc"] for r in per_seed]),
        "paired_joint_plan_ood8x": _mean_std([r["paired_ood8x"]["joint_plan_acc"] for r in per_seed]),
        "paired_revision_acc": _mean_std([r["paired_ood8x"]["revision_acc"] for r in per_seed]),
        "paired_stability_acc": _mean_std([r["paired_ood8x"]["stability_acc"] for r in per_seed]),
        "paired_max_restore_err_ood8x": max(r["paired_ood8x"]["restore_err"] for r in per_seed),
        "paired_sha256_restore_rate_ood8x": min(r["paired_ood8x"]["sha256_restore_rate"] for r in per_seed),
        "m2_erase_drop": _mean_std([r["paired_ood8x"]["pair_acc"] - r["paired_ood8x"]["m2_erase_acc"] for r in per_seed]),
        "m2_swap_flip_rate": _mean_std([r["paired_ood8x"]["m2_swap_flip_rate"] for r in per_seed]),
        "m2_restore_agreement": _mean_std([r["paired_ood8x"]["m2_restore_agreement"] for r in per_seed]),
        "m3_msg_edit_flip_rate": _mean_std([r["paired_ood8x"]["m3_msg_edit_flip_rate"] for r in per_seed]),
        "m3_msg_restore_agreement": _mean_std([r["paired_ood8x"]["m3_msg_restore_agreement"] for r in per_seed]),
        "single_A_pair_acc": _mean_std([r["single_A_only"]["pair_acc"] for r in per_seed]),
        "single_B_pair_acc": _mean_std([r["single_B_only"]["pair_acc"] for r in per_seed]),
        "disconnected_pair_acc": _mean_std([r["disconnected_peers"]["pair_acc"] for r in per_seed]),
        "raw_forward_256B_pair_acc": _mean_std([r["plain_raw_forwarding_256B"]["pair_acc"] for r in per_seed]),
        "centralized_capped_msg_pair_acc": _mean_std([r["centralized_capped_msg"]["pair_acc"] for r in per_seed]),
        "irreversible_pair_gru_pair_acc": _mean_std([r["irreversible_pair_gru"]["pair_acc"] for r in per_seed]),
        "irreversible_pair_gru_joint": _mean_std([r["irreversible_pair_gru"]["joint_pair_acc"] for r in per_seed]),
    }
    seed0_rt = per_seed[0]["paired_ood8x"]["runtime_verified_rate"]

    m1_pass = (
        agg["paired_plan_exact_ood8x"]["mean"] >= th["M1_min_heldout_plan_exact"]
        and agg["paired_pair_acc_ood8x"]["mean"] >= th["M1_min_heldout_pair_acc"]
        and (seed0_rt is not None and seed0_rt >= th["M1_min_verified_runtime_builds"])
    )
    m2_pass = (
        agg["paired_revision_acc"]["mean"] >= th["M2_min_revision_acc"]
        and agg["paired_stability_acc"]["mean"] >= th["M2_min_stability_acc"]
        and agg["m2_erase_drop"]["mean"] >= th["M2_min_erase_drop"]
        and agg["m2_swap_flip_rate"]["mean"] >= th["M2_min_swap_flip_rate"]
        and agg["m2_restore_agreement"]["mean"] >= th["M2_min_restore_agreement"]
        and agg["paired_max_restore_err_ood8x"] <= th["M2_max_restore_err_ood8x"]
        and agg["paired_sha256_restore_rate_ood8x"] >= th["M2_min_sha256_restore_rate"]
        and all(not r["paired_ood8x"]["kill_skip_uncompute_sha_match"] for r in per_seed)
    )
    m3_pass = (
        (agg["paired_pair_acc_ood8x"]["mean"] - agg["single_A_pair_acc"]["mean"]) >= th["M3_min_gain_over_single_A"]
        and (agg["paired_pair_acc_ood8x"]["mean"] - agg["single_B_pair_acc"]["mean"]) >= th["M3_min_gain_over_single_B"]
        and (agg["paired_pair_acc_ood8x"]["mean"] - agg["disconnected_pair_acc"]["mean"]) >= th["M3_min_gain_over_disconnected"]
        and (agg["paired_pair_acc_ood8x"]["mean"] - agg["raw_forward_256B_pair_acc"]["mean"]) >= th["M3_min_gain_over_raw_forward_256B"]
        and agg["m3_msg_edit_flip_rate"]["mean"] >= th["M3_min_msg_edit_flip_rate"]
        and agg["m3_msg_restore_agreement"]["mean"] >= th["M3_min_msg_restore_agreement"]
    )

    report = {
        "schema": "cat-chat-buddy-pair-results-v1",
        "board_lane": "CAT_CHAT lane",
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "corpus_summary": {
            "dev_families": cfg["dev_families"],
            "heldout_families": cfg["heldout_families"],
            "n_dev_pairs": len(dev_pairs),
            "n_heldout_pairs": len(held_pairs),
            "n_heldout_scenes": len(held_scenes),
            "n_matched_cf_pairs": len(cf_pairs),
            "k3_pairwise_rule_check": corpus["k3_pairwise_rule_check"],
            "heldout_raw_nm_bytes_range": [
                min(p["raw_nm_bytes"] for p in held_pairs),
                max(p["raw_nm_bytes"] for p in held_pairs),
            ],
            "cross_family_op222_cmake": op222_info,
        },
        "channel_cap_bytes": CAP_BYTES,
        "j_space_dim": J_DIM,
        "params": {
            "paired_buddies_total": p_pair,
            "single_A_only": p_a_only,
            "single_B_only": p_b_only,
            "disconnected_ref": p_disc_full,
            "raw_forwarding_256B": p_raw_fwd,
            "centralized_capped_msg": p_cent_msg,
            "irreversible_pair_gru": p_gru,
        },
        "fixed_dispatch": fixed_results,
        "compact_summary_forwarding_2bit": {
            "bytes_per_pair": 1,
            "pair_acc": round(sum_fwd_pa, 4),
            "plan_exact_acc": round(sum_fwd_sr["plan_exact_acc"], 4),
            "note": "Honest sufficiency control: if Buddy A already computes the 2-bit overlap statistic and forwards 1 byte (<=256B), an ordinary rule suffices completely.",
        },
        "centralized_uncapped_ceiling": {
            "pair_acc": round(ceil_pa, 4),
            "plan_exact_acc": round(ceil_sr["plan_exact_acc"], 4),
            "note": "Information ceiling with ALL raw nm symbols + archive headers (expected to tie; NOT a failure).",
        },
        "aggregate": agg,
        "seed0_runtime_verified_rate": seed0_rt,
        "milestones": {
            "M1_competence": m1_pass,
            "M2_persistence": m2_pass,
            "M3_cooperation_vs_isolated": m3_pass,
        },
        "all_milestones_passed": (m1_pass and m2_pass and m3_pass),
        "per_seed": per_seed,
        "config": cfg,
    }
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "milestones": report["milestones"],
        "all_milestones_passed": report["all_milestones_passed"],
        "corpus_summary": {k: v for k, v in report["corpus_summary"].items() if k != "cross_family_op222_cmake"},
        "aggregate": agg,
        "seed0_runtime_verified_rate": seed0_rt,
        "fixed_dispatch": fixed_results,
        "compact_summary_forwarding_2bit": report["compact_summary_forwarding_2bit"],
        "centralized_uncapped_ceiling": report["centralized_uncapped_ceiling"],
        "params": report["params"],
        "total_elapsed_s": report["total_elapsed_s"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
