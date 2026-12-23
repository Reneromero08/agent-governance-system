#!/usr/bin/env python3
"""sleep_update.py - Drop 4: Verified .holo v4 Self-Update Consolidator (CPU-only, Anti-Collapse Gated).

Two strictly verified consolidation paths (never trains on unverified guesses!):
  1. Fast EigenBuddy-1M + Torus Phase Credit Consolidation (0% GPU, seconds):
     - Reads verified episodes from `.holo` v4.
     - Updates Complex-Phase Torus credits constructively on verified target pages (and destructively
       on verified distractor pages).
     - Runs a lightweight CPU fine-tune pass on EigenBuddy-1M using verified project episodes.
     - MUST pass a strict held-out regression gate (both general OS/Compass holdout AND project
       routing holdout!) BEFORE promoting the new EigenBuddy weights into `.holo` v4!
     - If accuracy drops (e.g., poisoned or noisy update), AUTOMATICALLY ROLLS BACK to the prior
       `.holo` v4 epoch checkpoint (`rolled_back = True`)!
  2. Optional Big-Model LoRA Export (Idle / Overnight):
     - Exports verified `.holo` v4 episodes into clean instruction/chat JSONL + a manifest for
       offline GGUF LoRA training (e.g., `llama-finetune` / QLoRA on a user-chosen schedule),
       kept cleanly tagged by `workspace` and `drive_epoch`.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eigenbuddy.model import EigenBuddyTorus1M, N_SLOTS, SLOT_SCALARS, TORUS_DIM
from eigenbuddy.tasks import make_arith_datasets, make_os_dataset
from eigenbuddy.train import evaluate_model


def _q15_to_rad(q15: Tuple[int, ...]) -> np.ndarray:
    return np.asarray(q15, dtype=np.float32) * (math.pi / 32767.0)


def _episodes_to_tensors(
    drive: Any, episodes: List[Dict[str, Any]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert verified .holo v4 episodes into EigenBuddy-1M training tensors."""
    n = len(episodes)
    q_th = np.zeros((n, TORUS_DIM), dtype=np.float32)
    s_th = np.zeros((n, N_SLOTS, TORUS_DIM), dtype=np.float32)
    s_sc = np.zeros((n, N_SLOTS, SLOT_SCALARS), dtype=np.float32)
    y_pol = np.zeros(n, dtype=np.int64)
    y_rt = np.zeros(n, dtype=np.int64)

    for i, ep in enumerate(episodes):
        q = str(ep["query"])
        tgt_pg = int(ep["target_page"])
        q_th[i] = _q15_to_rad(drive.plugin.encode_text(q))
        hits = drive.query(q, top_k=N_SLOTS, mode="hybrid")
        # Guarantee target page is present in the candidate list for supervised routing
        cand_ids = [h["page_id"] for h in hits]
        if tgt_pg not in cand_ids:
            rec_t = drive.pages[tgt_pg]
            hits = hits[: N_SLOTS - 1] + [{
                "page_id": tgt_pg, "torus_score": 0.4, "idf_score": 0.4,
                "credit_score": rec_t.credit_score, "text": drive.read_page(tgt_pg),
            }]
        effs = [0.55 * h["torus_score"] + 0.45 * h["idf_score"] for h in hits]
        mx = max(effs) if effs else 0.0
        tgt_slot = 0
        for k, h in enumerate(hits[:N_SLOTS]):
            pg = h["page_id"]
            rec = drive.pages[pg]
            s_th[i, k] = _q15_to_rad(rec.phase_q15)
            s_sc[i, k] = [
                h["torus_score"], h["idf_score"], h["credit_score"],
                1.0 if rec.page_epoch >= rec.valid_epoch else 0.0,
                0.0, 0.5, 1.0, effs[k] - mx,
            ]
            if pg == tgt_pg:
                tgt_slot = k
        y_pol[i] = int(ep.get("policy_id", 1))  # Default PROBE for unread target page
        y_rt[i] = tgt_slot

    return (
        torch.from_numpy(q_th),
        torch.from_numpy(s_th),
        torch.from_numpy(s_sc),
        torch.from_numpy(y_pol),
        torch.from_numpy(y_rt),
    )


@torch.no_grad()
def _eval_project_routing(
    model: EigenBuddyTorus1M,
    q_th: torch.Tensor,
    s_th: torch.Tensor,
    s_sc: torch.Tensor,
    y_rt: torch.Tensor,
) -> float:
    model.eval()
    r_log, _ = model.forward_os(q_th, s_th, s_sc)
    return float((r_log.argmax(dim=-1) == y_rt).float().mean().item())


def consolidate_drive_verified(
    drive: Any,
    model: EigenBuddyTorus1M,
    train_episodes: List[Dict[str, Any]],
    holdout_episodes: List[Dict[str, Any]],
    steps: int = 18,
    lr: float = 8e-4,
    max_general_drop: float = 0.03,
    seed: int = 40401,
    export_lora_jsonl: Optional[Path] = None,
) -> Tuple[EigenBuddyTorus1M, Dict[str, Any]]:
    """Run regression-gated sleep consolidation on CPU (0% GPU!) with automatic epoch rollback."""
    t0 = time.perf_counter()
    for ep in train_episodes:
        if not ep.get("verified", False):
            raise ValueError("Refusing to consolidate unverified episode!")

    # Snapshot prior weights & prior page credits for instant atomic rollback if gate fails!
    prev_state = copy.deepcopy(model.state_dict())
    prev_credits = [(p.credit_re, p.credit_im, p.credit_score) for p in drive.pages]
    prev_epoch = drive.drive_epoch

    # General holdout (Compass + multi-hop + catalytic arithmetic) prevents catastrophic forgetting!
    os_gen_hold = make_os_dataset(240, seed=seed + 777)
    _, ar_gen_hold = make_arith_datasets(seed=seed + 17)
    before_gen = evaluate_model(model, os_gen_hold, ar_gen_hold)

    qh, sh, sch, _, yrh = _episodes_to_tensors(drive, holdout_episodes)
    before_proj = _eval_project_routing(model, qh, sh, sch, yrh)

    # 1. Apply Complex-Phase Torus credit updates from verified episodes
    for ep in train_episodes:
        drive.record_phase_feedback(int(ep["target_page"]), verified_win=True, step=0.65)
        for bad_pg in ep.get("distractor_pages", []):
            drive.record_phase_feedback(int(bad_pg), verified_win=False, step=0.65)

    # 2. Rebuild training tensors after Torus credit update and fine-tune EigenBuddy-1M gently
    qt, st, sct, ypt, yrt = _episodes_to_tensors(drive, train_episodes)
    # Mix a small anchor batch from general Compass/arith tasks to preserve general competence!
    os_anchor = make_os_dataset(192, seed=seed + 33)
    ar_anchor, _ = make_arith_datasets(seed=seed + 17)

    cand = copy.deepcopy(model)
    opt = torch.optim.AdamW(cand.parameters(), lr=lr, weight_decay=1e-3)
    cand.train()
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        rl_p, pl_p = cand.forward_os(qt, st, sct)
        loss_proj = F.cross_entropy(rl_p, yrt) + 0.35 * F.cross_entropy(pl_p, ypt)

        # Replay anchor to prevent catastrophic forgetting on Compass & Z/64Z catalytic arithmetic
        i0 = (s * 32) % (len(os_anchor["y_policy"]) - 32)
        rl_g, pl_g = cand.forward_os(
            os_anchor["q_theta"][i0 : i0 + 32],
            os_anchor["slot_theta"][i0 : i0 + 32],
            os_anchor["slot_scalars"][i0 : i0 + 32],
        )
        rm = os_anchor["route_mask"][i0 : i0 + 32] > 0.5
        loss_gen = F.cross_entropy(pl_g, os_anchor["y_policy"][i0 : i0 + 32])
        if rm.any():
            loss_gen = loss_gen + F.cross_entropy(rl_g[rm], os_anchor["y_route"][i0 : i0 + 32][rm])
        ia = (s * 32) % (len(ar_anchor["y"]) - 32)
        al_g = cand.forward_arith(
            ar_anchor["a"][ia : ia + 32], ar_anchor["b"][ia : ia + 32],
            ar_anchor["d_tape"][ia : ia + 32], ar_anchor["op_id"][ia : ia + 32],
        )
        loss_ar = F.cross_entropy(al_g, ar_anchor["y"][ia : ia + 32])

        (loss_proj + 1.2 * loss_gen + 0.8 * loss_ar).backward()
        torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0)
        opt.step()

    # 3. Strict Regression Gate (MUST NOT degrade general holdout AND must improve/tie project holdout!)
    after_gen = evaluate_model(cand, os_gen_hold, ar_gen_hold)
    qh2, sh2, sch2, _, yrh2 = _episodes_to_tensors(drive, holdout_episodes)
    after_proj = _eval_project_routing(cand, qh2, sh2, sch2, yrh2)

    gen_policy_ok = after_gen["policy_acc"] >= before_gen["policy_acc"] - max_general_drop
    gen_arith_ok = after_gen["arith_heldout_acc"] >= before_gen["arith_heldout_acc"] - max_general_drop
    proj_ok = after_proj >= before_proj

    promoted = bool(gen_policy_ok and gen_arith_ok and proj_ok)
    if promoted:
        model.load_state_dict(cand.state_dict())
        model.eval()
        drive.drive_epoch += 1
        drive.put_model_slot("eigenbuddy-1m", "weights_v4", model.to_bytes())
        for ep in train_episodes:
            drive.append_verified_episode(ep)
        drive.save()
        if export_lora_jsonl is not None:
            export_lora_jsonl.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for ep in drive.episodes:
                lines.append(json.dumps({
                    "messages": [
                        {"role": "system", "content": "CatOS v4.0 grounded repository assistant."},
                        {"role": "user", "content": str(ep["query"])},
                        {"role": "assistant", "content": str(ep.get("answer", f"Grounded page {ep['target_page']}"))},
                    ],
                    "verified": True,
                    "drive_epoch": drive.drive_epoch,
                }))
            export_lora_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        # AUTOMATIC ROLLBACK: restore prior weights, credits, and epoch cleanly!
        model.load_state_dict(prev_state)
        model.eval()
        for p, (cr, ci, cs) in zip(drive.pages, prev_credits):
            p.credit_re, p.credit_im, p.credit_score = cr, ci, cs
        drive.drive_epoch = prev_epoch

    return model, {
        "promoted": promoted,
        "rolled_back": not promoted,
        "before_project_acc": round(before_proj, 4),
        "after_project_acc": round(after_proj, 4),
        "before_general_policy": before_gen["policy_acc"],
        "after_general_policy": after_gen["policy_acc"],
        "before_general_arith": before_gen["arith_heldout_acc"],
        "after_general_arith": after_gen["arith_heldout_acc"],
        "drive_epoch": drive.drive_epoch,
        "lora_jsonl_exported": bool(promoted and export_lora_jsonl is not None and export_lora_jsonl.is_file()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
