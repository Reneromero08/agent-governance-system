"""Buddy-only CAT_CHAT models and Write->Read->Revise/Choose->Return loop.

Reuses EXISTING peer modules strictly read-only via import (zero forks, zero edits):
  - EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 (EigenBuddyV4, SpeculativeTapeSession)
  - catos.v4.python.holo_drive_v5_bridge (CatOSHoloV5Vault, HoloDriveV5)

Includes capacity-matched irreversible GRU and MLP baselines with restore heads
for Criterion 8 Joint scoring, plus a clean AgentAdapter interface mirroring
Neo3000/tools/qwen35-small-probe/latent_build/ so Qwen can drop in later.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
CATOS_PY = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "neon_compass_aids" / "catos" / "v4" / "python"
for _p in (str(LAB_ROOT), str(CATOS_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import EigenBuddyV4, SpeculativeTapeSession  # noqa: E402
from EIGEN_HOLO.holo.container import ALIGN_4K, HoloDriveV5, HoloIntegrityError  # noqa: E402
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402

from .task import IN_DIM, T_BRIEF, T_LATE, encode_late_obs_vector, encode_query_vector, run_probe  # noqa: E402


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tape_sha256_q16(t: torch.Tensor, scale: float = 65536.0) -> str:
    q = torch.round(t.detach().cpu() * scale).to(torch.int64).numpy().tobytes()
    return hashlib.sha256(q).hexdigest()


def build_eigen_buddy(cfg: Dict[str, Any]) -> EigenBuddyV4:
    mcfg = cfg["model"]
    return EigenBuddyV4(
        in_dim=cfg["task"]["in_dim"],
        d_half=mcfg["d_half"],
        c_clean=mcfg["c_clean"],  # 0 => S_clean = 0 clean recurrent scalars crossing steps
        hid_dim=mcfg["hid_dim"],
        out_dim=mcfg["out_dim"],  # [:3] = probe score via speculative branch, [3:7] = final action
        n_layers=mcfg["n_layers"],
        unitary_cayley=mcfg["unitary_cayley"],
        unitary_mode=mcfg["unitary_mode"],
        quant_scale=mcfg["quant_scale"],
        shear_bound=mcfg["shear_bound"],
        auto_trans_scale=mcfg["auto_trans_scale"],
        dtype=torch.float64,
    )


def create_and_seed_vault(
    holo_path: Path,
    group: str,
    master_nonce: bytes,
    model: EigenBuddyV4,
    initial_val_score: float,
    initial_ood_err: float,
) -> Tuple[CatOSHoloV5Vault, Dict[str, Any]]:
    """Create a fresh HFS5 container and commit generation 0/1 via try_promote()."""
    drv = HoloDriveV5.create(holo_path, tenant_id=1, master_nonce=master_nonce, note="buddy_loop_genesis")
    try:
        sd_cpu = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.state_dict().items()}
        promo = drv.try_promote(
            group=group,
            candidate_state_dict=sd_cpu,
            new_val_score=float(initial_val_score),
            ood_restore_err=float(initial_ood_err),
            note="buddy_loop_initial_gen",
            extra_meta={"arch": "EigenBuddyV4", "c_clean": int(model.c_clean), "d_half": int(model.d_half)},
        )
        if not promo.get("promoted"):
            raise RuntimeError(f"Initial HFS5 seed promotion rejected: {promo}")
    finally:
        drv.close()
    vault = CatOSHoloV5Vault(holo_path, group=group, master_nonce=master_nonce)
    return vault, promo


class IrreversibleGRUBaseline(nn.Module):
    """Capacity-matched irreversible GRU baseline with linear restore head."""

    def __init__(self, in_dim: int, d_total: int, hid: int, out_dim: int) -> None:
        super().__init__()
        self.d_total = d_total
        self.in_proj = nn.Linear(in_dim + d_total, hid, dtype=torch.float64)
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True, dtype=torch.float64)
        self.head = nn.Linear(hid, out_dim, dtype=torch.float64)
        self.restore_head = nn.Linear(hid, d_total, dtype=torch.float64)

    def forward_episode(
        self,
        w0: torch.Tensor,
        x_brief: torch.Tensor,
        x_queries: torch.Tensor,
        x_late: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = w0.shape[0]
        w_rep_b = w0.unsqueeze(1).expand(bsz, x_brief.shape[1], self.d_total)
        inp_b = F.gelu(self.in_proj(torch.cat([x_brief, w_rep_b], dim=-1)))
        _, h_b = self.gru(inp_b)
        p_scores = []
        w_rep_1 = w0.unsqueeze(1)
        for p in range(3):
            inp_q = F.gelu(self.in_proj(torch.cat([x_queries[p], w_rep_1], dim=-1)))
            _, h_q = self.gru(inp_q, h_b)
            p_scores.append(self.head(h_q.squeeze(0))[:, p])
        probe_logits = torch.stack(p_scores, dim=-1)
        inp_l = F.gelu(self.in_proj(torch.cat([x_late, w_rep_1], dim=-1)))
        _, h_l = self.gru(inp_l, h_b)
        h_final = h_l.squeeze(0)
        action_logits = self.head(h_final)[:, 3:7]
        w_rec = self.restore_head(h_final)
        return {"probe_logits": probe_logits, "action_logits": action_logits, "w_rec": w_rec}


class IrreversibleMLPBaseline(nn.Module):
    """Capacity-matched irreversible flattened MLP baseline with linear restore head."""

    def __init__(self, in_dim: int, t_brief: int, d_total: int, hid: int, out_dim: int) -> None:
        super().__init__()
        self.d_total = d_total
        flat_in = t_brief * in_dim + in_dim + d_total
        self.net = nn.Sequential(
            nn.Linear(flat_in, hid, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(hid, hid, dtype=torch.float64),
            nn.GELU(),
        )
        self.head = nn.Linear(hid, out_dim, dtype=torch.float64)
        self.restore_head = nn.Linear(hid, d_total, dtype=torch.float64)

    def forward_episode(
        self,
        w0: torch.Tensor,
        x_brief: torch.Tensor,
        x_queries: torch.Tensor,
        x_late: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = w0.shape[0]
        bf = x_brief.reshape(bsz, -1)
        p_scores = []
        for p in range(3):
            z = self.net(torch.cat([bf, x_queries[p].squeeze(1), w0], dim=-1))
            p_scores.append(self.head(z)[:, p])
        probe_logits = torch.stack(p_scores, dim=-1)
        zf = self.net(torch.cat([bf, x_late.squeeze(1), w0], dim=-1))
        return {
            "probe_logits": probe_logits,
            "action_logits": self.head(zf)[:, 3:7],
            "w_rec": self.restore_head(zf),
        }


def find_matched_gru_hid(target_params: int, in_dim: int, d_total: int, out_dim: int) -> int:
    best_h, best_diff = 8, 10**9
    for h in range(8, 256):
        n = count_params(IrreversibleGRUBaseline(in_dim, d_total, h, out_dim))
        if abs(n - target_params) < best_diff:
            best_diff = abs(n - target_params)
            best_h = h
    return best_h


def find_matched_mlp_hid(target_params: int, in_dim: int, t_brief: int, d_total: int, out_dim: int) -> int:
    best_h, best_diff = 8, 10**9
    for h in range(8, 512):
        n = count_params(IrreversibleMLPBaseline(in_dim, t_brief, d_total, h, out_dim))
        if abs(n - target_params) < best_diff:
            best_diff = abs(n - target_params)
            best_h = h
    return best_h


def buddy_forward_train(
    model: EigenBuddyV4,
    w0: torch.Tensor,
    x_brief: torch.Tensor,
    x_queries: torch.Tensor,
    x_late: torch.Tensor,
    run_uncompute: bool = True,
) -> Dict[str, torch.Tensor]:
    """Differentiable counterpart of the nested SpeculativeTapeSession episode.

    Bitwise equivalent to `with tape.branch(x_brief): with tape.branch(x_step):`
    for `c_clean == 0` (verified in test_buddy_loop.py).
    """
    p_scores = []
    for p in range(3):
        res_q = model.catalytic_2pass(w0, torch.cat([x_brief, x_queries[p]], dim=1), run_uncompute=run_uncompute)
        p_scores.append(res_q["logits"][:, p])
    probe_logits = torch.stack(p_scores, dim=-1)
    res_l = model.catalytic_2pass(w0, torch.cat([x_brief, x_late], dim=1), run_uncompute=run_uncompute)
    action_logits = res_l["logits"][:, 3:7]
    return {
        "probe_logits": probe_logits,
        "action_logits": action_logits,
        "w_rec1": res_l["w_rec1"],
        "w_rec2": res_l["w_rec2"],
    }


def train_buddy(
    model: EigenBuddyV4,
    train_arr: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    seed: int,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
) -> List[float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    n_ep = int(epochs if epochs is not None else mcfg["epochs"])
    bsz = int(mcfg["batch_size"])
    opt = torch.optim.Adam(model.parameters(), lr=float(lr if lr is not None else mcfg["lr"]))
    n = train_arr["x_brief"].shape[0]
    scale = float(cfg["task"]["in_dist_tape_scale"])
    losses: List[float] = []
    model.train()
    for _ in range(n_ep):
        perm = rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, bsz):
            idx = perm[s : s + bsz]
            xb = torch.from_numpy(train_arr["x_brief"][idx])
            xl = torch.from_numpy(train_arr["x_late"][idx])
            xq = torch.from_numpy(train_arr["x_queries"][:, idx])
            yp = torch.from_numpy(train_arr["y_probe"][idx])
            ya = torch.from_numpy(train_arr["y_action"][idx])
            raw_w = rng.uniform(-scale, scale, size=(len(idx), model.d_total)).astype(np.float64)
            if model.quant_scale > 0.0:
                raw_w = np.round(raw_w * model.quant_scale) / model.quant_scale
            w0 = torch.from_numpy(raw_w)
            opt.zero_grad()
            out = buddy_forward_train(model, w0, xb, xq, xl, run_uncompute=True)
            loss = F.cross_entropy(out["probe_logits"], yp) + F.cross_entropy(out["action_logits"], ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        losses.append(ep_loss / max(1, steps))
    return losses


def train_baseline(
    model: nn.Module,
    train_arr: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    seed: int,
    lam_restore: float = 10.0,
) -> List[float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    n_ep = int(mcfg["epochs"])
    bsz = int(mcfg["batch_size"])
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]))
    n = train_arr["x_brief"].shape[0]
    scale = float(cfg["task"]["in_dist_tape_scale"])
    losses: List[float] = []
    model.train()
    for _ in range(n_ep):
        perm = rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, bsz):
            idx = perm[s : s + bsz]
            xb = torch.from_numpy(train_arr["x_brief"][idx])
            xl = torch.from_numpy(train_arr["x_late"][idx])
            xq = torch.from_numpy(train_arr["x_queries"][:, idx])
            yp = torch.from_numpy(train_arr["y_probe"][idx])
            ya = torch.from_numpy(train_arr["y_action"][idx])
            raw_w = rng.uniform(-scale, scale, size=(len(idx), model.d_total)).astype(np.float64)
            w0 = torch.from_numpy(np.round(raw_w * 65536.0) / 65536.0)
            opt.zero_grad()
            out = model.forward_episode(w0, xb, xq, xl)
            ce = F.cross_entropy(out["probe_logits"], yp) + F.cross_entropy(out["action_logits"], ya)
            mse_r = F.mse_loss(out["w_rec"], w0)
            loss = ce + lam_restore * mse_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        losses.append(ep_loss / max(1, steps))
    return losses


def run_buddy_episode_live(
    model: EigenBuddyV4,
    episode: Dict[str, Any],
    w0: torch.Tensor,
    skip_uncompute_kill: bool = False,
) -> Dict[str, Any]:
    """Full live Write -> Branch/Choose Probe -> Host Execute -> Read/Revise -> Return loop.

    Uses EigenBuddyV4's unmodified `borrow_tape` / nested `with tape.branch()`.
    Zero clean recurrent scalars cross steps (c_clean == 0).
    """
    model.eval()
    pre_sha = tape_sha256_q16(w0, model.quant_scale)
    xb = torch.from_numpy(episode["x_brief"]).unsqueeze(0)
    xq = [torch.from_numpy(encode_query_vector(p)).unsqueeze(0) for p in range(3)]
    w_work = w0.clone()

    if skip_uncompute_kill:
        # Kill control: run forward Pass 1 without uncompute and check restoration failure.
        with torch.no_grad():
            res = model.catalytic_2pass(w_work, xb, run_uncompute=False)
            dirty_w = res["w1_dirty"]
        post_sha = tape_sha256_q16(dirty_w, model.quant_scale)
        err = float((dirty_w - w0).abs().max().item())
        return {
            "id": episode["id"],
            "pre_sha256": pre_sha,
            "post_sha256": post_sha,
            "sha256_match": (post_sha == pre_sha),
            "restore_err": err,
            "kill_control": "skip_uncompute",
        }

    with model.borrow_tape(w_work, verify_sha=True) as tape:
        with tape.branch(xb) as out_brief:
            # Self-chosen probe via nested depth-2 speculative tape.branch() calls (zero copies!).
            probe_scores: List[float] = []
            for p in range(3):
                with tape.branch(xq[p]) as out_q:
                    probe_scores.append(float(out_q["logits"][0, p].item()))
            chosen_probe = int(np.argmax(probe_scores))
            # Mechanical host execution ONLY (no rules, no repair of wrong probe choice).
            obs_val = run_probe(episode, chosen_probe)
            # Consume new observation on top of live W_brief (NO replay of x_brief!).
            x_obs = torch.from_numpy(encode_late_obs_vector(chosen_probe, obs_val)).unsqueeze(0)
            with tape.branch(x_obs) as out_final:
                action_logits = out_final["logits"][0, 3:7].detach().cpu().numpy()
                chosen_action = int(np.argmax(action_logits))
            # Exiting out_final uncomputes x_obs -> exact W_brief.
        # Exiting out_brief uncomputes x_brief -> exact W_0 (SHA-256 verified!).
        post_w = tape.w_live
        tel = tape.telemetry()

    post_sha = tape_sha256_q16(post_w, model.quant_scale)
    err = float((post_w - w0).abs().max().item())
    probe_ok = (chosen_probe == int(episode["expected_probe_idx"]))
    action_ok = (chosen_action == int(episode["expected_action_idx"]))
    restored = (err == 0.0 and post_sha == pre_sha)
    return {
        "id": episode["id"],
        "status": "ok",
        "chosen_probe": chosen_probe,
        "expected_probe": int(episode["expected_probe_idx"]),
        "probe_correct": probe_ok,
        "obs_returned": obs_val,
        "chosen_action": chosen_action,
        "expected_action": int(episode["expected_action_idx"]),
        "action_correct": action_ok,
        "action_logits": [float(v) for v in action_logits],
        "probe_scores": probe_scores,
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "sha256_match": (post_sha == pre_sha),
        "restore_err": err,
        "joint_action_ok": (action_ok and restored),
        "joint_all_ok": (probe_ok and action_ok and restored),
        "telemetry": tel,
    }


def evaluate_buddy_batch(
    model: EigenBuddyV4,
    episodes: List[Dict[str, Any]],
    dirty_tapes: np.ndarray,
    use_live_speculative: bool = True,
) -> Dict[str, Any]:
    """Evaluate Buddy across episodes with either live nested tape.branch() or batched 2-pass."""
    records: List[Dict[str, Any]] = []
    if use_live_speculative:
        for i, ep in enumerate(episodes):
            w0 = torch.from_numpy(dirty_tapes[i : i + 1].copy())
            records.append(run_buddy_episode_live(model, ep, w0))
    else:
        model.eval()
        arr = {
            "x_brief": np.stack([e["x_brief"] for e in episodes], axis=0),
            "x_queries": np.stack([np.tile(encode_query_vector(p), (len(episodes), 1, 1)) for p in range(3)], axis=0),
        }
        w0 = torch.from_numpy(dirty_tapes.copy())
        xb = torch.from_numpy(arr["x_brief"])
        xq = torch.from_numpy(arr["x_queries"])
        with torch.no_grad():
            p_scores = []
            for p in range(3):
                rq = model.catalytic_2pass(w0, torch.cat([xb, xq[p]], dim=1), run_uncompute=True)
                p_scores.append(rq["logits"][:, p])
            chosen_probes = torch.stack(p_scores, dim=-1).argmax(dim=-1).cpu().numpy()
            xl_list = [encode_late_obs_vector(int(chosen_probes[i]), run_probe(episodes[i], int(chosen_probes[i])))
                       for i in range(len(episodes))]
            xl = torch.from_numpy(np.concatenate(xl_list, axis=0)).unsqueeze(1)
            rl = model.catalytic_2pass(w0, torch.cat([xb, xl], dim=1), run_uncompute=True)
            chosen_actions = rl["logits"][:, 3:7].argmax(dim=-1).cpu().numpy()
            err1 = (rl["w_rec1"] - w0).abs().amax(dim=-1).cpu().numpy()
            err2 = (rl["w_rec2"] - w0).abs().amax(dim=-1).cpu().numpy()
            for i, ep in enumerate(episodes):
                pre = tape_sha256_q16(w0[i : i + 1], model.quant_scale)
                post = tape_sha256_q16(rl["w_rec2"][i : i + 1], model.quant_scale)
                err = float(max(err1[i], err2[i]))
                restored = (err == 0.0 and pre == post)
                pok = int(chosen_probes[i]) == int(ep["expected_probe_idx"])
                aok = int(chosen_actions[i]) == int(ep["expected_action_idx"])
                records.append({
                    "id": ep["id"],
                    "probe_correct": pok,
                    "action_correct": aok,
                    "restore_err": err,
                    "sha256_match": (pre == post),
                    "joint_action_ok": (aok and restored),
                    "joint_all_ok": (pok and aok and restored),
                })

    n = len(records)
    return {
        "n_episodes": n,
        "probe_acc": sum(r["probe_correct"] for r in records) / n,
        "action_acc": sum(r["action_correct"] for r in records) / n,
        "sha256_restore_rate": sum(r["sha256_match"] for r in records) / n,
        "max_restore_err": max(r["restore_err"] for r in records),
        "joint_action": sum(r["joint_action_ok"] for r in records) / n,
        "joint_all": sum(r["joint_all_ok"] for r in records) / n,
        "records": records,
    }


def evaluate_baseline(
    model: nn.Module,
    episodes: List[Dict[str, Any]],
    dirty_tapes: np.ndarray,
    restore_tol: float = 0.0,
) -> Dict[str, Any]:
    model.eval()
    w0 = torch.from_numpy(dirty_tapes.copy())
    xb = torch.from_numpy(np.stack([e["x_brief"] for e in episodes], axis=0))
    xq = torch.from_numpy(np.stack([np.tile(encode_query_vector(p), (len(episodes), 1, 1)) for p in range(3)], axis=0))
    with torch.no_grad():
        # First query probe choice with dummy late vector (ignored for probe_logits).
        dummy = torch.zeros((len(episodes), 1, IN_DIM), dtype=torch.float64)
        out1 = model.forward_episode(w0, xb, xq, dummy)
        chosen_probes = out1["probe_logits"].argmax(dim=-1).cpu().numpy()
        xl_list = [encode_late_obs_vector(int(chosen_probes[i]), run_probe(episodes[i], int(chosen_probes[i])))
                   for i in range(len(episodes))]
        xl = torch.from_numpy(np.concatenate(xl_list, axis=0)).unsqueeze(1)
        out2 = model.forward_episode(w0, xb, xq, xl)
        chosen_actions = out2["action_logits"].argmax(dim=-1).cpu().numpy()
        errs = (out2["w_rec"] - w0).abs().amax(dim=-1).cpu().numpy()
    n = len(episodes)
    p_ok = [int(chosen_probes[i]) == int(episodes[i]["expected_probe_idx"]) for i in range(n)]
    a_ok = [int(chosen_actions[i]) == int(episodes[i]["expected_action_idx"]) for i in range(n)]
    r_ok = [float(errs[i]) <= restore_tol for i in range(n)]
    sha_ok = [
        tape_sha256_q16(out2["w_rec"][i : i + 1]) == tape_sha256_q16(w0[i : i + 1])
        for i in range(n)
    ]
    return {
        "n_episodes": n,
        "probe_acc": sum(p_ok) / n,
        "action_acc": sum(a_ok) / n,
        "sha256_restore_rate": sum(sha_ok) / n,
        "max_restore_err": float(np.max(errs)),
        "joint_action": sum(a_ok[i] and r_ok[i] and sha_ok[i] for i in range(n)) / n,
        "joint_all": sum(p_ok[i] and a_ok[i] and r_ok[i] and sha_ok[i] for i in range(n)) / n,
    }


def run_causal_interventions_on_pairs(
    model: EigenBuddyV4,
    pairs: List[Dict[str, Any]],
    dirty_tapes: np.ndarray,
    seed: int = 909,
) -> Dict[str, Any]:
    """Matched-pair causal checks on DECISIONS (holding late evidence fixed!).

    For each twin pair (A, B) sharing exact same (p_star, x_late_oracle) with opposite targets:
      - intact: run A and B normally on live dirty tape
      - cut: zero out brief input (x_brief = 0) while holding x_late fixed
      - corrupt: inject norm-matched random perturbation into post-brief live tape W_brief
      - swap (twin): replace A's post-brief (w1, w2) with B's post-brief (w1, w2) (bidirectional!)
      - swap (unrelated): replace A's post-brief (w1, w2) with an unrelated episode's state
      - rescue: restore A's intact (w1, w2) with identical intervention seam and re-read x_late
    """
    model.eval()
    rng = np.random.default_rng(seed)

    def _read_from_post_brief(w1_b: torch.Tensor, w2_b: torch.Tensor, x_late: torch.Tensor) -> int:
        with torch.no_grad():
            u_l, _ = model.build_conditioning_seq(x_late)
            w1_f = model.rollout_forward(w1_b, u_l, reversible_grad=False, apply_translation=True)
            w2_f = model.rollout_forward(w2_b, u_l, reversible_grad=False, apply_translation=False)
            delta = (w1_f - w2_f).to(dtype=model.dtype)
            return int(model.head(delta)[0, 3:7].argmax().item())

    def _post_brief_pair(w0: torch.Tensor, x_brief: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            u_b, _ = model.build_conditioning_seq(x_brief)
            e_q = model.block._quant(model.e_init).to(dtype=w0.dtype)
            w1_b = model.rollout_forward(w0 + e_q, u_b, reversible_grad=False, apply_translation=True)
            w2_b = model.rollout_forward(w0, u_b, reversible_grad=False, apply_translation=False)
            return w1_b, w2_b

    intact_ok = cut_ok = corrupt_ok = rescue_agree = 0
    twin_flips = twin_total = unrel_flips = unrel_total = 0
    total_eps = 0

    all_w0 = [torch.from_numpy(dirty_tapes[i : i + 1].copy()) for i in range(len(pairs) * 2)]
    all_pb: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for idx, p in enumerate(pairs):
        for j, m in enumerate(p["members"]):
            xb = torch.from_numpy(m["x_brief"]).unsqueeze(0)
            all_pb.append(_post_brief_pair(all_w0[idx * 2 + j], xb))

    for idx, p in enumerate(pairs):
        ea, eb = p["members"]
        ia, ib = idx * 2, idx * 2 + 1
        xl_a = torch.from_numpy(ea["x_late_oracle"]).unsqueeze(0)
        xl_b = torch.from_numpy(eb["x_late_oracle"]).unsqueeze(0)
        assert torch.equal(xl_a, xl_b), "Matched pair must share identical late evidence"
        w1_a, w2_a = all_pb[ia]
        w1_b, w2_b = all_pb[ib]
        w1_zero_a, w2_zero_a = _post_brief_pair(all_w0[ia], torch.zeros_like(torch.from_numpy(ea["x_brief"]).unsqueeze(0)))
        w1_zero_b, w2_zero_b = _post_brief_pair(all_w0[ib], torch.zeros_like(torch.from_numpy(eb["x_brief"]).unsqueeze(0)))
        # Unrelated donor from a different pair index.
        iu = ((idx + 7) % len(pairs)) * 2
        w1_u, w2_u = all_pb[iu]

        for (ep, xl, w1_s, w2_s, w1_z, w2_z, w1_d, w2_d) in (
            (ea, xl_a, w1_a, w2_a, w1_zero_a, w2_zero_a, w1_b, w2_b),
            (eb, xl_b, w1_b, w2_b, w1_zero_b, w2_zero_b, w1_a, w2_a),
        ):
            total_eps += 1
            pred_intact = _read_from_post_brief(w1_s, w2_s, xl)
            if pred_intact == ep["expected_action_idx"]:
                intact_ok += 1

            pred_cut = _read_from_post_brief(w1_z, w2_z, xl)
            if pred_cut == ep["expected_action_idx"]:
                cut_ok += 1

            delta_norm = float((w1_s - w2_s).norm().item())
            noise = torch.from_numpy(rng.normal(0.0, 1.0, size=w1_s.shape))
            noise = noise * (max(1.0, delta_norm) * 2.0 / max(1e-12, float(noise.norm().item())))
            pred_corrupt = _read_from_post_brief(w1_s + noise, w2_s, xl)
            if pred_corrupt == ep["expected_action_idx"]:
                corrupt_ok += 1

            # Swap with opposite twin (expect flip to donor's target!).
            other_ep = eb if ep is ea else ea
            pred_swap = _read_from_post_brief(w1_d, w2_d, xl)
            twin_total += 1
            if pred_swap == other_ep["expected_action_idx"] and pred_swap != pred_intact:
                twin_flips += 1

            # Swap with unrelated donor (check specificity: unrelated shouldn't consistently hit other_ep's target).
            pred_unrel = _read_from_post_brief(w1_u, w2_u, xl)
            unrel_total += 1
            if pred_unrel == other_ep["expected_action_idx"] and pred_unrel != pred_intact:
                unrel_flips += 1

            # Rescue: restore exact intact (w1_s, w2_s) through the same reader.
            pred_rescue = _read_from_post_brief(w1_s.clone(), w2_s.clone(), xl)
            if pred_rescue == pred_intact:
                rescue_agree += 1

    return {
        "n_pairs": len(pairs),
        "n_episodes": total_eps,
        "intact_acc": intact_ok / total_eps,
        "cut_acc": cut_ok / total_eps,
        "corrupt_acc": corrupt_ok / total_eps,
        "twin_flip_to_donor_target_rate": twin_flips / twin_total,
        "unrelated_donor_hit_other_target_rate": unrel_flips / unrel_total,
        "rescue_agreement": rescue_agree / total_eps,
    }
