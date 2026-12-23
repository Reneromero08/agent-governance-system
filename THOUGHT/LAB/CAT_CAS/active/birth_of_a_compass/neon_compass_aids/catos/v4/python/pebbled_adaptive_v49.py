#!/usr/bin/env python3
"""pebbled_adaptive_v49.py - CatOS v4.9 Bennett / Williams O(log T) Recursive Pebbled Uncomputation.

Drops directly onto any unmodified full-state adaptive catalytic model (including
EIGEN_HOLO's `EigenBuddyV4.catalytic_lockstep_adaptive`, imported read-only) and
replaces its O(T) saved branch-trace (`u_trace` of length T) with exact recursive
binary-tree pebbling requiring at most `ceil(log2(T)) + 1` active checkpoint slots
for BOTH:
  1. Bit-exact `0.0` `Q16` SHA-256 reverse uncomputation (`pebbled_lockstep_adaptive_v49`),
     where live dirty tapes `(w1, w2)` are ONLY ever reversed algebraically via
     `block.step_inverse(...)` (never overwritten from checkpoints), verified with a
     1-ULP checkpoint-corruption kill control; and
  2. Exact `O(log T)`-memory recursive checkpointed autograd (`pebbled_lockstep_autograd_v49`)
     matching standard `O(T)` autograd to machine precision in `float64`.

Honest scope note: each pebble checkpoints the twin dirty-tape boundary `(w1_m, w2_m)`
(`O(d_total * log T)` total space vs `O(T * (in_dim + c_clean))` saved trace space).
This gives an exact asymptotic `O(log T)` vs `O(T)` crossover as depth `T` grows; it
is explicitly NOT single-tape `S_clean = 0` and NOT a C-Wall 2 crossing claim.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _encode_x(model: Any, x_seq: torch.Tensor) -> torch.Tensor:
    if x_seq.dtype in (torch.int64, torch.int32, torch.long):
        if model.tok_emb is None:
            raise RuntimeError("Discrete token input requires model.tok_emb (n_vocab > 0)")
        return model.tok_emb(x_seq)
    return x_seq.to(dtype=model.dtype)


def _adaptive_step_fwd(
    model: Any,
    w1: torch.Tensor,
    w2: torch.Tensor,
    x_t: torch.Tensor,
    shuffle_gate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    delta_prev = w1 - w2
    if shuffle_gate and delta_prev.shape[0] > 1:
        delta_prev = torch.roll(delta_prev, shifts=1, dims=0)
    b_t = model.branch_gate(delta_prev)
    u_t = torch.cat([x_t, b_t], dim=-1)
    w1_next = model.block.step_forward(w1, u_t, apply_translation=True)
    w2_next = model.block.step_forward(w2, u_t, apply_translation=False)
    return w1_next, w2_next, u_t


def _adaptive_step_inv(
    model: Any,
    w1_end: torch.Tensor,
    w2_end: torch.Tensor,
    w1_prev_ckpt: torch.Tensor,
    w2_prev_ckpt: torch.Tensor,
    x_t: torch.Tensor,
    shuffle_gate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algebraically invert step t on live `(w1_end, w2_end)` using `u_t` recomputed from boundary ckpt."""
    delta_prev = w1_prev_ckpt - w2_prev_ckpt
    if shuffle_gate and delta_prev.shape[0] > 1:
        delta_prev = torch.roll(delta_prev, shifts=1, dims=0)
    b_t = model.branch_gate(delta_prev)
    u_t = torch.cat([x_t, b_t], dim=-1)
    w1_prev = model.block.step_inverse(w1_end, u_t, apply_translation=True)
    w2_prev = model.block.step_inverse(w2_end, u_t, apply_translation=False)
    return w1_prev, w2_prev


def pebbled_lockstep_adaptive_v49(
    model: Any,
    w0: torch.Tensor,
    x_seq: torch.Tensor,
    run_uncompute: bool = True,
    shuffle_gate: bool = False,
    corrupt_mid_pebble_ulp: float = 0.0,
) -> Dict[str, Any]:
    """Full-state adaptive lockstep forward + Bennett/Williams O(log T) pebbled exact uncomputation.

    Forward pass keeps ZERO intermediate trace vectors (`u_trace` length = 0!).
    Reverse uncomputation uses recursive binary-tree pebbling over `(start, end)` so
    peak live checkpoint slots NEVER exceed `ceil(log2(T)) + 1`.
    """
    if model.c_clean <= 0 or model.branch_gate is None:
        raise RuntimeError("pebbled_lockstep_adaptive_v49 requires model.c_clean > 0 and branch_gate")

    x_emb = _encode_x(model, x_seq)
    t_steps = int(x_emb.shape[1])
    e_q = model.block._quant(model.e_init)

    # 1. Forward pass (0 saved trace vectors!)
    w1 = w0 + e_q
    w2 = w0.clone()
    for t in range(t_steps):
        w1, w2, _ = _adaptive_step_fwd(model, w1, w2, x_emb[:, t, :], shuffle_gate=shuffle_gate)

    w1_end, w2_end = w1, w2
    delta = w1_end - w2_end
    logits = model.head(delta)

    # 2. Bennett / Williams O(log T) recursive pebbled exact algebraic uncomputation
    w_rec1 = w1_end.detach()
    w_rec2 = w2_end.detach()
    stats = {
        "T": t_steps,
        "saved_u_trace_steps": 0,
        "active_pebbles": 0,
        "max_pebbles": 0,
        "theoretical_log2_bound": int(math.ceil(math.log2(max(1, t_steps)))) + 1,
        "fwd_recompute_steps": 0,
        "inv_uncompute_steps": 0,
        "corrupted_once": False,
    }

    if run_uncompute and t_steps > 0:
        with torch.no_grad():
            xe_d = x_emb.detach()
            e_qd = e_q.detach()
            # Live tapes that will ONLY ever be mutated by exact `step_inverse`!
            live_w1 = w1_end.detach().clone()
            live_w2 = w2_end.detach().clone()

            def _recurse_uncompute(
                start: int,
                end: int,
                ckpt_w1: torch.Tensor,
                ckpt_w2: torch.Tensor,
            ) -> None:
                nonlocal live_w1, live_w2
                if end - start == 1:
                    live_w1, live_w2 = _adaptive_step_inv(
                        model,
                        live_w1,
                        live_w2,
                        ckpt_w1,
                        ckpt_w2,
                        xe_d[:, start, :],
                        shuffle_gate=shuffle_gate,
                    )
                    stats["inv_uncompute_steps"] += 1
                    return

                mid = (start + end) // 2
                # Advance forward from `ckpt` (start -> mid) in-place with ZERO trace!
                m_w1, m_w2 = ckpt_w1, ckpt_w2
                for t in range(start, mid):
                    m_w1, m_w2, _ = _adaptive_step_fwd(model, m_w1, m_w2, xe_d[:, t, :], shuffle_gate=shuffle_gate)
                    stats["fwd_recompute_steps"] += 1

                # Optional kill control: perturb 1 ULP of mid pebble to prove live tape is NOT copied!
                if corrupt_mid_pebble_ulp != 0.0 and not stats["corrupted_once"]:
                    m_w1 = m_w1.clone()
                    m_w1[:, 0] = m_w1[:, 0] + float(corrupt_mid_pebble_ulp)
                    stats["corrupted_once"] = True

                # Push mid pebble
                stats["active_pebbles"] += 1
                if stats["active_pebbles"] > stats["max_pebbles"]:
                    stats["max_pebbles"] = stats["active_pebbles"]

                # Right half (mid -> end) uncomputes live tape from `end` down to `mid`
                _recurse_uncompute(mid, end, m_w1, m_w2)

                # Free mid pebble IMMEDIATELY before recursing left!
                del m_w1, m_w2
                stats["active_pebbles"] -= 1

                # Left half (start -> mid) uncomputes live tape from `mid` down to `start`
                _recurse_uncompute(start, mid, ckpt_w1, ckpt_w2)

            # Root pebble at t = 0
            root_w1 = (w0 + e_qd).detach()
            root_w2 = w0.detach()
            stats["active_pebbles"] = 1
            stats["max_pebbles"] = 1
            _recurse_uncompute(0, t_steps, root_w1, root_w2)
            del root_w1, root_w2
            stats["active_pebbles"] = 0

            w_rec1 = live_w1 - e_qd
            w_rec2 = live_w2

    # Accounting: bytes per sample (comparing O(log T) pebbles vs O(T) u_trace)
    elem_bytes = int(w0.element_size())
    pebble_bytes_per_sample = int(stats["max_pebbles"] * 2 * model.d_total * elem_bytes)
    std_utrace_bytes_per_sample = int(t_steps * (model.in_dim + model.c_clean) * elem_bytes)

    return {
        "delta": delta,
        "logits": logits,
        "w1_dirty": w1_end,
        "w_rec1": w_rec1,
        "w_rec2": w_rec2,
        "pebble_stats": {
            "T": stats["T"],
            "saved_u_trace_steps": stats["saved_u_trace_steps"],
            "max_pebbles": stats["max_pebbles"],
            "theoretical_log2_bound": stats["theoretical_log2_bound"],
            "fwd_recompute_steps": stats["fwd_recompute_steps"],
            "inv_uncompute_steps": stats["inv_uncompute_steps"],
            "pebble_bytes_per_sample": pebble_bytes_per_sample,
            "std_utrace_bytes_per_sample": std_utrace_bytes_per_sample,
            "slot_reduction_x": round(float(t_steps) / max(1.0, float(stats["max_pebbles"])), 2),
            "byte_reduction_x": round(float(std_utrace_bytes_per_sample) / max(1.0, float(pebble_bytes_per_sample)), 2),
        },
    }


class _PebbledAdaptiveAutogradFn(torch.autograd.Function):
    """Exact O(log T) recursive checkpointed autograd over full-state adaptive lockstep rollouts.

    Saves ONLY the initial `(w1_0, w2_0)` and read-only `x_emb` during forward (0 intermediate
    step activations!), then uses binary-tree recursive checkpointing during backward so peak
    saved tape boundaries NEVER exceed `ceil(log2(T)) + 1`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        w1_0: torch.Tensor,
        w2_0: torch.Tensor,
        x_emb: torch.Tensor,
        model: Any,
        shuffle_gate: bool,
        *params: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.model = model
        ctx.shuffle_gate = bool(shuffle_gate)
        ctx.n_params = len(params)
        t_steps = int(x_emb.shape[1])
        with torch.no_grad():
            w1, w2 = w1_0.detach(), w2_0.detach()
            for t in range(t_steps):
                w1, w2, _ = _adaptive_step_fwd(model, w1, w2, x_emb[:, t, :].detach(), shuffle_gate=ctx.shuffle_gate)
        ctx.save_for_backward(w1_0.detach(), w2_0.detach(), x_emb.detach())
        return w1.clone(), w2.clone()

    @staticmethod
    def backward(ctx: Any, grad_w1: torch.Tensor, grad_w2: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        w1_0, w2_0, x_emb = ctx.saved_tensors
        model = ctx.model
        shuffle_gate = ctx.shuffle_gate
        params = tuple(list(model.branch_gate.parameters()) + list(model.block.parameters()))
        t_steps = int(x_emb.shape[1])

        g_w1 = grad_w1.detach()
        g_w2 = grad_w2.detach()
        g_x = torch.zeros_like(x_emb)
        acc_p = [torch.zeros_like(p) for p in params]

        def _bwd_segment(start: int, end: int, c_w1: torch.Tensor, c_w2: torch.Tensor) -> None:
            nonlocal g_w1, g_w2
            if end - start == 1:
                with torch.enable_grad():
                    v1 = c_w1.detach().requires_grad_(True)
                    v2 = c_w2.detach().requires_grad_(True)
                    vx = x_emb[:, start, :].detach().requires_grad_(True)
                    o1, o2, _ = _adaptive_step_fwd(model, v1, v2, vx, shuffle_gate=shuffle_gate)
                    grads = torch.autograd.grad(
                        outputs=(o1, o2),
                        inputs=(v1, v2, vx, *params),
                        grad_outputs=(g_w1, g_w2),
                        allow_unused=True,
                    )
                g_w1 = grads[0].detach() if grads[0] is not None else torch.zeros_like(g_w1)
                g_w2 = grads[1].detach() if grads[1] is not None else torch.zeros_like(g_w2)
                if grads[2] is not None:
                    g_x[:, start, :] = grads[2].detach()
                for idx, gp in enumerate(grads[3:]):
                    if gp is not None:
                        acc_p[idx] = acc_p[idx] + gp.detach()
                return

            mid = (start + end) // 2
            with torch.no_grad():
                m1, m2 = c_w1, c_w2
                for t in range(start, mid):
                    m1, m2, _ = _adaptive_step_fwd(model, m1, m2, x_emb[:, t, :], shuffle_gate=shuffle_gate)
            _bwd_segment(mid, end, m1, m2)
            del m1, m2
            _bwd_segment(start, mid, c_w1, c_w2)

        _bwd_segment(0, t_steps, w1_0, w2_0)
        return (g_w1, g_w2, g_x, None, None, *acc_p)


def pebbled_lockstep_autograd_v49(
    model: Any,
    w0: torch.Tensor,
    x_seq: torch.Tensor,
    shuffle_gate: bool = False,
) -> Dict[str, torch.Tensor]:
    """Differentiable O(log T)-memory forward+backward for full-state adaptive `EigenBuddyV4`."""
    x_emb = _encode_x(model, x_seq)
    e_q = model.block._quant(model.e_init)
    w1_0 = w0 + e_q
    w2_0 = w0.clone()
    params = tuple(list(model.branch_gate.parameters()) + list(model.block.parameters()))
    w1_end, w2_end = _PebbledAdaptiveAutogradFn.apply(w1_0, w2_0, x_emb, model, shuffle_gate, *params)
    delta = w1_end - w2_end
    return {"delta": delta, "logits": model.head(delta), "w1_dirty": w1_end, "w2_dirty": w2_end}


def benchmark_pebbled_uncomputation_v49(device: torch.device) -> Dict[str, Any]:
    """Verify O(log T) pebbling across T=8..512, exact 0.0 SHA-256 restore, kill control, & grad parity."""
    from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4  # noqa: PLC0415

    t0 = time.perf_counter()
    torch.manual_seed(4920)
    model = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=8, hid_dim=32, out_dim=25, n_vocab=4,
        shear_bound=1.2, quant_scale=65536.0, use_translation=False,
    ).to(device)
    model.eval()

    # 1. Depth sweep T = 8, 32, 128, 512: verify O(log T) pebbles, 0.0 restore, exact match to O(T) trace
    rows: List[Dict[str, Any]] = []
    for depth_t in (8, 32, 128, 512):
        torch.manual_seed(4920 + depth_t)
        w0 = torch.round(torch.randn(16, 10, dtype=torch.float64, device=device) * 65536.0) / 65536.0
        x_seq = torch.randint(0, 4, (16, depth_t), device=device)

        with torch.no_grad():
            ref = model.catalytic_lockstep_adaptive(w0, x_seq, run_uncompute=True)
            ts0 = time.perf_counter()
            peb = pebbled_lockstep_adaptive_v49(model, w0, x_seq, run_uncompute=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            peb_ms = (time.perf_counter() - ts0) * 1000.0

            delta_diff = float((ref["delta"] - peb["delta"]).abs().max().item())
            s1, e1 = model.exact_sha256_match(w0, peb["w_rec1"])
            s2, e2 = model.exact_sha256_match(w0, peb["w_rec2"])

        pstat = peb["pebble_stats"]
        rows.append({
            "T": depth_t,
            "max_pebbles": pstat["max_pebbles"],
            "log2_bound": pstat["theoretical_log2_bound"],
            "saved_u_trace_steps": pstat["saved_u_trace_steps"],
            "slot_reduction_x": pstat["slot_reduction_x"],
            "pebble_bytes_per_sample": pstat["pebble_bytes_per_sample"],
            "std_utrace_bytes_per_sample": pstat["std_utrace_bytes_per_sample"],
            "byte_reduction_x": pstat["byte_reduction_x"],
            "fwd_recompute_steps": pstat["fwd_recompute_steps"],
            "inv_uncompute_steps": pstat["inv_uncompute_steps"],
            "delta_parity_max_diff": delta_diff,
            "restore_max_err": max(e1, e2),
            "sha256_restore": round(min(s1, s2), 4),
            "elapsed_ms": round(peb_ms, 2),
        })

    # 2. Kill control: corrupt 1 ULP of mid checkpoint -> live tape restore MUST fail!
    w0_k = torch.round(torch.randn(16, 10, dtype=torch.float64, device=device) * 65536.0) / 65536.0
    x_k = torch.randint(0, 4, (16, 16), device=device)
    with torch.no_grad():
        kill_res = pebbled_lockstep_adaptive_v49(model, w0_k, x_k, run_uncompute=True, corrupt_mid_pebble_ulp=0.25)
        ks1, ke1 = model.exact_sha256_match(w0_k, kill_res["w_rec1"])
        ks2, ke2 = model.exact_sha256_match(w0_k, kill_res["w_rec2"])

    # 3. Exact O(log T) autograd gradient parity at T = 16 (float64, quant_scale=0.0)
    m_ag = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=4, hid_dim=24, out_dim=10, n_vocab=4,
        shear_bound=1.0, quant_scale=0.0, use_translation=False,
    ).to(device)
    w0_ag = torch.randn(8, 10, dtype=torch.float64, device=device)
    x_ag = torch.randint(0, 4, (8, 16), device=device)

    m_ag.zero_grad(set_to_none=True)
    w_ref = w0_ag.clone().requires_grad_(True)
    r_std = m_ag.catalytic_lockstep_adaptive(w_ref, x_ag, run_uncompute=False)
    r_std["logits"].pow(2).mean().backward()
    gw_ref = w_ref.grad.detach().clone()
    gp_ref = [p.grad.detach().clone() for p in m_ag.parameters() if p.grad is not None]

    m_ag.zero_grad(set_to_none=True)
    w_peb = w0_ag.clone().requires_grad_(True)
    r_peb = pebbled_lockstep_autograd_v49(m_ag, w_peb, x_ag)
    r_peb["logits"].pow(2).mean().backward()
    gw_peb = w_peb.grad.detach().clone()
    gp_peb = [p.grad.detach().clone() for p in m_ag.parameters() if p.grad is not None]

    ag_fwd_diff = float((r_std["logits"].detach() - r_peb["logits"].detach()).abs().max().item())
    ag_gw_diff = float((gw_ref - gw_peb).abs().max().item())
    ag_gp_diff = max(float((a - b).abs().max().item()) for a, b in zip(gp_ref, gp_peb))

    passed = bool(
        all(
            r["max_pebbles"] <= r["log2_bound"]
            and r["saved_u_trace_steps"] == 0
            and r["delta_parity_max_diff"] == 0.0
            and r["restore_max_err"] == 0.0
            and r["sha256_restore"] == 1.0
            for r in rows
        )
        and rows[-1]["slot_reduction_x"] >= 50.0
        and rows[-1]["byte_reduction_x"] >= 30.0
        and max(ke1, ke2) > 0.0
        and min(ks1, ks2) < 0.5
        and ag_fwd_diff < 1e-12
        and ag_gw_diff < 1e-11
        and ag_gp_diff < 1e-11
    )
    return {
        "passed": passed,
        "device": str(device),
        "depth_scaling": rows,
        "pebble_corrupt_kill_control": {
            "restore_max_err": round(max(ke1, ke2), 6),
            "sha256_restore": round(min(ks1, ks2), 4),
            "detected_corruption": bool(max(ke1, ke2) > 0.0 and min(ks1, ks2) < 0.5),
        },
        "autograd_o_log_t_parity_T16": {
            "fwd_max_diff": ag_fwd_diff,
            "grad_w0_max_diff": ag_gw_diff,
            "grad_param_max_diff": ag_gp_diff,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    import json
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            res = benchmark_pebbled_uncomputation_v49(dev)
        print(json.dumps({"meta": meta, "result": res}, indent=2))
    finally:
        gov.release()
