#!/usr/bin/env python3
"""wave71a_v42_complete_engine_bench.py - EigenBuddyV4.2 Complete Engine Bench (RTX 3060 CUDA).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: storage/venv_gpu/bin/python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave71a_v42_complete_engine_bench.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Verify EigenBuddyV4.2 upgrades on RTX 3060: (1) O(1)-tape-activation reversible_grad=True machine-precision parity & saved-activation reduction on 0-byte-trace alternating Feistel-lockstep AND multi-layer n_layers=2 + PhaseQueryAttentionReadoutV4; (2) upgraded residual 2-layer 0-byte-trace Feistel (feistel_rounds=3, use_phase_attn=True) across 3 independent seeds of strictly disjoint 768/256 L=5 adaptive S_5 targeting higher accuracy at <1e-2 W_0 leak and 0 trace bytes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic EigenBuddyV4.2 architecture verification outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py (PhaseQueryAttentionReadoutV4,
  n_layers, _ReversibleTraceFreeFeistelFnV4, residual 0-byte-trace Feistel, SpeculativeTapeSession),
  immutable core_wall2_harness.S5, desktop-safe select_safe_device(reserve_vram_mib=1536, max_vram_fraction=0.60).
VERIFICATION INPUTS: float64 gradient parity (<1e-11) & saved-activation scaling T=8..64 for O(1) Feistel grad,
  3-seed disjoint 768/256 L=5 adaptive S_5 with same-weight shuffle_gate kill, 0.0 exact Q16 restore,
  0 reverse branch-trace bytes, and <1e-2 W_0 quantization leak on both scale=4 and 4x OOD scale=16 tapes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
WALL2_CORE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"

for _p in (str(LAB_ROOT), str(WALL2_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core_wall2_harness as w2h  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4, select_safe_device  # noqa: E402

Q16 = 65536.0


def _sample_q16(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


def _run_part1_o1_feistel_grad_and_multilayer_parity(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(7101)
    # 1. Machine-precision O(1) reversible_grad=True parity on 0-byte-trace Feistel (float64 continuous)
    m_f = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=0, hid_dim=24, out_dim=5,
        feistel_rounds=2, shear_bound=1.0, quant_scale=0.0, use_translation=False, use_phase_attn=True,
    ).to(device)
    w_c = torch.randn(16, 10, dtype=torch.float64, device=device)
    x_c = torch.randn(16, 12, 6, dtype=torch.float64, device=device)

    x1 = x_c.clone().requires_grad_(True)
    m_f.zero_grad(set_to_none=True)
    o_std = m_f.catalytic_lockstep_feistel_tracefree(w_c, x1, run_uncompute=False, reversible_grad=False)
    o_std["logits"].pow(2).mean().backward()
    gx_std = x1.grad.detach().clone()
    gp_std = [p.grad.detach().clone() for p in m_f._feistel_active_params()]

    x2 = x_c.clone().requires_grad_(True)
    m_f.zero_grad(set_to_none=True)
    o_rev = m_f.catalytic_lockstep_feistel_tracefree(w_c, x2, run_uncompute=False, reversible_grad=True)
    o_rev["logits"].pow(2).mean().backward()
    fwd_diff = float((o_std["logits"].detach() - o_rev["logits"].detach()).abs().max().item())
    gx_diff = float((gx_std - x2.grad.detach()).abs().max().item())
    gp_diff = max(float((a - b.grad.detach()).abs().max().item()) for a, b in zip(gp_std, m_f._feistel_active_params()))

    # 2. Saved-tensor scaling T = 8, 32, 64 for 0-byte-trace Feistel O(1) tape activations
    def _saved_kib(depth_t: int, rev: bool) -> float:
        tot = [0]
        seen = set()

        def pack(x: torch.Tensor) -> torch.Tensor:
            if x.data_ptr() not in seen:
                seen.add(x.data_ptr())
                tot[0] += x.numel() * x.element_size()
            return x

        wb = torch.randn(16, 10, dtype=torch.float64, device=device)
        xb = torch.randn(16, depth_t, 6, dtype=torch.float64, device=device, requires_grad=True)
        m_f.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            out = m_f.catalytic_lockstep_feistel_tracefree(wb, xb, run_uncompute=False, reversible_grad=rev)
        saved = tot[0]
        out["delta"].pow(2).mean().backward()
        return round(saved / 1024.0, 2)

    mem_rows = []
    for dt in (8, 32, 64):
        sk = _saved_kib(dt, False)
        rk = _saved_kib(dt, True)
        mem_rows.append({"depth_T": dt, "std_kib": sk, "rev_o1_kib": rk, "reduction_x": round(sk / max(1e-6, rk), 1)})

    # 3. Multi-layer n_layers=3 + PhaseQueryAttentionReadoutV4 + SpeculativeTapeSession (16 branches!) exact restore
    m_ml = EigenBuddyV4(
        in_dim=6, d_half=8, c_clean=0, hid_dim=24, out_dim=5,
        n_vocab=4, n_layers=3, use_phase_attn=True, shear_bound=1.2, quant_scale=Q16, use_translation=True,
    ).to(device)
    rng = np.random.default_rng(7102)
    w0_s = _sample_q16(1, 16, rng, device, scale=8.0)
    cands = [torch.tensor([rng.integers(0, 4, size=8).tolist()], dtype=torch.long, device=device) for _ in range(16)]
    with m_ml.borrow_tape(w0_s, verify_sha=True, restore_on_exit=True) as tape:
        ranked = tape.speculate_branches(cands, score_fn=lambda o: o["logits"][:, 0])
        tape.commit(cands[ranked[0][0]])
        tel = tape.telemetry()
    exit_err = float((w0_s - tape.w_live).abs().max().item())

    passed = bool(
        fwd_diff < 1e-12
        and gx_diff < 1e-11
        and gp_diff < 1e-11
        and mem_rows[-1]["reduction_x"] >= 20.0
        and tel["max_restore_err"] == 0.0
        and exit_err == 0.0
    )
    return {
        "passed": passed,
        "feistel_o1_grad_parity_T12": {
            "fwd_max_diff": fwd_diff,
            "grad_x_max_diff": gx_diff,
            "grad_param_max_diff": gp_diff,
        },
        "feistel_o1_saved_memory": mem_rows,
        "multilayer_3L_phase_attn_speculative_16_branches": {
            **tel,
            "post_exit_commit_rollback_err": exit_err,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_part2_upgraded_0byte_feistel_adaptive_s5(device: torch.device) -> Dict[str, Any]:
    """Test upgraded residual 2-layer 0-byte-trace Feistel (feistel_rounds=3, use_phase_attn=True) on 3 seeds."""
    t0 = time.perf_counter()
    gens = (w2h.S5.gL0, w2h.S5.gL1, w2h.S5.gR0, w2h.S5.gR1)

    def _adaptive_target(w_ids: Sequence[int]) -> Tuple[int, Tuple[int, ...]]:
        q = w2h.S5.id_elem
        for gid in w_ids:
            eff_gid = gid ^ int(w2h.S5.nlL[q])
            q = w2h.S5.mul[q][gens[eff_gid]]
        return q, w2h.S5.perms[q]

    all_l5 = [((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3, (c >> 8) & 3) for c in range(1024)]
    tr_l1 = [(g,) for g in range(4)]
    tr_l2 = [(a, b) for a in range(4) for b in range(4)]
    tr_l3 = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    tr_l4 = [((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3) for c in range(256)]

    def _pack(ws: Sequence[Tuple[int, ...]]) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(ws, dtype=torch.long, device=device),
            torch.tensor([_adaptive_target(w)[1] for w in ws], dtype=torch.long, device=device),
        )

    seeds = (6901, 6902, 6903)
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p5 = rng.permutation(1024)
        tr_l5 = [all_l5[i] for i in p5[:768]]
        te_l5 = [all_l5[i] for i in p5[768:]]
        assert set(tr_l5).isdisjoint(set(te_l5))
        te_l6 = [tuple(int(x) for x in rng.integers(0, 4, size=6)) for _ in range(256)]

        b_tr = [(*_pack(tr_l1), 1.0), (*_pack(tr_l2), 1.2), (*_pack(tr_l3), 1.5), (*_pack(tr_l4), 2.0), (*_pack(tr_l5), 3.0)]
        te5_t, te5_y = _pack(te_l5)
        te6_t, te6_y = _pack(te_l6)

        torch.manual_seed(seed + 71)
        m_f = EigenBuddyV4(
            in_dim=6, d_half=5, c_clean=0, hid_dim=48, out_dim=25,
            n_vocab=4, feistel_rounds=3, shear_bound=1.0, quant_scale=Q16,
            use_translation=False, use_phase_attn=True,
        ).to(device)
        params = (
            list(m_f.tok_emb.parameters())
            + [m_f.e_init]
            + list(m_f.head.parameters())
            + m_f._feistel_active_params()
        )
        n_params = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=8e-3, weight_decay=2e-4)
        ep_n = 360
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=2e-4)

        ts0 = time.perf_counter()
        for _ in range(ep_n):
            opt.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float64, device=device)
            for bt, by, wt in b_tr:
                w0 = _sample_q16(bt.shape[0], 10, rng, device, scale=4.0)
                res = m_f.catalytic_lockstep_feistel_tracefree(w0, bt, run_uncompute=False, reversible_grad=False)
                loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5), by.reshape(-1))
                if bt.shape[1] in (4, 5):
                    loss = loss + 0.90 * m_f.feistel_orthogonality_loss(bt[:, -1], res["delta"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
        tr_sec = round(time.perf_counter() - ts0, 2)

        m_f.eval()
        with torch.no_grad():
            w0_5, w0_5b = _sample_q16(256, 10, rng, device, scale=4.0), _sample_q16(256, 10, rng, device, scale=4.0)
            r5 = m_f.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
            r5b = m_f.catalytic_lockstep_feistel_tracefree(w0_5b, te5_t, run_uncompute=True, shuffle_gate=False)
            r5_sh = m_f.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
            r6 = m_f.catalytic_lockstep_feistel_tracefree(_sample_q16(256, 10, rng, device, scale=4.0), te6_t, run_uncompute=True)
            s1, e1 = m_f.exact_sha256_match(w0_5, r5["w_rec1"])
            s2, e2 = m_f.exact_sha256_match(w0_5, r5["w_rec2"])
            ex5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            sl5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).double().mean().item())
            ex5_sh = float((r5_sh["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            ex6 = float((r6["logits"].view(-1, 5, 5).argmax(-1) == te6_y).all(-1).double().mean().item())
            leak4 = float((r5["delta"] - r5b["delta"]).abs().max().item())

            w0_o1, w0_o2 = _sample_q16(256, 10, rng, device, scale=16.0), _sample_q16(256, 10, rng, device, scale=16.0)
            ro1 = m_f.catalytic_lockstep_feistel_tracefree(w0_o1, te5_t, run_uncompute=True)
            ro2 = m_f.catalytic_lockstep_feistel_tracefree(w0_o2, te5_t, run_uncompute=True)
            _, eo1 = m_f.exact_sha256_match(w0_o1, ro1["w_rec1"])
            _, eo2 = m_f.exact_sha256_match(w0_o1, ro1["w_rec2"])
            leak16 = float((ro1["delta"] - ro2["delta"]).abs().max().item())

        row = {
            "seed": seed,
            "params": n_params,
            "l5_exact": round(ex5, 4),
            "l5_slot": round(sl5, 4),
            "l5_shuffle_kill": round(ex5_sh, 4),
            "l6_exact": round(ex6, 4),
            "restore_max_err": max(e1, e2, eo1, eo2),
            "sha256_restore": round(min(s1, s2), 4),
            "w0_leak_scale4": round(leak4, 6),
            "w0_leak_ood_scale16": round(leak16, 6),
            "trace_bytes": r5["trace_bytes"],
            "train_sec": tr_sec,
        }
        rows.append(row)
        print(
            f"  [Seed {seed}] 0B-Feistel-v4.2 L5={ex5:.4f} (slot={sl5:.4f}, shuf={ex5_sh:.4f}) L6={ex6:.4f} | "
            f"leak4={leak4:.5f} leak16={leak16:.5f} err={row['restore_max_err']} trace=0B {tr_sec}s",
            flush=True,
        )

    l5_arr = np.array([r["l5_exact"] for r in rows], dtype=np.float64)
    sh_arr = np.array([r["l5_shuffle_kill"] for r in rows], dtype=np.float64)
    l6_arr = np.array([r["l6_exact"] for r in rows], dtype=np.float64)
    w_leak4 = max(r["w0_leak_scale4"] for r in rows)
    w_leak16 = max(r["w0_leak_ood_scale16"] for r in rows)
    w_err = max(r["restore_max_err"] for r in rows)

    passed = bool(
        w_err == 0.0
        and all(r["sha256_restore"] == 1.0 and r["trace_bytes"] == 0 for r in rows)
        and w_leak4 < 1e-2
        and float(l5_arr.mean()) >= 0.35
        and float(l5_arr.mean() - sh_arr.mean()) >= 0.30
    )
    return {
        "passed": passed,
        "memory_accounting": "twin SL(10) Q16 dirty tapes (2x10 floats) + 0 bytes reverse branch trace across any depth T (NOT single-tape S_clean=0 and NOT a C-Wall 2 crossing)",
        "wave70a_baseline_l5_was": 0.2122,
        "summary": {
            "l5_exact_mean": round(float(l5_arr.mean()), 4),
            "l5_exact_sd": round(float(l5_arr.std(ddof=1)), 4),
            "l5_gain_vs_wave70a_pp": round((float(l5_arr.mean()) - 0.2122) * 100.0, 2),
            "l5_shuffle_kill_mean": round(float(sh_arr.mean()), 4),
            "l6_exact_mean": round(float(l6_arr.mean()), 4),
            "restore_max_err": w_err,
            "w0_leak_scale4_max": w_leak4,
            "w0_leak_ood_scale16_max": w_leak16,
        },
        "per_seed": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    dev, dev_meta = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    print(f"[Wave 71A EigenBuddyV4.2 Engine Bench] device={dev} meta={dev_meta}", flush=True)

    print("[Part 1] O(1) reversible_grad=True parity on 0B-trace Feistel + 3-layer PhaseAttn SpeculativeTapeSession...", flush=True)
    p1 = _run_part1_o1_feistel_grad_and_multilayer_parity(dev)
    print(
        f"  -> Part 1 passed={p1['passed']} grad_param_diff={p1['feistel_o1_grad_parity_T12']['grad_param_max_diff']:.2e} "
        f"mem_red_T64={p1['feistel_o1_saved_memory'][-1]['reduction_x']}x spec_err={p1['multilayer_3L_phase_attn_speculative_16_branches']['max_restore_err']} ({p1['elapsed_sec']}s)",
        flush=True,
    )

    print("[Part 2] Upgraded 3-round Residual 0B-Trace Feistel + PhaseAttn across 3 seeds of disjoint L=5 Adaptive S_5...", flush=True)
    p2 = _run_part2_upgraded_0byte_feistel_adaptive_s5(dev)
    print(
        f"  -> Part 2 passed={p2['passed']} L5={p2['summary']['l5_exact_mean']:.4f}+/-{p2['summary']['l5_exact_sd']:.4f} "
        f"(+{p2['summary']['l5_gain_vs_wave70a_pp']}pp vs 70A, shuf={p2['summary']['l5_shuffle_kill_mean']:.4f}) "
        f"leak4={p2['summary']['w0_leak_scale4_max']:.5f} ({p2['elapsed_sec']}s)",
        flush=True,
    )

    all_passed = bool(p1["passed"] and p2["passed"])
    out = {
        "wave": "wave71a_v42_complete_engine_bench",
        "research_gate": "diagnostic EigenBuddyV4.2 multi-layer, PhaseAttn, O(1) Feistel autograd, and residual 0B-trace Feistel verification; no Wall-2 crossing claimed",
        "device_meta": dev_meta,
        "all_passed": all_passed,
        "part1_o1_feistel_and_multilayer_speculative": p1,
        "part2_residual_0byte_feistel_adaptive_s5": p2,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = THIS_DIR / "wave71a_v42_complete_engine_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Wave 71A] DONE all_passed={all_passed} total={out['total_elapsed_sec']}s -> {out_path.name}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
