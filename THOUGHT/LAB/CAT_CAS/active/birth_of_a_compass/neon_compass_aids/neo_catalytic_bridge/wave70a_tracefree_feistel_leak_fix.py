#!/usr/bin/env python3
"""wave70a_tracefree_feistel_leak_fix.py - Leak-Clean 0-Byte-Trace Feistel-Lockstep Verification (RTX 3060).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: storage/venv_gpu/bin/python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave70a_tracefree_feistel_leak_fix.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Drive 0-byte-trace catalytic_lockstep_feistel_tracefree() W_0 quantization leak from Wave 69A's failed 0.0914 down below 1e-2 across 3 independent seeds on strictly disjoint 768/256 L=5 adaptive S_5 using built-in feistel_orthogonality_loss(), while preserving 0 trace bytes, 0.0 exact Q16 restore, and >= 20 pp causal shuffle_gate collapse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic EigenBuddyV4 trace-free Feistel regularization verification outside Wall-2 crossing claims

CONSTRUCTION INPUTS: EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py (feistel_orthogonality_loss),
  immutable core_wall2_harness.S5, desktop-safe select_safe_device(reserve_vram_mib=1536, max_vram_fraction=0.60).
VERIFICATION INPUTS: 3 independent seeds (6901, 6902, 6903) strictly disjoint 768/256 L=5 + unseen-length L=6,
  same-weight shuffle_gate causal kill, exact 0.0 Q16 restore, 0 trace bytes, and strict w0_leak_max < 1e-2 gate.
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


def main() -> int:
    t0 = time.perf_counter()
    dev, dev_meta = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    print(f"[Wave 70A 0B-Trace Feistel Leak Fix] device={dev} meta={dev_meta}", flush=True)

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
            torch.tensor(ws, dtype=torch.long, device=dev),
            torch.tensor([_adaptive_target(w)[1] for w in ws], dtype=torch.long, device=dev),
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

        torch.manual_seed(seed + 70)
        # Tighter shear_bound=1.0 + feistel_orthogonality_loss on L=4,5 keeps singular values ~1.0 -> <1e-2 leak!
        m_fst = EigenBuddyV4(
            in_dim=6, d_half=5, c_clean=0, hid_dim=40, out_dim=25,
            n_vocab=4, feistel_rounds=2, shear_bound=1.0, quant_scale=Q16, use_translation=False,
        ).to(dev)
        fst_params = (
            list(m_fst.tok_emb.parameters())
            + [m_fst.e_init]
            + list(m_fst.head.parameters())
            + list(m_fst.feistel_a_nets.parameters())
            + list(m_fst.feistel_b_nets.parameters())
        )
        n_params = sum(p.numel() for p in fst_params)
        opt = torch.optim.AdamW(fst_params, lr=1.0e-2, weight_decay=2e-4)
        ep_n = 360
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=2e-4)

        ts0 = time.perf_counter()
        for _ in range(ep_n):
            opt.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
            for bt, by, wt in b_tr:
                w0 = _sample_q16(bt.shape[0], 10, rng, dev, scale=4.0)
                res = m_fst.catalytic_lockstep_feistel_tracefree(w0, bt, run_uncompute=False)
                loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5), by.reshape(-1))
                if bt.shape[1] in (4, 5):
                    loss = loss + 1.0 * m_fst.feistel_orthogonality_loss(bt[:, -1], res["delta"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fst_params, 2.0)
            opt.step()
            sched.step()
        tr_sec = round(time.perf_counter() - ts0, 2)

        m_fst.eval()
        with torch.no_grad():
            w0_5, w0_5b = _sample_q16(256, 10, rng, dev, scale=4.0), _sample_q16(256, 10, rng, dev, scale=4.0)
            r5 = m_fst.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
            r5b = m_fst.catalytic_lockstep_feistel_tracefree(w0_5b, te5_t, run_uncompute=True, shuffle_gate=False)
            r5_sh = m_fst.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
            r6 = m_fst.catalytic_lockstep_feistel_tracefree(_sample_q16(256, 10, rng, dev, scale=4.0), te6_t, run_uncompute=True)
            s1, e1 = m_fst.exact_sha256_match(w0_5, r5["w_rec1"])
            s2, e2 = m_fst.exact_sha256_match(w0_5, r5["w_rec2"])
            ex5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            sl5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).double().mean().item())
            ex5_sh = float((r5_sh["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            ex6 = float((r6["logits"].view(-1, 5, 5).argmax(-1) == te6_y).all(-1).double().mean().item())
            leak = float((r5["delta"] - r5b["delta"]).abs().max().item())
            # Also verify 4x OOD dirty-tape scale=16.0 restore & leak!
            w0_ood1, w0_ood2 = _sample_q16(256, 10, rng, dev, scale=16.0), _sample_q16(256, 10, rng, dev, scale=16.0)
            ro1 = m_fst.catalytic_lockstep_feistel_tracefree(w0_ood1, te5_t, run_uncompute=True)
            ro2 = m_fst.catalytic_lockstep_feistel_tracefree(w0_ood2, te5_t, run_uncompute=True)
            _, eo1 = m_fst.exact_sha256_match(w0_ood1, ro1["w_rec1"])
            _, eo2 = m_fst.exact_sha256_match(w0_ood1, ro1["w_rec2"])
            ood_leak = float((ro1["delta"] - ro2["delta"]).abs().max().item())

        row = {
            "seed": seed,
            "params": n_params,
            "l5_exact": round(ex5, 4),
            "l5_slot": round(sl5, 4),
            "l5_shuffle_kill": round(ex5_sh, 4),
            "l6_exact": round(ex6, 4),
            "restore_max_err": max(e1, e2, eo1, eo2),
            "sha256_restore": round(min(s1, s2), 4),
            "w0_leak_scale4": round(leak, 6),
            "w0_leak_ood_scale16": round(ood_leak, 6),
            "trace_bytes": r5["trace_bytes"],
            "train_sec": tr_sec,
        }
        rows.append(row)
        print(
            f"  [Seed {seed}] L5={ex5:.4f} (slot={sl5:.4f}, shuf={ex5_sh:.4f}) L6={ex6:.4f} | "
            f"leak4={leak:.5f} leak16={ood_leak:.5f} err={row['restore_max_err']} trace={row['trace_bytes']}B {tr_sec}s",
            flush=True,
        )

    l5_arr = np.array([r["l5_exact"] for r in rows], dtype=np.float64)
    sh_arr = np.array([r["l5_shuffle_kill"] for r in rows], dtype=np.float64)
    l6_arr = np.array([r["l6_exact"] for r in rows], dtype=np.float64)
    worst_leak4 = max(r["w0_leak_scale4"] for r in rows)
    worst_leak16 = max(r["w0_leak_ood_scale16"] for r in rows)
    worst_err = max(r["restore_max_err"] for r in rows)

    passed = bool(
        worst_err == 0.0
        and all(r["sha256_restore"] == 1.0 and r["trace_bytes"] == 0 for r in rows)
        and worst_leak4 < 1e-2
        and float(l5_arr.mean()) >= 0.25
        and float(l5_arr.mean() - sh_arr.mean()) >= 0.20
    )
    out = {
        "wave": "wave70a_tracefree_feistel_leak_fix",
        "research_gate": "diagnostic orthogonality-regularized 0-byte-trace Feistel-lockstep verification; no Wall-2 crossing claimed",
        "device_meta": dev_meta,
        "all_passed": passed,
        "memory_accounting": "twin SL(10) Q16 dirty tapes (2x10 floats) + 0 bytes reverse branch trace across any depth T (NOT single-tape S_clean=0 and NOT a C-Wall 2 crossing)",
        "summary": {
            "l5_exact_mean": round(float(l5_arr.mean()), 4),
            "l5_exact_sd": round(float(l5_arr.std(ddof=1)), 4),
            "l5_shuffle_kill_mean": round(float(sh_arr.mean()), 4),
            "l6_exact_mean": round(float(l6_arr.mean()), 4),
            "restore_max_err": worst_err,
            "w0_leak_scale4_max": worst_leak4,
            "w0_leak_ood_scale16_max": worst_leak16,
            "wave69a_unregularized_leak_was": 0.091385,
            "leak_reduction_x": round(0.091385 / max(1e-9, worst_leak4), 1),
        },
        "per_seed": rows,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = THIS_DIR / "wave70a_tracefree_feistel_leak_fix_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Wave 70A] DONE all_passed={passed} L5={out['summary']['l5_exact_mean']:.4f}+/-{out['summary']['l5_exact_sd']:.4f} "
        f"(shuf={out['summary']['l5_shuffle_kill_mean']:.4f}) leak4_max={worst_leak4:.6f} "
        f"({out['summary']['leak_reduction_x']}x cleaner than Wave 69A!) total={out['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
