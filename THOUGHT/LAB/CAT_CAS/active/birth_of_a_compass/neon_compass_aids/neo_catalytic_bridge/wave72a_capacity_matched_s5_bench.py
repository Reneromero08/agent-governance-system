#!/usr/bin/env python3
"""wave72a_capacity_matched_s5_bench.py - Fair ~26.7K Capacity-Matched 3-Seed Adaptive S_5 Comparison.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: storage/venv_gpu/bin/python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave72a_capacity_matched_s5_bench.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Close Wave 71A red-team's parameter-mismatch caveat by racing 0B-Feistel-v4.2 (26,668p, 0 reverse branch-trace bytes), Capacity-Matched Lockstep-Adaptive c=8 (~26.7Kp), and Capacity-Matched Irreversible GRU (~26.5Kp) across the exact same 3 seeds (6901, 6902, 6903) on disjoint 768/256 L=5 and unseen-length L=6 Adaptive S_5 with paired deltas, L6 comparators, and chance baselines.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: capacity-matched multi-seed diagnostic on twin-tape adaptive S_5 (NOT single-tape S_clean=0, NOT Wall-2 crossing)

CONSTRUCTION INPUTS: exact S_5 group algebra (`core_wall2_harness.S5`), 3 paired disjoint splits (768/256 L=5 + 256 L=6),
  and 3 capacity-matched models (~26.5K-26.7K params): 0B-Feistel-v4.2, Lockstep-c8, and Irreversible GRU.
VERIFICATION INPUTS: per-seed paired L5/L6 exact accuracy, shuffle_gate causal kills, exact 0.0 Q16 restore + SHA-256,
  in-dist (scale=4) & 4x OOD (scale=16) W_0 shadow leak, exact param counts, and training wall-clock time.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
MOONSHOT_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"

for _p in (str(LAB_ROOT), str(MOONSHOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core_wall2_harness as w2h  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4, select_safe_device  # noqa: E402

Q16 = 65536.0
CHANCE_S5 = round(1.0 / 120.0, 6)


def _sample_q16(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


class _CapacityMatchedGRU(nn.Module):
    def __init__(self, n_vocab: int = 4, emb_dim: int = 6, hid_dim: int = 86, out_dim: int = 25) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb_dim, dtype=torch.float64)
        self.cell = nn.GRUCell(emb_dim, hid_dim, dtype=torch.float64)
        self.head = nn.Linear(hid_dim, out_dim, dtype=torch.float64)
        self.hid_dim = hid_dim

    def forward(self, toks: torch.Tensor) -> torch.Tensor:
        x = self.emb(toks)
        h = torch.zeros(toks.shape[0], self.hid_dim, dtype=torch.float64, device=toks.device)
        for t in range(toks.shape[1]):
            h = self.cell(x[:, t, :], h)
        return self.head(h)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def main() -> int:
    t0 = time.perf_counter()
    dev, dev_meta = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    print(f"[Wave 72A Capacity-Matched ~26.7K Adaptive S_5 Bench] device={dev} meta={dev_meta}", flush=True)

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
    ep_n = 360
    per_seed: List[Dict[str, Any]] = []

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

        # ---- Model A: 0B-Feistel-v4.2 (26,668 params, 0 bytes reverse branch trace) ----
        torch.manual_seed(seed + 71)
        m_f = EigenBuddyV4(
            in_dim=6, d_half=5, c_clean=0, hid_dim=48, out_dim=25,
            n_vocab=4, feistel_rounds=3, shear_bound=1.0, quant_scale=Q16,
            use_translation=False, use_phase_attn=True,
        ).to(dev)
        f_params = (
            list(m_f.tok_emb.parameters())
            + [m_f.e_init]
            + list(m_f.head.parameters())
            + m_f._feistel_active_params()
        )
        f_nparams = sum(p.numel() for p in f_params)
        opt_f = torch.optim.AdamW(f_params, lr=8e-3, weight_decay=2e-4)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=ep_n, eta_min=2e-4)
        ts0 = time.perf_counter()
        for _ in range(ep_n):
            opt_f.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
            for bt, by, wt in b_tr:
                w0 = _sample_q16(bt.shape[0], 10, rng, dev, scale=4.0)
                res = m_f.catalytic_lockstep_feistel_tracefree(w0, bt, run_uncompute=False, reversible_grad=False)
                loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5), by.reshape(-1))
                if bt.shape[1] in (4, 5):
                    loss = loss + 0.90 * m_f.feistel_orthogonality_loss(bt[:, -1], res["delta"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f_params, 2.0)
            opt_f.step()
            sch_f.step()
        f_sec = round(time.perf_counter() - ts0, 2)
        m_f.eval()
        with torch.no_grad():
            w0_5, w0_5b = _sample_q16(256, 10, rng, dev, scale=4.0), _sample_q16(256, 10, rng, dev, scale=4.0)
            r5 = m_f.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
            r5b = m_f.catalytic_lockstep_feistel_tracefree(w0_5b, te5_t, run_uncompute=True, shuffle_gate=False)
            r5_sh = m_f.catalytic_lockstep_feistel_tracefree(w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
            r6 = m_f.catalytic_lockstep_feistel_tracefree(_sample_q16(256, 10, rng, dev, scale=4.0), te6_t, run_uncompute=True)
            s1, e1 = m_f.exact_sha256_match(w0_5, r5["w_rec1"])
            s2, e2 = m_f.exact_sha256_match(w0_5, r5["w_rec2"])
            w0_o1, w0_o2 = _sample_q16(256, 10, rng, dev, scale=16.0), _sample_q16(256, 10, rng, dev, scale=16.0)
            ro1 = m_f.catalytic_lockstep_feistel_tracefree(w0_o1, te5_t, run_uncompute=True)
            ro2 = m_f.catalytic_lockstep_feistel_tracefree(w0_o2, te5_t, run_uncompute=True)
            _, eo1 = m_f.exact_sha256_match(w0_o1, ro1["w_rec1"])
            _, eo2 = m_f.exact_sha256_match(w0_o1, ro1["w_rec2"])
            f_l5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            f_l6 = float((r6["logits"].view(-1, 5, 5).argmax(-1) == te6_y).all(-1).double().mean().item())
            f_sh = float((r5_sh["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            f_leak4 = float((r5["delta"] - r5b["delta"]).abs().max().item())
            f_leak16 = float((ro1["delta"] - ro2["delta"]).abs().max().item())
            f_err = max(e1, e2, eo1, eo2)
            f_sha = round(min(s1, s2), 4)

        # ---- Model B: Capacity-Matched Lockstep-Adaptive c=8 (~26.7K params, T*(d_in+8) reverse trace) ----
        torch.manual_seed(seed + 72)
        m_lk = EigenBuddyV4(
            in_dim=6, d_half=5, c_clean=8, hid_dim=192, out_dim=25,
            n_vocab=4, shear_bound=2.0, quant_scale=Q16, use_translation=False, use_phase_attn=True,
        ).to(dev)
        lk_params = (
            list(m_lk.tok_emb.parameters())
            + [m_lk.e_init]
            + list(m_lk.head.parameters())
            + list(m_lk.block.parameters())
            + list(m_lk.branch_gate.parameters())
        )
        lk_nparams = sum(p.numel() for p in lk_params)
        opt_lk = torch.optim.AdamW(lk_params, lr=8e-3, weight_decay=2e-4)
        sch_lk = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lk, T_max=ep_n, eta_min=2e-4)
        ts1 = time.perf_counter()
        for _ in range(ep_n):
            opt_lk.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
            for bt, by, wt in b_tr:
                w0 = _sample_q16(bt.shape[0], 10, rng, dev, scale=4.0)
                res = m_lk.catalytic_lockstep_adaptive(w0, bt, run_uncompute=False)
                loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5), by.reshape(-1))
                if bt.shape[1] in (4, 5):
                    loss = loss + 0.30 * m_lk.block.orthogonality_loss(res["u_seq"][:, -1, :])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lk_params, 2.0)
            opt_lk.step()
            sch_lk.step()
        lk_sec = round(time.perf_counter() - ts1, 2)
        m_lk.eval()
        with torch.no_grad():
            w0_5, w0_5b = _sample_q16(256, 10, rng, dev, scale=4.0), _sample_q16(256, 10, rng, dev, scale=4.0)
            r5 = m_lk.catalytic_lockstep_adaptive(w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
            r5b = m_lk.catalytic_lockstep_adaptive(w0_5b, te5_t, run_uncompute=True, shuffle_gate=False)
            r5_sh = m_lk.catalytic_lockstep_adaptive(w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
            r6 = m_lk.catalytic_lockstep_adaptive(_sample_q16(256, 10, rng, dev, scale=4.0), te6_t, run_uncompute=True)
            ls1, le1 = m_lk.exact_sha256_match(w0_5, r5["w_rec1"])
            ls2, le2 = m_lk.exact_sha256_match(w0_5, r5["w_rec2"])
            lk_l5 = float((r5["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            lk_l6 = float((r6["logits"].view(-1, 5, 5).argmax(-1) == te6_y).all(-1).double().mean().item())
            lk_sh = float((r5_sh["logits"].view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            lk_leak4 = float((r5["delta"] - r5b["delta"]).abs().max().item())
            lk_err = max(le1, le2)
            lk_sha = round(min(ls1, ls2), 4)
            lk_trace_bytes = int(te5_t.shape[1] * (6 + 8) * 8)  # per-sample T*(d_in+c_clean)*float64

        # ---- Model C: Capacity-Matched Irreversible GRU (~26,451 params, 0.0% Joint by construction) ----
        torch.manual_seed(seed + 73)
        gru = _CapacityMatchedGRU(n_vocab=4, emb_dim=6, hid_dim=86, out_dim=25).to(dev)
        g_nparams = gru.count_params()
        opt_g = torch.optim.AdamW(gru.parameters(), lr=8e-3, weight_decay=2e-4)
        sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=ep_n, eta_min=2e-4)
        ts2 = time.perf_counter()
        for _ in range(ep_n):
            opt_g.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
            for bt, by, wt in b_tr:
                loss = loss + wt * F.cross_entropy(gru(bt).view(-1, 5), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), 2.0)
            opt_g.step()
            sch_g.step()
        g_sec = round(time.perf_counter() - ts2, 2)
        gru.eval()
        with torch.no_grad():
            g_l5 = float((gru(te5_t).view(-1, 5, 5).argmax(-1) == te5_y).all(-1).double().mean().item())
            g_l6 = float((gru(te6_t).view(-1, 5, 5).argmax(-1) == te6_y).all(-1).double().mean().item())

        row = {
            "seed": seed,
            "feistel_0b": {
                "params": f_nparams, "l5_exact": round(f_l5, 4), "l6_exact": round(f_l6, 4),
                "l5_shuffle_kill": round(f_sh, 4), "restore_err": f_err, "sha256": f_sha,
                "w0_leak_scale4": round(f_leak4, 6), "w0_leak_ood16": round(f_leak16, 6),
                "trace_bytes": 0, "joint_l5": round(f_l5 if f_err == 0.0 else 0.0, 4), "train_sec": f_sec,
            },
            "lockstep_c8": {
                "params": lk_nparams, "l5_exact": round(lk_l5, 4), "l6_exact": round(lk_l6, 4),
                "l5_shuffle_kill": round(lk_sh, 4), "restore_err": lk_err, "sha256": lk_sha,
                "w0_leak_scale4": round(lk_leak4, 6), "trace_bytes_per_sample": lk_trace_bytes,
                "joint_l5": round(lk_l5 if lk_err == 0.0 else 0.0, 4), "train_sec": lk_sec,
            },
            "irreversible_gru": {
                "params": g_nparams, "l5_exact": round(g_l5, 4), "l6_exact": round(g_l6, 4),
                "joint_l5": 0.0, "train_sec": g_sec,
            },
            "paired_deltas_pp": {
                "feistel_minus_gru_l5_pp": round((f_l5 - g_l5) * 100.0, 2),
                "feistel_minus_gru_l6_pp": round((f_l6 - g_l6) * 100.0, 2),
                "feistel_minus_lockstep_l5_pp": round((f_l5 - lk_l5) * 100.0, 2),
                "feistel_minus_lockstep_l6_pp": round((f_l6 - lk_l6) * 100.0, 2),
            },
        }
        per_seed.append(row)
        print(
            f"  [Seed {seed}] 0B-Feistel({f_nparams}p) L5={f_l5:.4f} L6={f_l6:.4f} shuf={f_sh:.4f} leak4={f_leak4:.5f} ({f_sec}s) | "
            f"Lockstep-c8({lk_nparams}p) L5={lk_l5:.4f} L6={lk_l6:.4f} ({lk_sec}s) | "
            f"GRU({g_nparams}p) L5={g_l5:.4f} L6={g_l6:.4f} Joint=0.0 ({g_sec}s)",
            flush=True,
        )

    def _ms(vals: Sequence[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return {"mean": round(float(arr.mean()), 4), "sd": round(sd, 4), "se": round(sd / math.sqrt(max(1, len(arr))), 4)}

    f_l5s = [r["feistel_0b"]["l5_exact"] for r in per_seed]
    f_l6s = [r["feistel_0b"]["l6_exact"] for r in per_seed]
    f_shs = [r["feistel_0b"]["l5_shuffle_kill"] for r in per_seed]
    lk_l5s = [r["lockstep_c8"]["l5_exact"] for r in per_seed]
    lk_l6s = [r["lockstep_c8"]["l6_exact"] for r in per_seed]
    g_l5s = [r["irreversible_gru"]["l5_exact"] for r in per_seed]
    g_l6s = [r["irreversible_gru"]["l6_exact"] for r in per_seed]

    w_err = max(r["feistel_0b"]["restore_err"] for r in per_seed)
    w_leak4 = max(r["feistel_0b"]["w0_leak_scale4"] for r in per_seed)
    w_leak16 = max(r["feistel_0b"]["w0_leak_ood16"] for r in per_seed)
    param_ratio_f_g = round(per_seed[0]["feistel_0b"]["params"] / per_seed[0]["irreversible_gru"]["params"], 4)
    param_ratio_f_lk = round(per_seed[0]["feistel_0b"]["params"] / per_seed[0]["lockstep_c8"]["params"], 4)

    passed = bool(
        w_err == 0.0
        and all(r["feistel_0b"]["sha256"] == 1.0 and r["feistel_0b"]["trace_bytes"] == 0 for r in per_seed)
        and w_leak4 < 1e-2
        and w_leak16 < 1e-2
        and abs(param_ratio_f_g - 1.0) <= 0.05
        and abs(param_ratio_f_lk - 1.0) <= 0.05
        and float(np.mean(f_l5s)) >= 0.45
        and float(np.mean(f_shs)) <= 0.02
    )

    out = {
        "wave": "wave72a_capacity_matched_s5_bench",
        "research_gate": "diagnostic capacity-matched (~26.7K) 3-seed L5/L6 adaptive S_5 comparison (0B-Feistel vs Lockstep-c8 vs Irreversible GRU); NOT single-tape S_clean=0 and NOT a Wall-2 crossing",
        "device_meta": dev_meta,
        "all_passed": passed,
        "chance_s5_exact": CHANCE_S5,
        "param_matching": {
            "feistel_0b_params": per_seed[0]["feistel_0b"]["params"],
            "lockstep_c8_params": per_seed[0]["lockstep_c8"]["params"],
            "irreversible_gru_params": per_seed[0]["irreversible_gru"]["params"],
            "ratio_feistel_to_gru": param_ratio_f_g,
            "ratio_feistel_to_lockstep": param_ratio_f_lk,
        },
        "summary": {
            "feistel_0b": {
                "l5": _ms(f_l5s), "l6": _ms(f_l6s), "shuffle_kill": _ms(f_shs),
                "restore_max_err": w_err, "w0_leak_scale4_max": w_leak4, "w0_leak_ood16_max": w_leak16,
                "trace_bytes": 0, "joint_l5_mean": _ms(f_l5s)["mean"] if w_err == 0.0 else 0.0,
            },
            "lockstep_c8": {
                "l5": _ms(lk_l5s), "l6": _ms(lk_l6s),
                "restore_max_err": max(r["lockstep_c8"]["restore_err"] for r in per_seed),
                "w0_leak_scale4_max": max(r["lockstep_c8"]["w0_leak_scale4"] for r in per_seed),
                "trace_bytes_per_sample": per_seed[0]["lockstep_c8"]["trace_bytes_per_sample"],
            },
            "irreversible_gru": {
                "l5": _ms(g_l5s), "l6": _ms(g_l6s), "joint_l5_mean": 0.0,
            },
            "paired_deltas_pp": {
                "feistel_minus_gru_l5": _ms([r["paired_deltas_pp"]["feistel_minus_gru_l5_pp"] for r in per_seed]),
                "feistel_minus_gru_l6": _ms([r["paired_deltas_pp"]["feistel_minus_gru_l6_pp"] for r in per_seed]),
                "feistel_minus_lockstep_l5": _ms([r["paired_deltas_pp"]["feistel_minus_lockstep_l5_pp"] for r in per_seed]),
                "feistel_minus_lockstep_l6": _ms([r["paired_deltas_pp"]["feistel_minus_lockstep_l6_pp"] for r in per_seed]),
            },
        },
        "per_seed": per_seed,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = THIS_DIR / "wave72a_capacity_matched_s5_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Wave 72A] DONE all_passed={passed} | 0B-Feistel L5={out['summary']['feistel_0b']['l5']['mean']:.4f} L6={out['summary']['feistel_0b']['l6']['mean']:.4f} "
        f"| Lockstep-c8 L5={out['summary']['lockstep_c8']['l5']['mean']:.4f} L6={out['summary']['lockstep_c8']['l6']['mean']:.4f} "
        f"| GRU L5={out['summary']['irreversible_gru']['l5']['mean']:.4f} L6={out['summary']['irreversible_gru']['l6']['mean']:.4f} (Joint=0.0) "
        f"total={out['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
