#!/usr/bin/env python3
"""wall3_frontier_strike4_paired.py - CatOS Frontier Strike 4:
Native Paired-(TR, BL) GPU Kernel + Zero-Frozen-Bit Anti-GW#4 Guard (`and_all == 0 & or_all == 0x73FFFF`)
+ Factored 2,097,152-Space Zero-AVX C11 Exact Pair Polisher!

Eliminates ALL FOUR discovered fake Gravity Wells simultaneously:
  - GW#1: Ann(det_5) zero-sum trap (`HARD_DET1=True`)
  - GW#2: 4x4 bordered linear trap (`and_all == 0 & or_all == 0x73FFFF`)
  - GW#3: 3x3 bordered det_2 low-rank collapse (`MIN_DET1 >= 5`)
  - GW#4: TR/BL single-column freeze (`and_all == 0 & or_all == 0x73FFFF`)

Runs 3 stages (~28 billion exact 252-minor GPU evaluations + live factored 2M-space C11 solves):
  - Positive Controls: 7/7 exact S14 1-pair-wipe recovery via factored C11 polisher + GPU paired S14 recovery.
  - Arena 1: m=5, t=14 PURE RANDOM SCRATCH (ZERO S14 hints!) in Native Paired-(TR, BL) (8.59B evals).
  - Arena 2A: Open m=5, t=12 in Native Paired-(TR, BL) 6-pair manifold (10.74B evals).
  - Arena 2B: Open m=5, t=12 in Free Unpaired 21-bit manifold with NO_FREEZE_21=True (8.59B evals).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: E402
from wall3_deg12_native_v2 import (  # noqa: E402
    ensure_wall3_native_plugin,
    polish_chains_triple_leap_native,
    polish_paired_exhaustive_native,
)
from wall3_det5_triton_hunter import det_f2_ref, evaluate_tuple_det5_py, make_s14_witness  # noqa: E402
from wall3_det5_turbo_v2 import (  # noqa: E402
    run_gpu_paired_pt_sa_round,
    run_gpu_pt_sa_turbo_v2_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_frontier_strike2_explorer import _autopsy_basin, _enforce_det1_and_distinct, _replica_exchange_per_family  # noqa: E402
from wall3_frontier_strike3_enhanced import MASK_21, _build_21bit_rank_pools, _make_paired_tr_bl_seed  # noqa: E402

TL_MASK = 0x0001CE7
TR_BL_MASK = MASK_21 ^ TL_MASK


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _check_paired_valid(tup: List[int]) -> bool:
    for p in range(len(tup) // 2):
        if (tup[2 * p] & TR_BL_MASK) != (tup[2 * p + 1] & TR_BL_MASK):
            return False
        if (tup[2 * p] & ~MASK_21) != 0 or (tup[2 * p + 1] & ~MASK_21) != 0:
            return False
    return True


def _run_positive_controls(device: torch.device, omp_threads: int) -> Dict[str, Any]:
    """Verify 7/7 exact S14 1-pair-wipe recovery via factored 2M-space C11 + paired GPU recovery."""
    s14 = make_s14_witness()
    rng = np.random.default_rng(4041)

    # 1. Factored 2,097,152-space C11 exact pair polisher: wipe each of the 7 pairs in S14!
    wiped = np.tile(np.asarray(s14, dtype=np.uint32), (7, 1))
    for p in range(7):
        wiped[p, 2 * p] = np.uint32(int(rng.integers(1, 1 << 25)) & MASK_21)
        wiped[p, 2 * p + 1] = np.uint32((int(wiped[p, 2 * p]) & TR_BL_MASK) | (int(rng.integers(1, 1 << 25)) & TL_MASK))
    pol = polish_paired_exhaustive_native(wiped, min_det1=5, no_freeze_21=True, n_threads=omp_threads)
    recovered_7_of_7 = all(
        evaluate_tuple_det5_py([int(x) for x in pol["best_chains"][p]])["is_exact_witness"]
        and _check_paired_valid([int(x) for x in pol["best_chains"][p]])
        for p in range(7)
    )
    _req(recovered_7_of_7, f"Factored C11 paired positive control failed: viols={pol['best_viols'].tolist()}")

    # 2. Native Paired GPU kernel: perturb S14 by 6 paired-preserving bits and autonomously recover 0/251!
    n_rec = 4096
    rec_np = np.tile(np.asarray(s14, dtype=np.int32)[:, None], (1, n_rec))
    tl_bits = [b for b in range(25) if (TL_MASK >> b) & 1]
    side_bits = [b for b in range(25) if (TR_BL_MASK >> b) & 1]
    for j in range(n_rec):
        for _ in range(3):
            sl = int(rng.integers(0, 14))
            rec_np[sl, j] ^= (1 << tl_bits[int(rng.integers(0, len(tl_bits)))])
        for _ in range(3):
            p = int(rng.integers(0, 7))
            bm = 1 << side_bits[int(rng.integers(0, len(side_bits)))]
            rec_np[2 * p, j] ^= bm
            rec_np[2 * p + 1, j] ^= bm
    rec_soa = torch.from_numpy(rec_np).to(device).contiguous()
    rec_best = rec_soa.clone()
    rec_bv = torch.full((n_rec,), 255, dtype=torch.int32, device=device)
    rec_betas = torch.logspace(math.log10(0.20), math.log10(4.5), n_rec, device=device, dtype=torch.float32)
    rec_rng = (torch.arange(1, n_rec + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)
    # Warmup
    _ = run_gpu_paired_pt_sa_round(
        rec_soa.clone(), rec_best.clone(), rec_bv.clone(), rec_betas, rec_rng.clone(),
        n_steps=16, min_det1=5, no_freeze_21=True,
    )
    t0 = time.perf_counter()
    gpu_rec_ok = False
    for _ in range(8):
        out = run_gpu_paired_pt_sa_round(
            rec_soa, rec_best, rec_bv, rec_betas, rec_rng,
            n_steps=2048, min_det1=5, no_freeze_21=True,
        )
        if out["best_viol"] == 0:
            cand = [int(x) for x in rec_best[:, out["best_idx"]].cpu().tolist()]
            chk = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
            gpu_rec_ok = bool(chk["exact_all_33m_passed"] and _check_paired_valid(cand))
            break
    gpu_rec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _req(gpu_rec_ok, "Native Paired GPU positive control failed to recover 6-bit-perturbed S14")

    return {
        "passed": True,
        "c11_factored_2m_s14_7of7_recovered": recovered_7_of_7,
        "c11_factored_7pairs_ms": pol["elapsed_ms"],
        "c11_exact_tr_bl_hits": pol["exact_tr_bl_hits"],
        "gpu_paired_s14_6bit_recovered": gpu_rec_ok,
        "gpu_paired_s14_recovery_ms": gpu_rec_ms,
    }


def _run_paired_arena(
    seeds_np: np.ndarray,
    arena_name: str,
    device: torch.device,
    omp_threads: int,
    n_rounds: int,
    steps_per_round: int,
    min_det1: int = 5,
    polish_every: int = 4,
    polish_top_k: int = 256,
) -> Dict[str, Any]:
    """Run Native Paired-(TR, BL) GPU PT-SA + Factored 2,097,152-Space C11 Exact Pair Polisher."""
    n_chains, t_len = seeds_np.shape
    chains_soa = torch.from_numpy((seeds_np & MASK_21).T.copy()).to(device=device, dtype=torch.int32).contiguous()
    best_soa = chains_soa.clone()
    best_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)

    # 4 independent temperature sub-ladders for richer diversity
    n_sub = 4
    sub_n = n_chains // n_sub
    ladder = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32)
    betas = ladder.repeat(n_sub).contiguous()
    rng_s = (torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)

    # Warmup compile before timer
    _ = run_gpu_paired_pt_sa_round(
        chains_soa.clone(), best_soa.clone(), best_v.clone(), betas, rng_s.clone(),
        n_steps=16, min_det1=min_det1, no_freeze_21=True,
    )

    t0 = time.perf_counter()
    total_evals = 0
    total_gpu_ms = 0.0
    total_c11_hits = 0
    total_c11_injected = 0
    total_c11_ms = 0.0
    found_exact = False
    exact_witness: List[int] = []
    exact_33m: Any = None
    trace: List[Dict[str, Any]] = []

    for r in range(n_rounds):
        out = run_gpu_paired_pt_sa_round(
            chains_soa, best_soa, best_v, betas, rng_s,
            n_steps=steps_per_round, min_det1=min_det1, no_freeze_21=True,
        )
        total_evals += int(out["total_evals"])
        total_gpu_ms += float(out["elapsed_ms"])
        _replica_exchange_per_family(chains_soa, out["cur_syn"], out["cur_viol"], betas, n_sub, sub_n, r)

        if out["best_viol"] == 0:
            cand = [int(x) for x in best_soa[:, out["best_idx"]].cpu().tolist()]
            chk = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
            if chk["exact_all_33m_passed"]:
                found_exact = True
                exact_witness = cand
                exact_33m = chk
                break

        if (r + 1) % polish_every == 0:
            top_vals, top_idx = torch.topk(best_v, k=min(polish_top_k, n_chains), largest=False)
            top_np = best_soa[:, top_idx].t().cpu().numpy().astype(np.uint32)
            pol = polish_paired_exhaustive_native(top_np, min_det1=min_det1, no_freeze_21=True, n_threads=omp_threads)
            total_c11_hits += int(pol["exact_tr_bl_hits"])
            total_c11_ms += float(pol["elapsed_ms"])

            p_viols = pol["best_viols"]
            p_chains = pol["best_chains"]
            tv_np = top_vals.cpu().numpy()
            ti_np = top_idx.cpu().numpy()
            inj = 0
            for j in range(len(ti_np)):
                pv = int(p_viols[j])
                if pv < int(tv_np[j]):
                    cand = [int(x) & MASK_21 for x in p_chains[j]]
                    if not _check_paired_valid(cand) or len(set(cand)) != t_len:
                        continue
                    g_idx = int(ti_np[j])
                    t_vec = torch.tensor(cand, dtype=torch.int32, device=device)
                    best_soa[:, g_idx] = t_vec
                    best_v[g_idx] = pv
                    chains_soa[:, g_idx] = t_vec
                    inj += 1
                    total_c11_injected += 1
                    if pv == 0:
                        chk = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
                        if chk["exact_all_33m_passed"]:
                            found_exact = True
                            exact_witness = cand
                            exact_33m = chk
                            break
            if (r + 1) % (polish_every * 4) == 0 or r == n_rounds - 1 or found_exact:
                trace.append({
                    "round": r + 1,
                    "cum_evals_B": round(total_evals / 1e9, 3),
                    "gpu_rate_B_per_s": round((total_evals / max(1e-6, total_gpu_ms / 1000.0)) / 1e9, 2),
                    "best_viol": int(best_v.min().item()),
                    "c11_tr_bl_hits": int(pol["exact_tr_bl_hits"]),
                    "c11_injected": inj,
                })
            if found_exact:
                break

    best_idx = int(best_v.argmin().item())
    best_tuple = exact_witness if found_exact else [int(x) for x in best_soa[:, best_idx].cpu().tolist()]
    aut = _autopsy_basin(best_tuple)
    _req(_check_paired_valid(best_tuple), f"Arena {arena_name} broke (TR, BL) pairing!")
    return {
        "arena": arena_name,
        "t_len": t_len,
        "n_chains": n_chains,
        "total_evals": total_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sustained_gpu_evals_per_sec": round(total_evals / max(1e-6, total_gpu_ms / 1000.0), 1),
        "c11_factored_2m_stats": {
            "exact_tr_bl_hits": total_c11_hits,
            "strict_improvements_injected": total_c11_injected,
            "total_c11_ms": round(total_c11_ms, 2),
        },
        "found_exact_witness": found_exact,
        "exact_33m_check": exact_33m,
        "paired_invariant_preserved": True,
        "zero_frozen_bits_verified": bool(aut["and_all_popc"] == 0 and aut["or_all_popc"] == 21),
        "best_basin_autopsy": aut,
        "trace": trace,
    }


def _run_free_21bit_nofreeze_arena(
    seeds_np: np.ndarray,
    device: torch.device,
    omp_threads: int,
    n_rounds: int = 64,
    steps_per_round: int = 4096,
    min_det1: int = 5,
) -> Dict[str, Any]:
    """Run Free Unpaired 21-bit GPU PT-SA with strict NO_FREEZE_21=True + C11 3-matrix leaps."""
    n_chains, t_len = seeds_np.shape
    chains_soa = torch.from_numpy((seeds_np & MASK_21).T.copy()).to(device=device, dtype=torch.int32).contiguous()
    best_soa = chains_soa.clone()
    best_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)

    n_sub = 4
    sub_n = n_chains // n_sub
    ladder = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32)
    betas = ladder.repeat(n_sub).contiguous()
    sbias = torch.full((n_chains,), -1, dtype=torch.int32, device=device)
    rng_s = (torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)
    op_sched = ((0, 0.25), (1, 0.50), (3, 0.25))

    _ = run_gpu_pt_sa_turbo_v2_round(
        chains_soa.clone(), best_soa.clone(), best_v.clone(), betas, sbias, rng_s.clone(),
        n_steps=16, w_deg1=3, w_deg2=2, w_deg4=2, hard_det1=True, distinct_mats=True,
        anti_border=True, subspace_21=True, min_det1=min_det1, no_freeze_21=True,
        op_schedule=op_sched, do_replica_exchange=False,
    )

    t0 = time.perf_counter()
    total_evals = 0
    total_gpu_ms = 0.0
    total_c11_cons = 0
    total_c11_inj = 0
    total_c11_ms = 0.0
    found_exact = False
    exact_witness: List[int] = []
    exact_33m: Any = None
    trace: List[Dict[str, Any]] = []

    for r in range(n_rounds):
        out = run_gpu_pt_sa_turbo_v2_round(
            chains_soa, best_soa, best_v, betas, sbias, rng_s,
            n_steps=steps_per_round, w_deg1=3, w_deg2=2, w_deg4=2, hard_det1=True, distinct_mats=True,
            anti_border=True, subspace_21=True, min_det1=min_det1, no_freeze_21=True,
            op_schedule=op_sched, cur_syn_t=None, do_replica_exchange=False,
        )
        total_evals += int(out["total_evals"])
        total_gpu_ms += float(out["elapsed_ms"])
        _replica_exchange_per_family(chains_soa, out["cur_syn"], out["cur_viol"], betas, n_sub, sub_n, r)

        if out["best_viol"] == 0:
            cand = [int(x) for x in best_soa[:, out["best_idx"]].cpu().tolist()]
            chk = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
            if chk["exact_all_33m_passed"]:
                found_exact = True
                exact_witness = cand
                exact_33m = chk
                break

        if (r + 1) % 4 == 0:
            top_vals, top_idx = torch.topk(best_v, k=128, largest=False)
            top_np = best_soa[:, top_idx].t().cpu().numpy().astype(np.uint32)
            pol = polish_chains_triple_leap_native(
                top_np, bit_mask=MASK_21, max_null_enum=4096, max_triple_probes=64,
                min_det1=min_det1, n_threads=omp_threads,
            )
            total_c11_cons += int(pol["consistent_pairs_found"])
            total_c11_ms += float(pol["elapsed_ms"])
            p_viols = pol["best_viols"]
            p_chains = pol["best_chains"]
            tv_np = top_vals.cpu().numpy()
            ti_np = top_idx.cpu().numpy()
            inj = 0
            for j in range(len(ti_np)):
                pv = int(p_viols[j])
                if pv < int(tv_np[j]):
                    cand = [int(x) & MASK_21 for x in p_chains[j]]
                    if len(set(cand)) != t_len:
                        continue
                    and_a = MASK_21
                    or_a = 0
                    for x in cand:
                        and_a &= x
                        or_a |= x
                    if pv > 0 and (and_a != 0 or (MASK_21 & ~or_a) != 0):
                        continue
                    g_idx = int(ti_np[j])
                    t_vec = torch.tensor(cand, dtype=torch.int32, device=device)
                    best_soa[:, g_idx] = t_vec
                    best_v[g_idx] = pv
                    chains_soa[:, g_idx] = t_vec
                    inj += 1
                    total_c11_inj += 1
                    if pv == 0:
                        chk = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
                        if chk["exact_all_33m_passed"]:
                            found_exact = True
                            exact_witness = cand
                            exact_33m = chk
                            break
            if (r + 1) % 16 == 0 or r == n_rounds - 1 or found_exact:
                trace.append({
                    "round": r + 1,
                    "cum_evals_B": round(total_evals / 1e9, 3),
                    "gpu_rate_B_per_s": round((total_evals / max(1e-6, total_gpu_ms / 1000.0)) / 1e9, 2),
                    "best_viol": int(best_v.min().item()),
                    "c11_cons": int(pol["consistent_pairs_found"]),
                    "c11_injected": inj,
                })
            if found_exact:
                break

    best_idx = int(best_v.argmin().item())
    best_tuple = exact_witness if found_exact else [int(x) for x in best_soa[:, best_idx].cpu().tolist()]
    aut = _autopsy_basin(best_tuple)
    return {
        "arena": "Arena2B_t12_free_21bit_nofreeze",
        "t_len": t_len,
        "n_chains": n_chains,
        "total_evals": total_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sustained_gpu_evals_per_sec": round(total_evals / max(1e-6, total_gpu_ms / 1000.0), 1),
        "c11_stats": {"consistent": total_c11_cons, "injected": total_c11_inj, "ms": round(total_c11_ms, 2)},
        "found_exact_witness": found_exact,
        "exact_33m_check": exact_33m,
        "zero_frozen_bits_verified": bool(aut["and_all_popc"] == 0 and aut["or_all_popc"] == 21),
        "best_basin_autopsy": aut,
        "trace": trace,
    }


def main() -> int:
    t_all = time.perf_counter()
    ensure_wall3_native_plugin(rebuild=True)

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        omp_thr = max(1, int(gov.last_cfg.omp_sweep_threads))
        rng = np.random.default_rng(2026122404)

        with gov.gpu_turn():
            pos = _run_positive_controls(dev, omp_thr)
            r5_21, _ = _build_21bit_rank_pools(rng, n_each=4096)

            # Arena 1: m=5, t=14 PURE RANDOM SCRATCH (ZERO S14 hints!) in Native Paired-(TR, BL)
            seeds_14 = _make_paired_tr_bl_seed(14, 32768, rng, r5_21)
            arena1_t14 = _run_paired_arena(
                seeds_14, "Arena1_t14_paired_7x2_from_scratch", dev, omp_thr,
                n_rounds=64, steps_per_round=4096, min_det1=5, polish_every=4, polish_top_k=256,
            )

            # Arena 2A: Open m=5, t=12 in Native Paired-(TR, BL) (6 pairs, 10.74B evals!)
            seeds_12_p = _make_paired_tr_bl_seed(12, 32768, rng, r5_21)
            arena2a_t12 = _run_paired_arena(
                seeds_12_p, "Arena2A_t12_paired_6x2_nofreeze", dev, omp_thr,
                n_rounds=80, steps_per_round=4096, min_det1=5, polish_every=4, polish_top_k=256,
            )

            # Arena 2B: Open m=5, t=12 in Free Unpaired 21-bit with strict NO_FREEZE_21=True (8.59B evals!)
            seeds_12_f = _enforce_det1_and_distinct(
                rng.integers(1, 1 << 25, size=(32768, 12), dtype=np.int32) & MASK_21, r5_21, rng
            )
            arena2b_t12 = _run_free_21bit_nofreeze_arena(
                seeds_12_f, dev, omp_thr, n_rounds=64, steps_per_round=4096, min_det1=5,
            )

        report = {
            "passed": bool(pos["passed"]),
            "research_gate": "diagnostic CatOS Frontier Strike 4 (Native Paired-(TR, BL) GPU + Zero-Frozen-Bit Anti-GW#4 + Factored 2M-space C11 Polisher)",
            "wall3_t12_status": "BROKEN" if (arena2a_t12["found_exact_witness"] or arena2b_t12["found_exact_witness"]) else "OPEN",
            "t14_from_scratch_solved": bool(arena1_t14["found_exact_witness"]),
            "meta": {**meta, "omp_threads": omp_thr},
            "positive_controls": pos,
            "arena1_t14_paired_from_scratch": arena1_t14,
            "arena2a_t12_paired_nofreeze": arena2a_t12,
            "arena2b_t12_free21_nofreeze": arena2b_t12,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        }
        out_path = FRONTIER_DIR / "wall3_frontier_strike4_results.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
        print(json.dumps(report, indent=2))
        print("CATOS_WALL3_STRIKE4_PAIRED_DONE=YES")
        return 0
    finally:
        gov.release()


if __name__ == "__main__":
    raise SystemExit(main())
