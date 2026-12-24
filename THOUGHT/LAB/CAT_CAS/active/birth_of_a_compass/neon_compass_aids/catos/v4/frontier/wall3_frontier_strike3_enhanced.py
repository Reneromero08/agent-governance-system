#!/usr/bin/env python3
"""wall3_frontier_strike3_enhanced.py - CatOS Frontier Strike 3:
All 4 Enhancements Stacked Together & Tested Live!

Enhancements stacked from Strike 2's autopsy:
  1. Strict 21-Bit 2x2-Zero-Corner Subspace Lock (`SUBSPACE_21=True`, `0x73FFFF`) in BOTH
     the GPU hunter AND the C11 exact linear polisher (16^t smaller search space, zero leak!).
  2. Exact `det_bits` Rank-5 Floor (`MIN_DET1 >= 5`) + Gravity Well #2/#3 Repulsion inside
     BOTH GPU and C11 (blocks low-rank 3x3-in-5x5 `det_2` traps AND 4x4 linear traps!).
  3. Valley-Surfing Multi-Matrix Schedule (75% degree-1-preserving pair moves!) + C11 21-Bit
     Exact Pair & 3-Matrix Atomic Leap Polisher (`wall3_polish_chains_triple_leap_omp`) +
     Paired-(TR, BL) Constructive Ansatz (`6` pairs for `t=12`, `7` pairs for `t=14`).
  4. Drop-in `triton_sl4_v410` Acceleration Bridge benchmarked live on Neon's brand-new
     Wave 72 `EigenBuddyV4.3` (`n_layers=2`, `PhaseAttn`, `c_clean=8`) with zero edits to `EIGEN_HOLO/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: E402
from triton_sl4_v410 import benchmark_ebv43_v410_bridge  # noqa: E402
from wall3_deg12_native_v2 import (  # noqa: E402
    ensure_wall3_native_plugin,
    polish_chains_triple_leap_native,
    verify_all_33m_cpu_native,
)
from wall3_det5_triton_hunter import (  # noqa: E402
    det_f2_ref,
    evaluate_tuple_det5_py,
    make_s14_witness,
)
from wall3_det5_turbo_v2 import (  # noqa: E402
    run_gpu_pt_sa_turbo_v2_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_frontier_strike2_explorer import (  # noqa: E402
    _autopsy_basin,
    _enforce_det1_and_distinct,
    _rank_f2_5,
    _replica_exchange_per_family,
)

MASK_21 = 0x73FFFF  # Bottom-right 2x2 corner (rows 3..4, cols 3..4) strictly 0!


def _build_21bit_rank_pools(rng: np.random.Generator, n_each: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Build random rank-5 and rank-4 pools strictly inside the 21-bit 0x73FFFF subspace."""
    r5: List[int] = []
    r4: List[int] = []
    while len(r5) < n_each or len(r4) < n_each:
        batch = rng.integers(1, 1 << 25, size=8192, dtype=np.int32) & MASK_21
        for x in batch:
            ix = int(x)
            rk = _rank_f2_5(ix)
            if rk == 5 and len(r5) < n_each:
                r5.append(ix)
            elif rk == 4 and len(r4) < n_each:
                r4.append(ix)
    return np.asarray(r5, dtype=np.int32), np.asarray(r4, dtype=np.int32)


def _make_paired_tr_bl_seed(t_len: int, n_chains: int, rng: np.random.Generator, r5_pool: np.ndarray) -> np.ndarray:
    """Seed pairs sharing identical (TR 3x2, BL 2x3) and differing only in TL (3x3) -- S14's exact pairing motif!"""
    # Mask for TR (cols 3..4 in rows 0..2) + BL (cols 0..2 in rows 3..4)
    # Row r: bits 5*r .. 5*r+4.
    # TL = rows 0..2, cols 0..2 -> bits {0,1,2, 5,6,7, 10,11,12} = 0x0001CE7
    tl_mask = 0x0001CE7
    tr_bl_mask = MASK_21 ^ tl_mask
    n_pairs = t_len // 2
    out = np.empty((n_chains, t_len), dtype=np.int32)
    for c in range(n_chains):
        for p in range(n_pairs):
            base = int(r5_pool[int(rng.integers(0, len(r5_pool)))])
            tr_bl = base & tr_bl_mask
            tl1 = int(rng.integers(1, 512))
            tl2 = int(rng.integers(1, 512))
            while tl2 == tl1:
                tl2 = int(rng.integers(1, 512))
            # Pack 9-bit tl into rows 0..2 cols 0..2
            m1 = tr_bl | (tl1 & 7) | (((tl1 >> 3) & 7) << 5) | (((tl1 >> 6) & 7) << 10)
            m2 = tr_bl | (tl2 & 7) | (((tl2 >> 3) & 7) << 5) | (((tl2 >> 6) & 7) << 10)
            out[c, 2 * p] = m1
            out[c, 2 * p + 1] = m2
    return _enforce_det1_and_distinct(out, r5_pool, rng)


def run_enhanced_21bit_strike(
    seeds_np: np.ndarray,
    family_names: List[str],
    device: torch.device,
    omp_threads: int,
    n_rounds: int,
    steps_per_round: int,
    min_det1: int = 5,
    polish_every: int = 4,
    polish_top_k: int = 128,
    triple_probes: int = 64,
    op_schedule: Tuple[Tuple[int, float], ...] = ((0, 0.25), (1, 0.50), (3, 0.25)),
) -> Dict[str, Any]:
    """Run strictly 21-bit locked, rank-floored, valley-surfing GPU + 3-matrix-leap C11 hybrid hunt."""
    n_chains, t_len = seeds_np.shape
    n_families = len(family_names)
    n_per_fam = n_chains // n_families

    chains_soa = torch.from_numpy((seeds_np & MASK_21).T.copy()).to(device=device, dtype=torch.int32).contiguous()
    best_soa = chains_soa.clone()
    best_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)

    ladder = torch.logspace(math.log10(0.05), math.log10(5.5), n_per_fam, device=device, dtype=torch.float32)
    betas = ladder.repeat(n_families).contiguous()
    sbias = torch.full((n_chains,), -1, dtype=torch.int32, device=device)
    rng_s = (torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)

    # Full warmup (compiles all OP_MODEs cleanly before timer!)
    _ = run_gpu_pt_sa_turbo_v2_round(
        chains_soa.clone(), best_soa.clone(), best_v.clone(), betas, sbias, rng_s.clone(),
        n_steps=16, w_deg1=3, w_deg2=2, w_deg4=2,
        hard_det1=True, distinct_mats=True, anti_border=True,
        subspace_21=True, min_det1=min_det1, op_schedule=op_schedule,
        do_replica_exchange=False,
    )

    t0 = time.perf_counter()
    total_evals = 0
    total_gpu_ms = 0.0
    total_c11_solves = 0
    total_c11_cons = 0
    total_c11_injected = 0
    total_triple_hits = 0
    total_c11_ms = 0.0
    found_exact = False
    exact_witness: List[int] = []
    exact_33m: Any = None
    round_trace: List[Dict[str, Any]] = []

    for r in range(n_rounds):
        out = run_gpu_pt_sa_turbo_v2_round(
            chains_soa, best_soa, best_v, betas, sbias, rng_s,
            n_steps=steps_per_round, w_deg1=3, w_deg2=2, w_deg4=2,
            hard_det1=True, distinct_mats=True, anti_border=True,
            subspace_21=True, min_det1=min_det1, op_schedule=op_schedule,
            cur_syn_t=None, do_replica_exchange=False,
        )
        total_evals += int(out["total_evals"])
        total_gpu_ms += float(out["elapsed_ms"])

        _replica_exchange_per_family(chains_soa, out["cur_syn"], out["cur_viol"], betas, n_families, n_per_fam, r)

        if out["best_viol"] == 0:
            cand = [int(x) for x in best_soa[:, out["best_idx"]].cpu().tolist()]
            chk33 = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
            if chk33["exact_all_33m_passed"]:
                found_exact = True
                exact_witness = cand
                exact_33m = chk33
                break

        if (r + 1) % polish_every == 0:
            top_vals, top_idx = torch.topk(best_v, k=min(polish_top_k, n_chains), largest=False)
            top_np = best_soa[:, top_idx].t().cpu().numpy().astype(np.uint32)
            pol = polish_chains_triple_leap_native(
                top_np,
                bit_mask=MASK_21,
                max_null_enum=4096,
                max_triple_probes=triple_probes,
                min_det1=min_det1,
                n_threads=omp_threads,
            )
            total_c11_solves += int(pol["total_solves"])
            total_c11_cons += int(pol["consistent_pairs_found"])
            total_triple_hits += int(pol["triple_leap_improvements"])
            total_c11_ms += float(pol["elapsed_ms"])

            pol_viols = pol["best_viols"]
            pol_chains = pol["best_chains"]
            top_vals_np = top_vals.cpu().numpy()
            top_idx_np = top_idx.cpu().numpy()
            injected = 0
            for j in range(len(top_idx_np)):
                pv = int(pol_viols[j])
                if pv < int(top_vals_np[j]):
                    cand = [int(x) & MASK_21 for x in pol_chains[j]]
                    if len(set(cand)) != t_len:
                        continue
                    ev_c = evaluate_tuple_det5_py(cand)
                    if ev_c["det_sum"] != 1:
                        continue
                    if pv > 0 and ev_c["v_deg1"] == 0 and ev_c["v_deg2"] == 0 and ev_c["v_deg3"] <= 1 and ev_c["v_deg4"] <= 3:
                        continue
                    g_idx = int(top_idx_np[j])
                    t_vec = torch.tensor(cand, dtype=torch.int32, device=device)
                    best_soa[:, g_idx] = t_vec
                    best_v[g_idx] = pv
                    chains_soa[:, g_idx] = t_vec
                    injected += 1
                    total_c11_injected += 1
                    if pv == 0:
                        chk33 = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
                        if chk33["exact_all_33m_passed"]:
                            found_exact = True
                            exact_witness = cand
                            exact_33m = chk33
                            break

            if (r + 1) % (polish_every * 2) == 0 or r == n_rounds - 1 or found_exact:
                fam_bests = {}
                for fi, fn in enumerate(family_names):
                    sl = best_v[fi * n_per_fam : (fi + 1) * n_per_fam]
                    fam_bests[fn] = int(sl.min().item())
                round_trace.append({
                    "round": r + 1,
                    "cum_evals_B": round(total_evals / 1e9, 3),
                    "gpu_rate_B_per_s": round((total_evals / max(1e-6, total_gpu_ms / 1000.0)) / 1e9, 2),
                    "global_best_viol": int(best_v.min().item()),
                    "family_bests": fam_bests,
                    "c11_cons": int(pol["consistent_pairs_found"]),
                    "c11_triple_hits": int(pol["triple_leap_improvements"]),
                    "c11_injected": injected,
                })
            if found_exact:
                break

    per_family: Dict[str, Any] = {}
    for fi, fn in enumerate(family_names):
        sl = best_v[fi * n_per_fam : (fi + 1) * n_per_fam]
        loc_i = int(sl.argmin().item())
        g_i = fi * n_per_fam + loc_i
        tup = [int(x) for x in best_soa[:, g_i].cpu().tolist()]
        ev = evaluate_tuple_det5_py(tup)
        n_rk5 = sum(det_f2_ref(x, 5) for x in tup)
        per_family[fn] = {
            "best_viol": int(ev["total_viol"]),
            "det_sum": int(ev["det_sum"]),
            "n_rank5_mats": n_rk5,
            "breakdown": {k: int(ev[k]) for k in ("v_deg1", "v_deg2", "v_deg3", "v_deg4")},
            "stayed_in_21bit": all((x & ~MASK_21) == 0 for x in tup),
        }

    best_idx = int(best_v.argmin().item())
    best_tuple = exact_witness if found_exact else [int(x) for x in best_soa[:, best_idx].cpu().tolist()]
    autopsy = _autopsy_basin(best_tuple)
    # Verify 100% stayed inside 21-bit subspace!
    all_21bit_clean = bool(all((x & ~MASK_21) == 0 for x in best_tuple))

    return {
        "t_len": t_len,
        "n_chains": n_chains,
        "min_det1_enforced": min_det1,
        "total_evals": total_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sustained_gpu_evals_per_sec": round(total_evals / max(1e-6, total_gpu_ms / 1000.0), 1),
        "c11_21bit_triple_stats": {
            "total_solves": total_c11_solves,
            "consistent_found": total_c11_cons,
            "triple_leap_improvements": total_triple_hits,
            "total_injected": total_c11_injected,
            "total_c11_ms": round(total_c11_ms, 2),
        },
        "found_exact_witness": found_exact,
        "exact_33m_check": exact_33m,
        "winning_family": family_names[best_idx // n_per_fam],
        "stayed_strictly_21bit": all_21bit_clean,
        "per_family_summary": per_family,
        "best_basin_autopsy": autopsy,
        "round_trace": round_trace,
    }


def main() -> int:
    t_all = time.perf_counter()
    # Ensure upgraded zero-AVX C11 plugin (with 21-bit & 3-matrix leap polisher!) is cleanly rebuilt
    ensure_wall3_native_plugin(rebuild=True)

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        omp_thr = max(1, int(gov.last_cfg.omp_sweep_threads))
        rng = np.random.default_rng(2026122403)

        with gov.gpu_turn():
            r5_21, r4_21 = _build_21bit_rank_pools(rng, n_each=4096)

            # ---------------------------------------------------------------
            # TRACK A: m=5, t=14 PURE FROM-SCRATCH (ZERO S14 HINTS!) in Strict 21-bit Subspace!
            #   32,768 chains (16,384 free random + 16,384 paired-(TR,BL) random), MIN_DET1=5
            # ---------------------------------------------------------------
            n14_half = 16384
            t14_f0 = _enforce_det1_and_distinct(
                rng.integers(1, 1 << 25, size=(n14_half, 14), dtype=np.int32) & MASK_21, r5_21, rng
            )
            t14_f1 = _make_paired_tr_bl_seed(14, n14_half, rng, r5_21)
            seeds_14 = np.concatenate([t14_f0, t14_f1], axis=0)
            track_a_t14 = run_enhanced_21bit_strike(
                seeds_np=seeds_14,
                family_names=["T14_21bit_free_random", "T14_21bit_paired_7x2_random"],
                device=dev,
                omp_threads=omp_thr,
                n_rounds=48,
                steps_per_round=4096,
                min_det1=5,
                polish_every=4,
                polish_top_k=128,
                triple_probes=64,
            )

            # ---------------------------------------------------------------
            # TRACK B: Open m=5, t=12 WORLD-RECORD STRIKE (40,960 chains x 64 rounds x 4,096 = 10.7B evals!)
            #   Strict 21-bit lock + MIN_DET1=5 + Anti-GW2/GW3 + Valley-Surfing + C11 3-Matrix Leaps!
            # ---------------------------------------------------------------
            n_pf = 10240  # 4 families x 10,240 = 40,960 chains!
            e0 = _enforce_det1_and_distinct(
                rng.integers(1, 1 << 25, size=(n_pf, 12), dtype=np.int32) & MASK_21, r5_21, rng
            )
            e1 = _make_paired_tr_bl_seed(12, n_pf, rng, r5_21)

            s14 = np.asarray(make_s14_witness(), dtype=np.int32)
            e2 = np.empty((n_pf, 12), dtype=np.int32)
            for c in range(n_pf):
                drop = rng.choice(14, size=2, replace=False)
                row = s14[[i for i in range(14) if i not in drop]].copy()
                for _ in range(1 + (c % 3)):
                    sl = int(rng.integers(0, 12))
                    # Pick random active bit in MASK_21
                    b = int(rng.integers(0, 25))
                    while not ((MASK_21 >> b) & 1):
                        b = int(rng.integers(0, 25))
                    row[sl] ^= (1 << b)
                e2[c] = row & MASK_21
            e2 = _enforce_det1_and_distinct(e2, r5_21, rng)

            e3 = np.empty((n_pf, 12), dtype=np.int32)
            for c in range(n_pf):
                n5 = 5 if (c % 2 == 0) else 7
                e3[c, :n5] = r5_21[rng.integers(0, len(r5_21), size=n5)]
                e3[c, n5:] = r4_21[rng.integers(0, len(r4_21), size=12 - n5)]
                rng.shuffle(e3[c])
            e3 = _enforce_det1_and_distinct(e3, r5_21, rng)

            seeds_12 = np.concatenate([e0, e1, e2, e3], axis=0)
            track_b_t12 = run_enhanced_21bit_strike(
                seeds_np=seeds_12,
                family_names=[
                    "E0_21bit_free_random",
                    "E1_21bit_paired_6x2",
                    "E2_21bit_s14_drop2",
                    "E3_21bit_rank5_rank4",
                ],
                device=dev,
                omp_threads=omp_thr,
                n_rounds=64,
                steps_per_round=4096,
                min_det1=5,
                polish_every=4,
                polish_top_k=128,
                triple_probes=64,
            )

            # ---------------------------------------------------------------
            # TRACK C (Enhancement #4): Live Drop-in v4.10 Triton Bridge on Neon's Wave 72 EigenBuddyV4.3!
            # ---------------------------------------------------------------
            track_c_ebv43 = benchmark_ebv43_v410_bridge(dev)

        report = {
            "passed": bool(track_c_ebv43["passed"]),
            "research_gate": "diagnostic CatOS Frontier Strike 3 (all 4 enhancements stacked: 21-bit lock, MIN_DET1>=5 rank floor, C11 3-matrix leaps, & EigenBuddyV4.3 Triton v4.10 bridge)",
            "wall3_t12_status": "BROKEN" if track_b_t12["found_exact_witness"] else "OPEN",
            "t14_from_scratch_solved": bool(track_a_t14["found_exact_witness"]),
            "meta": {**meta, "omp_threads": omp_thr},
            "track_a_t14_21bit_from_scratch": track_a_t14,
            "track_b_t12_21bit_4family_hunt": track_b_t12,
            "track_c_ebv43_v410_triton_bridge": track_c_ebv43,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        }

        out_path = FRONTIER_DIR / "wall3_frontier_strike3_results.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
        print(json.dumps(report, indent=2))
        print("CATOS_WALL3_STRIKE3_ENHANCED_DONE=YES")
        return 0
    finally:
        gov.release()


if __name__ == "__main__":
    raise SystemExit(main())
