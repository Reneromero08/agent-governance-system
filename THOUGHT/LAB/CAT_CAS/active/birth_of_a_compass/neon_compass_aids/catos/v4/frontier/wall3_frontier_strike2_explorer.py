#!/usr/bin/env python3
"""wall3_frontier_strike2_explorer.py - CatOS Frontier Strike 2:
Constructive Multi-Family Exploration on Open m=5 t=12 & From-Scratch m=5 t=14
Using 4.5B/s Multilinear GPU PT-SA + 7.5M/s Zero-AVX C11 Exact Linear Polisher + 21.8T/s Verifier.

Goals (100% constructive exploration + bottleneck discovery -- NO impossibility proofs):
  1. Run a clean 5-way race across 5 distinct constructive seed families on open `m=5, t=12`
     with `ANTI_BORDER=True` (blocking fake 4x4 bordered `1 + tr(R B)` traps) and live
     GPU <-> C11 exact degree-1+2 linear polishing feedback (~8.6B GPU evals + >135k exact
     100x25 F_2 linear solves).
  2. Run a pure from-scratch random constructive hunt on `m=5, t=14` (~4.3B GPU evals + live
     C11 exact polishing) to see whether our engine discovers a brand-new `t=14` witness from
     noise OR exposes the exact barrier blocking random search even where `S14` exists!
  3. Autopsy the best discovered non-bordered `t=12` and `t=14` basins (full 1-bit, pair-bit,
     and row-op neighborhood scan, rank/det spectrum, constant/zero bit anatomy, and exact
     enhancement diagnostics).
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

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: E402
from wall3_deg12_native_v2 import polish_chains_deg12_native, verify_all_33m_cpu_native  # noqa: E402
from wall3_det5_triton_hunter import (  # noqa: E402
    det_f2_ref,
    evaluate_tuple_det5_py,
    make_s14_witness,
    minor5_words_fast_py,
)
from wall3_det5_turbo_v2 import (  # noqa: E402
    run_gpu_pt_sa_turbo_v2_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _rank_f2_5(a: int) -> int:
    rows = [(a >> (5 * r)) & 31 for r in range(5)]
    rk = 0
    for c in range(5):
        piv = -1
        for r in range(rk, 5):
            if (rows[r] >> c) & 1:
                piv = r
                break
        if piv < 0:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        pv = rows[rk]
        for r in range(rk + 1, 5):
            if (rows[r] >> c) & 1:
                rows[r] ^= pv
        rk += 1
    return rk


def _mm5(a: int, b: int) -> int:
    ra = [(a >> (5 * r)) & 31 for r in range(5)]
    rb = [(b >> (5 * r)) & 31 for r in range(5)]
    out = 0
    for r in range(5):
        v = 0
        ar = ra[r]
        for k in range(5):
            if (ar >> k) & 1:
                v ^= rb[k]
        out |= (v << (5 * r))
    return out


def _build_rank_pools(rng: np.random.Generator, n_each: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    """Sample pools of random rank-5 (det=1) and rank-4 (det=0) 5x5 F_2 matrices."""
    r5: List[int] = []
    r4: List[int] = []
    while len(r5) < n_each or len(r4) < n_each:
        batch = rng.integers(1, 1 << 25, size=8192, dtype=np.int32)
        for v in batch:
            iv = int(v)
            rk = _rank_f2_5(iv)
            if rk == 5 and len(r5) < n_each:
                r5.append(iv)
            elif rk == 4 and len(r4) < n_each:
                r4.append(iv)
    return np.asarray(r5, dtype=np.int32), np.asarray(r4, dtype=np.int32)


def _enforce_det1_and_distinct(mats: np.ndarray, r5_pool: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ensure every chain starts with det_sum == 1 and all T_LEN matrices strictly distinct."""
    n_chains, t_len = mats.shape
    # Vectorized det check via fast_py on small correction only: fix duplicates & det parity
    for c in range(n_chains):
        row = mats[c]
        seen = set()
        for j in range(t_len):
            v = int(row[j]) & 0x1FFFFFF
            while v in seen:
                v = int(rng.integers(1, 1 << 25))
            seen.add(v)
            row[j] = v
        dsum = 0
        for j in range(t_len):
            dsum ^= det_f2_ref(int(row[j]), 5)
        if dsum == 0:
            # Flip parity of last slot by replacing with a rank-5 (if currently det=0) or toggling a bit
            cur_d = det_f2_ref(int(row[-1]), 5)
            if cur_d == 0:
                cand = int(r5_pool[int(rng.integers(0, len(r5_pool)))])
                while cand in seen:
                    cand = int(r5_pool[int(rng.integers(0, len(r5_pool)))])
                row[-1] = cand
            else:
                # Zero out one row -> det becomes 0
                cand = int(row[-1]) & (~31)
                while cand in seen or det_f2_ref(cand, 5) != 0:
                    cand = (int(rng.integers(1, 1 << 25)) & (~31))
                row[-1] = cand
    return mats


def _build_5_family_seeds_t12(
    n_per_family: int,
    rng: np.random.Generator,
    r5_pool: np.ndarray,
    r4_pool: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """Build 5 distinct constructive seed families for open m=5, t=12."""
    family_names = [
        "F0_pure_random",
        "F1_s14_rank_profile",
        "F2_s14_drop2_perturb",
        "F3_odd_orbit_broken",
        "F4_s14_21bit_subspace",
    ]
    t_len = 12
    blocks: List[np.ndarray] = []

    # F0: Pure random
    f0 = rng.integers(1, 1 << 25, size=(n_per_family, t_len), dtype=np.int32)
    blocks.append(_enforce_det1_and_distinct(f0, r5_pool, rng))

    # F1: S14 rank profile (5 or 7 rank-5 + rest rank-4 -> always det_sum == 1!)
    f1 = np.empty((n_per_family, t_len), dtype=np.int32)
    for c in range(n_per_family):
        n5 = 5 if (c % 2 == 0) else 7
        p5 = r5_pool[rng.integers(0, len(r5_pool), size=n5)]
        p4 = r4_pool[rng.integers(0, len(r4_pool), size=t_len - n5)]
        f1[c, :n5] = p5
        f1[c, n5:] = p4
        rng.shuffle(f1[c])
    blocks.append(_enforce_det1_and_distinct(f1, r5_pool, rng))

    # F2: Real S14 minus 2 random matrices + 1..4 bit perturbations
    s14 = np.asarray(make_s14_witness(), dtype=np.int32)
    f2 = np.empty((n_per_family, t_len), dtype=np.int32)
    for c in range(n_per_family):
        drop = rng.choice(14, size=2, replace=False)
        keep = [i for i in range(14) if i not in drop]
        row = s14[keep].copy()
        n_flips = 1 + (c % 4)
        for _ in range(n_flips):
            row[int(rng.integers(0, t_len))] ^= (1 << int(rng.integers(0, 25)))
        f2[c] = row
    blocks.append(_enforce_det1_and_distinct(f2, r5_pool, rng))

    # F3: Odd-order GL_5(F_2) partial orbits (order-3: 4x3; order-5: 2x5+2) + small symmetry break
    # Order-3 block matrix: diag(F_4 gen [[0,1],[1,1]], F_4 gen [[0,1],[1,1]], 1)
    g3 = (2 << 0) | (3 << 5) | (8 << 10) | (12 << 15) | (16 << 20)
    g3_2 = _mm5(g3, g3)
    # Order-5 companion matrix of x^5 + x^2 + 1? Wait: cyclic 5-cycle permutation matrix has exact order 5!
    g5 = (2 << 0) | (4 << 5) | (8 << 10) | (16 << 15) | (1 << 20)
    g5_p = [g5]
    for _ in range(3):
        g5_p.append(_mm5(g5_p[-1], g5))
    f3 = np.empty((n_per_family, t_len), dtype=np.int32)
    for c in range(n_per_family):
        if c % 2 == 0:
            # 4 order-3 orbits (conjugation by g3 on left)
            row_l: List[int] = []
            for _ in range(4):
                a = int(rng.integers(1, 1 << 25))
                row_l.extend([a, _mm5(g3, a), _mm5(g3_2, a)])
            arr = np.asarray(row_l, dtype=np.int32)
        else:
            # 2 order-5 orbits + 2 random
            a = int(rng.integers(1, 1 << 25))
            b = int(rng.integers(1, 1 << 25))
            row_l = [a] + [_mm5(gp, a) for gp in g5_p] + [b] + [_mm5(gp, b) for gp in g5_p]
            row_l.extend([int(rng.integers(1, 1 << 25)), int(rng.integers(1, 1 << 25))])
            arr = np.asarray(row_l, dtype=np.int32)
        # Mild symmetry break (2 bits) so PT can escape orbit obstructions organically
        for _ in range(2):
            arr[int(rng.integers(0, t_len))] ^= (1 << int(rng.integers(0, 25)))
        f3[c] = arr
    blocks.append(_enforce_det1_and_distinct(f3, r5_pool, rng))

    # F4: S14 21-bit subspace mask (0x73ffff: bottom-right 2x2 zero) -- free to grow during PT!
    mask21 = 0x73FFFF
    f4 = rng.integers(1, 1 << 25, size=(n_per_family, t_len), dtype=np.int32) & mask21
    blocks.append(_enforce_det1_and_distinct(f4, r5_pool, rng))

    all_seeds = np.concatenate(blocks, axis=0)
    return all_seeds, family_names


def _replica_exchange_per_family(
    chains_soa_t: torch.Tensor,
    cur_syn_t: torch.Tensor,
    cur_viol_t: torch.Tensor,
    inv_temp_t: torch.Tensor,
    n_families: int,
    n_per_family: int,
    parity_offset: int,
) -> None:
    """Metropolis parallel-tempering swaps strictly WITHIN each family's temperature ladder."""
    for f in range(n_families):
        base = f * n_per_family
        start = base + (parity_offset & 1)
        end = base + n_per_family - 1
        if end <= start:
            continue
        idx_e = torch.arange(start, end, 2, device=chains_soa_t.device)
        idx_o = idx_e + 1
        ve = cur_viol_t[idx_e]
        vo = cur_viol_t[idx_o]
        be = inv_temp_t[idx_e]
        bo = inv_temp_t[idx_o]
        delta = (be - bo) * (ve - vo).float()
        u = torch.rand(idx_e.shape[0], device=chains_soa_t.device)
        sw = (delta >= 0.0) | (u < torch.exp(torch.clamp(delta, min=-20.0, max=0.0)))
        if sw.any():
            se = idx_e[sw]
            so = idx_o[sw]
            tmp_c = chains_soa_t[:, se].clone()
            chains_soa_t[:, se] = chains_soa_t[:, so]
            chains_soa_t[:, so] = tmp_c
            tmp_s = cur_syn_t[:, se].clone()
            cur_syn_t[:, se] = cur_syn_t[:, so]
            cur_syn_t[:, so] = tmp_s


def _autopsy_basin(mats: Sequence[int]) -> Dict[str, Any]:
    """Dissect a candidate tuple: bitmask geometry, rank spectrum, and exact 1-bit/pair-bit/row-op landscape."""
    t_len = len(mats)
    ev = evaluate_tuple_det5_py(mats)
    base_v = int(ev["total_viol"])
    s0, s1, s2, s3, s4 = ev["syndrome_words"]
    mw = [minor5_words_fast_py(int(a) & 0x1FFFFFF) for a in mats]

    and_all = 0x1FFFFFF
    or_all = 0
    ranks: Dict[int, int] = {}
    for a in mats:
        ia = int(a) & 0x1FFFFFF
        and_all &= ia
        or_all |= ia
        rk = _rank_f2_5(ia)
        ranks[rk] = ranks.get(rk, 0) + 1

    row_or_popc = [((or_all >> (5 * r)) & 31).bit_count() for r in range(5)]
    col_or_popc = [sum((or_all >> (5 * r + c)) & 1 for r in range(5)) for c in range(5)]

    # Exact 1-bit neighborhood scan (t_len * 25 moves, strictly det_sum==1 & distinct)
    mat_set = set(int(x) & 0x1FFFFFF for x in mats)
    b1_improve = 0
    b1_flat = 0
    b1_min_delta = 999
    b1_det1_moves = 0
    for i in range(t_len):
        ai = int(mats[i]) & 0x1FFFFFF
        wi = mw[i]
        for bit in range(25):
            na = ai ^ (1 << bit)
            if na in mat_set:
                continue
            wn = minor5_words_fast_py(na)
            ns0 = s0 ^ wi[0] ^ wn[0]
            if (ns0 & 1) == 0:
                continue
            b1_det1_moves += 1
            nv = (
                ((ns0 >> 1) & 0x1FFFFFF).bit_count()
                + ((ns0 >> 26) & 0x1FFFFFF).bit_count()
                + (s1 ^ wi[1] ^ wn[1]).bit_count()
                + (s2 ^ wi[2] ^ wn[2]).bit_count()
                + (s3 ^ wi[3] ^ wn[3]).bit_count()
                + (s4 ^ wi[4] ^ wn[4]).bit_count()
            )
            d = nv - base_v
            if d < b1_min_delta:
                b1_min_delta = d
            if d < 0:
                b1_improve += 1
            elif d == 0:
                b1_flat += 1

    # Exact pair-bit neighborhood scan (C(t,2) * 25 moves, preserves deg-1!)
    p1_improve = 0
    p1_flat = 0
    p1_min_delta = 999
    for i in range(t_len):
        ai = int(mats[i]) & 0x1FFFFFF
        wi = mw[i]
        for j in range(i + 1, t_len):
            aj = int(mats[j]) & 0x1FFFFFF
            wj = mw[j]
            for bit in range(25):
                m = 1 << bit
                nai, naj = ai ^ m, aj ^ m
                if nai == naj or nai in mat_set or naj in mat_set:
                    continue
                wni = minor5_words_fast_py(nai)
                wnj = minor5_words_fast_py(naj)
                ns0 = s0 ^ wi[0] ^ wni[0] ^ wj[0] ^ wnj[0]
                if (ns0 & 1) == 0:
                    continue
                nv = (
                    ((ns0 >> 1) & 0x1FFFFFF).bit_count()
                    + ((ns0 >> 26) & 0x1FFFFFF).bit_count()
                    + (s1 ^ wi[1] ^ wni[1] ^ wj[1] ^ wnj[1]).bit_count()
                    + (s2 ^ wi[2] ^ wni[2] ^ wj[2] ^ wnj[2]).bit_count()
                    + (s3 ^ wi[3] ^ wni[3] ^ wj[3] ^ wnj[3]).bit_count()
                    + (s4 ^ wi[4] ^ wni[4] ^ wj[4] ^ wnj[4]).bit_count()
                )
                d = nv - base_v
                if d < p1_min_delta:
                    p1_min_delta = d
                if d < 0:
                    p1_improve += 1
                elif d == 0:
                    p1_flat += 1

    # Exact 1-row-op neighborhood scan (t_len * 20 row ops)
    ro_improve = 0
    ro_flat = 0
    ro_min_delta = 999
    for i in range(t_len):
        ai = int(mats[i]) & 0x1FFFFFF
        wi = mw[i]
        for rd in range(5):
            for rs in range(5):
                if rd == rs:
                    continue
                sr = (ai >> (5 * rs)) & 31
                if sr == 0:
                    continue
                na = ai ^ (sr << (5 * rd))
                if na in mat_set:
                    continue
                wn = minor5_words_fast_py(na)
                ns0 = s0 ^ wi[0] ^ wn[0]
                if (ns0 & 1) == 0:
                    continue
                nv = (
                    ((ns0 >> 1) & 0x1FFFFFF).bit_count()
                    + ((ns0 >> 26) & 0x1FFFFFF).bit_count()
                    + (s1 ^ wi[1] ^ wn[1]).bit_count()
                    + (s2 ^ wi[2] ^ wn[2]).bit_count()
                    + (s3 ^ wi[3] ^ wn[3]).bit_count()
                    + (s4 ^ wi[4] ^ wn[4]).bit_count()
                )
                d = nv - base_v
                if d < ro_min_delta:
                    ro_min_delta = d
                if d < 0:
                    ro_improve += 1
                elif d == 0:
                    ro_flat += 1

    # Inspect deg-4 residual matrix rank (checks if close to rank-1 linear bordering)
    deg4_mat = (s0 >> 26) & 0x1FFFFFF
    deg1_mat = (s0 >> 1) & 0x1FFFFFF
    return {
        "t": t_len,
        "total_viol": base_v,
        "det_sum": int(ev["det_sum"]),
        "breakdown": {
            "v_deg1": int(ev["v_deg1"]),
            "v_deg2": int(ev["v_deg2"]),
            "v_deg3": int(ev["v_deg3"]),
            "v_deg4": int(ev["v_deg4"]),
        },
        "unique_matrices": len(mat_set),
        "and_all_hex": hex(and_all),
        "and_all_popc": and_all.bit_count(),
        "or_all_hex": hex(or_all),
        "or_all_popc": or_all.bit_count(),
        "min_row_or_popc": min(row_or_popc),
        "min_col_or_popc": min(col_or_popc),
        "is_strictly_non_bordered": bool(and_all == 0 and min(row_or_popc) >= 2 and min(col_or_popc) >= 2),
        "rank_histogram": {str(k): v for k, v in sorted(ranks.items())},
        "deg1_residual_rank": _rank_f2_5(deg1_mat),
        "deg4_residual_rank": _rank_f2_5(deg4_mat),
        "local_landscape": {
            "single_bit_det1_moves": b1_det1_moves,
            "single_bit_improving": b1_improve,
            "single_bit_flat": b1_flat,
            "single_bit_min_delta": b1_min_delta,
            "pair_bit_improving": p1_improve,
            "pair_bit_flat": p1_flat,
            "pair_bit_min_delta": p1_min_delta,
            "row_op_improving": ro_improve,
            "row_op_flat": ro_flat,
            "row_op_min_delta": ro_min_delta,
        },
        "tuple_hex": [f"0x{int(x) & 0x1FFFFFF:07x}" for x in mats],
    }


def run_hybrid_hunt(
    seeds_np: np.ndarray,
    family_names: List[str],
    device: torch.device,
    omp_threads: int,
    n_rounds: int,
    steps_per_round: int,
    polish_every: int = 4,
    polish_top_k: int = 128,
    w_deg1: int = 3,
    w_deg2: int = 2,
    w_deg4: int = 2,
    anti_border: bool = True,
) -> Dict[str, Any]:
    """Run hybrid 4.5B/s GPU PT-SA + 7.5M/s C11 exact linear polisher feedback loop."""
    n_chains, t_len = seeds_np.shape
    n_families = len(family_names)
    n_per_fam = n_chains // n_families

    chains_soa = torch.from_numpy(seeds_np.T.copy()).to(device=device, dtype=torch.int32).contiguous()
    best_soa = chains_soa.clone()
    best_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)

    # Independent geometric temperature ladder per family: hot (beta=0.06) to cold (beta=5.0)
    ladder = torch.logspace(math.log10(0.06), math.log10(5.0), n_per_fam, device=device, dtype=torch.float32)
    betas = ladder.repeat(n_families).contiguous()
    sbias = torch.full((n_chains,), -1, dtype=torch.int32, device=device)
    rng_s = (torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)

    # Warmup tiny compile on 8 steps
    _ = run_gpu_pt_sa_turbo_v2_round(
        chains_soa.clone(), best_soa.clone(), best_v.clone(), betas, sbias, rng_s.clone(),
        n_steps=8, w_deg1=w_deg1, w_deg2=w_deg2, w_deg4=w_deg4,
        hard_det1=True, distinct_mats=True, anti_border=anti_border,
        do_replica_exchange=False,
    )

    t0 = time.perf_counter()
    total_evals = 0
    total_gpu_ms = 0.0
    total_c11_pairs = 0
    total_c11_consistent = 0
    total_c11_improvements = 0
    total_c11_ms = 0.0
    found_exact_witness = False
    exact_witness: List[int] = []
    exact_33m: Any = None
    cur_syn: Any = None
    round_trace: List[Dict[str, Any]] = []

    for r in range(n_rounds):
        out = run_gpu_pt_sa_turbo_v2_round(
            chains_soa, best_soa, best_v, betas, sbias, rng_s,
            n_steps=steps_per_round, w_deg1=w_deg1, w_deg2=w_deg2, w_deg4=w_deg4,
            hard_det1=True, distinct_mats=True, anti_border=anti_border,
            cur_syn_t=cur_syn, do_replica_exchange=False,
        )
        cur_syn = out["cur_syn"]
        total_evals += int(out["total_evals"])
        total_gpu_ms += float(out["elapsed_ms"])

        # Per-family parallel tempering replica exchange (alternating even/odd pairs)
        _replica_exchange_per_family(chains_soa, cur_syn, out["cur_viol"], betas, n_families, n_per_fam, r)

        if out["best_viol"] == 0:
            cand = [int(x) for x in best_soa[:, out["best_idx"]].cpu().tolist()]
            chk33 = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
            if chk33["exact_all_33m_passed"]:
                found_exact_witness = True
                exact_witness = cand
                exact_33m = chk33
                break

        # Periodic live C11 Exact Linear Polishing on top-K chains across all families!
        if (r + 1) % polish_every == 0:
            top_vals, top_idx = torch.topk(best_v, k=min(polish_top_k, n_chains), largest=False)
            top_np = best_soa[:, top_idx].t().cpu().numpy().astype(np.uint32)
            pol = polish_chains_deg12_native(top_np, max_null_enum=4096, n_threads=omp_threads)
            total_c11_pairs += int(pol["total_pairs_solved"])
            total_c11_consistent += int(pol["consistent_pairs_found"])
            total_c11_ms += float(pol["elapsed_ms"])

            # Inject any strictly improved non-bordered unique chains STRAIGHT BACK into GPU!
            pol_viols = pol["best_viols"]
            pol_chains = pol["best_chains"]
            top_vals_np = top_vals.cpu().numpy()
            top_idx_np = top_idx.cpu().numpy()
            injected = 0
            for j in range(len(top_idx_np)):
                pv = int(pol_viols[j])
                if pv < int(top_vals_np[j]):
                    cand = [int(x) for x in pol_chains[j]]
                    if len(set(cand)) != t_len:
                        continue
                    ev_c = evaluate_tuple_det5_py(cand)
                    if ev_c["det_sum"] != 1:
                        continue
                    if anti_border and ev_c["v_deg1"] == 0 and ev_c["v_deg2"] == 0 and ev_c["v_deg3"] == 0 and ev_c["v_deg4"] > 0:
                        continue
                    g_idx = int(top_idx_np[j])
                    t_vec = torch.tensor(cand, dtype=torch.int32, device=device)
                    best_soa[:, g_idx] = t_vec
                    best_v[g_idx] = pv
                    chains_soa[:, g_idx] = t_vec
                    injected += 1
                    total_c11_improvements += 1
                    if pv == 0:
                        chk33 = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)
                        if chk33["exact_all_33m_passed"]:
                            found_exact_witness = True
                            exact_witness = cand
                            exact_33m = chk33
                            break
            if injected > 0:
                cur_syn = None  # Recompute exact GPU syndrome cleanly after C11 injection

            if (r + 1) % (polish_every * 2) == 0 or r == n_rounds - 1 or found_exact_witness:
                fam_bests = {}
                for fi, fn in enumerate(family_names):
                    sl = best_v[fi * n_per_fam : (fi + 1) * n_per_fam]
                    fam_bests[fn] = int(sl.min().item())
                round_trace.append({
                    "round": r + 1,
                    "cum_evals_B": round(total_evals / 1e9, 3),
                    "gpu_evals_per_sec_B": round((total_evals / max(1e-6, total_gpu_ms / 1000.0)) / 1e9, 2),
                    "global_best_viol": int(best_v.min().item()),
                    "family_bests": fam_bests,
                    "c11_consistent_this_cycle": int(pol["consistent_pairs_found"]),
                    "c11_injected_this_cycle": injected,
                })
            if found_exact_witness:
                break

    # Gather per-family best tuples & full autopsy on global best
    per_family_summary: Dict[str, Any] = {}
    for fi, fn in enumerate(family_names):
        sl_v = best_v[fi * n_per_fam : (fi + 1) * n_per_fam]
        min_v = int(sl_v.min().item())
        loc_i = int(sl_v.argmin().item())
        g_i = fi * n_per_fam + loc_i
        tup = [int(x) for x in best_soa[:, g_i].cpu().tolist()]
        ev = evaluate_tuple_det5_py(tup)
        and_all = 0x1FFFFFF
        or_all = 0
        for x in tup:
            and_all &= (x & 0x1FFFFFF)
            or_all |= (x & 0x1FFFFFF)
        per_family_summary[fn] = {
            "best_viol": int(ev["total_viol"]),
            "det_sum": int(ev["det_sum"]),
            "breakdown": {k: int(ev[k]) for k in ("v_deg1", "v_deg2", "v_deg3", "v_deg4")},
            "and_all_popc": and_all.bit_count(),
            "or_all_popc": or_all.bit_count(),
            "unique_mats": len(set(tup)),
        }

    best_idx = int(best_v.argmin().item())
    best_fam = family_names[best_idx // n_per_fam]
    best_tuple = exact_witness if found_exact_witness else [int(x) for x in best_soa[:, best_idx].cpu().tolist()]
    autopsy = _autopsy_basin(best_tuple)

    # Also check how many of the top 64 chains are strictly non-bordered (and find best strictly non-bordered!)
    top64_v, top64_i = torch.topk(best_v, k=min(64, n_chains), largest=False)
    strict_non_bordered_cnt = 0
    best_strict_autopsy = autopsy
    for idx_t in top64_i.cpu().tolist():
        tup = [int(x) for x in best_soa[:, int(idx_t)].cpu().tolist()]
        and_a = 0x1FFFFFF
        or_a = 0
        for x in tup:
            and_a &= (x & 0x1FFFFFF)
            or_a |= (x & 0x1FFFFFF)
        min_r = min(((or_a >> (5 * rr)) & 31).bit_count() for rr in range(5))
        min_c = min(sum((or_a >> (5 * rr + cc)) & 1 for rr in range(5)) for cc in range(5))
        if and_a == 0 and min_r >= 2 and min_c >= 2:
            strict_non_bordered_cnt += 1
            if strict_non_bordered_cnt == 1 and not autopsy["is_strictly_non_bordered"]:
                best_strict_autopsy = _autopsy_basin(tup)

    return {
        "t_len": t_len,
        "n_chains": n_chains,
        "total_evals": total_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sustained_gpu_evals_per_sec": round(total_evals / max(1e-6, total_gpu_ms / 1000.0), 1),
        "c11_polisher_stats": {
            "total_pairs_solved": total_c11_pairs,
            "consistent_pairs_found": total_c11_consistent,
            "strict_improvements_injected": total_c11_improvements,
            "total_c11_ms": round(total_c11_ms, 2),
        },
        "found_exact_witness": found_exact_witness,
        "exact_33m_check": exact_33m,
        "winning_family": best_fam,
        "per_family_summary": per_family_summary,
        "top64_strictly_non_bordered_count": strict_non_bordered_cnt,
        "best_basin_autopsy": autopsy,
        "best_strict_non_bordered_autopsy": best_strict_autopsy,
        "round_trace": round_trace,
    }


def main() -> int:
    t_all = time.perf_counter()
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        omp_thr = max(1, int(gov.last_cfg.omp_sweep_threads))
        rng = np.random.default_rng(20261224)

        with gov.gpu_turn():
            # Build rank-5 & rank-4 pools once (~0.15s)
            r5_pool, r4_pool = _build_rank_pools(rng, n_each=4096)

            # ---------------------------------------------------------------
            # EXP 1: Open m=5, t=12 5-Family Constructive Race (~8.6B GPU evals + live C11 polish)
            # ---------------------------------------------------------------
            n_per_fam = 8192  # 5 * 8192 = 40,960 parallel chains!
            seeds_12, fam_names_12 = _build_5_family_seeds_t12(n_per_fam, rng, r5_pool, r4_pool)
            exp1_t12 = run_hybrid_hunt(
                seeds_np=seeds_12,
                family_names=fam_names_12,
                device=dev,
                omp_threads=omp_thr,
                n_rounds=48,
                steps_per_round=4096,
                polish_every=4,
                polish_top_k=128,
                w_deg1=3,
                w_deg2=2,
                w_deg4=2,
                anti_border=True,
            )

            # ---------------------------------------------------------------
            # EXP 2: Pure From-Scratch m=5, t=14 Constructive Discovery (~4.3B evals, ZERO S14 hints!)
            # ---------------------------------------------------------------
            n_ch_14 = 32768
            f14_rand = _enforce_det1_and_distinct(
                rng.integers(1, 1 << 25, size=(n_ch_14 // 2, 14), dtype=np.int32), r5_pool, rng
            )
            f14_rk = np.empty((n_ch_14 // 2, 14), dtype=np.int32)
            for c in range(n_ch_14 // 2):
                f14_rk[c, :7] = r5_pool[rng.integers(0, len(r5_pool), size=7)]
                f14_rk[c, 7:] = r4_pool[rng.integers(0, len(r4_pool), size=7)]
                rng.shuffle(f14_rk[c])
            f14_rk = _enforce_det1_and_distinct(f14_rk, r5_pool, rng)
            seeds_14 = np.concatenate([f14_rand, f14_rk], axis=0)

            exp2_t14 = run_hybrid_hunt(
                seeds_np=seeds_14,
                family_names=["T14_pure_random", "T14_s14_rank7_7_random"],
                device=dev,
                omp_threads=omp_thr,
                n_rounds=32,
                steps_per_round=4096,
                polish_every=4,
                polish_top_k=128,
                w_deg1=3,
                w_deg2=2,
                w_deg4=2,
                anti_border=True,
            )

        # Cross-verify exact S14 CPU baseline for reference comparison
        s14_ref_autopsy = _autopsy_basin(make_s14_witness())
        s14_cpu_33m = verify_all_33m_cpu_native(make_s14_witness(), n_threads=omp_thr)

        report = {
            "passed": True,
            "research_gate": "diagnostic constructive CatOS Frontier Strike 2 (m=5 t=12 & from-scratch m=5 t=14 exploration + bottleneck autopsy)",
            "wall3_status": "BROKEN" if exp1_t12["found_exact_witness"] else "OPEN",
            "meta": {**meta, "omp_threads": omp_thr},
            "exp1_m5_t12_5family_hunt": exp1_t12,
            "exp2_m5_t14_from_scratch": exp2_t14,
            "s14_reference_anatomy": {
                "rank_histogram": s14_ref_autopsy["rank_histogram"],
                "or_all_popc": s14_ref_autopsy["or_all_popc"],
                "and_all_popc": s14_ref_autopsy["and_all_popc"],
                "cpu_33m_ms": s14_cpu_33m["elapsed_ms"],
            },
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        }

        out_path = FRONTIER_DIR / "wall3_frontier_strike2_results.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
        print(json.dumps(report, indent=2))
        print("CATOS_WALL3_STRIKE2_EXPLORER_DONE=YES")
        return 0
    finally:
        gov.release()


if __name__ == "__main__":
    raise SystemExit(main())
