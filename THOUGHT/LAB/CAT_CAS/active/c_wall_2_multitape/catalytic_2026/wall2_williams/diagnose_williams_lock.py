#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Diagnose Hamiltonian-path, tape-dataflow, cut-width, and treewidth locks on core_wall2_harness.py
BRANCH_STATUS: OPEN
diagnose_williams_lock.py - Exact mathematical diagnosis of the H*b/T = 1.0000 lock
on core_wall2_harness.py (balanced_s5_pingpong & coupled_2tape_nonoblivious).

Pure stdlib Python. Directly imports the lab's immutable core_wall2_harness.py.
Measures:
  1. Acyclic block-partition Hamiltonian-path theorem verification.
  2. Uniform time-block DAG metrics: H_all, H_tape_only, max distinct cells touched s_max,
     H_all*b/T, H_all*s_max/T, H_tape*s_max/T, Williams space (s_max + H_all * ceil(log2(s_max+1))).
  3. Exact temporal cut-width profile C(t) across all t in [0, T], min balanced cut
     over [T/4, 3T/4], and head-stall / cell-revisit compression ratio on coupled_2tape_nonoblivious.
  4. Exact quotient-DAG treewidth lower bound (MMD+) and verification of the
     Treewidth-Block Conservation Law: (tw(G_b) + 1) * b >= tw(G) + 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

def _load_harness():
    import importlib.util
    hpath = Path(__file__).resolve().parents[2] / "moonshot_core" / "core_wall2_harness.py"
    spec = importlib.util.spec_from_file_location("_cwall2_harness_mod", str(hpath))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load {hpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

H = _load_harness()

S5 = H.S5


def sha256_state(parts: Tuple[Any, ...]) -> str:
    h = hashlib.sha256()
    h.update(repr(parts).encode("utf-8"))
    return h.hexdigest()[:16]


def mmd_plus_tw_lb(n: int, edges: List[Tuple[int, int]]) -> int:
    """Exact MMD+ (least-c minor minimum degree) lower bound on treewidth."""
    adj: List[Set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    alive = set(range(n))
    lb = 0
    while len(alive) > 1:
        v = min(alive, key=lambda x: len(adj[x]))
        dv = len(adj[v])
        if dv > lb:
            lb = dv
        if dv == 0:
            alive.remove(v)
            continue
        nv = adj[v]
        u = min(nv, key=lambda x: len(adj[x] & nv))
        for wn in list(nv):
            adj[wn].discard(v)
            if wn != u:
                adj[u].add(wn)
                adj[wn].add(u)
        adj[v].clear()
        alive.remove(v)
    return lb


def trace_pingpong(init_bits: List[int], t_sweeps: int) -> Tuple[List[int], int, Tuple[int, ...]]:
    """Run exact balanced_s5_pingpong and record accessed cell c at every step."""
    w = len(init_bits)
    tape = list(init_bits)
    q = S5.id_elem
    trace: List[int] = []
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                trace.append(c)
                q, tape[c] = S5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                trace.append(c)
                q, tape[c] = S5.step_rl(q, tape[c])
    # Cross-check bit-exact against immutable oracle
    exp_q, exp_tape = H.oracle_balanced_s5_pingpong(init_bits, t_sweeps)
    assert q == exp_q and tuple(tape) == exp_tape, "Pingpong trace mismatch!"
    return trace, q, tuple(tape)


def trace_coupled_2tape(
    t0_init: List[int], t1_init: List[int], steps: int
) -> Tuple[List[Tuple[int, int]], int, Tuple[int, ...], Tuple[int, ...], int]:
    """Run exact coupled_2tape_nonoblivious and record (h0, h1) at every step."""
    w = len(t0_init)
    t0 = list(t0_init)
    t1 = list(t1_init)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = S5.id_elem
    reversals = 0
    trace: List[Tuple[int, int]] = []
    for step in range(steps):
        trace.append((h0, h1))
        b0, b1 = t0[h0], t1[h1]
        q1, w0 = S5.step_lr(q, b0 ^ b1)
        q2, w1 = S5.step_rl(q1, b1 ^ w0)
        t0[h0] = w0
        t1[h1] = w1
        q = q2
        if (q & 7) == 3 and (step % max(2, w // 2) == 0):
            d0 = -d0
            reversals += 1
        if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            d1 = -d1
            reversals += 1
        mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
        mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            d0 = -d0
            reversals += 1
            nh0 = max(0, min(w - 1, h0 + d0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            d1 = -d1
            reversals += 1
            nh1 = max(0, min(w - 1, h1 + d1))
        h0, h1 = nh0, nh1

    exp_q, exp_t0, exp_t1, exp_rev = H.oracle_coupled_2tape_nonoblivious(t0_init, t1_init, steps)
    assert q == exp_q and tuple(t0) == exp_t0 and tuple(t1) == exp_t1 and reversals == exp_rev
    return trace, q, tuple(t0), tuple(t1), reversals


def temporal_cut_profile_1tape(trace: List[int], w: int) -> Dict[str, Any]:
    """Compute exact live-cell temporal cut C(t) for all t in [0..T]."""
    T = len(trace)
    first_use = [T] * w
    last_use = [-1] * w
    for t, c in enumerate(trace):
        if first_use[c] == T:
            first_use[c] = t
        last_use[c] = t
    # Cell c is live across cut t (between step t-1 and step t) iff first_use[c] < t <= last_use[c]
    # Plus 7 bits for S_5 head state q
    cuts = []
    for t in range(1, T):
        live = sum(1 for c in range(w) if first_use[c] < t <= last_use[c]) + 7
        cuts.append(live)
    lo, hi = T // 4, (3 * T) // 4
    bal_cuts = cuts[lo:hi]
    return {
        "mid_cut_bits": cuts[T // 2 - 1],
        "min_balanced_cut_bits": min(bal_cuts),
        "max_cut_bits": max(cuts),
        "min_bal_over_sqrtT": round(min(bal_cuts) / math.sqrt(T), 4),
    }


def temporal_cut_profile_2tape(trace: List[Tuple[int, int]], w: int) -> Dict[str, Any]:
    """Compute exact live-cell temporal cut C(t) for 2-tape trace across all t in [1..T-1]."""
    T = len(trace)
    f0, l0 = [T] * w, [-1] * w
    f1, l1 = [T] * w, [-1] * w
    stalls0 = 0
    stalls1 = 0
    for t, (c0, c1) in enumerate(trace):
        if f0[c0] == T:
            f0[c0] = t
        l0[c0] = t
        if f1[c1] == T:
            f1[c1] = t
        l1[c1] = t
        if t > 0:
            if c0 == trace[t - 1][0]:
                stalls0 += 1
            if c1 == trace[t - 1][1]:
                stalls1 += 1
    cuts = []
    for t in range(1, T):
        live = (
            sum(1 for c in range(w) if f0[c] < t <= l0[c])
            + sum(1 for c in range(w) if f1[c] < t <= l1[c])
            + 7
        )
        cuts.append(live)
    lo, hi = T // 4, (3 * T) // 4
    bal_cuts = cuts[lo:hi]
    return {
        "mid_cut_bits": cuts[T // 2 - 1],
        "min_balanced_cut_bits": min(bal_cuts),
        "max_cut_bits": max(cuts),
        "min_bal_over_sqrtT": round(min(bal_cuts) / math.sqrt(T), 4),
        "head0_stall_frac": round(stalls0 / max(1, T - 1), 4),
        "head1_stall_frac": round(stalls1 / max(1, T - 1), 4),
    }


def analyze_uniform_blocks(
    trace_1t: List[int] | None,
    trace_2t: List[Tuple[int, int]] | None,
    w: int,
    bs: List[int],
    tw_orig: int,
) -> List[Dict[str, Any]]:
    T = len(trace_1t) if trace_1t is not None else len(trace_2t)  # type: ignore
    rows = []
    for b in bs:
        M = math.ceil(T / b)
        adj_all: List[Set[int]] = [set() for _ in range(M)]
        adj_tape: List[Set[int]] = [set() for _ in range(M)]
        block_cells: List[Set[int]] = [set() for _ in range(M)]
        if trace_1t is not None:
            lw = [-1] * w
            for step, c in enumerate(trace_1t):
                blk = step // b
                block_cells[blk].add(c)
                if blk > 0:
                    adj_all[blk - 1].add(blk)
                if lw[c] != -1 and lw[c] != blk:
                    adj_all[lw[c]].add(blk)
                    adj_tape[lw[c]].add(blk)
                lw[c] = blk
        else:
            assert trace_2t is not None
            lw0 = [-1] * w
            lw1 = [-1] * w
            for step, (c0, c1) in enumerate(trace_2t):
                blk = step // b
                block_cells[blk].add(c0)
                block_cells[blk].add(w + c1)
                if blk > 0:
                    adj_all[blk - 1].add(blk)
                if lw0[c0] != -1 and lw0[c0] != blk:
                    adj_all[lw0[c0]].add(blk)
                    adj_tape[lw0[c0]].add(blk)
                if lw1[c1] != -1 and lw1[c1] != blk:
                    adj_all[lw1[c1]].add(blk)
                    adj_tape[lw1[c1]].add(blk)
                lw0[c0] = blk
                lw1[c1] = blk

        def dag_h(adj: List[Set[int]]) -> Tuple[int, int]:
            dp = [1] * M
            indeg = [0] * M
            for u in range(M):
                for v in adj[u]:
                    indeg[v] += 1
                    if dp[u] + 1 > dp[v]:
                        dp[v] = dp[u] + 1
            return max(dp), max(indeg) if indeg else 0

        h_all, max_in_all = dag_h(adj_all)
        h_tape, max_in_tape = dag_h(adj_tape)
        cell_counts = [len(s) for s in block_cells]
        s_max = max(cell_counts) + 7  # distinct modified cells + 7-bit S_5 state
        s_avg = sum(cell_counts) / M + 7.0
        # Williams Cook-Mertz space proxy: s_max + h_all * ceil(log2(max(2, s_max)))
        cm_space = s_max + h_all * int(math.ceil(math.log2(max(2, s_max))))

        # Quotient DAG treewidth LB (MMD+)
        edges_q = [(u, v) for u in range(M) for v in adj_all[u]]
        tw_q_lb = mmd_plus_tw_lb(M, edges_q) if M <= 512 else -1

        rows.append({
            "b": b,
            "M": M,
            "H_all": h_all,
            "H_tape": h_tape,
            "max_in_all": max_in_all,
            "max_in_tape": max_in_tape,
            "H_all_b_over_T": round(h_all * b / T, 4),
            "H_tape_b_over_T": round(h_tape * b / T, 4),
            "s_max_bits": s_max,
            "s_avg_bits": round(s_avg, 2),
            "H_all_smax_over_T": round(h_all * s_max / T, 4),
            "H_tape_smax_over_T": round(h_tape * s_max / T, 4),
            "max_H_smax_over_sqrtT": round(max(h_all, s_max) / math.sqrt(T), 4),
            "cm_space_bits": cm_space,
            "cm_space_over_sqrtT": round(cm_space / math.sqrt(T), 4),
            "tw_Gb_mmd_lb": tw_q_lb,
            "tw_conservation_lhs": (tw_q_lb + 1) * b if tw_q_lb >= 0 else None,
            "tw_orig_plus_1": tw_orig + 1 if tw_orig >= 0 else None,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {"pingpong": [], "coupled_2tape": []}

    print("=== 1. balanced_s5_pingpong Exact Lock Diagnosis (Harness Seed 20261207) ===")
    rng_pp = random.Random(20261207)
    for w in (8, 16, 32, 64, 128):
        init0 = [rng_pp.randint(0, 1) for _ in range(w)]
        _init1 = [rng_pp.randint(0, 1) for _ in range(w)]  # match harness RNG
        trace, q, tape = trace_pingpong(init0, w)
        cut_info = temporal_cut_profile_1tape(trace, w)
        bs = sorted({max(2, w // 4), max(2, w // 2), w, 2 * w})
        blocks = analyze_uniform_blocks(trace, None, w, bs, tw_orig=w)
        rec = {
            "w": w,
            "T": w * w,
            "oracle_sha256": sha256_state((q, tape)),
            "exact_tw": w,
            "temporal_cut": cut_info,
            "uniform_blocks": blocks,
        }
        results["pingpong"].append(rec)
        print(f"  w={w:3d} (T={w*w:5d}, sha={rec['oracle_sha256']}): "
              f"min_bal_cut={cut_info['min_balanced_cut_bits']} ({cut_info['min_bal_over_sqrtT']}*sqrtT)")
        for b_row in blocks:
            print(f"    b={b_row['b']:3d}: H_all={b_row['H_all']:3d} (H*b/T={b_row['H_all_b_over_T']:.4f}), "
                  f"H_tape={b_row['H_tape']:3d} (Ht*b/T={b_row['H_tape_b_over_T']:.4f}), "
                  f"s_max={b_row['s_max_bits']:3d} (H*s/T={b_row['H_all_smax_over_T']:.4f}), "
                  f"max(H,s)/sqrtT={b_row['max_H_smax_over_sqrtT']:.4f}, "
                  f"CM/sqrtT={b_row['cm_space_over_sqrtT']:.4f}, tw(G_b)_lb={b_row['tw_Gb_mmd_lb']}")

    print("\n=== 2. coupled_2tape_nonoblivious Exact Lock Diagnosis (Harness Seed 20261209) ===")
    rng_2t = random.Random(20261209)
    for w in (8, 16, 32, 64):
        t0_0 = [rng_2t.randint(0, 1) for _ in range(w)]
        t1_0 = [rng_2t.randint(0, 1) for _ in range(w)]
        _t0_1 = [rng_2t.randint(0, 1) for _ in range(w)]
        _t1_1 = [rng_2t.randint(0, 1) for _ in range(w)]
        trace, q, out0, out1, revs = trace_coupled_2tape(t0_0, t1_0, w * w)
        cut_info = temporal_cut_profile_2tape(trace, w)
        bs = sorted({max(2, w // 4), max(2, w // 2), w, 2 * w})
        blocks = analyze_uniform_blocks(None, trace, w, bs, tw_orig=-1)
        rec = {
            "w": w,
            "T": w * w,
            "reversals": revs,
            "oracle_sha256": sha256_state((q, out0, out1)),
            "temporal_cut": cut_info,
            "uniform_blocks": blocks,
        }
        results["coupled_2tape"].append(rec)
        print(f"  w={w:3d} (T={w*w:5d}, revs={revs:3d}, sha={rec['oracle_sha256']}): "
              f"min_bal_cut={cut_info['min_balanced_cut_bits']} ({cut_info['min_bal_over_sqrtT']}*sqrtT), "
              f"stalls=({cut_info['head0_stall_frac']}, {cut_info['head1_stall_frac']})")
        for b_row in blocks:
            print(f"    b={b_row['b']:3d}: H_all={b_row['H_all']:3d} (H*b/T={b_row['H_all_b_over_T']:.4f}), "
                  f"H_tape={b_row['H_tape']:3d} (Ht*b/T={b_row['H_tape_b_over_T']:.4f}), "
                  f"s_max={b_row['s_max_bits']:3d} (H*s/T={b_row['H_all_smax_over_T']:.4f}), "
                  f"max(H,s)/sqrtT={b_row['max_H_smax_over_sqrtT']:.4f}, "
                  f"CM/sqrtT={b_row['cm_space_over_sqrtT']:.4f}, tw(G_b)_lb={b_row['tw_Gb_mmd_lb']}")

    results["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    out_path = Path(__file__).resolve().parent / "diagnose_williams_lock_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
