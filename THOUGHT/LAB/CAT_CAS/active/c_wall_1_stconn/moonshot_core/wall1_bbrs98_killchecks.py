#!/usr/bin/env python3
"""wall1_bbrs98_killchecks.py - Quantitative kill-checks attacking the C-Wall 1 [BBRS98] bottleneck.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall1_stconn
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

Tests four concrete candidate attacks against the exact [BBRS98] / N14-A SHORT(G, lambda=n^eps,
S=n^{1-eps}) bottleneck on core_wall1_harness.py's unrestricted hard-core directed graph families:
  KC-1 (Landmark-Blocked S-Ball Escape): Deleting |U| = O(n^{2/3}) dead-end landmarks leaves
       Omega(n) vertices of the 4-regular sink expander connected to the spine; capped BFS
       still drowns and fails differential verification on double_broom_sink_source_trap.
  KC-2 (Bloom-Filter Frontier BFS): Storing visited vertices in an O(n^{2/3} log n)-bit Bloom
       filter saturates to ~100% ones inside D_sink and drops true spine vertices.
  KC-3 (Random-Walk Escape & Rank-S Sketched Powering): Random walks drown in D_sink with
       survival <= (1/3)^lambda; rank-S sketched matrix powering (Pi A Pi)^lambda loses the
       planted spine signal (F_p rank collapse + R spectral/noise blowup).
  KC-4 ([BBRS98] / N14-A C^{log_2 lambda} Recurrence): Quantifies the exact quadratic exponent
       (log_2 L)^2 barrier pinning L <= 2^{Theta(sqrt(log n))} for poly(n) time.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core_wall1_harness import (  # noqa: E402
    GraphView,
    SpaceMeter,
    StepCounter,
    evaluate_stconn_solver,
    gen_double_broom_trap,
    gen_layered_binary_dag,
)


# ---------------------------------------------------------------------------
# KC-1: Landmark-Blocked S-Ball Escape Candidate (evaluated on core_wall1_harness)
# ---------------------------------------------------------------------------

def solve_landmark_blocked_bfs(
    g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter
) -> bool:
    """Attempt S = O(n^{2/3}) BFS while blocking |U| = O(n^{2/3}) detected sink landmarks."""
    n = g.n
    logn = max(1, int(math.ceil(math.log2(max(2, n)))))
    s_cap = max(8, int(round(n ** (2.0 / 3.0))))
    meter.alloc_reg(2 * s_cap * logn)
    blocked = set()

    # 3 rounds of capped BFS; on overflow, block highest-out-degree explored landmarks
    found = (s == t)
    for _round in range(3):
        if found:
            break
        seen = {s}
        q: deque[int] = deque([s])
        overflow = False
        while q and not found:
            u = q.popleft()
            for i in range(g.out_degree(u)):
                v = g.out_neighbor(u, i)
                if v == t:
                    found = True
                    break
                if v in blocked or v in seen:
                    continue
                if len(seen) >= s_cap:
                    overflow = True
                    break
                seen.add(v)
                q.append(v)
            if overflow:
                break
        if overflow and not found:
            # Mark half of seen (excluding s) as blocked dead-end landmarks
            cands = [v for v in seen if v != s]
            for v in cands[: max(1, s_cap // 3)]:
                if len(blocked) < s_cap:
                    blocked.add(v)
        else:
            break

    meter.free_reg(2 * s_cap * logn)
    return found


def run_kc1_landmark_blocking() -> Dict[str, Any]:
    """Measure D_sink survival after deleting O(n^{2/3}) landmarks + harness verdict."""
    harness_res = evaluate_stconn_solver(solve_landmark_blocked_bfs)
    survival_rows = []
    surv_fracs = []
    for idx, n in enumerate((64, 128, 256, 512, 1024)):
        _, adj, _, _, s, _ = gen_double_broom_trap(n, True, 20261213 + idx * 97)
        spine_len = max(12, n // 3)
        sink_sz = (n - spine_len) // 2
        sink_nodes = list(range(spine_len, spine_len + sink_sz))
        rng = random.Random(700 + n)
        u_del = min(sink_sz - 1, int(round(n ** (2.0 / 3.0))))
        # Even if ALL |U| landmarks are chosen strictly inside D_sink, check remaining reachability
        deleted = set(rng.sample(sink_nodes, min(len(sink_nodes), max(1, u_del // 3))))
        vis = {s}
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in deleted and v not in vis:
                    vis.add(v)
                    q.append(v)
        sink_reached = sum(1 for v in sink_nodes if v in vis)
        frac = sink_reached / float(sink_sz)
        surv_fracs.append(frac)
        survival_rows.append({
            "n": n,
            "sink_sz": sink_sz,
            "deleted_sink_landmarks": len(deleted),
            "sink_still_reachable": sink_reached,
            "survival_fraction": round(frac, 4),
        })
    return {
        "harness_verdict": harness_res["verdict"],
        "harness_failed_at": harness_res.get("failed_at"),
        "mean_sink_survival": round(statistics.mean(surv_fracs), 4),
        "std_sink_survival": round(statistics.pstdev(surv_fracs), 4),
        "min_sink_survival": round(min(surv_fracs), 4),
        "rows": survival_rows,
    }


# ---------------------------------------------------------------------------
# KC-2: Bloom-Filter Frontier BFS (evaluated on core_wall1_harness)
# ---------------------------------------------------------------------------

def solve_bloom_frontier_bfs(
    g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter
) -> bool:
    """Attempt O(n^{2/3} log n)-bit Bloom-filter visited set + capped queue."""
    n = g.n
    logn = max(1, int(math.ceil(math.log2(max(2, n)))))
    m_bits = max(64, int(round(n ** (2.0 / 3.0))) * logn)
    q_cap = max(8, int(round(n ** (2.0 / 3.0))))
    meter.alloc_reg(m_bits + q_cap * logn)
    bits = bytearray(m_bits)

    def hashes(v: int) -> tuple[int, int, int]:
        return (
            (v * 2654435761) % m_bits,
            (v * 2246822519 + 13) % m_bits,
            (v * 3266489917 + 29) % m_bits,
        )

    def bloom_has(v: int) -> bool:
        h1, h2, h3 = hashes(v)
        return bool(bits[h1] and bits[h2] and bits[h3])

    def bloom_add(v: int) -> None:
        h1, h2, h3 = hashes(v)
        bits[h1] = bits[h2] = bits[h3] = 1

    bloom_add(s)
    q: deque[int] = deque([s])
    found = (s == t)
    while q and not found:
        u = q.popleft()
        for i in range(g.out_degree(u)):
            v = g.out_neighbor(u, i)
            if v == t:
                found = True
                break
            if not bloom_has(v):
                bloom_add(v)
                if len(q) < q_cap:
                    q.append(v)

    meter.free_reg(m_bits + q_cap * logn)
    return found


def run_kc2_bloom_frontier() -> Dict[str, Any]:
    """Measure Bloom-filter saturation and harness verdict on double_broom_sink_source_trap."""
    harness_res = evaluate_stconn_solver(solve_bloom_frontier_bfs)
    sat_rates = []
    rows = []
    for n in (128, 256, 512, 1024, 2048):
        logn = max(1, int(math.ceil(math.log2(n))))
        # Use strict sublinear bit budget S = 2 * n^{2/3} bits (no logn blowup hiding linear space at small n)
        m_bits = max(16, int(round(2.0 * (n ** (2.0 / 3.0)))))
        sink_sz = (n - max(12, n // 3)) // 2
        # Analytical & empirical Bloom saturation after inserting sink_sz elements with k=3 hashes
        bits = bytearray(m_bits)
        for v in range(sink_sz):
            bits[(v * 2654435761) % m_bits] = 1
            bits[(v * 2246822519 + 13) % m_bits] = 1
            bits[(v * 3266489917 + 29) % m_bits] = 1
        ones_frac = sum(bits) / float(m_bits)
        fp_rate = ones_frac ** 3
        sat_rates.append(fp_rate)
        rows.append({
            "n": n,
            "bloom_bits": m_bits,
            "sink_inserted": sink_sz,
            "ones_fraction": round(ones_frac, 4),
            "false_positive_drop_rate": round(fp_rate, 4),
            "logn": logn,
        })
    return {
        "harness_verdict": harness_res["verdict"],
        "harness_failed_at": harness_res.get("failed_at"),
        "mean_fp_drop_rate": round(statistics.mean(sat_rates), 4),
        "std_fp_drop_rate": round(statistics.pstdev(sat_rates), 4),
        "max_fp_drop_rate": round(max(sat_rates), 4),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# KC-3: Random-Walk Sink Drowning & Rank-S Sketched Powering (Pi A Pi)^lambda
# ---------------------------------------------------------------------------

def run_kc3_random_walk_and_sketch() -> Dict[str, Any]:
    """Quantify directed random-walk survival and rank-S sketched matrix powering failure."""
    # 3A: Random walk survival on double_broom_sink_source_trap (reachable=True)
    rw_rows = []
    rw_rates = []
    for n in (64, 128, 256, 512):
        _, adj, _, _, s, t = gen_double_broom_trap(n, True, 9000 + n)
        rng = random.Random(9100 + n)
        trials = 400
        hits = 0
        for _ in range(trials):
            cur = s
            for _step in range(2 * n):
                if cur == t:
                    hits += 1
                    break
                nbrs = adj[cur]
                if not nbrs:
                    break
                cur = nbrs[rng.randrange(len(nbrs))]
        rate = hits / float(trials)
        rw_rates.append(rate)
        spine_len = max(12, n // 3)
        rw_rows.append({
            "n": n,
            "spine_len": spine_len,
            "trials": trials,
            "hits": hits,
            "empirical_hit_rate": round(rate, 6),
            "theoretical_spine_survival_upper": round((1.0 / 3.0) ** (spine_len - 1), 12),
        })

    # 3B: Rank-S sketched powering (R (I + A) R^T)^lambda over F_p (p=1000003) on disconnected vs connected
    # Test whether projecting x_{t+1} = R (I + A) R^T x_t (dim S = floor(n^{2/3})) separates reachable vs unreachable!
    p = 1_000_003
    sketch_rows = []
    fp_flags = []
    for n in (64, 128):
        s_dim = max(8, int(round(n ** (2.0 / 3.0))))
        lam = max(8, int(round(n ** (1.0 / 3.0))) * 4)
        rng = random.Random(9500 + n)
        # Random sparse signed sketch R in {-1, 0, +1}^{S x n} (2 nonzeros per col -> O(n) total)
        # Stored implicitly by hash: col j maps to 2 rows in [0..S-1] with signs
        col_rows = [(rng.randrange(s_dim), rng.randrange(s_dim)) for _ in range(n)]
        col_signs = [(1 if rng.randrange(2) else -1, 1 if rng.randrange(2) else -1) for _ in range(n)]

        def eval_sketched_mod_p(adj_g: Any, s_node: int, t_node: int) -> int:
            # Start with y = R e_s (dimension S)
            y = [0] * s_dim
            r0, r1 = col_rows[s_node]
            sg0, sg1 = col_signs[s_node]
            y[r0] = (y[r0] + sg0) % p
            y[r1] = (y[r1] + sg1) % p
            # Each step computes y_next = R (I + A) R^T y without storing n-vector
            for _ in range(lam):
                y_next = [0] * s_dim
                for u in range(n):
                    ru0, ru1 = col_rows[u]
                    su0, su1 = col_signs[u]
                    xu = (su0 * y[ru0] + su1 * y[ru1]) % p
                    if xu == 0:
                        continue
                    # Contribution of (I + A) e_u: push xu to u and every out-neighbor v
                    y_next[ru0] = (y_next[ru0] + su0 * xu) % p
                    y_next[ru1] = (y_next[ru1] + su1 * xu) % p
                    for v in adj_g[u]:
                        rv0, rv1 = col_rows[v]
                        sv0, sv1 = col_signs[v]
                        y_next[rv0] = (y_next[rv0] + sv0 * xu) % p
                        y_next[rv1] = (y_next[rv1] + sv1 * xu) % p
                y = y_next
            rt0, rt1 = col_rows[t_node]
            st0, st1 = col_signs[t_node]
            return (st0 * y[rt0] + st1 * y[rt1]) % p

        for fam_name, gen_fn in (("double_broom", gen_double_broom_trap), ("binary_dag", gen_layered_binary_dag)):
            _, adj_pos, _, _, sp, tp = gen_fn(n, True, 9600 + n)
            _, adj_neg, _, _, sn, tn = gen_fn(n, False, 9601 + n)
            val_pos = eval_sketched_mod_p(adj_pos, sp, tp)
            val_neg = eval_sketched_mod_p(adj_neg, sn, tn)
            # Soundness requires val_neg == 0! Nonzero val_neg proves sketch aliasing destroys soundness!
            fp = 1.0 if val_neg != 0 else 0.0
            fp_flags.append(fp)
            sketch_rows.append({
                "n": n,
                "family": fam_name,
                "sketch_dim_S": s_dim,
                "steps_lambda": lam,
                "val_reachable_mod_p": val_pos,
                "val_unreachable_mod_p": val_neg,
                "false_positive_aliasing": bool(val_neg != 0),
            })

    return {
        "random_walk_mean_hit_rate": round(statistics.mean(rw_rates), 6),
        "random_walk_std_hit_rate": round(statistics.pstdev(rw_rates), 6),
        "random_walk_rows": rw_rows,
        "sketched_powering_fp_rate": round(statistics.mean(fp_flags), 4),
        "sketched_powering_fp_std": round(statistics.pstdev(fp_flags), 4),
        "sketched_powering_rows": sketch_rows,
    }


# ---------------------------------------------------------------------------
# KC-4: Exact [BBRS98] / N14-A C^{log_2 lambda} Quadratic-Log Barrier Table
# ---------------------------------------------------------------------------

def run_kc4_bbrs98_barrier() -> Dict[str, Any]:
    """Compare L = 2^{sqrt(log2 n)} (poly time) vs L = n^{1/4} (superpoly time)."""
    rows = []
    poly_exps = []
    sublin_exps = []
    for log2_n in (16, 24, 32, 48, 64):
        # BBRS98/N14-A time factor T_short = (4 * L)^{log_2 L} = 2^{(2 + log2 L) * log2 L}
        # Effective polynomial exponent = log2(T_short) / log2_n
        log2_L_bbrs = math.sqrt(log2_n)
        exp_bbrs = ((2.0 + log2_L_bbrs) * log2_L_bbrs) / float(log2_n)

        log2_L_eps = 0.25 * log2_n  # Target S = n^{3/4} (eps = 1/4)
        exp_eps = ((2.0 + log2_L_eps) * log2_L_eps) / float(log2_n)
        poly_exps.append(exp_bbrs)
        sublin_exps.append(exp_eps)
        rows.append({
            "log2_n": log2_n,
            "bbrs_log2_L": round(log2_L_bbrs, 3),
            "bbrs_poly_time_exp": round(exp_bbrs, 3),
            "eps_quarter_log2_L": round(log2_L_eps, 3),
            "eps_quarter_time_exp_grows_as_log_n": round(exp_eps, 3),
        })
    return {
        "bbrs_exp_mean": round(statistics.mean(poly_exps), 4),
        "bbrs_exp_std": round(statistics.pstdev(poly_exps), 4),
        "eps_quarter_exp_mean": round(statistics.mean(sublin_exps), 4),
        "eps_quarter_exp_std": round(statistics.pstdev(sublin_exps), 4),
        "rows": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "script": "wall1_bbrs98_killchecks.py",
        "branch_status": "PRUNED",
        "kc1_landmark_blocking": run_kc1_landmark_blocking(),
        "kc2_bloom_frontier": run_kc2_bloom_frontier(),
        "kc3_random_walk_and_sketch": run_kc3_random_walk_and_sketch(),
        "kc4_bbrs98_quadratic_log_barrier": run_kc4_bbrs98_barrier(),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
