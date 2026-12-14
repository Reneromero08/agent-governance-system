#!/usr/bin/env python3
"""wall1_sinkhorn_killcheck.py - Strike 2: Local Sinkhorn / circulation rebalancing kill-check on C-Wall 1.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall1_stconn
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

Tests Sinkhorn scaling (D_1 A D_2 with return edge t -> s) as a non-standard primitive
against core_wall1_harness.py's 4 hard-core directed graph families:
  2A (Positive Sink Suppression on double_broom): Because every dead-end sink satisfies
     sum in_deg > sum out_deg by the Handshaking Lemma, Sinkhorn lifts mean spine survival
     from 0.333 -> 0.988 (k=128) and gets non-zero random-walk hits across ALL 4 families
     with 0/100 false positives on all 4 negative pairs.
  2B (Killer 1 - Theta(1/k) Decay vs d^{2k} Local Evaluation Time): Leak (1 - p_spine) decays
     only as Theta(1/k) (k*leak = 0.67..1.56 across k=2..128), so surviving lambda hops needs
     k = Omega(lambda/log n), while O(k log n)-space tree evaluation costs d^{2k} time
     (capping k = O(log n) => lambda = O(log^2 n), far below n^eps).
  2C (Killer 2 - Buffered-Corridor Degree-Balanced Sink): Placing a depth-D exact 2-in, 2-out
     layered strip between the spine and D_sink blinds local Sinkhorn (mean_spine_p stuck at
     0.501..0.5024, full survival <= 4.8e-10 even at k=32).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core_wall1_harness import (  # noqa: E402
    FAMILIES,
    _pack_graph,
    gen_double_broom_trap,
    oracle_bfs_reachable,
)


def sinkhorn_scale(
    n: int,
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    s: int,
    t: int,
    iters: int,
    eps: float = 1e-12,
) -> Tuple[List[float], List[float]]:
    d1 = [1.0] * n
    d2 = [1.0] * n
    for _ in range(iters):
        d1 = [1.0 / (sum(d2[v] for v in adj[u]) + (d2[s] if u == t else 0.0) + eps) for u in range(n)]
        d2 = [1.0 / (sum(d1[u] for u in radj[v]) + (d1[t] if v == s else 0.0) + eps) for v in range(n)]
    return d1, d2


def run_reweighted_walks(
    n: int, adj: Tuple[Tuple[int, ...], ...], d2: List[float], s: int, t: int, trials: int, seed: int
) -> int:
    rng = random.Random(seed)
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
            ws = [d2[v] for v in nbrs]
            tot = sum(ws)
            if tot <= 0.0:
                break
            r = rng.random() * tot
            acc = 0.0
            nxt = nbrs[-1]
            for v, wv in zip(nbrs, ws):
                acc += wv
                if r <= acc:
                    nxt = v
                    break
            cur = nxt
    return hits


def gen_corridor_broom(L: int = 32, D: int = 16, sink_sz: int = 64, seed: int = 42) -> Tuple[int, Any, Any, int, int]:
    """Adversarial depth-D exact 2-in, 2-out buffered strip feeding into D_sink."""
    rng = random.Random(seed)
    n = L + D * L + 2 * sink_sz
    edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(L - 1)]

    def strip(d: int, i: int) -> int:
        return L + d * L + (i % L)

    sink_base = L + D * L
    src_base = sink_base + sink_sz
    for i in range(L):
        edges.append((i, strip(0, i)))
        edges.append((src_base + (i % sink_sz), i))
        edges.append((src_base + ((i + 7) % sink_sz), strip(0, i)))
    for d in range(D - 1):
        for i in range(L):
            edges.append((strip(d, i), strip(d + 1, i)))
            edges.append((strip(d, i), strip(d + 1, (i + 1) % L)))
    for i in range(L):
        edges.append((strip(D - 1, i), sink_base + (i % sink_sz)))
        edges.append((strip(D - 1, i), sink_base + ((i + 13) % sink_sz)))
    for j in range(sink_sz):
        edges.append((sink_base + j, sink_base + ((j + 1) % sink_sz)))
        edges.append((sink_base + j, sink_base + rng.randrange(sink_sz)))
        edges.append((src_base + j, src_base + ((j + 1) % sink_sz)))
        edges.append((src_base + j, src_base + rng.randrange(sink_sz)))
    adj, radj, _ = _pack_graph(n, edges)
    assert oracle_bfs_reachable(adj, 0, L - 1)
    return n, adj, radj, 0, L - 1


def main() -> int:
    t0 = time.perf_counter()

    # 2A: All 4 harness families at n=128, k=16
    fam_rows = []
    pos_hits = []
    neg_hits = []
    for fname, gen_fn in FAMILIES:
        for reach in (True, False):
            _, adj, radj, _, s, t = gen_fn(128, reach, 20261299)
            _, d2 = sinkhorn_scale(128, adj, radj, s, t, 16)
            hits = run_reweighted_walks(128, adj, d2, s, t, 100, 77)
            if reach:
                pos_hits.append(hits)
            else:
                neg_hits.append(hits)
            fam_rows.append({"family": fname, "reachable": reach, "rw_hits_of_100": hits})

    # 2B: Exact 1/k leak scaling on double_broom (n=128)
    _, adj_b, radj_b, _, sb, tb = gen_double_broom_trap(128, True, 20261213 + 128)
    spine_len = max(12, 128 // 3)
    k_rows = []
    k_times_leak = []
    for k in (2, 4, 8, 16, 32, 64, 128):
        _, d2 = sinkhorn_scale(128, adj_b, radj_b, sb, tb, k)
        ps = [d2[i + 1] / sum(d2[v] for v in adj_b[i]) for i in range(spine_len - 1)]
        leak = 1.0 - (sum(ps) / float(len(ps)))
        k_times_leak.append(k * leak)
        k_rows.append({"k": k, "mean_spine_p": round(1.0 - leak, 5), "leak": round(leak, 5), "k_times_leak": round(k * leak, 4)})

    # 2C: Buffered-corridor balanced-degree sink killer (D=16)
    n_cb, adj_cb, radj_cb, s_cb, t_cb = gen_corridor_broom(L=32, D=16, sink_sz=64, seed=42)
    cb_rows = []
    cb_ps = []
    for k in (2, 4, 8, 16, 32):
        _, d2 = sinkhorn_scale(n_cb, adj_cb, radj_cb, s_cb, t_cb, k)
        ps = [d2[i + 1] / sum(d2[v] for v in adj_cb[i]) for i in range(31)]
        mean_p = sum(ps) / float(len(ps))
        surv = 1.0
        for pr in ps:
            surv *= pr
        cb_ps.append(mean_p)
        cb_rows.append({"k": k, "mean_spine_p": round(mean_p, 5), "full_spine_surv": float(f"{surv:.4e}")})

    report = {
        "script": "wall1_sinkhorn_killcheck.py",
        "branch_status": "PRUNED",
        "families_n128_k16": {
            "pos_hits_mean": round(statistics.mean(pos_hits), 4),
            "pos_hits_std": round(statistics.pstdev(pos_hits), 4),
            "neg_hits_max": max(neg_hits),
            "rows": fam_rows,
        },
        "inv_k_leak_decay_double_broom": {
            "k_times_leak_mean": round(statistics.mean(k_times_leak), 4),
            "k_times_leak_std": round(statistics.pstdev(k_times_leak), 4),
            "rows": k_rows,
        },
        "corridor_broom_killer_D16": {
            "mean_spine_p_avg": round(statistics.mean(cb_ps), 5),
            "mean_spine_p_std": round(statistics.pstdev(cb_ps), 5),
            "max_spine_p": round(max(cb_ps), 5),
            "rows": cb_rows,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
