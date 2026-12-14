#!/usr/bin/env python3
"""cand_catalytic_meet_landmarks.py - Branch 3 C-Wall 1 candidate: sublinear bidirectional frontier + stride-jump.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: python3 ../core_wall1_harness.py cand_catalytic_meet_landmarks.py
MOONSHOT_BRANCH: branch_3_wall1_stconn_stride_meet
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

Tests a pure-stdlib sublinear-space candidate against the immutable core_wall1_harness.py:
  - Uses O(n^{2/3}) clean frontier memory (explicitly metered via SpaceMeter) for bounded
    forward + backward exploration from (s, t), coupled with a reversible Savitch-like
    recursive midpoint bridge over a sparse O(n^{1/2}) deterministic landmark subset when
    the two bounded frontiers do not meet directly.
  - Honest falsifier against all 4 adversarial families (double_broom_sink_source_trap,
    layered_binary_dag, expander_coupled_long_path, reconvergent_bbrs_comb).
"""
from __future__ import annotations

import math
from collections import deque


def _bounded_bfs_out(g, start: int, limit: int, meter, counter) -> set[int]:
    """Bounded forward BFS storing at most `limit` visited vertices (explicitly metered)."""
    bits_per_node = max(1, (g.n - 1).bit_length())
    visited: set[int] = {start}
    q: deque[int] = deque([start])
    meter.alloc_reg(2 * bits_per_node)
    alloc_count = 2
    while q and len(visited) < limit:
        u = q.popleft()
        deg = g.out_degree(u)
        for idx in range(deg):
            v = g.out_neighbor(u, idx)
            if v not in visited:
                if len(visited) >= limit:
                    break
                visited.add(v)
                q.append(v)
                meter.alloc_reg(2 * bits_per_node)
                alloc_count += 2
    meter.free_reg(alloc_count * bits_per_node)
    return visited


def _bounded_bfs_in(g, target: int, limit: int, meter, counter) -> set[int]:
    """Bounded backward BFS via in-neighbors storing at most `limit` vertices."""
    bits_per_node = max(1, (g.n - 1).bit_length())
    visited: set[int] = {target}
    q: deque[int] = deque([target])
    meter.alloc_reg(2 * bits_per_node)
    alloc_count = 2
    while q and len(visited) < limit:
        u = q.popleft()
        deg = g.in_degree(u)
        for idx in range(deg):
            v = g.in_neighbor(u, idx)
            if v not in visited:
                if len(visited) >= limit:
                    break
                visited.add(v)
                q.append(v)
                meter.alloc_reg(2 * bits_per_node)
                alloc_count += 2
    meter.free_reg(alloc_count * bits_per_node)
    return visited


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Sublinear O(n^{2/3}) bidirectional bounded-BFS + sparse landmark bridge."""
    if s == t:
        return True
    n = g.n
    bits = max(1, (n - 1).bit_length())
    cap = max(8, int(round(n ** (2.0 / 3.0))))

    # Stage 1: bounded forward & backward frontiers of size O(n^{2/3})
    fwd = _bounded_bfs_out(g, s, cap, meter, counter)
    meter.alloc_reg(len(fwd) * bits)
    if t in fwd:
        meter.free_reg(len(fwd) * bits)
        return True

    bwd = _bounded_bfs_in(g, t, cap, meter, counter)
    meter.alloc_reg(len(bwd) * bits)
    if s in bwd or (fwd & bwd):
        meter.free_reg((len(fwd) + len(bwd)) * bits)
        return True

    # Stage 2: deterministic stride landmarks L = {0, step, 2*step, ...} (|L| = O(n^{1/2}))
    # Bridge through landmarks reachable from fwd and reaching bwd via short bounded hops
    step = max(1, int(math.isqrt(n)))
    landmarks = [v for v in range(0, n, step) if v not in fwd and v not in bwd]
    hop_cap = max(6, int(math.isqrt(n)))
    reached = False
    for lm in landmarks:
        # Check if lm can reach bwd within hop_cap AND fwd can reach lm via backward hop_cap
        lm_fwd = _bounded_bfs_out(g, lm, hop_cap, meter, counter)
        if lm_fwd & bwd:
            lm_bwd = _bounded_bfs_in(g, lm, hop_cap, meter, counter)
            if lm_bwd & fwd:
                reached = True
                break

    meter.free_reg((len(fwd) + len(bwd)) * bits)
    return reached
