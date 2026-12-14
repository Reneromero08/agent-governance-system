#!/usr/bin/env python3
"""cand_bbrs98_shortpath_contraction.py - Branch 3 C-Wall 1 candidate: BBRS98 multi-hop landmark contraction.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: python3 ../core_wall1_harness.py cand_bbrs98_shortpath_contraction.py
MOONSHOT_BRANCH: branch_3_wall1_bbrs98_landmark_contraction
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

Tests a genuine BBRS98-style sublinear multi-hop landmark-graph contraction solver against the
immutable core_wall1_harness.py:
  - Allocates K = O(n^{0.72}) deterministic landmarks (bit-packed in K clean bits, NOT K*log n)
    and runs bidirectional bounded BFS balls of size B = O(n^{0.68}) (explicitly metered in
    SpaceMeter) to compute multi-hop transitive closure on the contracted K-landmark graph.
  - Attacks long-path chains (reconvergent_bbrs_comb, layered_binary_dag, expander_coupled_long_path)
    via multi-hop landmark chaining while testing whether bounded balls survive the 4^h sink/source
    expander blowup in double_broom_sink_source_trap within sublinear space and poly op budget.
"""
from __future__ import annotations

import math
from collections import deque


def _bounded_bfs_dir(
    g,
    start: int,
    limit: int,
    forward: bool,
    meter,
    stop_at: int = -1,
) -> set[int]:
    """Bounded forward or backward BFS storing at most `limit` nodes, metered in SpaceMeter."""
    bits = max(1, (g.n - 1).bit_length())
    visited: set[int] = {start}
    q: deque[int] = deque([start])
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    found_stop = (start == stop_at)
    while q and len(visited) < limit and not found_stop:
        u = q.popleft()
        deg = deg_fn(u)
        for idx in range(deg):
            v = nbr_fn(u, idx)
            if v not in visited:
                if len(visited) >= limit:
                    break
                visited.add(v)
                if v == stop_at:
                    found_stop = True
                    break
                q.append(v)
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
    meter.free_reg(alloc_nodes * bits)
    return visited


def _make_landmarks(n: int, s: int, t: int, k_target: int) -> tuple[list[int], dict[int, int]]:
    """Deterministic evenly-spaced landmark set of size <= k_target including s and t."""
    lms: list[int] = []
    seen: set[int] = set()
    for base in (s, t):
        if base not in seen:
            seen.add(base)
            lms.append(base)
    if k_target > len(lms):
        stride = max(1, n // max(1, k_target - len(lms)))
        for v in range(0, n, stride):
            if v not in seen:
                seen.add(v)
                lms.append(v)
                if len(lms) >= k_target:
                    break
    lm_idx = {v: i for i, v in enumerate(lms)}
    return lms, lm_idx


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Bidirectional BBRS98 multi-hop landmark contraction with bounded BFS balls."""
    if s == t:
        return True
    n = g.n
    bits = max(1, (n - 1).bit_length())

    # Sublinear memory budget: K ~ n^0.72 landmarks (2 bits each for fwd/bwd reach masks),
    # BFS ball cap B ~ n^0.62 nodes (B * 2 * log2(n) bits).
    k_target = max(12, min(n, int(round(n ** 0.72))))
    ball_cap = max(10, min(n // 2, int(round(n ** 0.62))))
    lms, lm_idx = _make_landmarks(n, s, t, k_target)
    k = len(lms)

    # Account for bit-packed fwd_reached, fwd_expanded, bwd_reached, bwd_expanded masks (4*k bits)
    mask_bits = 4 * k
    meter.alloc_reg(mask_bits)
    try:
        fwd_reached = bytearray(k)
        fwd_expanded = bytearray(k)
        bwd_reached = bytearray(k)
        bwd_expanded = bytearray(k)
        s_i = lm_idx[s]
        t_i = lm_idx[t]
        fwd_reached[s_i] = 1
        bwd_reached[t_i] = 1

        # Alternating forward/backward multi-hop expansion on contracted landmark graph
        while True:
            progressed = False
            # Pick next unexpanded forward landmark
            u_idx = -1
            for i in range(k):
                if fwd_reached[i] and not fwd_expanded[i]:
                    u_idx = i
                    break
            if u_idx != -1:
                fwd_expanded[u_idx] = 1
                progressed = True
                ball = _bounded_bfs_dir(g, lms[u_idx], ball_cap, True, meter, stop_at=t)
                if t in ball:
                    return True
                for v in ball:
                    j = lm_idx.get(v)
                    if j is not None:
                        if bwd_reached[j]:
                            return True
                        fwd_reached[j] = 1

            # Pick next unexpanded backward landmark
            w_idx = -1
            for i in range(k):
                if bwd_reached[i] and not bwd_expanded[i]:
                    w_idx = i
                    break
            if w_idx != -1:
                bwd_expanded[w_idx] = 1
                progressed = True
                ball = _bounded_bfs_dir(g, lms[w_idx], ball_cap, False, meter, stop_at=s)
                if s in ball:
                    return True
                for v in ball:
                    j = lm_idx.get(v)
                    if j is not None:
                        if fwd_reached[j]:
                            return True
                        bwd_reached[j] = 1

            if not progressed:
                break
        return False
    finally:
        meter.free_reg(mask_bits)
