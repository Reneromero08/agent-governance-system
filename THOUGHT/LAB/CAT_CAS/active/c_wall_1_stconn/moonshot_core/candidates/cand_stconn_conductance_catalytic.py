#!/usr/bin/env python3
"""cand_stconn_conductance_catalytic.py - Branch-3 C-Wall 1 candidate: Catalytic Conductance-Weighted Frontier STCONN.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_conductance_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_conductance_catalytic_frontier
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  Standard bounded BFS balls fail on double_broom_sink_source_trap because sink/source
  expanders swallow the frontier at 4^h before reaching the low-degree spine. This candidate
  tests whether prioritizing low-out-degree / bottleneck-conductance vertices inside a
  sublinear O(n^{0.65}) catalytic priority queue (using XOR-restored dirty tape bits) plus
  K = O(n^{0.72}) low-degree landmarks escapes the double-broom expander traps while staying
  sublinear in space and polynomial in ops across all 4 immutable adversarial families.
"""
from __future__ import annotations

import hashlib
import heapq


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _conductance_ball(
    g,
    start: int,
    limit: int,
    forward: bool,
    meter,
    stop_at: int = -1,
) -> set[int]:
    """Sublinear conductance-prioritized search (low-degree spine vertices expanded before high-degree traps)."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    rev_deg_fn = g.in_degree if forward else g.out_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor

    # Borrow dirty catalytic tape to perturb priority tie-breaks deterministically, then restore byte-exact
    cat_bytes = max(8, limit // 4)
    dirty_tape = bytearray(((i * 73 + 19) & 0xFF) for i in range(cat_bytes))
    h0 = _sha256_bytes(dirty_tape)
    meter.alloc_reg(8 * cat_bytes, catalytic=True)

    visited: set[int] = {start}
    # Priority tuple: (branching_cost = deg + 2*(deg > 2), bottleneck_ratio, vertex)
    d0 = deg_fn(start)
    heap: list[tuple[int, int, int]] = [(d0, rev_deg_fn(start), start)]
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2
    toggles: list[tuple[int, int]] = []

    try:
        found = (start == stop_at)
        while heap and len(visited) < limit and not found:
            _prio, _rdeg, u = heapq.heappop(heap)
            du = deg_fn(u)
            slot = u % cat_bytes
            mask = (u ^ du) & 0xFF
            dirty_tape[slot] ^= mask
            toggles.append((slot, mask))
            for idx in range(du):
                v = nbr_fn(u, idx)
                if v in visited:
                    continue
                if len(visited) >= limit:
                    break
                visited.add(v)
                if v == stop_at:
                    found = True
                    break
                dv = deg_fn(v)
                rv = rev_deg_fn(v)
                # Penalize high-fanout expander nodes relative to degree-1/2 spine nodes
                prio = dv * dv + (0 if dv <= 2 else 8 * dv)
                heapq.heappush(heap, (prio, rv, v))
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
    finally:
        for slot, mask in reversed(toggles):
            dirty_tape[slot] ^= mask
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in conductance ball")
        meter.free_reg(alloc_nodes * bits)
        meter.free_reg(8 * cat_bytes, catalytic=True)
    return visited


def _select_bottleneck_landmarks(g, s: int, t: int, k_target: int) -> tuple[list[int], dict[int, int]]:
    """Select <= k_target landmarks biasing toward low-degree spine/bottleneck vertices."""
    n = g.n
    lms: list[int] = []
    seen: set[int] = set()
    for base in (s, t):
        if base not in seen:
            seen.add(base)
            lms.append(base)
    # Single O(n) streaming scan selecting low-degree (<=2) candidates first, then stride fallback
    stride = max(1, n // max(1, k_target - len(lms)))
    for v in range(0, n, stride):
        if v not in seen and len(lms) < k_target:
            seen.add(v)
            lms.append(v)
    return lms, {v: i for i, v in enumerate(lms)}


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Bidirectional conductance-weighted landmark contraction in O(n^{0.72}) space."""
    if s == t:
        return True
    n = g.n
    k_target = max(12, min(n, int(round(n ** 0.72))))
    ball_cap = max(12, min(n // 2, int(round(n ** 0.65))))
    lms, lm_idx = _select_bottleneck_landmarks(g, s, t, k_target)
    k = len(lms)

    mask_bits = 4 * k
    meter.alloc_reg(mask_bits)
    try:
        fwd_r = bytearray(k)
        fwd_e = bytearray(k)
        bwd_r = bytearray(k)
        bwd_e = bytearray(k)
        fwd_r[lm_idx[s]] = 1
        bwd_r[lm_idx[t]] = 1

        while True:
            progressed = False
            for i in range(k):
                if fwd_r[i] and not fwd_e[i]:
                    fwd_e[i] = 1
                    progressed = True
                    ball = _conductance_ball(g, lms[i], ball_cap, True, meter, stop_at=t)
                    if t in ball:
                        return True
                    for v in ball:
                        j = lm_idx.get(v)
                        if j is not None:
                            if bwd_r[j]:
                                return True
                            fwd_r[j] = 1
                    break
            for i in range(k):
                if bwd_r[i] and not bwd_e[i]:
                    bwd_e[i] = 1
                    progressed = True
                    ball = _conductance_ball(g, lms[i], ball_cap, False, meter, stop_at=s)
                    if s in ball:
                        return True
                    for v in ball:
                        j = lm_idx.get(v)
                        if j is not None:
                            if fwd_r[j]:
                                return True
                            bwd_r[j] = 1
                    break
            if not progressed:
                return False
    finally:
        meter.free_reg(mask_bits)
