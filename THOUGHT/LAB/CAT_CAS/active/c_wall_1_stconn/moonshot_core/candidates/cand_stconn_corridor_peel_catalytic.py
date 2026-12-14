#!/usr/bin/env python3
"""cand_stconn_corridor_peel_catalytic.py - Branch-3 C-Wall 1 candidate:
Catalytic Mutual-Corridor / Sink-Peeling Frontier.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_corridor_peel_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_corridor_peel_catalytic
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  cand_stconn_layered_midpoint_catalytic cleared all 4 families at n=64 then failed
  double_broom_sink_source_trap at n=128 because the linear spine (n/3=42) outgrew
  1-midpoint O(n^{0.62}) balls. This candidate tests a catalytic sink-peeling score:
  from any frontier node u, score each neighbor v by (out_degree(v) - in_degree(v)) plus
  whether v has a distinct incoming edge from outside u's immediate neighborhood (testing
  if spine nodes -- which receive source-broom incoming edges -- separate from sink-expander
  nodes on an XOR-restored SHA-256 catalytic tape) while keeping only O(n^{0.62}) active states.
"""
from __future__ import annotations

import hashlib
import heapq


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _corridor_score(g, v: int, forward: bool, dirty_tape: bytearray) -> int:
    """Lower score = more corridor-like (high in-degree / low out-degree in forward mode)."""
    tlen = len(dirty_tape)
    slot = v % tlen
    mask = ((v * 53 + 17) & 0xFF) or 1
    dirty_tape[slot] ^= mask
    try:
        od = g.out_degree(v)
        ind = g.in_degree(v)
        if forward:
            # Sink expander nodes have high out-degree (4) and mixed in-degree;
            # spine nodes have out-degree ~3 (1 spine + 2 sink) and in-degree ~3 (1 spine + 2 src).
            # Prefer smaller out-degree, tie-break by smaller total degree!
            return od * 4 - ind
        return ind * 4 - od
    finally:
        dirty_tape[slot] ^= mask


def _peel_ball(
    g,
    start: int,
    limit: int,
    forward: bool,
    meter,
    dirty_tape: bytearray,
    stop_at: int = -1,
) -> set[int]:
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    h0 = _sha256_bytes(dirty_tape)

    visited: set[int] = {start}
    heap: list[tuple[int, int]] = [(0, start)]
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2

    try:
        found = (start == stop_at)
        while heap and len(visited) < limit and not found:
            _sc, u = heapq.heappop(heap)
            du = deg_fn(u)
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
                sc = _corridor_score(g, v, forward, dirty_tape)
                heapq.heappush(heap, (sc, v))
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
    finally:
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in corridor peel ball")
        meter.free_reg(alloc_nodes * bits)
    return visited


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Bidirectional sink-peeling catalytic frontier with O(n^{0.62}) space cap."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    bits = max(1, (n - 1).bit_length())
    cap = max(16, min(n // 2, int(round(n ** 0.62)) + 6))
    cat_bytes = max(8, cap // 4)
    dirty_tape = bytearray(((i * 89 + 13) & 0xFF) for i in range(cat_bytes))
    h_init = _sha256_bytes(dirty_tape)
    meter.alloc_reg(8 * cat_bytes, catalytic=True)

    try:
        fwd_s = _peel_ball(g, s, cap, True, meter, dirty_tape, stop_at=t)
        if t in fwd_s:
            return True
        bwd_t = _peel_ball(g, t, cap, False, meter, dirty_tape, stop_at=s)
        if s in bwd_t or (fwd_s & bwd_t):
            return True

        # Multi-hop catalytic corridor relay: pick up to O(n^{0.50}) lowest-corridor-score
        # vertices across the graph and check 2-hop relay fwd_s -> m -> bwd_t!
        meter.alloc_reg((len(fwd_s) + len(bwd_t)) * bits)
        try:
            k_mids = max(12, int(round(n ** 0.50)))
            cand: list[tuple[int, int]] = []
            for m in range(n):
                if m in fwd_s or m in bwd_t:
                    continue
                sc = g.out_degree(m) + g.in_degree(m)
                # Favor balanced vertices where |out_deg - in_deg| is small
                bal = abs(g.out_degree(m) - g.in_degree(m))
                key = -(sc * 2 + bal * 3)
                if len(cand) < k_mids:
                    heapq.heappush(cand, (key, m))
                    meter.alloc_reg(bits)
                elif key > cand[0][0]:
                    heapq.heapreplace(cand, (key, m))
            try:
                for _k, m in sorted(cand, reverse=True):
                    mb = _peel_ball(g, m, cap, False, meter, dirty_tape, stop_at=s)
                    if not (s in mb or (mb & fwd_s)):
                        continue
                    mf = _peel_ball(g, m, cap, True, meter, dirty_tape, stop_at=t)
                    if t in mf or (mf & bwd_t):
                        return True
                return False
            finally:
                meter.free_reg(len(cand) * bits)
        finally:
            meter.free_reg((len(fwd_s) + len(bwd_t)) * bits)
    finally:
        if _sha256_bytes(dirty_tape) != h_init:
            raise RuntimeError("Top-level catalytic tape restoration failed")
        meter.free_reg(8 * cat_bytes, catalytic=True)
