#!/usr/bin/env python3
"""cand_stconn_reverse_savitch_catalytic.py - Branch-3 C-Wall 1 candidate:
Catalytic Backward-First Asymmetric Pruning + 2-Level Bounded Savitch Midpoint Relay.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_reverse_savitch_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_reverse_savitch_catalytic
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  Prior forward-BFS/degree candidates drowned in `double_broom`'s forward sink expander.
  Backward traversal from `t` NEVER enters dead-end sink expanders, while forward traversal
  from `s` avoids pure-source traps. This candidate tests a strictly sublinear O(n^{0.60})
  asymmetric backward-first meet-in-the-middle ball paired with bounded depth-2 Savitch
  midpoint recursion (testing low-branching pivot vertices on an XOR-restored catalytic tape)
  against immutable core_wall1_harness.py.
"""
from __future__ import annotations

import hashlib
import heapq


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _asymmetric_ball(
    g,
    start: int,
    cap: int,
    forward: bool,
    meter,
    dirty_tape: bytearray,
    target_set: set[int] | None = None,
) -> tuple[bool, set[int]]:
    """Expand an O(cap) frontier prioritizing low-branching (corridor) vertices in the travel direction."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    tlen = len(dirty_tape)
    h0 = _sha256_bytes(dirty_tape)

    visited: set[int] = {start}
    # Priority: (travel_branch_deg, dist, tie_hash) -- prefers low-branching corridors, ignores opposite-side leaks
    pq: list[tuple[int, int, int, int]] = [(deg_fn(start), 0, (start * 2654435761) & 0xFFFF, start)]
    toggles: list[tuple[int, int]] = []
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2

    try:
        if target_set is not None and start in target_set:
            return True, visited
        while pq and len(visited) < cap:
            _, dist, _, u = heapq.heappop(pq)
            du = deg_fn(u)
            for idx in range(du):
                v = nbr_fn(u, idx)
                if v in visited:
                    continue
                if len(visited) >= cap:
                    break
                visited.add(v)
                slot = v % tlen
                mask = ((v * 53 + idx + 7) & 0xFF) or 1
                dirty_tape[slot] ^= mask
                toggles.append((slot, mask))
                if target_set is not None and v in target_set:
                    return True, visited
                dv = deg_fn(v)
                heapq.heappush(pq, (dv, dist + 1, (v * 2654435761) & 0xFFFF, v))
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
        return False, visited
    finally:
        for slot, mask in reversed(toggles):
            dirty_tape[slot] ^= mask
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in reverse Savitch ball")
        meter.free_reg(alloc_nodes * bits)


def _meet_bounded(g, u: int, v: int, cap: int, meter, dirty_tape: bytearray) -> bool:
    """Backward-first asymmetric meet-in-the-middle within O(cap) live bits."""
    if u == v:
        return True
    hit_b, bwd = _asymmetric_ball(g, v, cap, False, meter, dirty_tape, {u})
    if hit_b:
        return True
    bits = max(1, (g.n - 1).bit_length())
    meter.alloc_reg(len(bwd) * bits)
    try:
        hit_f, _ = _asymmetric_ball(g, u, cap, True, meter, dirty_tape, bwd)
        return hit_f
    finally:
        meter.free_reg(len(bwd) * bits)


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Backward-first asymmetric corridor ball + 2-level Savitch midpoint relay."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    cap = max(16, min(n // 2, int(round(n ** 0.58)) + 6))
    dirty_tape = bytearray(((i * 31 + 17) & 0xFF) for i in range(64))

    # Level 0: direct backward-first meet
    if _meet_bounded(g, s, t, cap, meter, dirty_tape):
        return True

    # Level 1: test O(n^{0.55}) low-branching midpoint pivots (small out_deg + small in_deg)
    k_piv = max(10, min(n, int(round(n ** 0.55)) + 6))
    piv_cands: list[tuple[int, int, int]] = []
    for v in range(n):
        if v == s or v == t:
            continue
        score = g.out_degree(v) + g.in_degree(v)
        piv_cands.append((score, (v * 11400714819323198485) & 0xFFFFFFFF, v))
    piv_cands.sort()
    pivots = [v for _, _, v in piv_cands[:k_piv]]

    bits = max(1, (n - 1).bit_length())
    meter.alloc_reg(len(pivots) * bits)
    try:
        small_cap = max(12, cap // 2)
        for m in pivots:
            # Check m -> t backward-first (prunes sink-expander pivots immediately!)
            if _meet_bounded(g, m, t, small_cap, meter, dirty_tape):
                if _meet_bounded(g, s, m, small_cap, meter, dirty_tape):
                    return True
        return False
    finally:
        meter.free_reg(len(pivots) * bits)
