#!/usr/bin/env python3
"""cand_stconn_layered_midpoint_catalytic.py - Branch-3 C-Wall 1 candidate:
Non-Local Catalytic Midpoint-Cut + Degree-Priority Ball Hybrid.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_layered_midpoint_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_layered_midpoint_catalytic
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  Prior Branch-3 candidates relied on local stride landmarks or short walks; degree-priority
  balls survived double_broom and layered_binary_dag at n=64 but failed expander_coupled_long_path.
  This candidate adds a non-local 1-level Savitch midpoint cut (iterating candidate bridge
  vertices m in 0..n-1 with degree-sorted priority balls of cap O(n^{0.62}) and an XOR-restored
  SHA-256 catalytic tape) to test whether global 1-midpoint splitting bridges expander_coupled_long_path
  inside O(n^{0.65}) space and poly(n) time, or whether Theta(n)-sized expander halves still
  starve O(n^{0.62}) balls on either side of the bridge.
"""
from __future__ import annotations

import hashlib
import heapq


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _priority_ball(
    g,
    start: int,
    limit: int,
    forward: bool,
    meter,
    dirty_tape: bytearray,
    stop_at: int = -1,
) -> set[int]:
    """Bounded degree-prioritized ball with reversible catalytic tape disturbance."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    tlen = len(dirty_tape)
    h0 = _sha256_bytes(dirty_tape)

    visited: set[int] = {start}
    heap: list[tuple[int, int]] = [(deg_fn(start), start)]
    toggles: list[tuple[int, int]] = []
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2

    try:
        found = (start == stop_at)
        while heap and len(visited) < limit and not found:
            _d, u = heapq.heappop(heap)
            du = deg_fn(u)
            for idx in range(du):
                v = nbr_fn(u, idx)
                if v in visited:
                    continue
                if len(visited) >= limit:
                    break
                visited.add(v)
                slot = v % tlen
                mask = ((v * 37 + idx + 1) & 0xFF) or 1
                dirty_tape[slot] ^= mask
                toggles.append((slot, mask))
                if v == stop_at:
                    found = True
                    break
                heapq.heappush(heap, (deg_fn(v), v))
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
    finally:
        for slot, mask in reversed(toggles):
            dirty_tape[slot] ^= mask
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in midpoint ball")
        meter.free_reg(alloc_nodes * bits)
    return visited


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Non-local 1-midpoint Savitch cut with O(n^{0.62}) degree-priority catalytic balls."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    bits = max(1, (n - 1).bit_length())
    cap = max(16, min(n // 2, int(round(n ** 0.62)) + 6))
    cat_bytes = max(8, cap // 4)
    dirty_tape = bytearray(((i * 73 + 19) & 0xFF) for i in range(cat_bytes))
    h_init = _sha256_bytes(dirty_tape)
    meter.alloc_reg(8 * cat_bytes, catalytic=True)

    try:
        # Step 1: Bidirectional direct check (meet in the middle)
        fwd_s = _priority_ball(g, s, cap, True, meter, dirty_tape, stop_at=t)
        if t in fwd_s:
            return True
        bwd_t = _priority_ball(g, t, cap, False, meter, dirty_tape, stop_at=s)
        if s in bwd_t or (fwd_s & bwd_t):
            return True

        # Hold compact boundary sets while testing non-local midpoints m in 0..n-1
        meter.alloc_reg((len(fwd_s) + len(bwd_t)) * bits)
        try:
            # Prioritize low-degree candidate midpoints (corridor/bridge bottleneck vertices)
            # streamed with O(1) extra clean state per candidate (rank by out+in degree).
            cand_m: list[tuple[int, int]] = []
            max_m = max(16, int(round(n ** 0.55)))
            for m in range(n):
                if m in fwd_s or m in bwd_t:
                    continue
                deg_sum = g.out_degree(m) + g.in_degree(m)
                if len(cand_m) < max_m:
                    heapq.heappush(cand_m, (-deg_sum, m))
                    meter.alloc_reg(bits)
                elif -deg_sum > cand_m[0][0]:
                    heapq.heapreplace(cand_m, (-deg_sum, m))

            try:
                mids = [m for _neg_d, m in sorted(cand_m, key=lambda pair: -pair[0])]
                for m in mids:
                    # Does m reach bwd_t AND is m reachable from fwd_s?
                    mb = _priority_ball(g, m, cap, False, meter, dirty_tape, stop_at=s)
                    if not (s in mb or (mb & fwd_s)):
                        continue
                    mf = _priority_ball(g, m, cap, True, meter, dirty_tape, stop_at=t)
                    if t in mf or (mf & bwd_t):
                        return True
                return False
            finally:
                meter.free_reg(len(cand_m) * bits)
        finally:
            meter.free_reg((len(fwd_s) + len(bwd_t)) * bits)
    finally:
        if _sha256_bytes(dirty_tape) != h_init:
            raise RuntimeError("Top-level catalytic tape restoration failed")
        meter.free_reg(8 * cat_bytes, catalytic=True)
