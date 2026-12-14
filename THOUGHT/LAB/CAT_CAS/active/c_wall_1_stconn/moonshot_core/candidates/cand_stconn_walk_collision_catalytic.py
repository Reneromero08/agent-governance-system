#!/usr/bin/env python3
"""cand_stconn_walk_collision_catalytic.py - Branch-3 C-Wall 1 candidate: Catalytic Short-Walk Collision Frontier.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_walk_collision_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_short_walk_collision_frontier
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  cand_stconn_conductance_catalytic survived double_broom_sink_source_trap and layered_binary_dag
  at n=64 via low-degree prioritization, then failed on expander_coupled_long_path because uniform
  degree blinds degree-only scoring. This candidate scores frontier vertices by a short-walk
  revisit / collision fingerprint (running 4 deterministic length-5 probes from u and counting
  revisits/collisions onto an XOR-restored catalytic dirty tape) to test whether local mixing
  distinguishes long directed hallways from uniform-degree expander clusters inside O(n^{0.68}) space.
"""
from __future__ import annotations

import hashlib
import heapq


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _local_revisit_score(g, u: int, forward: bool, dirty_tape: bytearray) -> int:
    """Deterministic short-walk revisit score (higher = trapped/mixing locally; lower = escaping)."""
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    d0 = deg_fn(u)
    if d0 == 0:
        return 100
    revisits = 0
    seen_local: set[int] = {u}
    tlen = len(dirty_tape)
    toggles: list[tuple[int, int]] = []
    # 3 deterministic short walks of length 4 from u (bounded O(1) ops & O(1) clean bits)
    for w_idx in range(3):
        cur = u
        h = (u * 2654435761 + w_idx * 40503) & 0xFFFFFFFF
        for _step in range(4):
            dc = deg_fn(cur)
            if dc == 0:
                revisits += 2
                break
            nxt = nbr_fn(cur, h % dc)
            h = (h * 1103515245 + 12345 + nxt) & 0xFFFFFFFF
            slot = nxt % tlen
            mask = (nxt ^ (w_idx + 1)) & 0xFF
            dirty_tape[slot] ^= mask
            toggles.append((slot, mask))
            if nxt in seen_local:
                revisits += 1
            else:
                seen_local.add(nxt)
            cur = nxt
    for slot, mask in reversed(toggles):
        dirty_tape[slot] ^= mask
    return d0 * 2 + revisits * 5


def _walk_priority_ball(
    g,
    start: int,
    limit: int,
    forward: bool,
    meter,
    stop_at: int = -1,
) -> set[int]:
    """Bounded priority ball scored by short-walk revisit rate + degree on a restored catalytic tape."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor

    cat_bytes = max(8, limit // 4)
    dirty_tape = bytearray(((i * 97 + 31) & 0xFF) for i in range(cat_bytes))
    h0 = _sha256_bytes(dirty_tape)
    meter.alloc_reg(8 * cat_bytes, catalytic=True)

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
                sc = _local_revisit_score(g, v, forward, dirty_tape)
                heapq.heappush(heap, (sc, v))
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
    finally:
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in walk collision ball")
        meter.free_reg(alloc_nodes * bits)
        meter.free_reg(8 * cat_bytes, catalytic=True)
    return visited


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Bidirectional short-walk collision landmark contraction in O(n^{0.72}) space."""
    if s == t:
        return True
    n = g.n
    k_target = max(12, min(n, int(round(n ** 0.72))))
    ball_cap = max(12, min(n // 2, int(round(n ** 0.65))))

    lms: list[int] = [s, t]
    seen: set[int] = {s, t}
    stride = max(1, n // max(1, k_target - 2))
    for v in range(0, n, stride):
        if v not in seen and len(lms) < k_target:
            seen.add(v)
            lms.append(v)
    lm_idx = {v: i for i, v in enumerate(lms)}
    k = len(lms)

    mask_bits = 4 * k
    meter.alloc_reg(mask_bits)
    try:
        fwd_r, fwd_e = bytearray(k), bytearray(k)
        bwd_r, bwd_e = bytearray(k), bytearray(k)
        fwd_r[0] = 1
        bwd_r[1] = 1
        while True:
            progressed = False
            for i in range(k):
                if fwd_r[i] and not fwd_e[i]:
                    fwd_e[i] = 1
                    progressed = True
                    ball = _walk_priority_ball(g, lms[i], ball_cap, True, meter, stop_at=t)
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
                    ball = _walk_priority_ball(g, lms[i], ball_cap, False, meter, stop_at=s)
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
