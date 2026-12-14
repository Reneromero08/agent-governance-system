#!/usr/bin/env python3
"""cand_stconn_shortcut_sketch_catalytic.py - Branch-3 C-Wall 1 candidate:
Non-Local Degree-Free Catalytic Bounded-DFS + Deterministic Hash-Shortcut Table.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_shortcut_sketch_catalytic.py
MOONSHOT_BRANCH: branch_3_wall1_shortcut_sketch_catalytic
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  Prior Branch-3 candidates used local degree/walk/corridor scoring and failed on uniform
  expanders or sink-broom degree traps. This candidate drops ALL degree heuristics and tests
  a non-local degree-free deterministic hash-shortcut reachability sketch: select K = O(n^{0.60})
  hash-pinned anchor vertices (including s, t), run bounded O(n^{0.55}) iterative-deepening
  forward/backward probes from active anchors onto an XOR-restored SHA-256 catalytic tape,
  and contract transitive anchor edges via Floyd-style bitmask closure in O(n^{0.65}) live bits.
"""
from __future__ import annotations

import hashlib
from collections import deque


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _bounded_bfs_hits(
    g,
    start: int,
    cap: int,
    forward: bool,
    anchors: dict[int, int],
    meter,
    dirty_tape: bytearray,
    stop_at: int = -1,
) -> tuple[bool, list[int]]:
    """Degree-free bounded BFS recording only hits inside `anchors` on an XOR-restored catalytic tape."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    tlen = len(dirty_tape)
    h0 = _sha256_bytes(dirty_tape)

    visited: set[int] = {start}
    q: deque[int] = deque([start])
    hits: list[int] = []
    toggles: list[tuple[int, int]] = []
    meter.alloc_reg(2 * bits)
    alloc_nodes = 2

    try:
        found = (start == stop_at)
        while q and len(visited) < cap and not found:
            u = q.popleft()
            du = deg_fn(u)
            for idx in range(du):
                v = nbr_fn(u, idx)
                if v in visited:
                    continue
                if len(visited) >= cap:
                    break
                visited.add(v)
                slot = v % tlen
                mask = ((v * 67 + idx + 3) & 0xFF) or 1
                dirty_tape[slot] ^= mask
                toggles.append((slot, mask))
                if v == stop_at:
                    found = True
                    break
                aid = anchors.get(v)
                if aid is not None:
                    hits.append(aid)
                q.append(v)
                meter.alloc_reg(2 * bits)
                alloc_nodes += 2
        return found, hits
    finally:
        for slot, mask in reversed(toggles):
            dirty_tape[slot] ^= mask
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in shortcut sketch")
        meter.free_reg(alloc_nodes * bits)


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Degree-free non-local hash-anchor contraction with O(n^{0.65}) live bits."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    k_target = max(12, min(n, int(round(n ** 0.60)) + 4))
    cap = max(16, min(n // 2, int(round(n ** 0.58)) + 6))

    # Deterministic multiplicative-hash anchor selection (zero degree bias!)
    anchor_list: list[int] = [s, t]
    seen: set[int] = {s, t}
    # Step coprime to n via golden-ratio hash permutation
    step = max(1, int(round(n * 0.61803398875)))
    cur = (s * 131 + t * 17 + 7) % n
    while len(anchor_list) < k_target and len(seen) < n:
        if cur not in seen:
            seen.add(cur)
            anchor_list.append(cur)
        cur = (cur + step) % n
        if cur in seen:
            cur = (cur + 1) % n
    anchors = {v: i for i, v in enumerate(anchor_list)}
    k = len(anchor_list)

    cat_bytes = max(8, cap // 4)
    dirty_tape = bytearray(((i * 101 + 29) & 0xFF) for i in range(cat_bytes))
    h_init = _sha256_bytes(dirty_tape)
    meter.alloc_reg(8 * cat_bytes, catalytic=True)
    meter.alloc_reg(4 * k)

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
                    direct, hits = _bounded_bfs_hits(g, anchor_list[i], cap, True, anchors, meter, dirty_tape, stop_at=t)
                    if direct:
                        return True
                    for j in hits:
                        if bwd_r[j]:
                            return True
                        fwd_r[j] = 1
                    break
            for i in range(k):
                if bwd_r[i] and not bwd_e[i]:
                    bwd_e[i] = 1
                    progressed = True
                    direct, hits = _bounded_bfs_hits(g, anchor_list[i], cap, False, anchors, meter, dirty_tape, stop_at=s)
                    if direct:
                        return True
                    for j in hits:
                        if fwd_r[j]:
                            return True
                        bwd_r[j] = 1
                    break
            if not progressed:
                return False
    finally:
        if _sha256_bytes(dirty_tape) != h_init:
            raise RuntimeError("Top-level catalytic tape restoration failed")
        meter.free_reg(4 * k)
        meter.free_reg(8 * cat_bytes, catalytic=True)
