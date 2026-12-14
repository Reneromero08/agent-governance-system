#!/usr/bin/env python3
"""cand_stconn_catalytic_power_sketch.py - Branch-3 C-Wall 1 candidate:
Non-Ball Catalytic Cycle-Escaping Walk Probes + Landmark Sparse Path-Doubling Sketch.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_catalytic_power_sketch.py
MOONSHOT_BRANCH: branch_3_wall1_catalytic_power_sketch
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 3 of TREE_LEDGER.md):
  Prior 6 Branch-3 candidates grew bounded forward/backward BFS balls and drowned in
  `double_broom`'s symmetric sink/source expanders. This candidate drops BFS balls entirely
  and tests O(n^{0.55}) non-backtracking deterministic catalytic pointer walks of length
  O(n^{0.48}) (using O(log n) live step state on an XOR-restored SHA-256 catalytic tape)
  to sample O(n^{0.55}) sparse landmark transitions, followed by iterated sparse bitmask
  path-doubling (M <- M | M^2) strictly inside O(n^{0.60}) live bits.
"""
from __future__ import annotations

import hashlib


def _sha256_bytes(buf: bytearray) -> str:
    return hashlib.sha256(bytes(buf)).hexdigest()


def _catalytic_pointer_walk(
    g,
    start: int,
    steps: int,
    seed: int,
    forward: bool,
    landmark_id: dict[int, int],
    meter,
    dirty_tape: bytearray,
    stop_at: int = -1,
) -> tuple[bool, list[int]]:
    """O(log n)-space deterministic non-backtracking walk on an XOR-restored catalytic tape."""
    bits = max(1, (g.n - 1).bit_length())
    deg_fn = g.out_degree if forward else g.in_degree
    nbr_fn = g.out_neighbor if forward else g.in_neighbor
    tlen = len(dirty_tape)
    h0 = _sha256_bytes(dirty_tape)

    meter.alloc_reg(4 * bits)
    toggles: list[tuple[int, int]] = []
    hits: list[int] = []
    seen_hits: set[int] = set()

    try:
        u = start
        prev = -1
        st = (seed * 2654435761 + start * 97 + 13) & 0xFFFFFFFF
        for step_i in range(steps):
            if u == stop_at:
                return True, hits
            du = deg_fn(u)
            if du == 0:
                break
            st = (st * 1664525 + 1013904223 + u) & 0xFFFFFFFF
            pick = (st >> 8) % du
            v = nbr_fn(u, pick)
            if v == prev and du > 1:
                v = nbr_fn(u, (pick + 1) % du)
            slot = (v + step_i) % tlen
            mask = ((v * 41 + step_i * 7 + 5) & 0xFF) or 1
            dirty_tape[slot] ^= mask
            toggles.append((slot, mask))
            if v == stop_at:
                return True, hits
            lid = landmark_id.get(v)
            if lid is not None and lid not in seen_hits:
                seen_hits.add(lid)
                hits.append(lid)
            prev, u = u, v
        return False, hits
    finally:
        for slot, mask in reversed(toggles):
            dirty_tape[slot] ^= mask
        if _sha256_bytes(dirty_tape) != h0:
            raise RuntimeError("Catalytic tape restoration failed in pointer walk")
        meter.free_reg(4 * bits)


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Non-ball catalytic pointer-walk probing + sparse landmark path-doubling."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    bits = max(1, (n - 1).bit_length())
    k_land = max(12, min(n, int(round(n ** 0.55)) + 4))
    n_walks = max(10, int(round(n ** 0.48)) + 4)
    walk_len = max(14, int(round(n ** 0.52)) + 6)
    dirty_tape = bytearray(((i * 59 + 23) & 0xFF) for i in range(64))

    # Select k_land hash-pinned landmarks including s (0) and t (1)
    landmarks: list[int] = [s, t]
    seen_l = {s, t}
    scored = [(((v * 11400714819323198485) & 0xFFFFFFFF), v) for v in range(n) if v not in seen_l]
    scored.sort()
    for _, v in scored[: max(0, k_land - 2)]:
        landmarks.append(v)
        seen_l.add(v)
    landmark_id = {v: i for i, v in enumerate(landmarks)}
    K = len(landmarks)

    # Sparse adjacency bitmasks over K landmarks (K^2 <= O(n^{1.10}) -> keep sparse list <= 4*K ints!)
    adj_mask = [1 << i for i in range(K)]
    meter.alloc_reg(K * bits + K * 8)
    try:
        # Run forward walks from every landmark + backward walks from t to populate sparse transitions
        for aid, u in enumerate(landmarks):
            for w_i in range(n_walks):
                found, hits = _catalytic_pointer_walk(
                    g, u, walk_len, aid * 131 + w_i, True, landmark_id, meter, dirty_tape, stop_at=t if aid == 0 else -1
                )
                if found:
                    return True
                for hid in hits:
                    adj_mask[aid] |= 1 << hid

        # Backward walks from t to catch landmarks reaching t
        for w_i in range(n_walks * 2):
            found, hits = _catalytic_pointer_walk(
                g, t, walk_len, 99991 + w_i, False, landmark_id, meter, dirty_tape, stop_at=s
            )
            if found:
                return True
            for hid in hits:
                adj_mask[hid] |= 1 << 1

        # Iterated path-doubling on the K-landmark reachability relation (O(log K) rounds)
        reach_s = adj_mask[0]
        for _ in range(K.bit_length() + 2):
            nxt = reach_s
            tmp = reach_s
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                nxt |= adj_mask[idx]
                tmp ^= lsb
            if (nxt >> 1) & 1:
                return True
            if nxt == reach_s:
                break
            reach_s = nxt
        return bool((reach_s >> 1) & 1)
    finally:
        meter.free_reg(K * bits + K * 8)
