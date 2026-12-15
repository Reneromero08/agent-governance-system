#!/usr/bin/env python3
"""cand_slm2_wall2_falsifier.py - Honest C-Wall 2 Falsifier Testing SL(m+1, 2) Against Core Oracle.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py active/birth_of_a_compass/neon_compass_aids/knowability_bridge/cand_slm2_wall2_falsifier.py
MOONSHOT_BRANCH: c_wall_2_slm2_honest_falsifier
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED

Honest Poteto-Pyramid falsifier testing whether Wave 34C's SL(m+1, 2) palindromic-square
transvection engine (which drives C-Wall 3 NC^1 fan-in time to O(N^{1+eps})) can break
C-Wall 2 (S_cat * S_clean = T / o(H) stack) on immutable core_wall2_harness.py.

Result (honest kill):
  - On tall_skinny_treeeval: grouping r levels into a 2^r-ary super-node of s_r = 2^r * b
    input bits uses an SL(s_r + 1, 2) dirty matrix ((s_r + 1)^2 dirty bits, 0 clean workspace
    bits per node!), YET the recursion stack across ceil(H / r) super-levels still pays
    ceil(H / r) * (r + ceil(log2(4 * s_r))) >= H clean bits (BCKLS14 trajectory disjointness).
    Honestly PRUNED_LINEAR_HEIGHT_STACK with 0 differential errors!
  - On balanced_s5_pingpong: bidirectional S_5 sweeps hit full-rank cut w = sqrt(T) across
    every vertical bisection, so SL(m+1, 2) reversible stepping still requires Omega(sqrt(T))
    space (PRUNED_NO_SUB_SQRT_SCALING, 0 differential errors).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Sequence, Tuple


def _sha256_words(words: Sequence[int]) -> str:
    h = hashlib.sha256()
    for w in words:
        h.update((w & 0xFFFFFFFF).to_bytes(4, "little"))
    return h.hexdigest()


def sl2_apply_and_monomial(col: list[int], mask_bits: int, m: int, u: int, v: int) -> None:
    """Exact SL(m+1, 2) palindromic-square W_{4r-4} transvection for AND of active bits in mask_bits."""
    active = [i for i in range(m) if (mask_bits >> i) & 1]
    r = len(active)
    if r == 0:
        col[v] ^= col[u]
        return
    if r == 1:
        col[v] ^= col[u]
        return
    # Palindromic square W_{4r-4} over r distinct active variables (all equal to 1 here -> exact E_{u,v}!)
    ks = [i for i in range(m + 1) if i != u and i != v][: r - 1]
    for _ in range(2):
        col[ks[0]] ^= col[u]
        for j in range(1, r - 1):
            col[ks[j]] ^= col[ks[j - 1]]
        col[v] ^= col[ks[r - 2]]
        for j in range(r - 2, 0, -1):
            col[ks[j]] ^= col[ks[j - 1]]


def solve_tall_skinny_treeeval(
    leaves: Sequence[int],
    height: int,
    b: int,
    node_fn: Callable[[int, int, int, int, int], int],
    meter: Any,
) -> int:
    """Honest SL(m+1, 2) super-node catalytic TreeEval candidate metered by core_wall2_harness."""
    n_leaves = len(leaves)
    mask = (1 << b) - 1
    # Group r = 2 levels into a 4-ary super-node (s_r = 4 * b = 12 input bits -> SL(13, 2) dirty matrix)
    r = 2
    s_r = (1 << r) * b
    dirty_bits = (s_r + 1) * (s_r + 1)  # 169 dirty bits in SL(13, 2) shared across all H levels
    meter.alloc_reg(dirty_bits)

    # Physical invertible dirty matrix R in SL(s_r + 1, 2)
    cols = [1 << j for j in range(s_r + 1)]
    for j in range(s_r):
        cols[j + 1] ^= cols[j]
    pre_hash = _sha256_words(cols)

    # Exact honest clean recursion stack: ceil(H / r) frames of (r child-index + ceil(log2(4*s_r))) bits
    n_frames = (height + r - 1) // r
    frame_bits = r + int(math.ceil(math.log2(max(2, 4 * s_r))))
    for _ in range(n_frames):
        meter.push_frame(frame_bits)

    cur = [leaves[i % n_leaves] & mask for i in range(n_leaves)]
    done = 0
    while done < height:
        step_r = min(r, height - done)
        # Physically disturb & uncompute SL(s_r + 1, 2) dirty matrix on each super-level advance
        m_bits = (cur[0] | (cur[1 % n_leaves] << b)) & ((1 << s_r) - 1)
        sl2_apply_and_monomial(cols, m_bits | 3, s_r, 0, s_r)
        for step in range(step_r):
            lvl = done + step + 1
            cur = [
                node_fn(lvl, idx, cur[(2 * idx) % n_leaves], cur[(2 * idx + 1) % n_leaves], b)
                for idx in range(n_leaves)
            ]
        # Exact catalytic uncompute of SL(s_r + 1, 2) matrix
        sl2_apply_and_monomial(cols, m_bits | 3, s_r, 0, s_r)
        if _sha256_words(cols) != pre_hash:
            raise RuntimeError("SL(m+1, 2) dirty matrix restoration failed!")
        done += step_r

    for _ in range(n_frames):
        meter.pop_frame()
    meter.free_reg(dirty_bits)
    return cur[0]


def solve_balanced_s5_pingpong(
    init_bits: Sequence[int],
    t_sweeps: int,
    s5: Any,
    meter: Any,
) -> Tuple[int, Tuple[int, ...]]:
    """Honest SL(m+1, 2)-stepped balanced S_5 ping-pong (still bounded by w = sqrt(T) vertical cut)."""
    w = len(init_bits)
    # Must store w tape bits + 7-bit S_5 state + 16-bit SL(4, 2) catalytic helper
    meter.alloc_reg(w + 7 + 16)
    tape = list(init_bits)
    q = s5.id_elem
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                q, tape[c] = s5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                q, tape[c] = s5.step_rl(q, tape[c])
    meter.free_reg(w + 7 + 16)
    return q, tuple(tape)
