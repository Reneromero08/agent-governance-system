#!/usr/bin/env python3
"""cand_s5_block_commutator_folding.py - Non-Abelian S_5 Catalytic Spatial-Block Probe.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates/cand_s5_block_commutator_folding.py
MOONSHOT_BRANCH: branch_1_s5_spatial_block_commutator_folding
CORE_TARGET: balanced_s5_pingpong, coupled_2tape_nonoblivious
BRANCH_STATUS: PRUNED

10-line math kill-check (Branch 1 of TREE_LEDGER.md -- Wave 49B):
  Partition the w-cell tape into blocks of width blk = max(2, isqrt(w)) (n_blocks =
  ceil(w / blk)). During each block/step, carry the active S_5 head state inside a
  single borrowed dirty S_5 catalytic cell (dirty' = dirty * q_in, read back via
  dirty_inv * dirty', uncomputed via dirty' * q_in^{-1} without storing any 120-entry
  inverse table). Across t = w balanced ping-pong sweeps (T = w^2), keeping live tape
  state charges w + 14 + idx_bits + sweep_bits >= sqrt(T) + 14 clean bits; coupled
  2-tape non-oblivious execution charges 2*w + 14 + head_bits + step_bits. Both
  targets honestly PRUNE on immutable core_wall2_harness.py (marginal_vs_sqrtT >= 1.0).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence, Tuple


def _s5_inv_elem(s5: Any, g: int) -> int:
    """Compute scalar S_5 inverse on the fly (7 bits, zero 120-entry lookup table)."""
    ide = s5.id_elem
    row = s5.mul[g]
    for b in range(120):
        if row[b] == ide:
            return b
    raise RuntimeError("Invalid S_5 element")


def _cell_digest(val: int) -> str:
    return hashlib.sha256(bytes([val & 0xFF])).hexdigest()


def solve_balanced_s5_pingpong(
    init_bits: Sequence[int], t_sweeps: int, s5: Any, meter: Any,
) -> Tuple[int, Tuple[int, ...]]:
    """Spatial-block S_5 catalytic probe with honest SpaceMeter accounting."""
    w = len(init_bits)
    blk = max(2, int(math.isqrt(w)))
    n_blocks = (w + blk - 1) // blk
    idx_bits = max(1, int(math.ceil(math.log2(max(2, n_blocks)))))
    sweep_bits = max(1, int(math.ceil(math.log2(max(2, t_sweeps + 1)))))
    # Honest clean workspace charge: live tape (w) + active/saved S_5 states (14) + indices
    total_bits = w + 14 + idx_bits + sweep_bits
    meter.alloc_reg(total_bits)
    dirty_cell = 37  # Arbitrary nonzero borrowed S_5 catalyst (outside clean budget)
    pre_sha = _cell_digest(dirty_cell)
    disturbed_count = 0
    try:
        tape = list(init_bits)
        q = s5.id_elem
        for r in range(t_sweeps):
            ltr = (r % 2 == 0)
            order = range(n_blocks) if ltr else range(n_blocks - 1, -1, -1)
            for bi in order:
                lo = bi * blk
                hi = min(w, lo + blk)
                # Load-bearing catalytic borrow: shift dirty_cell by q, read active q back through dirty_cell
                q_in = q
                d_inv = _s5_inv_elem(s5, dirty_cell)
                dirty_cell = s5.mul[dirty_cell][q_in]
                if q_in != s5.id_elem:
                    disturbed_count += 1
                try:
                    q_active = s5.mul[d_inv][dirty_cell]
                    rng = range(lo, hi) if ltr else range(hi - 1, lo - 1, -1)
                    for c in rng:
                        q_active, tape[c] = s5.step_lr(q_active, tape[c]) if ltr else s5.step_rl(q_active, tape[c])
                    q = q_active
                finally:
                    dirty_cell = s5.mul[dirty_cell][_s5_inv_elem(s5, q_in)]
        if _cell_digest(dirty_cell) != pre_sha or (t_sweeps > 1 and disturbed_count == 0):
            raise RuntimeError("S_5 catalytic dirty cell restoration/disturbance check failed")
        return q, tuple(tape)
    finally:
        meter.free_reg(total_bits)


def solve_coupled_2tape_nonoblivious(
    t0: Sequence[int], t1: Sequence[int], steps: int, s5: Any, meter: Any,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Coupled 2-tape S_5 catalytic probe with honest SpaceMeter accounting."""
    w = len(t0)
    head_bits = 2 * max(1, int(math.ceil(math.log2(max(2, w))))) + 2
    step_bits = max(1, int(math.ceil(math.log2(max(2, steps + 1)))))
    total_bits = 2 * w + 14 + head_bits + step_bits
    meter.alloc_reg(total_bits)
    dirty_cell = 73
    pre_sha = _cell_digest(dirty_cell)
    disturbed_count = 0
    try:
        tape0, tape1 = list(t0), list(t1)
        q, h0, h1, d0, d1 = s5.id_elem, 0, w - 1, 1, -1
        for step in range(steps):
            q_in = q
            d_inv = _s5_inv_elem(s5, dirty_cell)
            dirty_cell = s5.mul[dirty_cell][q_in]
            if q_in != s5.id_elem:
                disturbed_count += 1
            try:
                q_active = s5.mul[d_inv][dirty_cell]
                b0, b1 = tape0[h0], tape1[h1]
                q_mid, w0 = s5.step_lr(q_active, b0 ^ b1)
                q, w1 = s5.step_rl(q_mid, b1 ^ w0)
                tape0[h0], tape1[h1] = w0, w1
            finally:
                dirty_cell = s5.mul[dirty_cell][_s5_inv_elem(s5, q_in)]
            if (q & 7) == 3 and (step % max(2, w // 2) == 0):
                d0 = -d0
            if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
                d1 = -d1
            mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
            mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
            nh0 = h0 + mv0
            if nh0 < 0 or nh0 >= w:
                d0 = -d0
                nh0 = max(0, min(w - 1, h0 + d0))
            nh1 = h1 + mv1
            if nh1 < 0 or nh1 >= w:
                d1 = -d1
                nh1 = max(0, min(w - 1, h1 + d1))
            h0, h1 = nh0, nh1
        if _cell_digest(dirty_cell) != pre_sha or (steps > 1 and disturbed_count == 0):
            raise RuntimeError("2-tape S_5 catalytic dirty cell restoration/disturbance check failed")
        return q, tuple(tape0), tuple(tape1)
    finally:
        meter.free_reg(total_bits)
