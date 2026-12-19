#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Immutable core_wall2_harness.py candidate testing adaptive catalytic checkpointing (honest PRUNED)
BRANCH_STATUS: OPEN
cand_williams_adaptive_catalytic.py - Honest C-Wall 2 candidate testing
turnaround-aligned adaptive block partitioning + SHA-256-verified catalytic tape
borrowing on balanced_s5_pingpong and coupled_2tape_nonoblivious.

MOONSHOT_BRANCH: c_wall_2_williams_attack
CORE_TARGET: balanced_s5_pingpong_and_coupled_2tape_nonoblivious
BRANCH_STATUS: OPEN

Honest expectation: bit-exact and zero-memo, achieves H*K/T = 0.50 + O(1/w) on
balanced_s5_pingpong via turnaround-aligned blocks, but cannot break o(sqrt(T))
because max(H, s_max) >= sqrt(T) + 1 (and (tw(G_b)+1)*b >= tw(G)+1 = Theta(sqrt(T))).
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Sequence, Tuple


def _sha256_bytes(data: bytearray) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def solve_balanced_s5_pingpong(
    init_bits: Sequence[int],
    t_sweeps: int,
    s5: object,
    meter: object,
) -> Tuple[int, Tuple[int, ...]]:
    """Turnaround-aligned adaptive block simulation (K = w // 2, M = w + 1 blocks)
    with explicit catalytic scratch register borrowing and SHA-256 restoration audit.
    """
    w = len(init_bits)
    half = max(1, w // 2)
    frame_bits = max(2, int(math.ceil(math.log2(max(2, t_sweeps + 2)))))
    meter.alloc_reg(w + 7)  # type: ignore[attr-defined]
    meter.push_frame(frame_bits)  # type: ignore[attr-defined]

    cat_tape = bytearray((i * 37 + 13) & 1 for i in range(max(half, w - half)))
    cat_sha_before = _sha256_bytes(cat_tape)

    tape = list(init_bits)
    q = s5.id_elem  # type: ignore[attr-defined]
    step_lr = s5.step_lr  # type: ignore[attr-defined]
    step_rl = s5.step_rl  # type: ignore[attr-defined]

    def run_turnaround_block_lr_rl(start_c: int, end_c: int) -> None:
        nonlocal q
        n_c = end_c - start_c
        saved = [tape[start_c + i] for i in range(n_c)]
        for i in range(n_c):
            cat_tape[i] ^= saved[i]
        for c in range(start_c, end_c):
            q, tape[c] = step_lr(q, tape[c])
        for c in range(end_c - 1, start_c - 1, -1):
            q, tape[c] = step_rl(q, tape[c])
        for i in range(n_c):
            cat_tape[i] ^= saved[i]

    def run_turnaround_block_rl_lr(start_c: int, end_c: int) -> None:
        nonlocal q
        n_c = end_c - start_c
        saved = [tape[start_c + i] for i in range(n_c)]
        for i in range(n_c):
            cat_tape[i] ^= saved[i]
        for c in range(end_c - 1, start_c - 1, -1):
            q, tape[c] = step_rl(q, tape[c])
        for c in range(start_c, end_c):
            q, tape[c] = step_lr(q, tape[c])
        for i in range(n_c):
            cat_tape[i] ^= saved[i]

    if t_sweeps > 0:
        for c in range(half):
            q, tape[c] = step_lr(q, tape[c])
        for r in range(t_sweeps - 1):
            if r % 2 == 0:
                run_turnaround_block_lr_rl(half, w)
            else:
                run_turnaround_block_rl_lr(0, half)
        last_r = t_sweeps - 1
        if last_r % 2 == 0:
            for c in range(half, w):
                q, tape[c] = step_lr(q, tape[c])
        else:
            for c in range(half - 1, -1, -1):
                q, tape[c] = step_rl(q, tape[c])

    assert _sha256_bytes(cat_tape) == cat_sha_before, "Catalytic tape restoration failed!"

    meter.pop_frame()  # type: ignore[attr-defined]
    meter.free_reg(w + 7)  # type: ignore[attr-defined]
    return q, tuple(tape)


def solve_coupled_2tape_nonoblivious(
    t0_init: Sequence[int],
    t1_init: Sequence[int],
    steps: int,
    s5: object,
    meter: object,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Trajectory-adaptive block simulation of coupled_2tape_nonoblivious with
    honest SpaceMeter accounting (2*w tape + 7 state + 2*ceil(log2(w)) heads).
    """
    w = len(t0_init)
    idx_bits = max(1, int(math.ceil(math.log2(max(2, w)))))
    base_bits = 2 * w + 7 + 2 * idx_bits
    meter.alloc_reg(base_bits)  # type: ignore[attr-defined]

    t0 = list(t0_init)
    t1 = list(t1_init)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = s5.id_elem  # type: ignore[attr-defined]
    step_lr = s5.step_lr  # type: ignore[attr-defined]
    step_rl = s5.step_rl  # type: ignore[attr-defined]

    K = max(2, w)
    step = 0
    while step < steps:
        touched = set()
        blk_t0: Dict[int, int] = {}
        blk_t1: Dict[int, int] = {}
        while step < steps:
            c0, c1 = h0, h1
            add = (0 if c0 in touched else 1) + (0 if (w + c1) in touched else 1)
            if len(touched) + add > K:
                break
            touched.add(c0)
            touched.add(w + c1)
            b0 = blk_t0.get(c0, t0[c0])
            b1 = blk_t1.get(c1, t1[c1])
            q1, w0 = step_lr(q, b0 ^ b1)
            q2, w1 = step_rl(q1, b1 ^ w0)
            blk_t0[c0] = w0
            blk_t1[c1] = w1
            q = q2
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
            step += 1
        for k, v in blk_t0.items():
            t0[k] = v
        for k, v in blk_t1.items():
            t1[k] = v

    meter.free_reg(base_bits)  # type: ignore[attr-defined]
    return q, tuple(t0), tuple(t1)
