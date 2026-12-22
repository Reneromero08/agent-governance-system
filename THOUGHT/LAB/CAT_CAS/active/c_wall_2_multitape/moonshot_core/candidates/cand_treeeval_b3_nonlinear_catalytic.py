#!/usr/bin/env python3
"""cand_treeeval_b3_nonlinear_catalytic.py - Lean-4 Theorem-6 Nonlinear B_3 Catalytic TreeEval.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_b3_nonlinear_catalytic.py
MOONSHOT_BRANCH: branch_1_b3_nonlinear_thm6_treeeval
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED

Direct TreeEval (b=3, N=64) plugin of our Lean-4-certified Theorem 6 universal nonlinear
block B_3 (6 dirty bits + 3 clean bits + 1 output bit, t=4 whole-block XOR oracle calls per
output bit -- Calls 1..3 accumulate readouts, Call 4 restores -- beating AGL(9) t>=5):
  - Cuts dirty tape from 33 encoded bits (HPR26 Z_6^11, 28.43 group bits) and 30 encoded bits
    (HPR26 Z_30^6, 29.44 group bits) down to 6 dirty bits with 0 fixed MV ROM bits (vs 4,205
    in Z_30^6) and 0 finite-field F_q arithmetic (pure GF(2) XOR/AND).
  - Streams ONLY the active 8-point x1 slice (zero 64-entry truth table materialized; 8 clean
    slice bits accounted in SpaceMeter) for each of the 3 output bits sequentially on the same
    6-bit dirty pool (12 total oracle XOR calls = same call budget as Z_30^6, 3x Z_6^11's 4
    calls; honest per-node trade-off: 5.5x less dirty tape vs Z_6^11, 3x more XOR calls).
  - Restores the 6-bit dirty pool bit-exact after every bit (direct equality + SHA-256 + 2
    negative controls: omit-uncompute caught & full forced-p=1 branch in gates+readouts).
  - Honest limit: core_wall2_harness.py tall_skinny_treeeval still requires Theta(H) clean
    height stack -> PRUNED_LINEAR_HEIGHT_STACK.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Sequence, Tuple


def _p3(a: int, b: int) -> int:
    a0, a1, a2 = a & 1, (a >> 1) & 1, (a >> 2) & 1
    b0, b1, b2 = b & 1, (b >> 1) & 1, (b >> 2) & 1
    return (a0 & a1 & b2) ^ (a0 & b1 & a2) ^ (b0 & a1 & a2)


def _mon_h(p: int, stage: int, m: int, a: int, b: int) -> int:
    a0, a1, a2 = a & 1, (a >> 1) & 1, (a >> 2) & 1
    b0, b1, b2 = b & 1, (b >> 1) & 1, (b >> 2) & 1
    ab = {3: (a0 & a1), 5: (a0 & a2), 6: (a1 & a2)}
    cr = {3: (a0 & b1) ^ (b0 & a1), 5: (a0 & b2) ^ (b0 & a2), 6: (a1 & b2) ^ (b1 & a2)}
    lin = {0: 1, 1: a0, 2: a1, 4: a2}
    if p:
        if stage == 1:
            return lin[m] if m in lin else (ab[m] ^ cr[m])
        if stage == 2:
            return cr[m] if m in cr else 0
        return lin[m] if (m in lin and m != 0) else (ab[m] if m in ab else 0)
    if stage == 1:
        return lin[m] if m in lin else ab[m]
    if stage == 2:
        return lin[m] if (m in lin and m != 0) else ((ab[m] ^ cr[m]) if m in ab else 0)
    return cr[m] if m in cr else 0


def _active_slice_anf(
    lvl: int, idx: int, x1: int, bit: int, node_fn: Callable[[int, int, int, int, int], int]
) -> Tuple[int, Tuple[int, ...]]:
    """Stream ONLY the 8-entry active x1 slice on-the-fly (zero 64-entry table materialized)."""
    vals = [(node_fn(lvl, idx, u0, x1, 3) >> bit) & 1 for u0 in range(8)]
    p = 0
    for v in vals:
        p ^= v
    coeffs = []
    for m in range(7):
        c = 0
        for u in range(8):
            if (u & m) == u:
                c ^= vals[u]
        coeffs.append(c)
    return p, tuple(coeffs)


def _eval_h(stage: int, st: Tuple[int, int, int], p: int, coeffs: Sequence[int]) -> int:
    b0, b1, c0 = st
    x1 = (b1 ^ c0) if stage == 1 else c0
    if stage == 1:
        a, b = b0, c0
        base = _p3(a, b) if p else 0
    elif stage == 2:
        u1 = b1 ^ x1
        a, b = (u1, b0) if p else (b0, u1)
        base = _p3(a, b)
    else:
        u1 = b1 ^ x1
        a, b = (b0, u1) if p else (u1, b0)
        base = _p3(a, b) if p else 0
    corr = 0
    for m, cm in enumerate(coeffs):
        if cm:
            corr ^= _mon_h(p, stage, m, a, b)
    return base ^ corr


def _b3_eval_bit(
    dirty: list[int], x0: int, x1: int, lvl: int, idx: int, bit: int,
    node_fn: Callable[[int, int, int, int, int], int],
    omit_uncompute: bool = False, force_p1: bool = False,
) -> int:
    """Execute Lean-4 Thm6_M3 (6d+3c+1o, t=4 XOR calls) for 1 arbitrary output bit f(x0, x1)."""
    orig = (dirty[0], dirty[1])
    pre = hashlib.sha256(bytes(dirty)).hexdigest()
    r0, r1 = dirty[0] & 7, dirty[1] & 7
    out = _p3(r0, r1)
    # U0 + Call 1 (whole-block XOR #1): x1 = b1 ^ c0 is now visible -> stream 8-bit active slice
    b0, b1, c0 = r0 ^ x0, r1 ^ x1, r1
    p_true, coeffs = _active_slice_anf(lvl, idx, b1 ^ c0, bit, node_fn)
    p_use = 1 if force_p1 else p_true
    out ^= _eval_h(1, (b0, b1, c0), p_use, coeffs)
    # U1 + Call 2 (whole-block XOR #2)
    nc = b1 ^ c0
    u1_0, u1_1 = (c0, b0) if p_use else (b0, c0)
    b0, b1, c0 = u1_0 ^ x0, u1_1 ^ x1, nc
    out ^= _eval_h(2, (b0, b1, c0), p_use, coeffs)
    # U2 + Call 3 (whole-block XOR #3; U2 is identical linear bijection on both branches at m=3!)
    b0, b1, c0 = (b1 ^ c0) ^ x0, b0 ^ x1, c0
    out ^= _eval_h(3, (b0, b1, c0), p_use, coeffs)
    # U3 + Call 4 (whole-block XOR #4: pure restoration call) + U4
    u1 = b1 ^ c0
    t0, t1 = (b0, u1) if p_use else (u1, b0)
    if not omit_uncompute:
        b0, b1, c0 = t1 ^ x0, (t0 ^ c0) ^ x1, t0
        b0, b1, c0 = b1, b0, c0 ^ b1
    else:
        b0, b1, c0 = t1, t0 ^ c0, t0
    dirty[0], dirty[1] = b0, b1
    if c0 != 0 or (dirty[0], dirty[1]) != orig or hashlib.sha256(bytes(dirty)).hexdigest() != pre:
        raise RuntimeError("B_3 nonlinear catalytic restoration failed")
    return out


def _b3_node_lookup(
    lvl: int, idx: int, x0: int, x1: int,
    node_fn: Callable[[int, int, int, int, int], int], dirty: list[int],
    omit_uncompute: bool = False, force_p1: bool = False,
) -> int:
    val = 0
    for bit in range(3):
        bit_out = _b3_eval_bit(dirty, x0, x1, lvl, idx, bit, node_fn,
                               omit_uncompute=omit_uncompute and bit == 0, force_p1=force_p1)
        val |= (bit_out & 1) << bit
    return val


def solve_tall_skinny_treeeval(
    leaves: Sequence[int], height: int, b: int,
    node_fn: Callable[[int, int, int, int, int], int], meter: Any,
) -> int:
    """Lean-4 Theorem 6 B_3 nonlinear catalytic TreeEval (b=3) with honest SpaceMeter."""
    n_leaves = len(leaves)
    if b != 3 or height < 1 or n_leaves < 2:
        raise ValueError(f"Expected b=3, height>=1, n_leaves>=2; got b={b}, H={height}, n={n_leaves}")
    reg_bits = 6 + 3 + 3 + 8 + (2 * n_leaves * b)  # 6 dirty + 3 clean + 3 out + 8 active slice + level scratch
    meter.alloc_reg(reg_bits)
    pushed = 0
    try:
        for _ in range(height):
            meter.push_frame(b + 2)
            pushed += 1
        dirty = [5, 3]
        pre = hashlib.sha256(bytes(dirty)).hexdigest()
        cur = [leaves[i] & 7 for i in range(n_leaves)]
        for lvl in range(1, height + 1):
            cur = [_b3_node_lookup(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], node_fn, dirty) for i in range(n_leaves)]
        if dirty != [5, 3] or hashlib.sha256(bytes(dirty)).hexdigest() != pre:
            raise RuntimeError("Final B_3 dirty pool restoration failed")
        return cur[0]
    finally:
        for _ in range(pushed):
            meter.pop_frame()
        meter.free_reg(reg_bits)


if __name__ == "__main__":
    fn = lambda l, i, x, y, b: ((x * 5 + y * 3 + 1) ^ (x & y)) & 7
    exact = sum(1 for x in range(8) for y in range(8) if _b3_node_lookup(1, 0, x, y, fn, [5, 3]) == fn(1, 0, x, y, 3))
    caught = False
    try:
        _b3_node_lookup(1, 0, 5, 6, fn, [5, 3], omit_uncompute=True)
    except RuntimeError:
        caught = True
    bad_hits = sum(1 for x in range(8) for y in range(8) if _b3_node_lookup(1, 0, x, y, fn, [5, 3], force_p1=True) != fn(1, 0, x, y, 3))
    print(json.dumps({"b3_exact_64": exact, "omit_uncompute_caught": caught, "force_p1_corrupts_count": bad_hits,
                      "dirty_bits": 6, "clean_bits": 3, "active_slice_bits": 8, "calls_per_bit": 4, "calls_3bit_node": 12, "rom_bits": 0}, indent=2))
