#!/usr/bin/env python3
"""cand_treeeval_mv_z30_hpr.py - 3-Prime Z_30 (2*3*5) HPR Matching-Vector Catalytic TreeEval.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_mv_z30_hpr.py
MOONSHOT_BRANCH: branch_1_z30_3prime_hpr_mv_treeeval
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED

Closed-form 3-prime Z_30 = Z_2 x Z_3 x Z_5 Matching-Vector catalytic TreeEval (arXiv:2602.14320):
  - Factors N = 64 (b = 3 only; guarded) as 2*4*8 via CRT into h = 6 cells in Z_30^6 (30 dirty
    bits vs Z_6^11's 33 dirty bits; compile-time ROM tables _U/_V/_GP/_INV31/_COEFFS = 4,205 bits
    generated from closed form, zero base64 blobs).
  - Off-diagonal inner products lie in |S_30| = 11 residues mod 30 -> exact deg-11 vanishing
    polynomial over F_31 (gamma = 3) gives a 12-call catalytic trajectory restoring the borrowed
    dirty Z_30^6 register bit-exact (external verifier SHA-256 + 2 negative controls: skipped
    uncompute caught by SHA-256, and perturbed zero-sum schedule corrupting node output).
  - Accounting note: core_wall2_harness tall_skinny_treeeval uses n_leaves=2 wrap-around; node_fn
    is an oracle and _sha is external verifier overhead. Honest limit: Theta(H) clean stack bits
    -> PRUNED_LINEAR_HEIGHT_STACK on core_wall2_harness.py (asymptotic Grolmusz improves
    exp(c (log N)^{1/2}) -> exp(c (log N)^{1/3}) on S_cat, not H -> o(H)).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any, Callable, Sequence, Tuple

_M, _H, _N, _Q, _GAMMA = 30, 6, 64, 31, 3
_GP = tuple(pow(_GAMMA, e, _Q) for e in range(_M))
_INV31 = (0,) + tuple(pow(a, -1, _Q) for a in range(1, _Q))


def _build_z30_mv() -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    """Construct closed-form Z_30^6 CRT matching vectors (N=64, b=3) and F_31 vanishing poly."""
    w2 = list(itertools.combinations(range(5), 2))[:8]
    u_list, v_list = [], []
    for a in range(_N):
        a2, a3, a5 = a & 1, (a >> 1) & 3, (a >> 3) & 7
        u2, v2 = [a2, 1 - a2, 0, 0, 0, 0], [1 - a2, a2, 0, 0, 0, 0]
        u3 = [1 if k == a3 else 0 for k in range(4)] + [0, 0]
        v3 = [0 if k == a3 else 1 for k in range(4)] + [0, 0]
        u5 = [1 if k in w2[a5] else 0 for k in range(5)] + [1]
        v5 = [1 if k in w2[a5] else 0 for k in range(5)] + [3]  # -2 mod 5 == 3
        u_list.append(tuple((15 * u2[k] + 10 * u3[k] + 6 * u5[k]) % _M for k in range(_H)))
        v_list.append(tuple((15 * v2[k] + 10 * v3[k] + 6 * v5[k]) % _M for k in range(_H)))
    u_tup, v_tup = tuple(u_list), tuple(v_list)

    s_set: set[int] = set()
    for a in range(_N):
        for b in range(_N):
            ip = sum(u_tup[a][k] * v_tup[b][k] for k in range(_H)) % _M
            if (a == b and ip != 0) or (a != b and ip == 0):
                raise RuntimeError("Z_30 matching-vector invariant violated")
            if a != b:
                s_set.add(ip)

    poly = [1]
    for s in sorted(s_set):
        r = _GP[s]
        nxt = [0] * (len(poly) + 1)
        for deg, c in enumerate(poly):
            nxt[deg] = (nxt[deg] - c * r) % _Q
            nxt[deg + 1] = (nxt[deg + 1] + c) % _Q
        poly = nxt
    if sum(poly) % _Q == 0:
        raise RuntimeError("Degenerate vanishing polynomial at z=1")
    return u_tup, v_tup, tuple(poly)


_U, _V, _COEFFS = _build_z30_mv()
_T_CALLS = len(_COEFFS)  # 12 calls (deg 11)
_DELTAS = (1,) * (_T_CALLS - 1) + ((_M - (_T_CALLS - 1)) % _M,)


def _sha(regs: Sequence[int]) -> str:
    return hashlib.sha256(bytes(r & 0xFF for r in regs)).hexdigest()


def _mv_z30_lookup(
    lvl: int, idx: int, x: int, node_fn: Callable[[int, int, int, int, int], int],
    dirty: list[int], corrupt: bool = False, bad_schedule: bool = False,
) -> int:
    """Evaluate b=3 TreeEval node via 12 Z_30^6 catalytic calls over F_31."""
    pre = _sha(dirty)
    deltas = ((2, 0) + _DELTAS[2:]) if bad_schedule else _DELTAS
    a_acc = b0 = b1 = b2 = 0
    for j in range(_T_CALLS):
        coef = _COEFFS[j]
        if coef:
            for a in range(_N):
                dot = sum(_U[a][k] * dirty[k] for k in range(_H)) % _M
                w = coef * _GP[dot]
                val = node_fn(lvl, idx, a & 7, (a >> 3) & 7, 3)
                a_acc += w
                b0 += w * (val & 1)
                b1 += w * ((val >> 1) & 1)
                b2 += w * ((val >> 2) & 1)
        if corrupt and j == _T_CALLS - 1:
            break
        delta = deltas[j]
        for k in range(_H):
            dirty[k] = (dirty[k] + delta * _V[x][k]) % _M
    if _sha(dirty) != pre:
        raise RuntimeError("Dirty Z_30 work-register restoration failed")
    inv = _INV31[a_acc % _Q]
    return ((b0 % _Q) * inv % _Q) | (((b1 % _Q) * inv % _Q) << 1) | (((b2 % _Q) * inv % _Q) << 2)


def solve_tall_skinny_treeeval(
    leaves: Sequence[int], height: int, b: int,
    node_fn: Callable[[int, int, int, int, int], int], meter: Any,
) -> int:
    """3-prime Z_30 HPR matching-vector TreeEval (b=3) with honest clean + catalytic SpaceMeter."""
    n_leaves = len(leaves)
    if b != 3 or height < 1 or n_leaves < 2:
        raise ValueError(f"Expected b=3, height>=1, n_leaves>=2; got b={b}, H={height}, n={n_leaves}")
    reg_bits = (_H * 5) + 20 + (2 * n_leaves * b)  # 30 dirty + 20 clean acc + 2*n_leaves*b scratch
    meter.alloc_reg(reg_bits)
    for _ in range(height):
        meter.push_frame(b + 2)
    try:
        dirty = [((i * 11) + 7) % _M for i in range(_H)]
        pre = _sha(dirty)
        cur = [leaves[i] & 7 for i in range(n_leaves)]
        for lvl in range(1, height + 1):
            cur = [_mv_z30_lookup(lvl, i, cur[(2 * i) % n_leaves] | (cur[(2 * i + 1) % n_leaves] << 3), node_fn, dirty) for i in range(n_leaves)]
        if _sha(dirty) != pre:
            raise RuntimeError("Final Z_30 dirty pool restoration failed")
        return cur[0]
    finally:
        for _ in range(height):
            meter.pop_frame()
        meter.free_reg(reg_bits)


if __name__ == "__main__":
    fn = lambda l, i, x, y, b: ((x * 5 + y * 3 + 1) ^ (x & y)) & 7
    caught = False
    try: _mv_z30_lookup(1, 0, 13, fn, [1, 2, 3, 4, 5, 6], corrupt=True)
    except RuntimeError: caught = True
    good_val = _mv_z30_lookup(1, 0, 13, fn, [1, 2, 3, 4, 5, 6])
    bad_val = _mv_z30_lookup(1, 0, 13, fn, [1, 2, 3, 4, 5, 6], bad_schedule=True)
    print(json.dumps({"b3_z30_vs_z6": {"z30_cells": _H, "z30_dirty_bits": _H * 5, "z30_calls": _T_CALLS,
          "z6_cells": 11, "z6_dirty_bits": 33, "z6_calls": 4, "static_rom_bits": 4205},
          "corrupt_uncompute_caught": caught, "good_val_matches_oracle": good_val == fn(1, 0, 5, 1, 3),
          "bad_schedule_restores_but_corrupts_output": bad_val != good_val}, indent=2))
