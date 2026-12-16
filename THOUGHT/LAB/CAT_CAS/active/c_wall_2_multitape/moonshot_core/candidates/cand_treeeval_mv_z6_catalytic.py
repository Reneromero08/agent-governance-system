#!/usr/bin/env python3
"""cand_treeeval_mv_z6_catalytic.py - Z6 matching-vector catalytic TreeEval candidate.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py active/c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_mv_z6_catalytic.py
MOONSHOT_BRANCH: branch_1_z6_mv_treeeval
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED

Implements the Henzinger-Pyne-Ragavan (arXiv:2602.14320) linear matching-vector step
over Z_6 for the b = 3 TreeEval node (s = 6 input bits, N = 64 table rows):
  - Explicit Z_6^11 S={1,3,4} matching-vector family (decoded from the verified
    Stage N12-A tensor witness; re-checked on import: diagonal 0, off-diagonal in S).
  - Four-call G0_AFFINE trajectory with exps [0,1,2,3], deltas [1,1,1,3] mod 6,
    output field F_7, gamma = 3, coefficients [1,1,3,3].
  - Work register R in Z_6^11 is genuinely borrowed from a dirty pool and returned
    bit-exactly after every node lookup (SHA-256 checked before/after); a corrupt
    uncompute control must be caught.
  - Clean stack is explicitly metered as height * (b + 2) bits (left child value +
    control), plus 12 clean accumulator bits and 48 fixed frontier scratch bits;
    the 33 dirty bits (11 Z_6 cells) are also allocated through SpaceMeter so
    the harness cannot hide catalytic space.

Honest limit: HPR gives O(log n) free space (= O(H) bits for a height-H tree) and
2^{O(log^eps n)} catalytic space; it is not sublinear in H. The harness crossing
threshold expects sublinear H clean space. The verdict is expected to be
PRUNED_LINEAR_HEIGHT_STACK. This is a faithful small matching-vector step and a
negative-control benchmark, not a crossing. The direct S5 and coupled-2-tape hooks
are honest PRUNED baselines kept so the harness evaluates all three targets.

Metering note: the harness tall_skinny_treeeval wraps with n_leaves=8, so this
prototype evaluates the cyclic layer recurrence bottom-up and explicitly meters
(a) 33 catalytic bits for the 11 Z_6 cells, (b) 12 clean accumulator bits,
(c) 48 actual bits for the fixed cur/nxt 8-entry x 3-bit frontier scratch, and
(d) a modeled recursive-stack surrogate of height * (b + 2) = 5*H bits. The
actual bottom-up recurrence has O(1) state in H; the 5*H surrogate is the space
an honest depth-H recursive tree evaluator would need to hold a left-child value
and control per level. BCKLS14 Theta(H) is background context, not a claim about
this fixed-width cyclic harness. The fixed Z6^11 constants U/V (2 x 64 x 11 =
1,408 Z6 entries; 279 compressed bytes / 1,408 raw bytes, about 3.6 kbit) are
public algorithm description for fixed b=3, not work-tape storage.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence, Tuple

_MV_B64 = (
    "eNrFk1mOwzAMQ68kgbz/2RproRQ0wWC+arQoaz9TjOWY5wDg5mx56ZLIySMJNnD9olkmHOw4EGIJlXBqG3yZhVua8Wh5oSWaZQP0nZGKkDU0i8zg22yxZZa6kx3NmCwmgZIeHkzA0ds8Holix2HMTo5mx0xsnnsbmGaPLonaFns6g9N3RhM7DhfcLOG3jNWeHf1YVDKH1TmcGgZdGGvAYNXB2NZXw4B1udphzMyGHbOJ7qZkrroIVhfGLheNR80rXQ1QyzgL0hQ7sBFf69sDbgOM24vGCE1CRVvzNed9vfVpR01yDJ/1rvn8nHNWu869/maXGbTw637wr57smu/PmTpepPqat/w6y/gTr5fl5x/9+ADl+A8j"
)
_M = 6
_H = 11
_N = 64
_Q = 7
_GAMMA = 3
_EXPS = (0, 1, 2, 3)
_DELTAS = (1, 1, 1, 3)
_COEFFS = (1, 1, 3, 3)
if tuple(sum(_DELTAS[:j]) % _M for j in range(len(_DELTAS))) != _EXPS or sum(_DELTAS) % _M != 0:
    raise ValueError("Invalid MV schedule")
_GP = tuple(pow(_GAMMA, e, _Q) for e in range(_M))
_INV = (0,) + tuple(pow(a, -1, _Q) for a in range(1, _Q))


def _load_mv() -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]:
    raw = zlib.decompress(base64.b64decode(_MV_B64)).decode("ascii")
    if len(raw) != 2 * _N * _H or any(c not in "012345" for c in raw):
        raise ValueError("Bad Z6 matching-vector payload")
    u = tuple(tuple(int(raw[(a * _H) + k]) for k in range(_H)) for a in range(_N))
    off = _N * _H
    v = tuple(tuple(int(raw[off + (a * _H) + k]) for k in range(_H)) for a in range(_N))
    for a in range(_N):
        for b in range(_N):
            ip = sum(u[a][k] * v[b][k] for k in range(_H)) % _M
            if (a == b and ip != 0) or (a != b and ip not in (1, 3, 4)):
                raise ValueError("Invalid Z6 MV inner product at %d,%d: %d" % (a, b, ip))
    return u, v


_U, _V = _load_mv()
LAST_STATS: dict[str, Any] = {}


def _sha(regs: Sequence[int]) -> str:
    if any(not isinstance(r, int) or r < 0 or r > 255 for r in regs):
        raise ValueError("Register values must be bytes")
    return hashlib.sha256(bytes(regs)).hexdigest()


def _mv_lookup(
    lvl: int,
    idx: int,
    x: int,
    node_fn: Callable[[int, int, int, int, int], int],
    dirty: list[int],
    corrupt: bool = False,
) -> int:
    """Evaluate one b=3 node value at input x=left|(right<<3) via 4 Z6 MV calls.

    The character gamma^{<u_a, R>} is computed from the current mutated dirty
    register R on every call, so the disturbed register is the causal carrier.
    """
    if not (0 <= x < _N):
        raise ValueError("x out of range")
    if any(not (0 <= v < _M) for v in dirty):
        raise ValueError("Dirty Z6 register out of range")
    pre = _sha(dirty)
    a_acc = 0
    b0 = 0
    b1 = 0
    b2 = 0
    for j in range(4):
        coef = _COEFFS[j]
        for a in range(_N):
            dot = sum(_U[a][k] * dirty[k] for k in range(_H)) % _M
            g = _GP[dot]
            w = coef * g
            val = node_fn(lvl, idx, a & 7, (a >> 3) & 7, 3)
            if not (0 <= val <= 7):
                raise ValueError("node_fn output out of 3-bit range")
            a_acc += w
            b0 += w * (val & 1)
            b1 += w * ((val >> 1) & 1)
            b2 += w * ((val >> 2) & 1)
        delta = _DELTAS[j]
        if corrupt and j == 3:
            break
        for k in range(_H):
            dirty[k] = (dirty[k] + delta * _V[x][k]) % _M
    if _sha(dirty) != pre:
        raise RuntimeError("Dirty Z6 work-register restoration failed")
    a_mod = a_acc % _Q
    if a_mod == 0:
        raise RuntimeError("Zero A accumulator")
    inv = _INV[a_mod]
    bits = ((b0 % _Q) * inv % _Q, (b1 % _Q) * inv % _Q, (b2 % _Q) * inv % _Q)
    if any(bit not in (0, 1) for bit in bits):
        raise RuntimeError("Non-boolean decoded bit: %r" % (bits,))
    return bits[0] | (bits[1] << 1) | (bits[2] << 2)


def solve_tall_skinny_treeeval(
    leaves: Sequence[int],
    height: int,
    b: int,
    node_fn: Callable[[int, int, int, int, int], int],
    meter: Any,
) -> int:
    """Z6 matching-vector node evaluation with explicit clean/catalytic accounting."""
    n_leaves = len(leaves)
    mask = (1 << b) - 1
    if b != 3:
        # Honest fallback: no MV family embedded for other widths.
        scratch_bits = 2 * n_leaves * b
        meter.alloc_reg(b + 2)
        meter.alloc_reg(scratch_bits)
        for _ in range(height):
            meter.push_frame(max(2, int(math.ceil(math.log2(max(2, b)))) + 2))
        cur = [leaves[i % n_leaves] & mask for i in range(n_leaves)]
        for lvl in range(1, height + 1):
            cur = [
                node_fn(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], b)
                for i in range(n_leaves)
            ]
        for _ in range(height):
            meter.pop_frame()
        meter.free_reg(scratch_bits)
        meter.free_reg(b + 2)
        LAST_STATS.clear()
        LAST_STATS.update({"b": b, "fallback": True})
        return cur[0]

    dirty_bits = _H * 3
    clean_acc_bits = 12
    scratch_bits = 2 * n_leaves * b
    frame_bits = b + 2
    meter.alloc_reg(dirty_bits)
    meter.alloc_reg(clean_acc_bits)
    meter.alloc_reg(scratch_bits)
    for _ in range(height):
        meter.push_frame(frame_bits)
    dirty = [((i * 7) + 5) % _M for i in range(_H)]
    pre = _sha(dirty)
    cur = [leaves[i % n_leaves] & mask for i in range(n_leaves)]
    nodes = 0
    for lvl in range(1, height + 1):
        nxt = []
        for idx in range(n_leaves):
            left = cur[(2 * idx) % n_leaves]
            right = cur[(2 * idx + 1) % n_leaves]
            x = left | (right << b)
            nxt.append(_mv_lookup(lvl, idx, x, node_fn, dirty))
            nodes += 1
        cur = nxt
        if _sha(dirty) != pre:
            raise RuntimeError("Catalytic dirty pool changed during level")
    for _ in range(height):
        meter.pop_frame()
    meter.free_reg(scratch_bits)
    meter.free_reg(clean_acc_bits)
    meter.free_reg(dirty_bits)
    post = _sha(dirty)
    if post != pre:
        raise RuntimeError("Final dirty pool restoration failed")
    LAST_STATS.clear()
    LAST_STATS.update({
        "b": b,
        "height": height,
        "nodes": nodes,
        "clean_stack_bits_modeled": height * frame_bits,
        "clean_scratch_bits": scratch_bits,
        "clean_acc_bits": clean_acc_bits,
        "catalytic_bits": dirty_bits,
        "peak_allocated_bits": height * frame_bits + scratch_bits + dirty_bits + clean_acc_bits,
        "pre_sha256": pre,
        "post_sha256": post,
        "restored": pre == post,
    })
    return cur[0]


def solve_balanced_s5_pingpong(
    init_bits: Sequence[int], t_sweeps: int, s5: Any, meter: Any
) -> Tuple[int, Tuple[int, ...]]:
    """Honest direct Axis-15a baseline (not a matching-vector claim)."""
    w = len(init_bits)
    meter.alloc_reg(w + 7)
    tape = list(init_bits)
    q = s5.id_elem
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                q, tape[c] = s5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                q, tape[c] = s5.step_rl(q, tape[c])
    meter.free_reg(w + 7)
    return q, tuple(tape)


def solve_coupled_2tape_nonoblivious(
    t0: Sequence[int], t1: Sequence[int], steps: int, s5: Any, meter: Any
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Honest direct Axis-15b baseline (not a matching-vector claim)."""
    w = len(t0)
    bits = 2 * w + 9 + 2 * int(math.ceil(math.log2(max(2, w))))
    meter.alloc_reg(bits)
    a = list(t0)
    b = list(t1)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = s5.id_elem
    for step in range(steps):
        bit0, bit1 = a[h0], b[h1]
        q1, w0 = s5.step_lr(q, bit0 ^ bit1)
        q2, w1 = s5.step_rl(q1, bit1 ^ w0)
        a[h0] = w0
        b[h1] = w1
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
    meter.free_reg(bits)
    return q, tuple(a), tuple(b)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core_wall2_harness import SpaceMeter, _tree_node_fn

    leaves = [1, 4, 2, 7, 0, 5, 3, 6]
    checks = []
    for height in (1, 2, 4, 8):
        meter = SpaceMeter()
        got = solve_tall_skinny_treeeval(leaves, height, 3, _tree_node_fn, meter)
        meter.assert_balanced()
        if meter.peak_total_bits != LAST_STATS.get("peak_allocated_bits"):
            raise SystemExit("Metered peak mismatch")
        cur = list(leaves)
        for lvl in range(1, height + 1):
            cur = [
                _tree_node_fn(lvl, i, cur[(2 * i) % 8], cur[(2 * i + 1) % 8], 3)
                for i in range(8)
            ]
        want = cur[0]
        checks.append({"height": height, "match": got == want, "got": got, "want": want})
        if got != want or not LAST_STATS.get("restored"):
            raise SystemExit("MV check failed")

    # Verify the MV lookup on all 64 table rows and all three output bits.
    basis_checks = 0
    for x in range(_N):
        for bit in range(3):
            def basis(lvl: int, idx: int, left: int, right: int, b: int, _x: int = x, _bit: int = bit) -> int:
                return (1 << _bit) if (left | (right << 3)) == _x else 0
            dirty = [((i * 7) + 5) % _M for i in range(_H)]
            got = _mv_lookup(1, 0, x, basis, dirty)
            if got != (1 << bit) or not all(dirty[i] == ((i * 7) + 5) % _M for i in range(_H)):
                raise SystemExit("MV basis-row check failed at %d,%d" % (x, bit))
            basis_checks += 1

    # Negative control: matched valid dirty state succeeds, then corrupt fails restoration.
    dirty = [i % _M for i in range(_H)]
    got_ok = _mv_lookup(1, 0, 0, _tree_node_fn, dirty)
    if got_ok != _tree_node_fn(1, 0, 0, 0, 3) or dirty != [i % _M for i in range(_H)]:
        raise SystemExit("Matched non-corrupt control failed")
    caught = False
    try:
        _mv_lookup(1, 0, 0, _tree_node_fn, [i % _M for i in range(_H)], corrupt=True)
    except RuntimeError as exc:
        caught = "restoration failed" in str(exc)
    if not caught:
        raise SystemExit("Corrupt uncompute was not caught")

    print(json.dumps({
        "self_test": "PASS",
        "checks": checks,
        "basis_rows_checked": basis_checks,
        "stats": LAST_STATS,
        "matched_clean_control": True,
        "corrupt_uncompute_caught": caught,
        "verdict": "PRUNED_LINEAR_HEIGHT_STACK (expected)",
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
