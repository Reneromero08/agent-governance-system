#!/usr/bin/env python3
"""cand_stconn_edenhofer_catalytic.py - True Load-Bearing Catalytic STCONN (Edenhofer arXiv:2602.21088).

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py THOUGHT/LAB/CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_edenhofer_catalytic.py
MOONSHOT_BRANCH: branch_3_edenhofer_2026_catalytic_stconn
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

True load-bearing catalytic linear-push walk evaluator (ZERO clean visited list!) inside
Edenhofer's k-interpolated Savitch recursion (arXiv:2602.21088):
  - Borrows dirty Z_P tape of (leaf_hops + 1) * n cells (P = 1000000007, 30 bits/cell, catalytic=True);
    clean leaf workspace is ONLY O(log P + log n) scalar bits.
  - Pass 1 propagates dirty background forward leaf_hops layers to read val0, then reverses; Pass 2
    adds +1 at (0, src), propagates forward to read val1, and reverses back to SHA-256 exact (even
    under OpBudgetExceeded via scalar watermark). (val1 - val0) mod P is the exact walk count mod P.
  - Honest verdict on core_wall1_harness.py: k = isqrt(n) hits PRUNED_SUPERPOLY_TIME (1.48s, max_ops=2.5M),
    while k = 1 solves 8/8 across all 4 families in poly time with O(log n) clean space but Omega(n^2)
    catalytic bits -> confirms arXiv:2602.21088 does not cross C-Wall 1 ([BBRS98]).
"""
from __future__ import annotations
import hashlib
import json
import math
from typing import Any, List
_P, _P_BITS = 1000000007, 30


def _sha(tape: List[int]) -> str:
    h = hashlib.sha256()
    for x in tape: h.update(x.to_bytes(4, "little"))
    return h.hexdigest()


def _catalytic_linear_push_reach(
    g: Any, src: int, dst: int, hop_lim: int, dirty: List[int],
    meter: Any, counter: Any, corrupt_restore: bool = False, perturb_mid: bool = False,
) -> bool:
    """True zero-clean-visited-list catalytic <= hop_lim walk test over Z_P."""
    n = g.n
    if src == dst: return True
    if hop_lim <= 0: return False
    if hop_lim == 1: return bool(g.has_edge(src, dst))

    pre = _sha(dirty)
    clean_bits = 2 * _P_BITS + 4 * max(1, int(math.ceil(math.log2(max(2, n)))))
    meter.alloc_reg(clean_bits)
    wL, wV, src_b, mid_b = -1, -1, False, False

    def cell_sum(base_s: int, v: int) -> int:
        acc = dirty[base_s + v]
        for j in range(g.in_degree(v)): acc += dirty[base_s + g.in_neighbor(v, j)]
        return acc % _P

    def push_fwd() -> None:
        nonlocal wL, wV
        for L in range(hop_lim):
            bs, bd = L * n, (L + 1) * n
            for v in range(n):
                dirty[bd + v] = (dirty[bd + v] + cell_sum(bs, v)) % _P
                wL, wV = L, v

    def uncompute_fwd() -> None:
        nonlocal wL, wV
        for L in range(wL, -1, -1):
            bs, bd = L * n, (L + 1) * n
            for v in range(wV if L == wL else (n - 1), -1, -1):
                dirty[bd + v] = (dirty[bd + v] - cell_sum(bs, v)) % _P
                wL, wV = (L, v - 1) if v > 0 else (L - 1, n - 1)
        wL, wV = -1, -1

    try:
        push_fwd()
        val0 = dirty[hop_lim * n + dst]
        uncompute_fwd()
        if perturb_mid:
            dirty[dst] = (dirty[dst] + 12345) % _P; mid_b = True
        dirty[src] = (dirty[src] + 1) % _P; src_b = True
        push_fwd()
        val1 = dirty[hop_lim * n + dst]
        if not corrupt_restore:
            uncompute_fwd()
            dirty[src] = (dirty[src] - 1) % _P; src_b = False
            if mid_b: dirty[dst] = (dirty[dst] - 12345) % _P; mid_b = False
        return ((val1 - val0) % _P) != 0
    except BaseException:
        for L in range(wL, -1, -1):
            bs, bd = L * n, (L + 1) * n
            for v in range(wV if L == wL else (n - 1), -1, -1):
                dirty[bd + v] = (dirty[bd + v] - ((dirty[bs + v] + sum(dirty[bs + u] for u in g._radj[v])) % _P)) % _P
        if src_b: dirty[src] = (dirty[src] - 1) % _P
        if mid_b: dirty[dst] = (dirty[dst] - 12345) % _P
        raise
    finally:
        meter.free_reg(clean_bits)
        if _sha(dirty) != pre: raise RuntimeError("Catalytic Z_P dirty tape restoration failed")


def _edenhofer_solve(g: Any, s: int, t: int, k_interp: int, meter: Any, counter: Any) -> bool:
    """Edenhofer k-interpolated catalytic STCONN: depth = ceil(log2 k), leaf_hops = ceil(n/k)."""
    n = g.n
    logn = max(1, int(math.ceil(math.log2(max(2, n)))))
    depth = max(0, int(math.ceil(math.log2(max(1, k_interp)))))
    leaf_hops = max(1, (n + k_interp - 1) // k_interp)
    cat_cells = (leaf_hops + 1) * n
    dirty = [((i * 2654435761 + 17) % _P) for i in range(cat_cells)]
    pre_all = _sha(dirty)
    meter.alloc_reg(cat_cells * _P_BITS, catalytic=True)

    def rec(u: int, v: int, d: int) -> bool:
        meter.push_frame(3 * logn)
        try:
            counter.tick(1)
            if u == v: return True
            if d == 0: return _catalytic_linear_push_reach(g, u, v, leaf_hops, dirty, meter, counter)
            return any(rec(u, mid, d - 1) and rec(mid, v, d - 1) for mid in range(n))
        finally:
            meter.pop_frame()

    try:
        ans = rec(s, t, depth)
        if _sha(dirty) != pre_all: raise RuntimeError("Final Edenhofer Z_P tape restoration failed")
        return ans
    finally:
        meter.free_reg(cat_cells * _P_BITS, catalytic=True)


def solve_stconn(g: Any, s: int, t: int, meter: Any, counter: Any) -> bool:
    """Edenhofer k = isqrt(n) interpolation -> honest PRUNED_SUPERPOLY_TIME on core_wall1_harness."""
    return _edenhofer_solve(g, s, t, max(2, int(math.isqrt(g.n))), meter, counter)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import core_wall1_harness as h1

    nt, ad, ra, es, st, tt = h1.gen_double_broom_trap(32, False, 7)
    corrupt_caught = False
    try: _catalytic_linear_push_reach(h1.GraphView(nt, ad, ra, es, h1.StepCounter()), st, tt, 4, [((i * 19 + 3) % _P) for i in range(5 * nt)], h1.SpaceMeter(), h1.StepCounter(), corrupt_restore=True)
    except RuntimeError: corrupt_caught = True
    mid_corrupt = _catalytic_linear_push_reach(h1.GraphView(nt, ad, ra, es, h1.StepCounter()), st, tt, 4, [((i * 19 + 3) % _P) for i in range(5 * nt)], h1.SpaceMeter(), h1.StepCounter(), perturb_mid=True)
    k1_ok = sum(1 for fn in (h1.gen_double_broom_trap, h1.gen_layered_binary_dag, h1.gen_expander_coupled_path, h1.gen_reconvergent_bbrs_comb) for reach in (True, False)
                if (lambda g0: _edenhofer_solve(h1.GraphView(g0[0], g0[1], g0[2], g0[3], h1.StepCounter()), g0[4], g0[5], 1, h1.SpaceMeter(), h1.StepCounter()) is reach)(fn(32, reach, 101)))
    print(json.dumps({"corrupt_restore_caught": corrupt_caught, "mid_perturb_corrupts_decision_despite_sha_ok": bool(mid_corrupt is True), "k1_exact_of_8": k1_ok}, indent=2))
    raise SystemExit(0 if (corrupt_caught and mid_corrupt is True and k1_ok == 8) else 1)
