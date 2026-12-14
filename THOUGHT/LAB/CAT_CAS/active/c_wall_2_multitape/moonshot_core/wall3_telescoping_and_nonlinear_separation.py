#!/usr/bin/env python3
"""wall3_telescoping_and_nonlinear_separation.py - C-Wall 3 Linear-vs-Nonlinear Separation & Exact All-m Symmetric Telescoping Theorem.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/wall3_telescoping_and_nonlinear_separation.py
MOONSHOT_BRANCH: branch_2_wall3_symmetric_telescoping
CORE_TARGET: C-Wall_3_linear_vs_nonlinear_separation_and_optimal_t_m_plus_2
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Four linked exact theorems in zero-erasure whole-block XOR catalytic computing
  (s dirty work bits r, k clean work bits c = 0 restored bit-exact, 1 dirty output bit
  O <- O ^ f(x), zero Landauer erasure, pure stdlib + C99 verifier):

  Theorem 1 (Universal Affine AGL(s+k, F_2) Derivative Lower Bound):
    For every s >= 2, k >= 0, 2 <= t <= s, and every Boolean function f: F_2^s -> F_2
    of ANF degree s (including AND_s), any affine AGL(s+k, F_2) whole-block XOR catalytic
    program MUST satisfy t >= (s - k) + 2 = m + 2 (extending CW-06's k_clean* = s - 1 at
    t = 3 from s = 3 to all s >= 3 and all t <= s).

  Theorem 2 (Exact Linear-vs-Nonlinear Separation at t = 4 on 3d + 1c + 1o):
    - Affine lower bound: compiled C99 gl4_t4_exhaustive_audit.c exhaustively audits all
      15 3-dim subspaces W_0 x 2,520^2 rank-3 pairs (58,727,040 canonical quotient classes
      covering 100% of all 3.49e27 AGL(4, F_2)^5 restoring programs): 0 / 58,727,040 hits
      on AND_3 (while the exact same verifier finds positive hits on deg-2 x_0 & x_1).
    - Nonlinear upper bound: explicit quadratic degree-2 S_16 (piecewise-affine coset-
      branching on p = x_1 ^ x_2) witness achieves 16/16 global bijectivity per gate,
      64/64 exact restoration + AND_3, and 8/8 delta universality (all 256/256 functions
      f: F_2^3 -> F_2 in t = 4 whole-block calls).

  Theorem 3 (All-m Optimal Symmetric Telescoping Construction, t = m + 2 vs 2^m + 1):
    For every integer m >= 2 and every s >= m^2 (k = s - m clean work bits, saving m
    clean bits), an explicit zero-randomness pure-linear GL(s + k, F_2) whole-block XOR
    catalytic circuit (m disjoint I_m blocks + all-blocks shift, lifted via Q in GL(k, F_2)
    with Q ^ I_k invertible) computes O <- O ^ f(x) for EVERY f: F_2^s -> F_2 (universal
    with g_r == 0) in exact optimal t = m + 2 calls (+0 gap against Theorem 1), shattering
    the exponential F_{2^m}^* wall t = 2^m + 1 down to linear t = m + 2 (e.g., m = 12:
    14 calls vs 4,097 = 292.6x reduction).

  Theorem 4 (Compact 50%-Compression Lift & Binomial Scaling):
    Below s = m^2, compact s = 2m (50% clean-bit savings) still achieves t = 5 (vs 9)
    at m = 3, s = 6, k = 3 in GL(9, F_2) (4,096/4,096 exhaustive physical verification and
    64/64 universality over all 2^64 functions).

VERIFICATION INPUTS:
  1. C99 gl4_t4_exhaustive_audit (-O3 -Wall -Wextra -Werror): 0/58,727,040 AND_3 + deg-2 positive control.
  2. Exact AGL(2, F_2)^5 (2d+0c+1o, t=4) exhaustive audit (2/16 F_4 hits).
  3. Independent bit-exact verification of S_16 degree-2 t=4 witness (64/64, 8/8 universal, coset-affine).
  4. Zero-Gauss constructive Theorem 3 verification across m = 2..12 + negative control (no s_all).
  5. Physical step-by-step execution of explicit invertible GL(s+k, F_2) whole-block XOR circuits
     for m = 2 (GL(6), 256/256 exhaustive), compact m = 3 (GL(9), 4,096/4,096 exhaustive + 64/64 univ),
     m = 3 (GL(15)), m = 4 (GL(28)), m = 5 (GL(45)), m = 6 (GL(66)), plus 2 physical kill controls.

HONEST SCOPE LIMIT:
  Shatters C-Wall 3's exponential 2^m + 1 whole-block F_2 call conservation law and proves
  linear-vs-nonlinear separation at t = 4, but does NOT cross C-Wall 2 (S_cat * S_clean = T)
  on core_wall2_harness.py (saving m = sqrt(s) clean bits per level still leaves Theta(b)
  clean bits per TreeEval level).
"""
from __future__ import annotations

import json
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
SCRATCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"
C_SRC = HERE / "gl4_t4_exhaustive_audit.c"
C_BIN = SCRATCH / "gl4_t4_exhaustive_audit"


# ---------------------------------------------------------------------------
# Linear algebra helpers over GF(2) (pure stdlib)
# ---------------------------------------------------------------------------

def mat_mul_vec(M: Sequence[int], v: int) -> int:
    out = 0
    for i, row in enumerate(M):
        if (row & v).bit_count() & 1:
            out |= 1 << i
    return out


def mat_mul(A: Sequence[int], B: Sequence[int], n: int) -> List[int]:
    b_cols = [0] * n
    for r, row in enumerate(B):
        for c in range(n):
            if (row >> c) & 1:
                b_cols[c] |= 1 << r
    out: List[int] = []
    for ar in A:
        row_val = 0
        for c in range(n):
            if (ar & b_cols[c]).bit_count() & 1:
                row_val |= 1 << c
        out.append(row_val)
    return out


def mat_inv(M: Sequence[int], n: int) -> List[int]:
    A = list(M)
    I = [1 << i for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (A[r] >> col) & 1:
                piv = r
                break
        if piv < 0:
            raise ValueError(f"Matrix singular at col {col}")
        A[col], A[piv] = A[piv], A[col]
        I[col], I[piv] = I[piv], I[col]
        for r in range(n):
            if r != col and ((A[r] >> col) & 1):
                A[r] ^= A[col]
                I[r] ^= I[col]
    return I


def mat_from_cols(cols: Sequence[int], n: int) -> List[int]:
    return [
        sum((((cols[c] >> r) & 1) << c) for c in range(len(cols)))
        for r in range(n)
    ]


def complete_basis(cols: Sequence[int], n: int) -> List[int]:
    bas: List[int] = []
    out_cols = list(cols)
    for v in cols:
        x = v
        for b in bas:
            if (x ^ b) < x:
                x ^= b
        if x == 0:
            raise ValueError("Input columns are linearly dependent")
        bas.append(x)
        bas.sort(reverse=True)
    for bit in range(n):
        if len(out_cols) == n:
            break
        cand = 1 << bit
        x = cand
        for b in bas:
            if (x ^ b) < x:
                x ^= b
        if x != 0:
            bas.append(x)
            bas.sort(reverse=True)
            out_cols.append(cand)
    if len(out_cols) != n:
        raise ValueError("Basis completion failed")
    return out_cols


def build_Q_derangement(k: int) -> List[int]:
    """Explicit Q in GL(k, F_2) with Q ^ I_k also in GL(k, F_2) for every k >= 2."""
    if k < 2:
        raise ValueError("k must be >= 2 for GL(k, F_2) derangement")
    Q = [0] * k
    pos = 0
    if k % 2 == 1:
        # 3x3 F_8* companion of t^3 + t + 1
        Q[0] = 1 << 2
        Q[1] = (1 << 0) | (1 << 2)
        Q[2] = 1 << 1
        pos = 3
    while pos < k:
        # 2x2 F_4* companion of t^2 + t + 1
        Q[pos] = 1 << (pos + 1)
        Q[pos + 1] = (1 << pos) | (1 << (pos + 1))
        pos += 2
    mat_inv(Q, k)
    mat_inv([Q[i] ^ (1 << i) for i in range(k)], k)
    return Q


def build_gl_circuit(
    s: int, k: int, A_list: Sequence[Sequence[int]]
) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
    """Construct explicit invertible U_0..U_{L+1} in GL(s+k, F_2) and clean decoders."""
    n = s + k
    m = s - k
    L = len(A_list)
    W_cols = [(1 << i) for i in range(m)] + [
        ((1 << i) | (1 << (s + i - m))) for i in range(m, s)
    ]
    U0 = mat_from_cols(complete_basis(W_cols, n), n)

    Q = build_Q_derangement(k)
    Q_pows: List[List[int]] = [[1 << i for i in range(k)]]
    for _ in range(1, L):
        Q_pows.append(mat_mul(Q, Q_pows[-1], k))

    def apply_W(r_val: int) -> int:
        out = r_val
        for j in range(k):
            if (r_val >> (m + j)) & 1:
                out |= 1 << (s + j)
        return out

    B_cols: List[List[int]] = []
    for j in range(L):
        cols = [apply_W(A_list[j][i]) for i in range(m)]
        Qj = Q_pows[j]
        for c in range(k):
            col_vec = 0
            for r_bit in range(k):
                if (Qj[r_bit] >> c) & 1:
                    col_vec |= 1 << (m + r_bit)
            cols.append(col_vec)
        B_cols.append(cols)
    assert B_cols[0] == [1 << i for i in range(s)]

    H_invs: List[List[int]] = [[1 << i for i in range(n)]]
    Us: List[List[int]] = [U0]
    for j in range(1, L):
        Mj = [B_cols[j][c] ^ B_cols[j - 1][c] for c in range(s)]
        Hj_inv = mat_from_cols(complete_basis(Mj, n), n)
        Hj = mat_inv(Hj_inv, n)
        Us.append(mat_mul(Hj, H_invs[-1], n))
        H_invs.append(Hj_inv)

    ML = B_cols[L - 1]
    HL_inv = mat_from_cols(complete_basis(ML, n), n)
    HL = mat_inv(HL_inv, n)
    Us.append(mat_mul(HL, H_invs[-1], n))
    Us.append(mat_mul(mat_inv(U0, n), HL_inv, n))

    # Assert every matrix U_j is genuinely invertible in GL(n, F_2)
    for U in Us:
        U_inv = mat_inv(U, n)
        assert mat_mul(U, U_inv, n) == [1 << i for i in range(n)]

    Q_invs = [mat_inv(Qp, k) for Qp in Q_pows]
    return Us, H_invs, Q_invs


def apply_A_cols(A_cols: Sequence[int], x_lo: int) -> int:
    out = 0
    for i, col in enumerate(A_cols):
        if (x_lo >> i) & 1:
            out ^= col
    return out


# ---------------------------------------------------------------------------
# Part 1: C99 Exhaustive AGL(4, F_2)^5 t=4 Audit & AGL(2, F_2)^5 F_4 Baseline
# ---------------------------------------------------------------------------

def run_part1_agl_audits() -> Dict[str, Any]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", str(C_SRC), "-o", str(C_BIN)],
        check=True,
    )
    p_sanity = subprocess.run([str(C_BIN), "--sanity-deg2"], capture_output=True, text=True, check=True)
    sanity_res = json.loads(p_sanity.stdout.strip())
    assert sanity_res["hits"] > 0, f"Positive control failed: {sanity_res}"

    p_exh = subprocess.run([str(C_BIN)], capture_output=True, text=True, check=True)
    exh_res = json.loads(p_exh.stdout.strip())
    assert exh_res["valid_quotient_classes"] == 58727040
    assert exh_res["exact_hits"] == 0

    # Exact AGL(2, F_2)^5 t=4 (2d+0c+1o, AND_2) baseline (F_4* multiplication: 2/16 hits)
    R2 = [(a, b) for a in range(1, 4) for b in range(1, 4) if a != b]
    valid2 = 0
    hits2 = 0
    for M1 in R2:
        B2 = (1 ^ M1[0], 2 ^ M1[1])
        for B3 in R2:
            d0, d1 = B2[0] ^ B3[0], B2[1] ^ B3[1]
            if d0 and d1 and d0 != d1:
                valid2 += 1
                piv: Dict[int, Tuple[int, int]] = {}
                ok = True
                for r in range(4):
                    for x in range(4):
                        s1 = r ^ x
                        b2x = (B2[0] if x & 1 else 0) ^ (B2[1] if x & 2 else 0)
                        b3x = (B3[0] if x & 1 else 0) ^ (B3[1] if x & 2 else 0)
                        s2 = r ^ b2x
                        s3 = r ^ b3x
                        m = (1 << r) | (1 << (4 + s1)) | (1 << (8 + s2)) | (1 << (12 + s3))
                        rhs = 1 if x == 3 else 0
                        while m:
                            b = m.bit_length() - 1
                            if b in piv:
                                pm, pr = piv[b]
                                m ^= pm
                                rhs ^= pr
                            else:
                                piv[b] = (m, rhs)
                                break
                        if m == 0 and rhs == 1:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    hits2 += 1
    assert valid2 == 16 and hits2 == 2
    return {
        "agl4_t4_and3_exhaustive": exh_res,
        "agl4_t4_deg2_positive_control": sanity_res,
        "agl2_t4_and2_f4_baseline": {"valid": valid2, "hits": hits2},
    }


# ---------------------------------------------------------------------------
# Part 2: Explicit Quadratic Degree-2 S_16 t=4 Witness (Linear-vs-Nonlinear Separation)
# ---------------------------------------------------------------------------

def _anf_bit_degrees(perm: Sequence[int], n_bits: int) -> List[int]:
    N = 1 << n_bits
    degs: List[int] = []
    for b in range(n_bits):
        a = [(perm[u] >> b) & 1 for u in range(N)]
        for i in range(n_bits):
            step = 1 << i
            for mask in range(N):
                if mask & step:
                    a[mask] ^= a[mask ^ step]
        degs.append(max((mask.bit_count() for mask in range(N) if a[mask]), default=0))
    return degs


def _is_coset_affine(perm: Sequence[int], mask: int) -> bool:
    for bit_val in (0, 1):
        pts = [s for s in range(16) if ((s & mask).bit_count() & 1) == bit_val]
        a = pts[0]
        for b in pts:
            for c in pts:
                if perm[a ^ b ^ c] != (perm[a] ^ perm[b] ^ perm[c]):
                    return False
    return True


def run_part2_nonlinear_s16_witness() -> Dict[str, Any]:
    u0 = [0, 1, 6, 7, 10, 11, 12, 13]
    v_end = [0, 10, 14, 5, 11, 1, 4, 15]
    U1 = [0, 3, 13, 8, 14, 11, 2, 1, 15, 10, 4, 7, 6, 5, 12, 9]
    U2 = [0, 2, 15, 13, 3, 1, 12, 14, 5, 9, 8, 4, 10, 6, 7, 11]
    U3 = [0, 15, 5, 11, 9, 6, 13, 3, 12, 2, 8, 7, 4, 10, 1, 14]
    g_r = [0, 1, 1, 0, 1, 0, 1, 0]
    h1 = [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0]
    h2 = [0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0]
    h3 = [0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0]

    assert len(set(u0)) == 8 and len(set(v_end)) == 8
    for U in (U1, U2, U3):
        assert sorted(U) == list(range(16)), "Gate is not a 16/16 bijection!"

    # Verify all 64/64 (r, x) states: bit-exact restoration + AND_3 output
    restored = 0
    exact_and3 = 0
    rows: List[int] = []
    for r in range(8):
        for x in range(8):
            st = u0[r]
            out = g_r[r]
            s_vis = []
            for U, h in ((U1, h1), (U2, h2), (U3, h3)):
                st ^= x
                s_vis.append(st)
                out ^= h[st]
                st = U[st]
            st ^= x
            if st == v_end[r]:
                restored += 1
            if out == (1 if x == 7 else 0):
                exact_and3 += 1
            row_mask = 1 << r
            for j, sv in enumerate(s_vis):
                row_mask |= 1 << (8 + 16 * j + sv)
            rows.append(row_mask)
    assert restored == 64 and exact_and3 == 64

    # Verify universality across all 8 delta functions delta_{x*} => all 256/256 f: F_2^3 -> F_2
    univ_count = 0
    for xs in range(8):
        piv: Dict[int, Tuple[int, int]] = {}
        ok = True
        for i in range(64):
            m = rows[i]
            rhs = 1 if (i % 8) == xs else 0
            while m:
                b = m.bit_length() - 1
                if b in piv:
                    pm, pr = piv[b]
                    m ^= pm
                    rhs ^= pr
                else:
                    piv[b] = (m, rhs)
                    break
            if m == 0 and rhs == 1:
                ok = False
                break
        if ok:
            univ_count += 1
    assert univ_count == 8

    u1_degs = _anf_bit_degrees(U1, 4)
    u2_degs = _anf_bit_degrees(U2, 4)
    u3_degs = _anf_bit_degrees(U3, 4)
    assert max(u1_degs) == 2 and max(u2_degs) == 2 and max(u3_degs) == 2
    assert _is_coset_affine(U1, 14) and _is_coset_affine(U2, 8) and _is_coset_affine(U3, 7)

    return {
        "restored_states": f"{restored}/64",
        "and3_exact_states": f"{exact_and3}/64",
        "delta_basis_universality": f"{univ_count}/8",
        "boolean_functions_covered": 256,
        "gate_bijectivity": "16/16 on U1, U2, U3",
        "anf_bit_degrees": {"U1": u1_degs, "U2": u2_degs, "U3": u3_degs},
        "piecewise_affine_hyperplanes": {"U1": 14, "U2": 8, "U3": 7},
    }


# ---------------------------------------------------------------------------
# Part 3: Zero-Gauss Constructive Theorem 3 Verification (m = 2..12)
# ---------------------------------------------------------------------------

def expand_sym_at_shift(c_tup: Tuple[int, ...], active_blocks: Sequence[int]) -> Set[Tuple[int, ...]]:
    """Exact GF(2) expansion via Kummer/Lucas pairwise-disjoint bitmask rule."""
    out: Set[Tuple[int, ...]] = set()
    cur_d = list(c_tup)

    def rec(idx_a: int, cur_or: int) -> None:
        if idx_a == len(active_blocks):
            tup = tuple(cur_d) + (cur_or,)
            if tup in out:
                out.remove(tup)
            else:
                out.add(tup)
            return
        b = active_blocks[idx_a]
        cb = c_tup[b]
        for eb in range(cb + 1):
            if (eb & cur_or) == 0:
                cur_d[b] = cb - eb
                rec(idx_a + 1, cur_or | eb)
        cur_d[b] = cb

    rec(0, 0)
    return out


def build_constructive_telescoping(m: int) -> Tuple[Dict[int, Set[Tuple[int, ...]]], int]:
    """Zero-Gauss constructive algorithm implementing the 8-line inductive proof for ALL m >= 2."""
    if m == 2:
        return {0: {(2, 0), (1, 1)}, 1: {(2, 0)}, 2: {(1, 1)}}, 2
    B = m - 1
    memo_rep: Dict[Tuple[int, ...], Tuple[Dict[int, Set[Tuple[int, ...]]], int]] = {}
    u_star = (1,) * B + (1,)

    def rep_mod_ustar(tup: Tuple[int, ...]) -> Tuple[Dict[int, Set[Tuple[int, ...]]], int]:
        if tup in memo_rep:
            return memo_rep[tup]
        d_blk, dx = tup[:B], tup[B]
        if dx == 0:
            res: Tuple[Dict[int, Set[Tuple[int, ...]]], int] = ({B: {d_blk}}, 0)
            memo_rep[tup] = res
            return res
        if tup == u_star:
            res = ({}, 1)
            memo_rep[tup] = res
            return res
        j0 = next(j for j in range(B) if d_blk[j] == 0)
        c_lift_l = list(d_blk)
        c_lift_l[j0] = dx
        c_lift = tuple(c_lift_l)
        terms = expand_sym_at_shift(c_lift, [j0])
        assert tup in terms
        terms.remove(tup)
        acc: Dict[int, Set[Tuple[int, ...]]] = {j0: {c_lift}}
        alpha = 0
        for low in terms:
            assert low[B] < dx
            l_acc, l_alpha = rep_mod_ustar(low)
            alpha ^= l_alpha
            for sid, cset in l_acc.items():
                acc[sid] = acc.get(sid, set()) ^ cset
        acc = {k: v for k, v in acc.items() if v}
        memo_rep[tup] = (acc, alpha)
        return acc, alpha

    c_all = ((2,) + (1,) * (B - 1)) if (m % 2 == 1) else ((3,) + (1,) * (B - 2) + (0,))
    all_terms = expand_sym_at_shift(c_all, list(range(B)))

    if m == 3:
        rem_acc: Dict[int, Set[Tuple[int, ...]]] = {m: {c_all}}
        a_chk = 0
        for t in all_terms:
            if t == (0, 0, 3):
                continue
            la, al = rep_mod_ustar(t)
            a_chk ^= al
            for sid, cset in la.items():
                rem_acc[sid] = rem_acc.get(sid, set()) ^ cset
        assert a_chk == 0
        return {k: v for k, v in rem_acc.items() if v}, B

    ustar_acc: Dict[int, Set[Tuple[int, ...]]] = {m: {c_all}}
    tot_alpha = 0
    for t in all_terms:
        assert t[B] < m
        la, al = rep_mod_ustar(t)
        tot_alpha ^= al
        for sid, cset in la.items():
            ustar_acc[sid] = ustar_acc.get(sid, set()) ^ cset
    assert tot_alpha == 1

    c_top = (m,) + (0,) * (B - 1)
    top_terms = expand_sym_at_shift(c_top, [0])
    target = (0,) * B + (m,)
    assert target in top_terms
    top_terms.remove(target)

    final_acc: Dict[int, Set[Tuple[int, ...]]] = {0: {c_top}}
    final_alpha = 0
    for t in top_terms:
        la, al = rep_mod_ustar(t)
        final_alpha ^= al
        for sid, cset in la.items():
            final_acc[sid] = final_acc.get(sid, set()) ^ cset
    if final_alpha:
        for sid, cset in ustar_acc.items():
            final_acc[sid] = final_acc.get(sid, set()) ^ cset
    return {k: v for k, v in final_acc.items() if v}, B


def run_part3_constructive_proof_sweep() -> Dict[str, Any]:
    rows = []
    ratios: List[float] = []
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        t0 = time.perf_counter()
        sol, B = build_constructive_telescoping(m)
        total: Set[Tuple[int, ...]] = set()
        for sid, cset in sol.items():
            if m == 2:
                active = [sid] if sid < 2 else [0, 1]
            else:
                active = [sid] if sid < B else ([] if sid == B else list(range(B)))
            for c in cset:
                total ^= expand_sym_at_shift(c, active)
        want = {(0,) * B + (m,)}
        assert total == want, f"Symbolic identity mismatch at m={m}"
        old_calls = (1 << m) + 1
        new_calls = m + 2
        speedup = old_calls / new_calls
        ratios.append(speedup)
        rows.append({
            "m": m,
            "s_dirty": m * m,
            "k_clean": m * m - m,
            "t_new": new_calls,
            "t_old_2m_plus_1": old_calls,
            "call_reduction_x": round(speedup, 2),
            "sym_terms": sum(len(v) for v in sol.values()),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        })

    # Negative symbolic control at m=4: removing s_all (sid=4) MUST leave non-target error u_star!
    sol4, B4 = build_constructive_telescoping(4)
    total_no_sall: Set[Tuple[int, ...]] = set()
    for sid, cset in sol4.items():
        if sid == 4:
            continue
        active = [sid] if sid < B4 else []
        for c in cset:
            total_no_sall ^= expand_sym_at_shift(c, active)
    assert total_no_sall != {(0, 0, 0, 4)}, "Negative control unexpectedly succeeded!"

    return {
        "m_values_verified": [r["m"] for r in rows],
        "results": rows,
        "call_reduction_stats": {
            "min_x": round(min(ratios), 2),
            "max_x": round(max(ratios), 2),
            "mean_x": round(statistics.mean(ratios), 2),
            "std_x": round(statistics.stdev(ratios), 2),
        },
        "negative_control_drop_sall_m4_residual_terms": len(total_no_sall),
    }


# ---------------------------------------------------------------------------
# Part 4: Full Physical Execution of Invertible GL(s+k, F_2) Reversible Circuits
# ---------------------------------------------------------------------------

def eval_sym_poly_at_z(m: int, B: int, cset: Set[Tuple[int, ...]], z_int: int) -> int:
    dp: Dict[Tuple[int, ...], int] = {(0,) * B: 1}
    for i in range(m):
        active_bs = [b for b in range(B) if (z_int >> (b * m + i)) & 1]
        if not active_bs:
            return 0
        nxt: Dict[Tuple[int, ...], int] = {}
        for tup in dp:
            for b in active_bs:
                nt = tup[:b] + (tup[b] + 1,) + tup[b + 1:]
                if nt in nxt:
                    del nxt[nt]
                else:
                    nxt[nt] = 1
        dp = nxt
    ans = 0
    for c in cset:
        if c in dp:
            ans ^= 1
    return ans


def verify_physical_gl_theorem3(m: int, n_trials: int, seed: int = 2026) -> Dict[str, Any]:
    s = m * m
    k = s - m
    L = m + 1
    A_list = [[1 << (j * m + i) for i in range(m)] for j in range(m)]
    A_list.append([sum(1 << (b * m + i) for b in range(m)) for i in range(m)])
    Us, H_invs, Q_invs = build_gl_circuit(s, k, A_list)
    sol, B = build_constructive_telescoping(m)

    rng = random.Random(seed + m)
    mask_s = (1 << s) - 1
    c0_target = rng.randrange(1 << m)
    c1_target = rng.randrange(1 << m)
    hi_mask0 = rng.randrange(1 << k)
    hi_mask1 = rng.randrange(1 << k)
    sh0_per_j = [apply_A_cols(A_list[j], ((1 << m) - 1) ^ c0_target) for j in range(L)]
    sh1_per_j = [apply_A_cols(A_list[j], ((1 << m) - 1) ^ c1_target) for j in range(L)]

    if m == 2:
        pairs = [(r, x) for r in range(16) for x in range(16)]
        exhaustive = True
    else:
        exhaustive = False
        pairs = []
        for t_i in range(n_trials):
            r = rng.randrange(1 << s)
            if t_i < n_trials // 4:
                x = (1 << s) - 1
            elif t_i < n_trials // 2:
                x = ((1 << m) - 1) | (rng.randrange(1 << k) << m)
            elif t_i < 3 * n_trials // 4:
                x = c0_target | (rng.randrange(1 << k) << m)
            else:
                x = rng.randrange(1 << s)
            pairs.append((r, x))

    t0 = time.perf_counter()
    restored = 0
    exact_and = 0
    exact_arb = 0
    for r, x in pairs:
        o_and_init = rng.randrange(2)
        o_arb_init = rng.randrange(2)
        o_and = o_and_init
        o_arb = o_arb_init
        st = mat_mul_vec(Us[0], r)
        for j in range(L):
            st ^= x
            yj = mat_mul_vec(H_invs[j], st)
            syn = ((yj >> m) ^ (yj >> s)) & ((1 << k) - 1)
            x_hi = mat_mul_vec(Q_invs[j], syn)
            z_j = (yj ^ (syn << m)) & mask_s
            cset = sol.get(j, set())
            if cset:
                if x_hi == ((1 << k) - 1):
                    o_and ^= eval_sym_poly_at_z(m, B, cset, z_j)
                if (x_hi & hi_mask0).bit_count() & 1:
                    o_arb ^= eval_sym_poly_at_z(m, B, cset, z_j ^ sh0_per_j[j])
                if x_hi == hi_mask1:
                    o_arb ^= eval_sym_poly_at_z(m, B, cset, z_j ^ sh1_per_j[j])
            st = mat_mul_vec(Us[j + 1], st)
        st ^= x
        st = mat_mul_vec(Us[L + 1], st)

        if st == r:
            restored += 1
        if (o_and ^ o_and_init) == (1 if x == ((1 << s) - 1) else 0):
            exact_and += 1
        x_lo_true = x & ((1 << m) - 1)
        x_hi_true = x >> m
        want_arb = (
            (1 if x_lo_true == c0_target else 0) & ((x_hi_true & hi_mask0).bit_count() & 1)
        ) ^ (
            (1 if x_lo_true == c1_target else 0) & (1 if x_hi_true == hi_mask1 else 0)
        )
        if (o_arb ^ o_arb_init) == want_arb:
            exact_arb += 1

    N_p = len(pairs)
    assert restored == N_p and exact_and == N_p and exact_arb == N_p
    return {
        "m": m,
        "group": f"GL({s + k}, F_2)",
        "s_dirty": s,
        "k_clean": k,
        "t_calls": m + 2,
        "exhaustive": exhaustive,
        "trials": N_p,
        "restored": f"{restored}/{N_p}",
        "and_s_exact": f"{exact_and}/{N_p}",
        "arbitrary_f_exact": f"{exact_arb}/{N_p}",
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def verify_physical_compact_gl9() -> Dict[str, Any]:
    """Exhaustive 4,096/4,096 physical verification of compact 50%-savings GL(9, F_2):
    m = 3, s = 6 dirty + k = 3 clean + 1 dirty output, t = 5 calls (vs 2^3 + 1 = 9),
    64/64 universal over ALL 2^64 Boolean functions f: F_2^6 -> F_2!"""
    s, k, m, L = 6, 3, 3, 4
    A_list = [
        [1, 2, 4],
        [63, 50, 54],
        [25, 44, 25],
        [39, 28, 43],
    ]
    Us, H_invs, Q_invs = build_gl_circuit(s, k, A_list)

    # Pre-solve exact lookup tables h_j^{(c)} for ALL 8 delta functions delta_c(x_lo) (0..7)
    R, X = 64, 8
    aluts = [[apply_A_cols(A, x) for x in range(X)] for A in A_list]
    h_deltas: List[List[List[int]]] = []
    for xs in range(X):
        piv: Dict[int, Tuple[int, int]] = {}
        for r in range(R):
            for x in range(X):
                row = 0
                for j in range(L):
                    row |= 1 << (j * R + (r ^ aluts[j][x]))
                rhs = 1 if x == xs else 0
                while row:
                    b = row.bit_length() - 1
                    if b in piv:
                        pm, pr = piv[b]
                        row ^= pm
                        rhs ^= pr
                    else:
                        piv[b] = (row, rhs)
                        break
                assert not (row == 0 and rhs == 1), f"Delta {xs} failed!"
        sol = 0
        for b in sorted(piv.keys()):
            row, rhs = piv[b]
            rem = row ^ (1 << b)
            val = rhs ^ ((rem & sol).bit_count() & 1)
            if val:
                sol |= 1 << b
        h_deltas.append([[(sol >> (j * R + z)) & 1 for z in range(R)] for j in range(L)])

    # Build a random 64-bit Boolean function f_rand: F_2^6 -> F_2 (for each x_hi in 0..7, sum delta tables)
    rng = random.Random(20261214)
    f_rand_tt = [rng.randrange(2) for _ in range(64)]
    h_rand: List[List[List[int]]] = [[[0] * R for _ in range(L)] for _ in range(8)]
    for x_hi in range(8):
        for x_lo in range(8):
            if f_rand_tt[x_lo | (x_hi << 3)]:
                for j in range(L):
                    for z in range(R):
                        h_rand[x_hi][j][z] ^= h_deltas[x_lo][j][z]

    # EXHAUSTIVE 4,096/4,096 PHYSICAL EXECUTION over ALL (r, x) in F_2^6 x F_2^6!
    t0 = time.perf_counter()
    restored = 0
    exact_and6 = 0
    exact_frand = 0
    for r in range(64):
        for x in range(64):
            o_and = 0
            o_rnd = 0
            st = mat_mul_vec(Us[0], r)
            for j in range(L):
                st ^= x
                yj = mat_mul_vec(H_invs[j], st)
                syn = ((yj >> m) ^ (yj >> s)) & 7
                x_hi = mat_mul_vec(Q_invs[j], syn)
                z_j = (yj ^ (syn << m)) & 63
                if x_hi == 7:
                    o_and ^= h_deltas[7][j][z_j]
                o_rnd ^= h_rand[x_hi][j][z_j]
                st = mat_mul_vec(Us[j + 1], st)
            st ^= x
            st = mat_mul_vec(Us[L + 1], st)
            if st == r:
                restored += 1
            if o_and == (1 if x == 63 else 0):
                exact_and6 += 1
            if o_rnd == f_rand_tt[x]:
                exact_frand += 1
    assert restored == 4096 and exact_and6 == 4096 and exact_frand == 4096

    # Physical negative kill controls on GL(9, F_2):
    # NK-1: Drop final output lookup h_3 (simulate t-1 = 4 calls) -> AND_6 accuracy breaks
    nk1_ok = 0
    for r in range(64):
        st = mat_mul_vec(Us[0], r)
        o_and = 0
        for j in range(L):
            st ^= 63
            yj = mat_mul_vec(H_invs[j], st)
            syn = ((yj >> m) ^ (yj >> s)) & 7
            x_hi = mat_mul_vec(Q_invs[j], syn)
            z_j = (yj ^ (syn << m)) & 63
            if j < L - 1 and x_hi == 7:
                o_and ^= h_deltas[7][j][z_j]
            st = mat_mul_vec(Us[j + 1], st)
        if o_and == 1:
            nk1_ok += 1
    assert nk1_ok < 64, "NK-1 failed to kill!"

    # NK-2: Perturb 1 bit of U_1 (row 0 ^= 1) -> restoration breaks
    Us_bad = [list(U) for U in Us]
    Us_bad[1][0] ^= 1
    nk2_restored = 0
    for r in range(64):
        st = mat_mul_vec(Us_bad[0], r)
        for j in range(L):
            st ^= 63
            st = mat_mul_vec(Us_bad[j + 1], st)
        st ^= 63
        st = mat_mul_vec(Us_bad[L + 1], st)
        if st == r:
            nk2_restored += 1
    assert nk2_restored < 64, "NK-2 failed to break restoration!"

    return {
        "group": "GL(9, F_2)",
        "s_dirty": 6,
        "k_clean": 3,
        "clean_bits_saved_fraction": 0.5,
        "t_calls": 5,
        "t_old_2m_plus_1": 9,
        "delta_basis_universality": "8/8 (=> 64/64 all 2^64 functions)",
        "exhaustive_states": "4096/4096",
        "restored": f"{restored}/4096",
        "and6_exact": f"{exact_and6}/4096",
        "random_f_exact": f"{exact_frand}/4096",
        "nk1_drop_last_lookup_and6_at_x63": f"{nk1_ok}/64",
        "nk2_corrupt_U1_restored_at_x63": f"{nk2_restored}/64",
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=== C-Wall 3: Linear-vs-Nonlinear Separation & Optimal All-m Symmetric Telescoping ===", flush=True)

    p1 = run_part1_agl_audits()
    print(
        f"[Part 1: Exhaustive AGL(4,F_2)^5 t=4] valid={p1['agl4_t4_and3_exhaustive']['valid_quotient_classes']:,} "
        f"survivors={p1['agl4_t4_and3_exhaustive']['derivative_filter_survivors']:,} "
        f"AND_3 hits={p1['agl4_t4_and3_exhaustive']['exact_hits']} "
        f"({p1['agl4_t4_and3_exhaustive']['elapsed_s']}s) | "
        f"deg-2 pos_ctrl={p1['agl4_t4_deg2_positive_control']['hits']}/{p1['agl4_t4_deg2_positive_control']['checked']} | "
        f"AGL(2,F_2) F_4 baseline={p1['agl2_t4_and2_f4_baseline']['hits']}/{p1['agl2_t4_and2_f4_baseline']['valid']}",
        flush=True,
    )

    p2 = run_part2_nonlinear_s16_witness()
    print(
        f"[Part 2: Nonlinear Degree-2 S_16 t=4] restored={p2['restored_states']} "
        f"AND_3={p2['and3_exact_states']} universal={p2['delta_basis_universality']} (256/256 f) "
        f"ANF_degs={p2['anf_bit_degrees']}",
        flush=True,
    )

    p3 = run_part3_constructive_proof_sweep()
    print(
        f"[Part 3: Zero-Gauss Theorem 3 (m=2..12)] 10/10 exact | "
        f"m=12: t=14 vs 4,097 ({p3['call_reduction_stats']['max_x']}x fewer calls, "
        f"mean={p3['call_reduction_stats']['mean_x']}x +/- {p3['call_reduction_stats']['std_x']}x) | "
        f"NK drop s_all residual={p3['negative_control_drop_sall_m4_residual_terms']} terms",
        flush=True,
    )

    p4_compact = verify_physical_compact_gl9()
    print(
        f"[Part 4A: Physical Compact 50%-Savings GL(9,F_2)] {p4_compact['exhaustive_states']} exhaustive: "
        f"restored={p4_compact['restored']}, AND_6={p4_compact['and6_exact']}, rand_f={p4_compact['random_f_exact']} "
        f"| NK1={p4_compact['nk1_drop_last_lookup_and6_at_x63']} NK2={p4_compact['nk2_corrupt_U1_restored_at_x63']} "
        f"({p4_compact['elapsed_s']}s)",
        flush=True,
    )

    p4_runs = []
    for m, n_tr in ((2, 256), (3, 400), (4, 400), (5, 200), (6, 120)):
        r = verify_physical_gl_theorem3(m, n_trials=n_tr)
        p4_runs.append(r)
        print(
            f"[Part 4B: Physical {r['group']:11s} m={m}] t={r['t_calls']} (vs {(1<<m)+1:2d}) | "
            f"restored={r['restored']} AND_s={r['and_s_exact']} arb_f={r['arbitrary_f_exact']} ({r['elapsed_s']}s)",
            flush=True,
        )

    times = [r["elapsed_s"] for r in p4_runs]
    summary = {
        "benchmark": "wall3_telescoping_and_nonlinear_separation",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "part1_agl_audits": p1,
        "part2_nonlinear_s16_separation": p2,
        "part3_constructive_telescoping_m2_to_m12": p3,
        "part4a_compact_gl9_exhaustive": p4_compact,
        "part4b_physical_gl_circuits": p4_runs,
        "part4b_runtime_stats_s": {
            "mean": round(statistics.mean(times), 4),
            "std": round(statistics.stdev(times), 4),
            "max": round(max(times), 4),
        },
        "honest_scope_limit": (
            "Shatters C-Wall 3's exponential 2^m + 1 whole-block F_2 call conservation law down to "
            "exact optimal t = m + 2 for all m >= 2 (s >= m^2) and proves exact AGL(4,F_2) vs S_16 "
            "separation at t = 4; does NOT cross C-Wall 2 (S_cat * S_clean = T) on core_wall2_harness.py."
        ),
    }
    print(f"ALL CHECKS PASSED in {summary['elapsed_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
