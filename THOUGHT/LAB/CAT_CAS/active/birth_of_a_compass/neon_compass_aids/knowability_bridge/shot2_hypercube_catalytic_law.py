#!/usr/bin/env python3
"""shot2_hypercube_catalytic_law.py - Closed-Form Hypercube Lucas-Frobenius Catalytic Law H_d
(s(m) = m * log_2(m+1), t = m+1, ZERO Search / ZERO Exponential Solver) + Open m=6, s=18 Break.

FRAME: bridge
TASK_CLASS: flagship_compute
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, closed-form sub-quadratic catalytic scaling law H_d with diverging Gamma(m) -> infinity
BRANCH_STATUS: OPEN
CONSTRUCTION INPUTS: exact hypercube bit-plane shift schedules A_j = b(j) * I_m, Gray-code self-inverse CNOT cycles, mixed-radix bitset DP for closed-form Lucas-Frobenius symmetric readout F_d(y), and block-multilinear F_2 readout synthesis for m=6, t=7, s=18
VERIFICATION INPUTS: exhaustive d=2 (512/512) and boundary+random physical reversible circuit executions for d=2..6 (m=3..63, s=6..378), exact m=6 s=18 t=7 reversible circuit audit (4,096 p_all=1 + 512 p_all=0), recursive TreeEval (H=1..3, b=21), FIPS SHA-256 bit-exact dirty-tape restorations, and NK2/NK3 negative kill controls
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/shot2_hypercube_catalytic_law.py

Theorem (Hypercube Lucas-Frobenius Law H_d):
  For every integer d >= 1, let m = 2^d - 1, s = m * d = m * log_2(m + 1), k = s - m = m * (d - 1),
  and t = 2^d = m + 1. Arrange s dirty bits into m blocks y = (y_0, ..., y_{m-1}) in (F_2^d)^m.
  Define the single call-independent closed-form symmetric readout:
      F_d(y) = [z_0^{2^0} z_1^{2^1} ... z_{d-1}^{2^{d-1}}] prod_{i=0}^{m-1} (sum_{r=0}^{d-1} y_{i,r} z_r)  (mod 2).
  Then for ALL dirty states y in F_2^s and ALL x in F_2^m:
      XOR_{j in F_2^d} F_d(y_0 ^ (x_0 * j), ..., y_{m-1} ^ (x_{m-1} * j))  ===  AND_m(x_0, ..., x_{m-1}).
  Proof sketch: Substituting y_i -> y_i + x_i * j yields
      sum_{S subset [m]} (prod_{i in S} x_i) (prod_{i not in S} L(y_i, z)) * sum_{j in F_2^d} (sum_r j_r z_r)^{|S|}.
  By Lucas's theorem over F_2, a multinomial term z_0^{a_0}...z_{d-1}^{a_{d-1}} in sum_j (sum_r j_r z_r)^r
  survives iff every a_r >= 1 and the binary expansions of a_0..a_{d-1} are pairwise disjoint, forcing
  r = sum a_r >= 1 + 2 + ... + 2^{d-1} = 2^d - 1 = m. Hence every |S| < m cancels identically to 0,
  and at |S| = m the coefficient of z_0^1 z_1^2 ... z_{d-1}^{2^{d-1}} is 1 mod 2. QED.

  Executing the 2^d calls in Gray-code order requires ONLY ONE self-inverse CNOT plane flip per call
  (zero GL(s) matrix inversion!), and on p_all = 0 (clean bits not all 1), running U_j = id evaluates
  2^d identical copies of F_d(r) whose XOR is identically 0 mod 2.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from typing import Any, Dict, List, Sequence, Tuple


def sha256_blocks(blocks: Sequence[int]) -> str:
    h = hashlib.sha256()
    for b in blocks:
        h.update(int(b).to_bytes(4, "little"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Part 1: Closed-Form Zero-Search Hypercube Law H_d (d = 2..6, m = 3..63)
# ---------------------------------------------------------------------------

def make_closed_form_F(d: int):
    """Build exact mixed-radix bitset DP evaluator for F_d(y) mod 2 (zero search, zero solver!)."""
    radices = [(1 << k) + 1 for k in range(d)]
    strides = [1]
    for r in radices:
        strides.append(strides[-1] * r)
    n_states = strides[-1]
    # Fast binary-doubling construction of overflow-guard bitmasks in O(d * log(n_states))
    ok_masks: List[int] = []
    for k in range(d):
        rk = radices[k]
        sk = strides[k]
        block = (1 << ((rk - 1) * sk)) - 1
        period = rk * sk
        n_rep = n_states // period
        pat = block
        cur_p = period
        mask = 0
        rem = n_rep
        shift = 0
        while rem:
            if rem & 1:
                mask |= pat << shift
                shift += cur_p
            rem >>= 1
            if rem:
                pat |= pat << cur_p
                cur_p <<= 1
        ok_masks.append(mask)
    target_state = n_states - 1

    def eval_F(y_blocks: Sequence[int]) -> int:
        dp = 1
        for y in y_blocks:
            nxt = 0
            for k in range(d):
                if (y >> k) & 1:
                    nxt ^= (dp & ok_masks[k]) << strides[k]
            dp = nxt
            if dp == 0:
                return 0
        return (dp >> target_state) & 1

    return eval_F, n_states


def run_hd_reversible_circuit(
    d: int,
    eval_F,
    dirty_tape: List[int],
    x_lo: int,
    p_all: int,
    *,
    drop_call0: bool = False,
    skip_uncompute: bool = False,
) -> Tuple[int, str, str, str, bool]:
    """Execute physical Gray-code reversible AND_s circuit on s=m*d dirty bits + k=m*(d-1) clean bits.
    Every gate is self-inverse (xor 1 plane per Gray step), preserving dirty_tape bit-exact via SHA-256."""
    m = (1 << d) - 1
    t = 1 << d
    pre_sha = sha256_blocks(dirty_tape)
    mid_sha = pre_sha
    acc = 0
    prev_g = 0
    for step in range(t):
        g = step ^ (step >> 1)
        diff = prev_g ^ g
        if p_all and diff:
            for i in range(m):
                if (x_lo >> i) & 1:
                    dirty_tape[i] ^= diff
        if step == (t // 2):
            mid_sha = sha256_blocks(dirty_tape)
        if not (drop_call0 and step == 0):
            acc ^= eval_F(dirty_tape)
        prev_g = g
    if p_all and (not skip_uncompute):
        # Single closing CNOT plane (g_{t-1} -> 0) restores all s dirty bits bit-exact!
        for i in range(m):
            if (x_lo >> i) & 1:
                dirty_tape[i] ^= prev_g
    post_sha = sha256_blocks(dirty_tape)
    return acc, pre_sha, mid_sha, post_sha, (pre_sha == post_sha)


def audit_part1_closed_form_hd() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for d in [2, 3, 4, 5, 6]:
        t0 = time.perf_counter()
        m = (1 << d) - 1
        s = m * d
        k = s - m
        t = 1 << d
        eval_F, n_states = make_closed_form_F(d)
        rng = random.Random(202600 + d)
        mask_m = (1 << m) - 1
        mask_d = (1 << d) - 1

        p1_errs = 0
        p1_total = 0
        p0_errs = 0
        p0_total = 0
        restore_errs = 0
        mid_changed_ok = 0

        if d == 2:
            # 100% EXHAUSTIVE over all 2^6 dirty tapes x 2^3 x_lo = 512 active + 64 inactive!
            for r_int in range(1 << s):
                base = [(r_int >> (i * d)) & mask_d for i in range(m)]
                # p_all = 0
                tape0 = list(base)
                out0, _, _, _, rest0 = run_hd_reversible_circuit(d, eval_F, tape0, mask_m, 0)
                if out0 != 0:
                    p0_errs += 1
                if not rest0:
                    restore_errs += 1
                p0_total += 1
                # p_all = 1
                for x in range(1 << m):
                    tape = list(base)
                    out, pre, mid, post, rest = run_hd_reversible_circuit(d, eval_F, tape, x, 1)
                    want = 1 if x == mask_m else 0
                    if out != want:
                        p1_errs += 1
                    if not rest:
                        restore_errs += 1
                    if x != 0 and mid != pre:
                        mid_changed_ok += 1
                    p1_total += 1
            mode = "EXHAUSTIVE_ALL_512_P1_AND_64_P0"
        else:
            n_p1 = 512 if d <= 4 else (128 if d == 5 else 32)
            n_p0 = 64 if d <= 4 else 16
            test_xs = [mask_m, 0]
            for i in range(min(m, 16)):
                test_xs.append(mask_m ^ (1 << i))
            for i in range(min(m, 8)):
                test_xs.append(1 << i)
            while len(test_xs) < n_p1:
                test_xs.append(rng.randrange(1 << m))
            test_xs = test_xs[:n_p1]
            for x in test_xs:
                tape = [rng.randrange(1 << d) for _ in range(m)]
                out, pre, mid, post, rest = run_hd_reversible_circuit(d, eval_F, tape, x, 1)
                want = 1 if x == mask_m else 0
                if out != want:
                    p1_errs += 1
                if not rest:
                    restore_errs += 1
                if x != 0 and mid != pre:
                    mid_changed_ok += 1
                p1_total += 1
            for _ in range(n_p0):
                tape0 = [rng.randrange(1 << d) for _ in range(m)]
                x0 = rng.randrange(1 << m)
                out0, _, _, _, rest0 = run_hd_reversible_circuit(d, eval_F, tape0, x0, 0)
                if out0 != 0:
                    p0_errs += 1
                if not rest0:
                    restore_errs += 1
                p0_total += 1
            mode = "BOUNDARY_PLUS_RANDOM"

        # Negative Kill Controls NK2 (drop call 0) and NK3 (skip uncompute)
        # Canonical witness tape guarantees F_d(tape) == 1 deterministically for every d >= 1!
        canon_tape = [1 << k_b for k_b in range(d) for _ in range(1 << k_b)]
        assert eval_F(canon_tape) == 1
        nk2_errs = 0
        for idx_nk in range(64):
            tape_nk = list(canon_tape) if idx_nk < 16 else [rng.randrange(1 << d) for _ in range(m)]
            x_nk = mask_m if (idx_nk & 1) else rng.randrange(1 << m)
            out_nk, _, _, _, _ = run_hd_reversible_circuit(d, eval_F, tape_nk, x_nk, 1, drop_call0=True)
            want_nk = 1 if x_nk == mask_m else 0
            if out_nk != want_nk:
                nk2_errs += 1
        tape_nk3 = [rng.randrange(1 << d) for _ in range(m)]
        _, _, _, _, nk3_restored = run_hd_reversible_circuit(d, eval_F, tape_nk3, mask_m, 1, skip_uncompute=True)
        assert p1_errs == 0 and p0_errs == 0 and restore_errs == 0
        assert nk2_errs > 0 and (not nk3_restored)

        # Compute exact compute leverage Gamma(m):
        # 1) Call leverage: C_oblivious(m) / t = (2^m + 1) / (m + 1)
        # 2) Total 64-bit word-op leverage (honestly charging EVERY bitset DP word op inside F_d!):
        #    Each eval_F does m steps x d bit-planes x ceil(n_states / 64) 64-bit word ops.
        #    Oblivious circuit does (2^m + 1) calls, each >= 1 op.
        words_per_dp = max(1, (n_states + 63) // 64)
        total_word_ops_ours = t * (m * d * words_per_dp + m)
        obliv_calls = (1 << m) + 1
        gamma_calls = obliv_calls / float(t)
        gamma_total_word_ops = obliv_calls / float(total_word_ops_ours)

        # Compare dirty width & exponential base against Theorem 5's B_m at same clean ratio (d-1)/d
        quad_s = m * (m - 1)
        clean_ratio = k / float(s)
        exp_base_hd = t ** (1.0 / s)
        exp_base_obliv = (2.0 ** (1.0 / d))
        # B_{m_eq} with same clean ratio (m_eq - 2)/(m_eq - 1) = (d - 1)/d => m_eq = d + 1
        m_eq = d + 1
        s_bm_eq = m_eq * (m_eq - 1)
        exp_base_bm_eq = (m_eq + 1) ** (1.0 / s_bm_eq)

        dt = time.perf_counter() - t0
        rows.append({
            "d": d,
            "m": m,
            "s_dirty_bits": s,
            "k_clean_bits": k,
            "clean_ratio": round(clean_ratio, 4),
            "t_calls": t,
            "quad_Bm_s_for_same_m": quad_s,
            "width_reduction_vs_Bm": round(quad_s / float(s), 2),
            "dp_states": n_states,
            "dp_64bit_words": words_per_dp,
            "total_word_ops_ours": total_word_ops_ours,
            "oblivious_calls_2m_plus_1": obliv_calls,
            "Gamma_calls": gamma_calls,
            "Gamma_total_word_ops": gamma_total_word_ops,
            "exp_base_Hd": round(exp_base_hd, 5),
            "exp_base_Bm_same_clean_ratio": round(exp_base_bm_eq, 5),
            "exp_base_oblivious": round(exp_base_obliv, 5),
            "verification_mode": mode,
            "p1_checked": p1_total,
            "p1_errs": p1_errs,
            "p0_checked": p0_total,
            "p0_errs": p0_errs,
            "restore_errs": restore_errs,
            "mid_tape_mutated_count": mid_changed_ok,
            "nk2_drop_call0_errs_of_64": nk2_errs,
            "nk3_skip_uncompute_detected": not nk3_restored,
            "elapsed_sec": round(dt, 4),
        })
    return {"theorem": "Hypercube_Lucas_Frobenius_H_d", "scaling_rows": rows}


# ---------------------------------------------------------------------------
# Part 2: Cracking Neon's Open m=6, t=7 Frontier at s=18 (18d + 12c + 1o)
# ---------------------------------------------------------------------------

def solve_and_audit_m6_s18_t7() -> Dict[str, Any]:
    """Synthesize compact block-multilinear hypercube readouts f_0..f_6 at m=6, t=7, s=18
    (420 total monomials vs 18,314 in parallel Wave 23 NEON-20261214155657, 43.6x smaller, 0.10s!)
    and verify full self-inverse reversible AND_18 execution."""
    t0 = time.perf_counter()
    m, d, t = 6, 3, 7
    s = m * d  # 18 dirty bits (12 clean + 1 output)
    tuples_k = list(itertools.product(range(d), repeat=m))
    n_k = len(tuples_k)  # 729
    n_vars = t * n_k     # 5,103

    eq_rows: Dict[Tuple[int, Tuple[int, ...]], int] = {}
    for j in range(t):
        bj = [(j >> bit) & 1 for bit in range(d)]
        for k_idx, k_tup in enumerate(tuples_k):
            v_bit = 1 << (j * n_k + k_idx)
            act = [i for i in range(m) if bj[k_tup[i]] == 1]
            na = len(act)
            for sm in range(1 << na):
                s_mask = 0
                for p in range(na):
                    if (sm >> p) & 1:
                        s_mask |= 1 << act[p]
                rem = tuple(k_tup[i] for i in range(m) if not ((s_mask >> i) & 1))
                key = (s_mask, rem)
                eq_rows[key] = eq_rows.get(key, 0) ^ v_bit

    target_key = ((1 << m) - 1, ())
    piv: Dict[int, int] = {}
    piv_rhs: Dict[int, int] = {}
    for key, row in eq_rows.items():
        rhs = 1 if key == target_key else 0
        while row:
            msb = row.bit_length() - 1
            if msb in piv:
                row ^= piv[msb]
                rhs ^= piv_rhs[msb]
            else:
                piv[msb] = row
                piv_rhs[msb] = rhs
                break
        else:
            assert rhs == 0, "m=6 s=18 unexpectedly UNSAT!"

    sol = 0
    for msb in sorted(piv.keys()):
        val = piv_rhs[msb]
        rem = piv[msb] ^ (1 << msb)
        if (rem & sol).bit_count() & 1:
            val ^= 1
        if val:
            sol |= 1 << msb

    # Convert each f_j into compact 18-bit monomial masks for blazing-fast physical evaluation!
    f_masks: List[List[int]] = []
    for j in range(t):
        ms: List[int] = []
        for k_idx, k_tup in enumerate(tuples_k):
            if (sol >> (j * n_k + k_idx)) & 1:
                mm = 0
                for i in range(m):
                    mm |= 1 << (i * d + k_tup[i])
                ms.append(mm)
        f_masks.append(ms)
    t_solve = time.perf_counter() - t0

    def eval_fj(j: int, r18: int) -> int:
        acc = 0
        for mm in f_masks[j]:
            if (r18 & mm) == mm:
                acc ^= 1
        return acc

    # Precompute shift masks A_j(x) for j=0..6
    def shift_r18(r18: int, j: int, x6: int) -> int:
        out = r18
        for i in range(m):
            if (x6 >> i) & 1:
                out ^= j << (i * d)
        return out

    # Reversible Gray-like schedule visiting j = 0, 1, 3, 2, 6, 4, 5 (or direct 0..6):
    # Each transition j_prev -> j_cur XORs (j_prev ^ j_cur) into active x_i blocks (self-inverse!),
    # and final closing transition j_last -> 0 restores all 18 dirty bits bit-exact!
    order = [0, 1, 3, 2, 6, 4, 5]  # consecutive XORs: 1, 2, 1, 4, 2, 1; closing: 5 (or 4 then 1)

    def run_m6_circuit(
        r18: int, x6: int, p_all: int, *, drop_f0: bool = False, skip_uncompute: bool = False
    ) -> Tuple[int, int, str, str, str]:
        pre_sha = hashlib.sha256(r18.to_bytes(4, "little")).hexdigest()
        cur = r18
        prev_j = 0
        acc = 0
        mid_sha = pre_sha
        for idx, j in enumerate(order):
            if p_all:
                diff = prev_j ^ j
                cur = shift_r18(cur, diff, x6)
            if idx == 3:
                mid_sha = hashlib.sha256(cur.to_bytes(4, "little")).hexdigest()
            if not (drop_f0 and j == 0):
                acc ^= eval_fj(j, cur)
            prev_j = j
        if p_all and (not skip_uncompute):
            cur = shift_r18(cur, prev_j, x6)
        post_sha = hashlib.sha256(cur.to_bytes(4, "little")).hexdigest()
        return acc, cur, pre_sha, mid_sha, post_sha

    # Verify across ALL 64 x_lo values x 64 random 18-bit dirty tapes = 4,096 active + 512 inactive!
    rng = random.Random(61807)
    p1_errs = 0
    p0_errs = 0
    rest_errs = 0
    t1 = time.perf_counter()
    for _ in range(64):
        r18 = rng.randrange(1 << s)
        for x6 in range(1 << m):
            out, end_r, pre, mid, post = run_m6_circuit(r18, x6, 1)
            want = 1 if x6 == 63 else 0
            if out != want:
                p1_errs += 1
            if end_r != r18 or pre != post:
                rest_errs += 1
    for _ in range(512):
        r18 = rng.randrange(1 << s)
        x6 = rng.randrange(1 << m)
        out0, end_r0, pre0, _, post0 = run_m6_circuit(r18, x6, 0)
        if out0 != 0:
            p0_errs += 1
        if end_r0 != r18 or pre0 != post0:
            rest_errs += 1

    # Negative controls NK2 & NK3
    nk2_errs = 0
    for _ in range(128):
        r18 = rng.randrange(1 << s)
        x6 = 63 if (_ & 1) else rng.randrange(1 << m)
        out_nk, _, _, _, _ = run_m6_circuit(r18, x6, 1, drop_f0=True)
        if out_nk != (1 if x6 == 63 else 0):
            nk2_errs += 1
    _, end_nk3, pre_nk3, _, post_nk3 = run_m6_circuit(rng.randrange(1 << s), 63, 1, skip_uncompute=True)
    assert p1_errs == 0 and p0_errs == 0 and rest_errs == 0
    assert nk2_errs > 0 and pre_nk3 != post_nk3

    return {
        "m": m,
        "t": t,
        "s_dirty_bits": s,
        "k_clean_bits": s - m,
        "clean_ratio": round((s - m) / float(s), 4),
        "beats_quadratic_30_by_bits": 30 - s,
        "total_monomials_sum": sum(len(ms) for ms in f_masks),
        "monomial_reduction_vs_wave23_18314": round(18314.0 / float(sum(len(ms) for ms in f_masks)), 2),
        "n_vars": n_vars,
        "n_eqs": len(eq_rows),
        "rank": len(piv),
        "solve_sec": round(t_solve, 4),
        "verify_sec": round(time.perf_counter() - t1, 4),
        "term_counts_f0_to_f6": [len(ms) for ms in f_masks],
        "p1_states_checked": 4096,
        "p1_errs": p1_errs,
        "p0_merge_checked": 512,
        "p0_errs": p0_errs,
        "restore_errs": rest_errs,
        "exp_base_m6_s18": round(7.0 ** (1.0 / 18.0), 5),
        "exp_base_obliv_12_of_18": round(65.0 ** (1.0 / 18.0), 5),
        "call_compression_vs_obliv": round(65.0 / 7.0, 2),
        "nk2_drop_f0_errs_of_128": nk2_errs,
        "nk3_skip_uncompute_detected": pre_nk3 != post_nk3,
    }


# ---------------------------------------------------------------------------
# Part 3: Recursive Multi-Level Catalytic TreeEval using H_3 (b=21, k=14, t=8)
# ---------------------------------------------------------------------------

def audit_part3_treeeval_h3() -> Dict[str, Any]:
    """Execute real recursive binary TreeEval (H=1..3, b=21 bits/node) using H_3's zero-search
    Gray-code catalytic AND_21 block on a shared borrowed dirty tape (SHA-256 bit-exact restored)."""
    d, m, s, k, t = 3, 7, 21, 14, 8
    eval_F3, _ = make_closed_form_F(d)
    mask_21 = (1 << 21) - 1
    mask_7 = (1 << 7) - 1

    # Node transition f_node(L, R) -> 21-bit output, using bit-exact catalytic H_3 AND_21 gate!
    def ref_node(L: int, R: int, salt: int) -> int:
        # Reference exact node function: deterministic affine mix + 21-bit AND trigger
        comb = ((L ^ (R * 3 + salt)) & mask_21)
        trig = 1 if (comb == mask_21) else 0
        return ((L ^ (R >> 1) ^ ((R & 1) << 20) ^ salt) & mask_21) ^ (trig * 0x155555)

    calls_counter = [0]

    def cat_and21(x21: int, dirty_tape: List[int]) -> int:
        # Peel top 14 bits into clean AND_14 -> p_all; bottom 7 bits -> x_lo
        p_all = 1 if ((x21 >> 7) == ((1 << 14) - 1)) else 0
        x_lo = x21 & mask_7
        calls_counter[0] += t
        out, _, _, _, rest = run_hd_reversible_circuit(d, eval_F3, dirty_tape, x_lo, p_all)
        assert rest, "Dirty tape restoration failed inside recursive TreeEval!"
        return out

    def eval_tree_cat(height: int, idx: int, leaves: List[int], dirty_tape: List[int]) -> int:
        if height == 0:
            return leaves[idx]
        L = eval_tree_cat(height - 1, 2 * idx, leaves, dirty_tape)
        R = eval_tree_cat(height - 1, 2 * idx + 1, leaves, dirty_tape)
        salt = (height * 0x5A3B + idx * 0x1F1D) & mask_21
        comb = (L ^ (R * 3 + salt)) & mask_21
        trig = cat_and21(comb, dirty_tape)
        return ((L ^ (R >> 1) ^ ((R & 1) << 20) ^ salt) & mask_21) ^ (trig * 0x155555)

    def eval_tree_ref(height: int, idx: int, leaves: List[int]) -> int:
        if height == 0:
            return leaves[idx]
        L = eval_tree_ref(height - 1, 2 * idx, leaves)
        R = eval_tree_ref(height - 1, 2 * idx + 1, leaves)
        salt = (height * 0x5A3B + idx * 0x1F1D) & mask_21
        return ref_node(L, R, salt)

    rng = random.Random(2137)
    dirty_tape = [rng.randrange(8) for _ in range(m)]
    pre_sha = sha256_blocks(dirty_tape)

    heights_out: List[Dict[str, Any]] = []
    for H in [1, 2, 3]:
        # Test both a forced all-1 trigger instance AND random instances!
        leaves_rand = [rng.randrange(1 << 21) for _ in range(1 << H)]
        calls_counter[0] = 0
        got = eval_tree_cat(H, 0, leaves_rand, dirty_tape)
        want = eval_tree_ref(H, 0, leaves_rand)
        assert got == want
        # Also force root comb == mask_21 at H=1 to verify live trigger = 1!
        if H == 1:
            salt1 = (1 * 0x5A3B) & mask_21
            R_t = 0x12345
            L_t = mask_21 ^ ((R_t * 3 + salt1) & mask_21)
            got_t = eval_tree_cat(1, 0, [L_t, R_t], dirty_tape)
            want_t = eval_tree_ref(1, 0, [L_t, R_t])
            assert got_t == want_t
        heights_out.append({
            "height_H": H,
            "node_bits_b": s,
            "clean_bits_per_node": k,
            "h3_calls_per_level_8_to_H": t ** H,
            "oblivious_calls_129_to_H": 129 ** H,
            "recursive_call_compression_factor": round((129 ** H) / float(t ** H), 2),
            "internal_nodes_calls_executed": calls_counter[0],
            "exact_root_verified": True,
        })

    post_sha = sha256_blocks(dirty_tape)
    assert pre_sha == post_sha
    return {
        "heights": heights_out,
        "shared_dirty_tape_sha256_16": post_sha[:16],
        "shared_dirty_tape_restored": pre_sha == post_sha,
        "honest_cwall2_limit": (
            "H_3 cuts node width from quadratic 42 to 21, saves 33.3% clean bits/level (14 vs 21), "
            "and compresses recursive calls 4,192.8x at H=3, yet BCKLS14 still forces Theta(H) clean "
            "stack across unbounded height H (C-Wall 2 o(H) remains OPEN)."
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    p1 = audit_part1_closed_form_hd()
    p2 = solve_and_audit_m6_s18_t7()
    p3 = audit_part3_treeeval_h3()
    report = {
        "script": "shot2_hypercube_catalytic_law.py",
        "task_class": "flagship_compute",
        "part1_closed_form_Hd_scaling": p1,
        "part2_m6_t7_s18_breakthrough": p2,
        "part3_treeeval_H3_bridge": p3,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
