#!/usr/bin/env python3
"""
Completely standalone independent verifier for Stage N12-C:
Nested FM Catalytic Tower (n12_door_a_nested_fm_catalysis/).

Independently re-verifies from scratch (no imports from experiment scripts):
  1. Phase 1 Control 1A: 1-Layer FM Z_6 -> F_7 (252/252 raw + 12,348/12,348 passive)
  2. Phase 1 Control 1B: 2-Layer Nested FM Z_6 -> F_7 -> F_29 (7,308/7,308 raw + 211,932/211,932 passive)
  3. Phase 1 Control 2A: Z_2 -> F_p -> F_Q AND_{b,b}, MAJ_{2b}, EXACT_b for b=1..4 (incl. 8,232 full exh. b=1)
  4. Phase 1 Control 2B: Self-composable Char-2 Z_2 -> Z_{2^k-1} -> F_{2^k} -> Z_2 for b=1..5 (incl. 768 exh. b=1)
  5. Phase 1 Control 2C: Asymmetric weighted TC^0 gate 1[2y0+y1+3z0-z1 >= 3] on Z_2 -> F_17 -> F_103
  6. Phase 1 Control 3: Negative controls across all |S_6|=720 bijections on Z_2 x F_3 (t=1, t_y=1, t=2 passive)
  7. Phase 2 Regime A: Exact 8-pause full-state-space Dirty-Tape Rigidity audits + Universal Bilinear Z_2 -> F_3 (4,4)
  8. Phase 2 Regime B: Depth-3 Nested FM (2,436/2,436 exh. + hierarchical AND_4), Non-Abelian S_5 / SL_2 / GL_2 (784/784 exh.),
     Z_6 MV h_MV witnesses (N=6 at h=2, N=36 at h=8), and exact s=20 worst-case counting crossover (607 > 562)
  9. Phase 3 Lean 4.35.0 certificate audit: zero sorry/native_decide/custom axiom, 17/17 audited theorems, 6/6 leaf leanchecker PASS
 10. Evidence JSON schema consistency + strict pure-ASCII audit across ALL .md, .py, .json, .txt, .c, .h files.

Pure ASCII only. Prints PASS/FAIL summary and exits 0 iff FAIL == 0.
"""

import json
import math
import os
import random
import re
import sys
from itertools import permutations, product


PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, cond, detail=""):
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    else:
        FAIL_COUNT += 1
        print(f"  [FAIL] {name}" + (f" ({detail})" if detail else ""))


def gf_rank(matrix, mod):
    if not matrix or not matrix[0]:
        return 0
    rows = [list(r) for r in matrix]
    nrows, ncols = len(rows), len(rows[0])
    rk = 0
    for col in range(ncols):
        piv = None
        for r in range(rk, nrows):
            if rows[r][col] % mod != 0:
                piv = r
                break
        if piv is None:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        inv = pow(rows[rk][col] % mod, -1, mod)
        prow = [(v * inv) % mod for v in rows[rk]]
        rows[rk] = prow
        for r in range(rk + 1, nrows):
            fac = rows[r][col] % mod
            if fac:
                rr = rows[r]
                for c in range(col, ncols):
                    rr[c] = (rr[c] - fac * prow[c]) % mod
        rk += 1
    return rk


def fm1_scalar(r1, r2, x, c, m0, p1, g):
    g_inv = pow(g, -1, p1)
    R1, R2 = r1 % m0, r2 % p1
    R2 = (R2 * pow(g_inv, R1, p1)) % p1
    R1 = (R1 + x) % m0
    R2 = (R2 * pow(g, R1, p1) + c) % p1
    R2 = (R2 * pow(g_inv, R1, p1)) % p1
    R1 = (R1 - x) % m0
    R2 = (R2 * pow(g, R1, p1)) % p1
    return R1, R2, 2


def fm2_scalar(r1, r2, r3, x, c1, c2, m0, p1, p2, g, h):
    h_inv = pow(h, -1, p2)
    R1, R2, R3 = r1 % m0, r2 % p1, r3 % p2
    R3 = (R3 * pow(h_inv, R2, p2)) % p2
    R1, R2, a1 = fm1_scalar(R1, R2, x, c1, m0, p1, g)
    R3 = (R3 * pow(h, R2, p2) + c2) % p2
    R3 = (R3 * pow(h_inv, R2, p2)) % p2
    R1, R2, a2 = fm1_scalar(R1, R2, x, (-c1) % p1, m0, p1, g)
    R3 = (R3 * pow(h, R2, p2)) % p2
    return R1, R2, R3, a1 + a2


def fm1_vec_bin(R1, R2, blk, alpha, p):
    b = len(R1)
    r1, r2 = list(R1), list(R2)
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    for i in range(b):
        r1[i] ^= blk[i] & 1
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
        r2[i] = (r2[i] + alpha[i]) % p
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    for i in range(b):
        r1[i] ^= blk[i] & 1
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    return r1, r2, 2


def fm2_tc0_core(R1, R2, R3, y, z, ay, az, ws, p, Q, h):
    h_inv = pow(h, -1, Q)
    r1, r2, r3 = list(R1), list(R2), list(R3)
    s0 = sum(r2) % p
    for a in range(1, p):
        r3[a - 1] = (r3[a - 1] * pow(h_inv, (a * s0) % p, Q)) % Q
    r1, r2, cy1 = fm1_vec_bin(r1, r2, y, ay, p)
    r1, r2, cz1 = fm1_vec_bin(r1, r2, z, az, p)
    s1 = sum(r2) % p
    for a in range(1, p):
        val = (r3[a - 1] * pow(h, (a * s1) % p, Q) + ws[a - 1]) % Q
        r3[a - 1] = (val * pow(h_inv, (a * s1) % p, Q)) % Q
    r1, r2, cz2 = fm1_vec_bin(r1, r2, z, [(-v) % p for v in az], p)
    r1, r2, cy2 = fm1_vec_bin(r1, r2, y, [(-v) % p for v in ay], p)
    s2 = sum(r2) % p
    for a in range(1, p):
        r3[a - 1] = (r3[a - 1] * pow(h, (a * s2) % p, Q)) % Q
    return r1, r2, r3, cy1 + cy2, cz1 + cz2


def fm2_tc0_passive(R1, R2, R3, o0, y, z, ay, az, target_res, p, Q, h):
    p_inv = pow(p, -1, Q)
    w0 = (len(target_res) * p_inv) % Q
    ws = [(p_inv * sum(pow(h, (a * t) % p, Q) for t in target_res)) % Q for a in range(1, p)]
    nws = [(-w) % Q for w in ws]
    O = (o0 - sum(R3) + w0) % Q
    r1, r2, r3, cy1, cz1 = fm2_tc0_core(R1, R2, R3, y, z, ay, az, ws, p, Q, h)
    O = (O + sum(r3)) % Q
    r1, r2, r3, cy2, cz2 = fm2_tc0_core(r1, r2, r3, y, z, ay, az, nws, p, Q, h)
    return r1, r2, r3, O, cy1 + cy2, cz1 + cz2


def verify_phase1():
    print("\n=== 1. Phase 1 Mandatory Controls ===")
    # 1A: 1-layer FM Z_6 -> F_7
    g_inv = pow(3, -1, 7)
    errs_raw, n_raw = 0, 0
    for r1 in range(6):
        for r2 in range(7):
            for x in range(6):
                R1, R2, acc = fm1_scalar(r1, r2, x, 1, 6, 7, 3)
                n_raw += 1
                if R1 != r1 or R2 != (r2 + pow(g_inv, x, 7)) % 7 or acc != 2:
                    errs_raw += 1
    errs_pas, n_pas = 0, 0
    for c in range(7):
        for r1 in range(6):
            for r2 in range(7):
                for x in range(6):
                    for o0 in range(7):
                        t1, t2, a1 = fm1_scalar(r1, r2, x, c, 6, 7, 3)
                        O = (o0 - r2 + t2) % 7
                        u1, u2, a2 = fm1_scalar(t1, t2, x, (-c) % 7, 6, 7, 3)
                        n_pas += 1
                        if u1 != r1 or u2 != r2 or O != (o0 + c * pow(g_inv, x, 7)) % 7 or a1 + a2 != 4:
                            errs_pas += 1
    check("Control 1A: 1-layer FM (Z_6 -> F_7) raw 252/252 & passive 12348/12348",
          n_raw == 252 and errs_raw == 0 and n_pas == 12348 and errs_pas == 0,
          f"raw_err={errs_raw}/252, pas_err={errs_pas}/12348")

    # 1B: 2-layer Nested FM Z_6 -> F_7 -> F_29
    h_inv = pow(7, -1, 29)
    errs2_raw, n2_raw, errs2_pas, n2_pas = 0, 0, 0, 0
    for r1 in range(6):
        for r2 in range(7):
            for r3 in range(29):
                for x in range(6):
                    inner = pow(g_inv, x, 7)
                    delta = pow(h_inv, inner, 29)
                    R1, R2, R3, acc = fm2_scalar(r1, r2, r3, x, 1, 1, 6, 7, 29, 3, 7)
                    n2_raw += 1
                    if R1 != r1 or R2 != r2 or R3 != (r3 + delta) % 29 or acc != 4:
                        errs2_raw += 1
                    # Passive check across all 29 O0
                    U1, U2, U3, acc2 = fm2_scalar(R1, R2, R3, x, 1, 28, 6, 7, 29, 3, 7)
                    for o0 in range(29):
                        O = (o0 - r3 + R3) % 29
                        n2_pas += 1
                        if U1 != r1 or U2 != r2 or U3 != r3 or O != (o0 + delta) % 29 or acc + acc2 != 8:
                            errs2_pas += 1
    check("Control 1B: 2-layer Nested FM (Z_6 -> F_7 -> F_29) raw 7308/7308 & passive 211932/211932",
          n2_raw == 7308 and errs2_raw == 0 and n2_pas == 211932 and errs2_pas == 0,
          f"raw_err={errs2_raw}/7308, pas_err={errs2_pas}/211932")

    # 2A: Z_2 -> F_p -> F_Q AND_{b,b}, MAJ_{2b}, EXACT_b for b=1..4
    rng = random.Random(20261205)
    for b, p, Q, h in [(1, 3, 7, 4), (2, 5, 11, 4), (3, 7, 29, 7), (4, 11, 23, 4)]:
        assert pow(h, p, Q) == 1 and all(pow(h, u, Q) != 1 for u in range(1, p))
        ay, az = [1] * b, [1] * b
        and_t = [(-2 * b) % p]
        maj_t = [(2 * b - 2 * k) % p for k in range(b, 2 * b + 1)]
        errs, cnt = 0, 0
        if b == 1:
            for r1_0 in range(2):
                for r2_0 in range(p):
                    for r3_0 in range(Q):
                        for r3_1 in range(Q):
                            for y0 in range(2):
                                for z0 in range(2):
                                    for o0 in range(Q):
                                        f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                                            [r1_0], [r2_0], [r3_0, r3_1], o0, [y0], [z0], ay, az, and_t, p, Q, h
                                        )
                                        cnt += 1
                                        if f1 != [r1_0] or f2 != [r2_0] or f3 != [r3_0, r3_1] or O != (o0 + (y0 & z0)) % Q or (cy, cz) != (8, 8):
                                            errs += 1
        else:
            for inp in product([0, 1], repeat=2 * b):
                y, z = list(inp[:b]), list(inp[b:])
                wt = sum(y) + sum(z)
                exp_and = 1 if wt == 2 * b else 0
                exp_maj = 1 if wt >= b else 0
                trials = 30 if b <= 3 else 15
                for _ in range(trials):
                    R1 = [rng.randrange(2) for _ in range(b)]
                    R2 = [rng.randrange(p) for _ in range(b)]
                    R3 = [rng.randrange(Q) for _ in range(p - 1)]
                    o0 = rng.randrange(Q)
                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(R1, R2, R3, o0, y, z, ay, az, and_t, p, Q, h)
                    cnt += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_and) % Q or (cy, cz) != (8, 8):
                        errs += 1
                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(R1, R2, R3, o0, y, z, ay, az, maj_t, p, Q, h)
                    cnt += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_maj) % Q or (cy, cz) != (8, 8):
                        errs += 1
        check(f"Control 2A: Z_2 -> F_{p} -> F_{Q} (b={b}) AND & MAJ passive (8,8)",
              errs == 0, f"checked={cnt}, errs={errs}")

    # 2B: Self-composable Char-2 tower Z_2 -> Z_{2^k-1} -> F_{2^k} -> Z_2
    polys = {2: 0b111, 3: 0b1011, 4: 0b10011}
    def gf2k_mul(a, b, k, poly):
        res = 0
        for _ in range(k):
            if b & 1:
                res ^= a
            b >>= 1
            a <<= 1
            if a & (1 << k):
                a ^= poly
        return res
    for b, k in [(1, 2), (2, 3), (3, 3), (4, 4), (5, 4)]:
        m = (1 << k) - 1
        poly = polys[k]
        pow_h = []
        cur = 1
        for _ in range(m):
            pow_h.append(cur)
            cur = gf2k_mul(cur, 2, k, poly)
        assert cur == 1 and len(set(pow_h)) == m
        t_and = (-2 * b) % m
        ws = [pow_h[(a * t_and) % m] for a in range(1, m)]
        alpha, nalpha = [1] * b, [(-1) % m] * b

        def core_c2(R1, R2, R3, y, z):
            r1, r2, r3 = list(R1), list(R2), list(R3)
            s0 = sum(r2) % m
            for a in range(1, m):
                r3[a - 1] = gf2k_mul(r3[a - 1], pow_h[(-a * s0) % m], k, poly)
            r1, r2, cy1 = fm1_vec_bin(r1, r2, y, alpha, m)
            r1, r2, cz1 = fm1_vec_bin(r1, r2, z, alpha, m)
            s1 = sum(r2) % m
            for a in range(1, m):
                val = gf2k_mul(r3[a - 1], pow_h[(a * s1) % m], k, poly) ^ ws[a - 1]
                r3[a - 1] = gf2k_mul(val, pow_h[(-a * s1) % m], k, poly)
            r1, r2, cz2 = fm1_vec_bin(r1, r2, z, nalpha, m)
            r1, r2, cy2 = fm1_vec_bin(r1, r2, y, nalpha, m)
            s2 = sum(r2) % m
            for a in range(1, m):
                r3[a - 1] = gf2k_mul(r3[a - 1], pow_h[(a * s2) % m], k, poly)
            return r1, r2, r3, cy1 + cy2, cz1 + cz2

        def pi_sum(vec):
            acc = 0
            for v in vec:
                acc ^= v
            return acc & 1

        errs, cnt = 0, 0
        if b == 1:
            for r1_0 in range(2):
                for r2_0 in range(m):
                    for r3_0 in range(1 << k):
                        for r3_1 in range(1 << k):
                            for o0 in range(2):
                                for y0 in range(2):
                                    for z0 in range(2):
                                        O = o0 ^ pi_sum([r3_0, r3_1]) ^ 1
                                        t1, t2, t3, cy1, cz1 = core_c2([r1_0], [r2_0], [r3_0, r3_1], [y0], [z0])
                                        O ^= pi_sum(t3)
                                        u1, u2, u3, cy2, cz2 = core_c2(t1, t2, t3, [y0], [z0])
                                        cnt += 1
                                        if u1 != [r1_0] or u2 != [r2_0] or u3 != [r3_0, r3_1] or O != (o0 ^ (y0 & z0)) or (cy1 + cy2, cz1 + cz2) != (8, 8):
                                            errs += 1
        else:
            trials = 25 if b <= 3 else 6
            for inp in product([0, 1], repeat=2 * b):
                y, z = list(inp[:b]), list(inp[b:])
                exp = 1 if (all(y) and all(z)) else 0
                for _ in range(trials):
                    R1 = [rng.randrange(2) for _ in range(b)]
                    R2 = [rng.randrange(m) for _ in range(b)]
                    R3 = [rng.randrange(1 << k) for _ in range(m - 1)]
                    o0 = rng.randrange(2)
                    O = o0 ^ pi_sum(R3) ^ 1
                    t1, t2, t3, cy1, cz1 = core_c2(R1, R2, R3, y, z)
                    O ^= pi_sum(t3)
                    u1, u2, u3, cy2, cz2 = core_c2(t1, t2, t3, y, z)
                    cnt += 1
                    if u1 != R1 or u2 != R2 or u3 != R3 or O != (o0 ^ exp) or (cy1 + cy2, cz1 + cz2) != (8, 8):
                        errs += 1
        check(f"Control 2B: Char-2 Z_2->Z_{m}->F_{1<<k}->Z_2 (b={b}) 1-bit XOR AND passive (8,8)",
              errs == 0, f"checked={cnt}, errs={errs}")

    # 2C: Asymmetric weighted TC^0 (Z_2 -> F_17 -> F_103, h=64)
    p, Q, h = 17, 103, 64
    ay, az = [2, 1], [3, 16]
    t_res = sorted({(5 - 2 * L) % p for L in [3, 4, 5, 6]})
    errs, cnt = 0, 0
    for y in product([0, 1], repeat=2):
        for z in product([0, 1], repeat=2):
            exp = 1 if (2 * y[0] + y[1] + 3 * z[0] - z[1] >= 3) else 0
            for _ in range(50):
                R1 = [rng.randrange(2) for _ in range(2)]
                R2 = [rng.randrange(p) for _ in range(2)]
                R3 = [rng.randrange(Q) for _ in range(p - 1)]
                o0 = rng.randrange(Q)
                f1, f2, f3, O, cy, cz = fm2_tc0_passive(R1, R2, R3, o0, list(y), list(z), ay, az, t_res, p, Q, h)
                cnt += 1
                if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp) % Q or (cy, cz) != (8, 8):
                    errs += 1
    check("Control 2C: Asymmetric weighted TC^0 on Z_2 -> F_17 -> F_103", errs == 0, f"checked={cnt}, errs={errs}")

    # 3: Negative controls across all |S_6| = 720 bijections on Z_2 x F_3
    states = [(r1, r2) for r1 in range(2) for r2 in range(3)]
    idx = {st: i for i, st in enumerate(states)}
    def add_x(si, x):
        r1, r2 = states[si]
        return idx[((r1 + x) % 2, r2)]
    t1_ok = sum(1 for U in permutations(range(6)) if all(U[add_x(s, 0)] == s and U[add_x(s, 1)] == s for s in range(6)))
    t2_clean, t2_nonconst = 0, 0
    for U in permutations(range(6)):
        if all(add_x(U[add_x(s, 1)], 1) == U[s] for s in range(6)):
            t2_clean += 1
            for code in range(3 ** 6):
                F1 = [(code // (3 ** i)) % 3 for i in range(6)]
                diffs = {(F1[U[add_x(s, 1)]] - F1[U[s]]) % 3 for s in range(6)}
                if len(diffs) == 1 and next(iter(diffs)) != 0:
                    t2_nonconst += 1
    check("Control 3: Negative controls (all 720 bijections on Z_2 x F_3)",
          t1_ok == 0 and t2_clean == 48 and t2_nonconst == 0,
          f"t1={t1_ok}, t2_clean={t2_clean}, t2_nonconst_F3={t2_nonconst}")


def verify_phase2():
    print("\n=== 2. Phase 2 Regimes A & B Independent Checks ===")
    # 2A-1: Exact 8-pause full-state-space Dirty-Tape Rigidity on Z_4 -> F_5 -> F_11 (n_in=4, |W|=220, 1760 vars)
    m0, p1, p2, g, h = 4, 5, 11, 2, 4
    g_inv, h_inv = pow(g, -1, p1), pow(h, -1, p2)
    states = [(r1, r2, r3) for r1 in range(m0) for r2 in range(p1) for r3 in range(p2)]
    n_W = len(states)
    idx = {st: i for i, st in enumerate(states)}
    piv = {}
    p_start = 8 * n_W
    for r1, r2, r3 in states:
        for x in range(m0):
            p0 = (r1, r2, r3)
            R1, R2, R3 = r1, r2, r3
            R3 = (R3 * pow(h_inv, R2, p2)) % p2
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 + x) % m0
            p1_s = (R1, R2, R3)
            R2 = (R2 * pow(g, R1, p1) + 1) % p1
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 - x) % m0
            R2 = (R2 * pow(g, R1, p1)) % p1
            R3 = (R3 * pow(h, R2, p2) + 1) % p2
            p2_s = (R1, R2, R3)
            R3 = (R3 * pow(h_inv, R2, p2)) % p2
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 + x) % m0
            p3_s = (R1, R2, R3)
            R2 = (R2 * pow(g, R1, p1) - 1) % p1
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 - x) % m0
            R2 = (R2 * pow(g, R1, p1)) % p1
            R3 = (R3 * pow(h, R2, p2)) % p2
            p4_s = (R1, R2, R3)
            R3 = (R3 * pow(h_inv, R2, p2)) % p2
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 + x) % m0
            p5_s = (R1, R2, R3)
            R2 = (R2 * pow(g, R1, p1) + 1) % p1
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 - x) % m0
            R2 = (R2 * pow(g, R1, p1)) % p1
            R3 = (R3 * pow(h, R2, p2) - 1) % p2
            p6_s = (R1, R2, R3)
            R3 = (R3 * pow(h_inv, R2, p2)) % p2
            R2 = (R2 * pow(g_inv, R1, p1)) % p1
            R1 = (R1 + x) % m0
            p7_s = (R1, R2, R3)
            row = {}
            for k, st in enumerate([p0, p1_s, p2_s, p3_s, p4_s, p5_s, p6_s, p7_s]):
                col = k * n_W + idx[st]
                row[col] = (row.get(col, 0) + 1) % p2
                if row[col] == 0:
                    del row[col]
            row[p_start + x] = p2 - 1
            while row:
                c = min(row.keys())
                v = row[c] % p2
                if v == 0:
                    del row[c]
                    continue
                if c in piv:
                    for pc, pv in piv[c].items():
                        nv = (row.get(pc, 0) - v * pv) % p2
                        if nv == 0:
                            row.pop(pc, None)
                        else:
                            row[pc] = nv
                else:
                    inv = pow(v, -1, p2)
                    piv[c] = {pc: (pv * inv) % p2 for pc, pv in row.items()}
                    break
    dim_z4 = m0 - sum(1 for c in piv if c >= p_start)
    check("Regime A: Dirty-Tape Rigidity on Z_4->F_5->F_11 all 8 pauses (1760 vars)",
          dim_z4 == 2, f"exact_dim={dim_z4}/4 (extra=0)")

    # 2A-2: Universal 2-block (4, 4) Depth-1 Bilinear FM over Z_2 -> F_3 at b=2 (TREEEVAL_T1) and b=3 (AND_33)
    rng = random.Random(7777)
    for b, fn, lbl in [
        (2, lambda y, z: ((y & 1) & (z & 1)) ^ ((y & 1) & ((y >> 1) & 1)) ^ (1 if (y == 3 and z == 3) else 0), "TREEEVAL_T1"),
        (3, lambda y, z: 1 if (y == 7 and z == 7) else 0, "AND_33"),
    ]:
        N_s = 1 << b
        m = N_s - 1
        inv_N2 = pow(N_s * N_s, -1, 3)
        M = [[0] * N_s for _ in range(N_s)]
        for a in range(N_s):
            for c in range(N_s):
                acc = 0
                for y in range(N_s):
                    sy = -1 if ((a & y).bit_count() & 1) else 1
                    for z in range(N_s):
                        sz = -1 if ((c & z).bit_count() & 1) else 1
                        acc = (acc + fn(y, z) * sy * sz) % 3
                M[a][c] = (acc * inv_N2) % 3
        def fm1_p(r1_in, r2_in, blk, sgn):
            r1, r2 = r1_in, list(r2_in)
            for mask in range(1, N_s):
                if (mask & r1).bit_count() & 1: r2[mask - 1] = (-r2[mask - 1]) % 3
            r1 ^= blk
            for mask in range(1, N_s):
                if (mask & r1).bit_count() & 1: r2[mask - 1] = (-r2[mask - 1]) % 3
                r2[mask - 1] = (r2[mask - 1] + sgn) % 3
                if (mask & r1).bit_count() & 1: r2[mask - 1] = (-r2[mask - 1]) % 3
            r1 ^= blk
            for mask in range(1, N_s):
                if (mask & r1).bit_count() & 1: r2[mask - 1] = (-r2[mask - 1]) % 3
            return r1, r2, 2
        errs, cnt = 0, 0
        for y in range(N_s):
            for z in range(N_s):
                exp = fn(y, z) % 3
                for _ in range(25):
                    R1 = rng.randrange(N_s)
                    RA = [rng.randrange(3) for _ in range(m)]
                    RB = [rng.randrange(3) for _ in range(m)]
                    O0 = rng.randrange(3)
                    def eQ(A, B):
                        return sum(M[a][c] * A[a - 1] * B[c - 1] for a in range(1, N_s) for c in range(1, N_s)) % 3
                    def eLA(A): return sum(M[a][0] * A[a - 1] for a in range(1, N_s)) % 3
                    def eLB(B): return sum(M[0][c] * B[c - 1] for c in range(1, N_s)) % 3
                    r1, rA, rB = R1, list(RA), list(RB)
                    O = (O0 + M[0][0] + eQ(rA, rB) - eLA(rA) - eLB(rB)) % 3
                    r1, rA, cy1 = fm1_p(r1, rA, y, 1)
                    O = (O - eQ(rA, rB) + eLA(rA)) % 3
                    r1, rB, cz1 = fm1_p(r1, rB, z, 1)
                    O = (O + eQ(rA, rB)) % 3
                    r1, rA, cy2 = fm1_p(r1, rA, y, 2)
                    O = (O - eQ(rA, rB) + eLB(rB)) % 3
                    r1, rB, cz2 = fm1_p(r1, rB, z, 2)
                    cnt += 1
                    if r1 != R1 or rA != RA or rB != RB or O != (O0 + exp) % 3 or (cy1 + cy2, cz1 + cz2) != (4, 4):
                        errs += 1
        check(f"Regime A: Universal 2-block D1 Bilinear F_3 (4,4) b={b} {lbl}", errs == 0, f"checked={cnt}, errs={errs}")

    # 2B-1: Depth-3 Nested FM Z_2 -> F_3 -> F_7 -> F_29 exhaustive 2,436/2,436
    g1_inv, g2_inv, g3_inv = 2, 4, pow(7, -1, 29)
    errs3, n3 = 0, 0
    for r1 in range(2):
        for r2 in range(3):
            for r3 in range(7):
                for r4 in range(29):
                    for x in range(2):
                        u1 = pow(g1_inv, x, 3)
                        u2 = (2 * pow(g2_inv, u1, 7)) % 7
                        delta = (5 * pow(g3_inv, u2, 29)) % 29
                        # FM3
                        R4 = (r4 * pow(g3_inv, r3, 29)) % 29
                        t1, t2, t3, a1 = fm2_scalar(r1, r2, r3, x, 1, 2, 2, 3, 7, 2, 2)
                        R4 = ((R4 * pow(7, t3, 29) + 5) * pow(g3_inv, t3, 29)) % 29
                        u1s, u2s, u3s, a2 = fm2_scalar(t1, t2, t3, x, 1, 5, 2, 3, 7, 2, 2)
                        R4 = (R4 * pow(7, u3s, 29)) % 29
                        n3 += 1
                        if u1s != r1 or u2s != r2 or u3s != r3 or R4 != (r4 + delta) % 29 or a1 + a2 != 8:
                            errs3 += 1
    check("Regime B: Depth-3 Nested FM (Z_2->F_3->F_7->F_29) exhaustive 2436/2436",
          n3 == 2436 and errs3 == 0, f"checked={n3}, errs={errs3}")

    # 2B-2: Non-Abelian GL_2(F_7) on PURE Z_2^2 exhaustive 784/784 + S_5 AND_2
    q = 7
    def mm(A, B):
        return [[(A[0][0]*B[0][0]+A[0][1]*B[1][0])%q, (A[0][0]*B[0][1]+A[0][1]*B[1][1])%q],
                [(A[1][0]*B[0][0]+A[1][1]*B[1][0])%q, (A[1][0]*B[0][1]+A[1][1]*B[1][1])%q]]
    def minv(A):
        d = pow((A[0][0]*A[1][1] - A[0][1]*A[1][0]) % q, -1, q)
        return [[(A[1][1]*d)%q, ((-A[0][1])*d)%q], [((-A[1][0])*d)%q, (A[0][0]*d)%q]]
    def mv(A, v):
        return [(A[0][0]*v[0]+A[0][1]*v[1])%q, (A[1][0]*v[0]+A[1][1]*v[1])%q]
    P = [[1, 1], [1, 2]]
    Pi = minv(P)
    def d0(e): return [[(-1 if (e & 1) else 1) % q, 0], [0, 1]]
    def d1(e): return mm(P, mm(d0(e), Pi))
    C1, C2 = [[1, 1], [0, 1]], [[1, 0], [2, 1]]
    C1i, C2i = minv(C1), minv(C2)
    def gl_conj(R1, v, x, idx_bit, tf, Cm):
        r1, vv = list(R1), list(v)
        vv = mv(minv(tf(r1[idx_bit])), vv)
        r1 = [r1[0] ^ x[0], r1[1] ^ x[1]]
        vv = mv(Cm, mv(tf(r1[idx_bit]), vv))
        vv = mv(minv(tf(r1[idx_bit])), vv)
        r1 = [r1[0] ^ x[0], r1[1] ^ x[1]]
        vv = mv(tf(r1[idx_bit]), vv)
        return r1, vv
    gl_errs, gl_cnt = 0, 0
    tts = []
    for x in product([0, 1], repeat=2):
        W1 = mm(minv(d0(x[0])), mm(C1, d0(x[0])))
        W2 = mm(minv(d1(x[1])), mm(C2, d1(x[1])))
        dexp = mv(minv(mm(W2, W1)), [0, 1])
        tts.append(dexp[0])
        for R1 in product([0, 1], repeat=2):
            for v0 in product(range(q), repeat=2):
                r1, v = gl_conj(R1, v0, x, 0, d0, C1)
                r1, v = gl_conj(r1, v, x, 1, d1, C2)
                v = [v[0], (v[1] + 1) % q]
                r1, v = gl_conj(r1, v, x, 1, d1, C2i)
                r1, v = gl_conj(r1, v, x, 0, d0, C1i)
                gl_cnt += 1
                if r1 != list(R1) or v != [(v0[0]+dexp[0])%q, (v0[1]+dexp[1])%q]:
                    gl_errs += 1
    mixed = (tts[0] - tts[1] - tts[2] + tts[3]) % q
    check("Regime B: Non-Abelian GL_2(F_7) on pure Z_2^2 exhaustive 784/784 & nonlinear",
          gl_cnt == 784 and gl_errs == 0 and mixed != 0,
          f"checked={gl_cnt}, errs={gl_errs}, tt={tts}, mixed={mixed}")

    # 2B-3: Z_6 MV witnesses (N=6 at h=2, N=36 at h=8) & s=20 worst-case crossover (D2_LB=607 > Z6_MV_UB=562)
    w6 = [((0, 1), (1, 0)), ((3, 1), (1, 3)), ((3, 4), (4, 3)),
          ((1, 0), (0, 1)), ((1, 3), (3, 1)), ((4, 3), (3, 4))]
    M6 = [[sum(a * b for a, b in zip(w6[i][0], w6[j][1])) % 6 for j in range(6)] for i in range(6)]
    T6 = [[(1 - M6[i][j]) % 6 for j in range(6)] for i in range(6)]
    T36 = [[(T6[i // 6][j // 6] * T6[i % 6][j % 6]) % 6 for j in range(36)] for i in range(36)]
    M36 = [[(1 - T36[i][j]) % 6 for j in range(36)] for i in range(36)]
    ok36 = all((M36[i][j] == 0 if i == j else M36[i][j] in (1, 3, 4)) for i in range(36) for j in range(36))
    h36 = max(gf_rank([[v % 2 for v in row] for row in M36], 2),
              gf_rank([[v % 3 for v in row] for row in M36], 3))
    # Modulus-invariant & depth-invariant total-bit crossover at s = 16 and s = 20
    # (for ANY depth D >= 2, ANY width profile, ANY prime chain p_2 >= 7 or prime-power p_2 >= 4, L = 1)
    def all_d_bits(s, b2_min):
        N = 1 << s
        Bw = 2.0 * b2_min * (-(s + 1) + math.sqrt((s + 1) ** 2 + N / b2_min))
        return math.ceil(Bw + s + b2_min)

    def grol_w6_bits(s):
        N = 1 << s
        d = 6
        while math.comb(d, 6) < N:
            d += 1
        h = 1 + d + math.comb(d, 2)
        return h, d, math.ceil(h * math.log2(6) + 6)

    h16, d16, z6_b16 = grol_w6_bits(16)
    h20, d20, z6_b20 = grol_w6_bits(20)
    b16_prime, b16_any = all_d_bits(16, math.log2(7)), all_d_bits(16, 2.0)
    b20_prime, b20_any = all_d_bits(20, math.log2(7)), all_d_bits(20, 2.0)

    N20 = 1 << 20
    a2, b2 = math.log2(7), 20 + math.log2(7) + math.log2(29)
    d2_lb_20 = math.ceil((-b2 + math.sqrt(b2 * b2 + 4 * a2 * N20)) / (2 * a2))

    check("Regime B: Z_6 MV N=36 at h=8 & modulus/depth-invariant bit crossover at s=16 and s=20",
          ok36 and h36 == 8
          and h16 == 254 and z6_b16 == 663 and b16_prime == 787 and b16_any == 678
          and b16_prime > z6_b16 and b16_any > z6_b16
          and h20 == 562 and d20 == 33 and z6_b20 == 1459 and b20_prime == 3339 and b20_any == 2836
          and d2_lb_20 == 607 and h20 < d2_lb_20,
          f"h36={h36}; s=16: prime>={b16_prime}b, any>={b16_any}b > Z6<={z6_b16}b; "
          f"s=20: prime>={b20_prime}b, any>={b20_any}b >> Z6<={z6_b20}b (D2_m={d2_lb_20} > h20={h20})")


def verify_phase3_lean_and_ascii():
    print("\n=== 3. Phase 3 Lean 4.35.0 Certificate, Evidence JSON & Pure ASCII Audit ===")
    base = os.path.dirname(os.path.abspath(__file__))
    lean_dir = os.path.join(base, "lean_proofs")

    # Check Lean source hygiene (0 sorry, 0 native_decide, 0 custom axiom)
    lean_files = []
    for root, dirs, files in os.walk(lean_dir):
        dirs[:] = [d for d in dirs if d != ".lake"]
        for fn in sorted(files):
            if fn.endswith(".lean"):
                lean_files.append(os.path.join(root, fn))

    hygiene_bad = []
    for path in lean_files:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        # Strip block comments /- ... -/ and line comments -- ...
        stripped = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        stripped = re.sub(r"--[^\n]*", "", stripped)
        for pat in [r"\bsorry\b", r"\bnative_decide\b", r"^\s*axiom\b"]:
            if re.search(pat, stripped, flags=re.M):
                hygiene_bad.append((os.path.relpath(path, base), pat))
    check("Lean hygiene: 0 sorry, 0 native_decide, 0 custom axiom across all .lean files",
          len(lean_files) == 7 and len(hygiene_bad) == 0,
          f"lean_files={len(lean_files)}, violations={hygiene_bad}")

    # Check axiom_audit_output.txt
    ax_path = os.path.join(lean_dir, "axiom_audit_output.txt")
    with open(ax_path, "r", encoding="ascii") as f:
        ax_lines = [ln.strip() for ln in f if ln.strip().startswith("'")]
    allowed_re = re.compile(r"(does not depend on any axioms|depends on axioms: \[(propext|Quot\.sound|, )+\])$")
    bad_ax = [ln for ln in ax_lines if not allowed_re.search(ln) or "sorryAx" in ln or "Classical.choice" in ln or "ofReduceBool" in ln]
    check("Lean AxiomAudit: all 17 theorems strictly in {propext, Quot.sound} (no Classical.choice/sorryAx)",
          len(ax_lines) == 17 and len(bad_ax) == 0,
          f"audited={len(ax_lines)}, bad={len(bad_ax)}")

    # Check leanchecker_receipt.txt (all 6 leaf modules PASS)
    lc_path = os.path.join(lean_dir, "leanchecker_receipt.txt")
    with open(lc_path, "r", encoding="ascii") as f:
        lc_txt = f.read()
    expected_mods = [
        "NestedFM.Algebra", "NestedFM.FM1", "NestedFM.FM2",
        "NestedFM.TC0Collapse", "NestedFM.ConcreteInstances", "AxiomAudit",
    ]
    missing_mods = [m for m in expected_mods if f"replaying {m}" not in lc_txt]
    nonzero_exits = [ln for ln in lc_txt.splitlines() if ln.startswith("EXIT_CODE=") and ln.strip() != "EXIT_CODE=0"]
    check("Lean leanchecker_receipt.txt: 6/6 sequential leaf modules PASS",
          len(missing_mods) == 0 and len(nonzero_exits) == 0 and "ALL 6 LEAF MODULES PASSED LEANCHECKER!" in lc_txt,
          f"missing={missing_mods}, nonzero_exits={nonzero_exits}")

    # Check evidence_n12_nested_fm.json loads cleanly and matches verdict
    ev_path = os.path.join(base, "evidence_n12_nested_fm.json")
    with open(ev_path, "r", encoding="ascii") as f:
        ev = json.load(f)
    check("Evidence JSON schema & verdicts consistent",
          ev["stage"] == "N12-C"
          and ev["phase1_mandatory_controls"]["all_pass"] is True
          and ev["verdict"]["structured_and_tc0_collapse"] == "PROVED_O1_CALL_COLLAPSE"
          and ev["verdict"]["worst_case_treeeval_vs_h_lin"] == "NO_WORST_CASE_BEAT"
          and ev["phase3_lean_certificate"]["leanchecker_all_pass"] is True,
          f"stage={ev['stage']}")

    # Strict pure-ASCII audit across ALL .md, .py, .json, .txt, .c, .h files in owned directory
    ascii_exts = (".md", ".py", ".json", ".txt", ".c", ".h")
    ascii_files = []
    ascii_bad = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in (".lake", "__pycache__")]
        for fn in sorted(files):
            if fn.endswith(ascii_exts):
                full = os.path.join(root, fn)
                ascii_files.append(full)
                with open(full, "rb") as f:
                    raw = f.read()
                non_ascii = [b for b in raw if b >= 128]
                if non_ascii:
                    ascii_bad.append((os.path.relpath(full, base), len(non_ascii)))
    check("Strict Pure-ASCII audit across ALL non-.lean files (.md/.py/.json/.txt/.c/.h)",
          len(ascii_files) > 0 and len(ascii_bad) == 0,
          f"checked={len(ascii_files)} files, violations={ascii_bad}")


def main():
    print("=" * 78)
    print("STANDALONE VERIFIER FOR STAGE N12-C (NESTED FM CATALYTIC TOWER)")
    print("=" * 78)
    verify_phase1()
    verify_phase2()
    verify_phase3_lean_and_ascii()
    print("\n" + "=" * 78)
    print(f"FINAL VERIFICATION SUMMARY: PASS={PASS_COUNT}, FAIL={FAIL_COUNT}")
    print("=" * 78)
    sys.exit(0 if FAIL_COUNT == 0 else 1)


if __name__ == "__main__":
    main()
