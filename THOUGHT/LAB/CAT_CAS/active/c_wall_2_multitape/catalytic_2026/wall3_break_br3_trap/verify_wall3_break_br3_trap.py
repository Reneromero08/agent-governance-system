#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 3 Strike (Breaking the br3=0 / Constant-Border Trap)
CORE_TARGET: Standalone pure-stdlib verifier for m=6, t=22 exact witness S22, Theorem A, Theorem B, and deliverable hygiene
BRANCH_STATUS: OPEN

Date: 2026-12-17
"""

import itertools
import math
import os
import random
import subprocess
import tempfile
import sys
from collections import Counter

# Canonical exact 0/924 witness at m=6, t=22 from Attack 2 (C2a_F8_mixd, d3=0)
# 6x6 F_2 matrices packed into 36-bit hex (row r in bits 6r..6r+5, col c in bit c)
S22_HEX_D0 = [
    0x043138c28, 0x1010b0438, 0x084150230, 0x142188810,
    0x1851e0608, 0x1c60d8a20, 0x0c7068e18, 0x1010b44b9,
    0x0841553b2, 0x14218f8d6, 0x1851e170b, 0x1c60dab64,
    0x0c706efdd, 0x04313bc6f, 0x14d434c81, 0x18e435db2,
    0x1cf4370f6, 0x0cb401133, 0x049402d44, 0x10c4361c5,
    0x08a403c77, 0x008400000,
]

# Second independent exact 0/924 witness from C2a_F8_mixd (d3=1)
S22_HEX_D1 = [
    0x0431f8c28, 0x1010f0438, 0x084050230, 0x142108810,
    0x1850a0608, 0x1c6158a20, 0x0c71a8e18, 0x1010f44b9,
    0x0840553b2, 0x14210f8d6, 0x1850a170b, 0x1c615ab64,
    0x0c71aefdd, 0x0431fbc6f, 0x049644cb1, 0x10c735d82,
    0x08a6b7cf6, 0x14d771133, 0x18e782174, 0x1cf7c6dc5,
    0x0cb6f3047, 0x008600000,
]


def unpack6(x):
    return [(x >> (6 * r)) & 0x3f for r in range(6)]


def det_f2(rows, n):
    m = list(rows)
    for col in range(n):
        bit = 1 << col
        piv = -1
        for r in range(col, n):
            if m[r] & bit:
                piv = r
                break
        if piv < 0:
            return 0
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        pv = m[col]
        for r in range(col + 1, n):
            if m[r] & bit:
                m[r] ^= pv
    return 1


def rank_f2(rows, n=6):
    m = list(rows)
    rk = 0
    for col in range(n):
        bit = 1 << col
        piv = -1
        for r in range(rk, n):
            if m[r] & bit:
                piv = r
                break
        if piv >= 0:
            if piv != rk:
                m[rk], m[piv] = m[piv], m[rk]
            pv = m[rk]
            for r in range(rk + 1, n):
                if m[r] & bit:
                    m[r] ^= pv
            rk += 1
    return rk


def minor_f2(mat, rlist, clist):
    k = len(rlist)
    if k == 0:
        return 1
    sub = []
    for r in rlist:
        row = mat[r]
        val = 0
        for j, c in enumerate(clist):
            if (row >> c) & 1:
                val |= (1 << j)
        sub.append(val)
    return det_f2(sub, k)


def verify_s22(name, hex_list, n_rand=20000):
    assert len(hex_list) == 22, f"{name}: expected 22 matrices"
    assert len(set(hex_list)) == 22, f"{name}: matrices not distinct"
    mats = [unpack6(x) for x in hex_list]

    # 1. Exhaustive check of all 924 minor equations (k=0..6)
    total_minors = 0
    viol = 0
    for k in range(7):
        target = 1 if k == 6 else 0
        for rlist in itertools.combinations(range(6), k):
            for clist in itertools.combinations(range(6), k):
                total_minors += 1
                s = 0
                for m in mats:
                    s ^= minor_f2(m, rlist, clist)
                if s != target:
                    viol += 1
    assert total_minors == 924 and viol == 0, f"{name}: {viol}/924 minor violations"

    # 2. Structured B checks (0, I_6, J_6, all A_i, all A_i^A_j)
    struct_Bs = [
        [0] * 6,
        [1 << r for r in range(6)],
        [0x3f] * 6,
    ]
    for i in range(22):
        for j in range(i, 22):
            if i == j:
                struct_Bs.append(mats[i])
            else:
                struct_Bs.append([mats[i][r] ^ mats[j][r] for r in range(6)])
    for B in struct_Bs:
        s = 0
        for m in mats:
            s ^= det_f2([m[r] ^ B[r] for r in range(6)], 6)
        assert s == 1, f"{name}: structured B check failed"

    # 3. Random B checks
    rng = random.Random(20261217)
    for _ in range(n_rand):
        B = [rng.getrandbits(6) for _ in range(6)]
        s = 0
        for m in mats:
            s ^= det_f2([m[r] ^ B[r] for r in range(6)], 6)
        assert s == 1, f"{name}: random B check failed"

    # 4. Anatomy & escape from br3=0
    ranks = Counter(rank_f2(m) for m in mats)
    min_diff_rk = min(
        rank_f2([mats[i][r] ^ mats[j][r] for r in range(6)])
        for i in range(22) for j in range(i + 1, 22)
    )
    br3s = Counter(tuple((m[r] >> 3) & 7 for r in range(3, 6)) for m in mats)
    assert len(br3s) == 2, f"{name}: expected 2 distinct br3 blocks, got {len(br3s)}"
    assert min_diff_rk >= 3, f"{name}: min pairwise diff rank < 3"
    print(f"[PASS] {name}: 22 distinct, 0/924 minors, {len(struct_Bs)} struct + {n_rand} rand B = 0 fail, "
          f"ranks={dict(ranks)}, min_diff_rk={min_diff_rk}, br3_blocks={len(br3s)}")


def verify_theorem_a():
    # Exhaustive check over M_3(F_2) (512 matrices): no rank-3 X has a non-degenerate
    # zero-sum 4-tuple {0, X, Y, X^Y} (Y != 0, X) satisfying sum det_3(Z + M) = 0 for all Z.
    D3 = []
    for m in range(512):
        rows = [m & 7, (m >> 3) & 7, (m >> 6) & 7]
        D3.append(det_f2(rows, 3))
    X_id = 1 | (2 << 3) | (4 << 6)  # I_3 (canonical rank-3 rep up to GL_3 x GL_3)
    valid_Y = 0
    for Y in range(1, 512):
        if Y == X_id:
            continue
        ok = True
        for Z in range(512):
            if (D3[Z] ^ D3[Z ^ X_id] ^ D3[Z ^ Y] ^ D3[Z ^ X_id ^ Y]) != 0:
                ok = False
                break
        if ok:
            valid_Y += 1
    assert valid_Y == 0, f"Theorem A failed: found {valid_Y} valid Y for X=I_3"
    print("[PASS] Theorem A (Type (1,0) Z_3 UNSAT at m=5, t=12): 0 non-degenerate rank-3 zero-sum 4-tuples in M_3(F_2)")


def verify_theorem_b():
    # Exhaustive check over all 4^6 = 4096 ordered triples (p1,q1,p2,q2,p3,q3) on br2=0:
    # D_i = [[0, p_i0, p_i1], [q_i0, 0, 0], [q_i1, 0, 0]]
    # With F = D_1 ^ D_2 ^ D_3, check the 4 k=2 minor equations on {3,4,5}x{3,4,5}:
    #   (p10*q10 ^ p20*q20 ^ p30*q30 ^ pf0*qf0) == 0, etc.
    valid = []
    for p1, q1, p2, q2, p3, q3 in itertools.product(range(4), repeat=6):
        pf = p1 ^ p2 ^ p3
        qf = q1 ^ q2 ^ q3
        ok = True
        for a in range(2):
            for b in range(2):
                s = (((p1 >> a) & 1) & ((q1 >> b) & 1)) \
                  ^ (((p2 >> a) & 1) & ((q2 >> b) & 1)) \
                  ^ (((p3 >> a) & 1) & ((q3 >> b) & 1)) \
                  ^ (((pf >> a) & 1) & ((qf >> b) & 1))
                if s != 0:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid.append((p1, q1, p2, q2, p3, q3))
    assert len(valid) == 928, f"Theorem B: expected 928 valid triples, got {len(valid)}"

    # Classify under translation, GL_2 x GL_2, S_3 permutation, and transpose
    gl2 = [m for m in range(16) if ((m & 1) & ((m >> 3) & 1)) ^ (((m >> 1) & 1) & ((m >> 2) & 1))]

    def apply_g(g, v):
        b0 = (((g >> 0) & 1) & (v & 1)) ^ (((g >> 1) & 1) & ((v >> 1) & 1))
        b1 = (((g >> 2) & 1) & (v & 1)) ^ (((g >> 3) & 1) & ((v >> 1) & 1))
        return b0 | (b1 << 1)

    def canon(t):
        pts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        best = None
        for gp in gl2:
            for gq in gl2:
                for trans in range(2):
                    for base in pts:
                        shifted = []
                        for p, q in pts:
                            sp = apply_g(gp, p ^ base[0])
                            sq = apply_g(gq, q ^ base[1])
                            shifted.append((sq, sp) if trans else (sp, sq))
                        shifted.sort()
                        cand = tuple(shifted)
                        if best is None or cand < best:
                            best = cand
        return best

    classes = Counter(canon(t) for t in valid)
    sizes = sorted(classes.values())
    assert len(classes) == 4 and sizes == [16, 192, 288, 432], f"Theorem B classes mismatch: {classes}"
    print(f"[PASS] Theorem B (Mixed-Border Classification): 928/4096 valid triples -> 4 canonical classes {sizes}")


def verify_hygiene():
    here = os.path.dirname(os.path.abspath(__file__))
    c_files = [
        "attack1_m5_z3_mitm.c",
        "attack2_m6_mixed_border_t22.c",
        "attack3_m5_nonsym_sa_ld.c",
        "verify_s22_witness.c",
    ]
    all_files = c_files + ["verify_wall3_break_br3_trap.py"]
    for fn in all_files:
        path = os.path.join(here, fn)
        assert os.path.exists(path), f"Missing deliverable: {fn}"
        with open(path, "rb") as f:
            raw = f.read()
        non_ascii = [b for b in raw if b >= 128]
        assert not non_ascii, f"{fn}: contains {len(non_ascii)} non-ASCII bytes"
        txt = raw.decode("ascii")
        for hdr in ("MOONSHOT_BRANCH:", "CORE_TARGET:", "BRANCH_STATUS: OPEN"):
            assert hdr in txt, f"{fn}: missing M1 header {hdr}"
    with tempfile.TemporaryDirectory() as td:
        for fn in c_files:
            path = os.path.join(here, fn)
            out = os.path.join(td, fn[:-2] + ".bin")
            cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", path, "-o", out, "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"{fn}: strict C99 compile failed:\n{res.stderr}"
    print(f"[PASS] Deliverable hygiene: all {len(all_files)} files 7-bit ASCII + M1 headers; "
          f"all {len(c_files)} C99 files compile cleanly with -std=c99 -O3 -Wall -Wextra -Werror -lm")


def main():
    print("=== Verifying C-Wall 3 Strike: Breaking the br3=0 / Constant-Border Trap ===")
    base_old = 8.0 ** (1.0 / 4.0)
    base_new = 22.0 ** (1.0 / 6.0)
    assert base_new < base_old
    print(f"[PASS] Asymptotic base barrier broken: 22^(1/6) = {base_new:.8f} < 8^(1/4) = {base_old:.8f}")
    verify_s22("S22_HEX_D0 (canonical)", S22_HEX_D0, n_rand=20000)
    verify_s22("S22_HEX_D1 (d3=1)", S22_HEX_D1, n_rand=5000)
    verify_theorem_a()
    verify_theorem_b()
    verify_hygiene()
    print("=== ALL VERIFICATIONS PASSED ===")


if __name__ == "__main__":
    main()
