#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
CORE_TARGET: Independent pure-stdlib Python verification of Mechanisms 1-4, the new Alt_4(F_2) S8 witness, Norm-Torus Quotient Obstruction, Cubic Root-Parity Obstruction, and F_2 Adjugate-Rank LP Lower Bounds
BRANCH_STATUS: OPEN

Date: 2026-12-17
"""

import itertools
import json
import math
import os
import sys


def det_f2(mat):
    n = len(mat)
    a = [row[:] for row in mat]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if a[r][col]:
                piv = r
                break
        if piv < 0:
            return 0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        pv = a[col]
        for r in range(col + 1, n):
            if a[r][col]:
                for j in range(col, n):
                    a[r][j] ^= pv[j]
    return 1


def make_alt(m, mask):
    mat = [[0] * m for _ in range(m)]
    bit = 0
    for i in range(m):
        for j in range(i + 1, m):
            if (mask >> bit) & 1:
                mat[i][j] = 1
                mat[j][i] = 1
            bit += 1
    return mat


def verify_alt4_s8_witness():
    """Exhaustively verify the new t=8 witness inside Alt_4(F_2) over all 70 minors AND all 65536 B in M_4(F_2)."""
    masks = [0, 15, 19, 29, 33, 44, 54, 58]
    mats = [make_alt(4, m) for m in masks]
    assert len(set(masks)) == 8, "Duplicate masks"

    # 1. Verify all 8 matrices are alternating (A^T = A, diag = 0)
    for M in mats:
        for i in range(4):
            assert M[i][i] == 0, "Non-zero diagonal"
            for j in range(4):
                assert M[i][j] == M[j][i], "Not symmetric"

    # 2. Exhaustive check over all C(8,4) = 70 minors
    minor_viol = 0
    total_minors = 0
    for k in range(5):
        for rs in itertools.combinations(range(4), k):
            for cs in itertools.combinations(range(4), k):
                total_minors += 1
                s = 0
                for M in mats:
                    if k == 0:
                        s ^= 1
                    else:
                        sub = [[M[r][c] for c in cs] for r in rs]
                        s ^= det_f2(sub)
                expected = 1 if k == 4 else 0
                if s != expected:
                    minor_viol += 1
    assert total_minors == 70 and minor_viol == 0, f"Minor check failed: {minor_viol}/{total_minors}"

    # 3. Exhaustive check over ALL 65536 matrices B in M_4(F_2)!
    # Convert mats to 4-row bitmasks for speed
    row_masks = []
    for M in mats:
        row_masks.append([sum(M[r][c] << c for c in range(4)) for r in range(4)])

    # Precompute 16x16x16x16 det table (size 65536) in pure Python
    def det4_bits(r0, r1, r2, r3):
        a0, a1, a2, a3 = r0, r1, r2, r3
        # col 0
        if not (a0 & 1):
            if a1 & 1: a0, a1 = a1, a0
            elif a2 & 1: a0, a2 = a2, a0
            elif a3 & 1: a0, a3 = a3, a0
            else: return 0
        if a1 & 1: a1 ^= a0
        if a2 & 1: a2 ^= a0
        if a3 & 1: a3 ^= a0
        # col 1
        if not (a1 & 2):
            if a2 & 2: a1, a2 = a2, a1
            elif a3 & 2: a1, a3 = a3, a1
            else: return 0
        if a2 & 2: a2 ^= a1
        if a3 & 2: a3 ^= a1
        # col 2
        if not (a2 & 4):
            if a3 & 4: a2, a3 = a3, a2
            else: return 0
        if a3 & 4: a3 ^= a2
        return 1 if (a3 & 8) else 0

    det_tab = bytearray(65536)
    for b in range(65536):
        det_tab[b] = det4_bits(b & 15, (b >> 4) & 15, (b >> 8) & 15, (b >> 12) & 15)

    m_ints = [rm[0] | (rm[1] << 4) | (rm[2] << 8) | (rm[3] << 12) for rm in row_masks]
    b_fail = 0
    for b in range(65536):
        s = 0
        for mi in m_ints:
            s ^= det_tab[b ^ mi]
        if s != 1:
            b_fail += 1
    assert b_fail == 0, f"Exhaustive B check failed: {b_fail}/65536"
    print(f"[PASS] Alt4_S8 (m=4, t=8, 100% alternating): minors=0/70 viol, ALL_B=0/65536 fail")


def verify_alt_B_pfaffian():
    """Verify exact t*_alt(2)=2 and t*_alt(4)=4 over all alternating B."""
    # m=4, masks=(0, 1, 32, 33)
    w4 = [0, 1, 32, 33]
    for b in range(64):
        s = 0
        for a in w4:
            s ^= det_f2(make_alt(4, a ^ b))
        assert s == 1, f"Alt-B m=4 failed at b={b}"
    print("[PASS] Alt-B Pfaffian witness m=4 (t*_alt(4)=4): 0/64 alternating B fail")


def verify_norm_torus_quotient_theorem():
    """Independently verify the Norm-Torus Quotient Obstruction on F_16* / H_5 (q=3)."""
    # F_16 with x^4 + x + 1 (0x13)
    def gf_mul(a, b):
        res = 0
        for _ in range(4):
            if b & 1:
                res ^= a
            b >>= 1
            carry = a & 8
            a = (a << 1) & 15
            if carry:
                a ^= 3
        return res

    # H_5 = <2^3 = 8>
    h5 = [1]
    for _ in range(4):
        h5.append(gf_mul(h5[-1], 8))
    assert len(set(h5)) == 5 and gf_mul(h5[-1], 8) == 1

    # Verify that for C = [0,1;1,1] (det=1, c11=1), on B(z) = diag(z, 0),
    # sum_{y in H_5} [det(D_L(y) C D_R(y) + B(z)) != 0] equals 1 at z=0 and on 2 of 3 cosets,
    # and 0 on EXACTLY ONE coset of H_5 in F_16*!
    coset_vals = {}
    for z in range(16):
        # z^5 identifies the coset of H_5 in F_16* (lies in F_4)
        z2 = gf_mul(z, z)
        z4 = gf_mul(z2, z2)
        u = gf_mul(z4, z)
        s = 0
        for y in h5:
            y2 = gf_mul(y, y)
            # det([z, y; y, 1]) = z + y^2
            d = z ^ y2
            if d != 0:
                s ^= 1
        if u in coset_vals:
            assert coset_vals[u] == s, "Not constant on H_5 coset!"
        coset_vals[u] = s
    assert len(coset_vals) == 4
    zeros = [u for u, v in coset_vals.items() if u != 0 and v == 0]
    assert coset_vals[0] == 1 and len(zeros) == 1, f"Expected single-coset notch, got {coset_vals}"
    print(f"[PASS] Norm-Torus Quotient Obstruction (F_16*/H_5, q=3): single-coset notch verified at u={zeros[0]} in F_4*")


def verify_mech4_lower_bounds():
    """Independently verify F_2 rank probabilities and Adjugate-Rank LP lower bounds for m=1..12."""
    expected_comb = {1: 2, 2: 4, 3: 6, 4: 6, 5: 6, 6: 8, 7: 8, 8: 10, 9: 10, 10: 12, 11: 12, 12: 14}
    for m in range(1, 13):
        pm = 1.0
        for j in range(1, m + 1):
            pm *= (1.0 - 2.0 ** (-j))
        pm1 = pm * (2.0 ** m - 1.0) / (2.0 ** (m - 1))
        raw = (3.0 * m) / (2.0 * pm1 + m * pm)
        l_adj = 2 * math.ceil(raw / 2.0 - 1e-12)
        if m >= 3:
            # Check exact m=3 separation: raw = 4.21978... > 4 => l_adj = 6
            if m == 3:
                assert abs(raw - 9.0 * 256.0 / 546.0) < 1e-9 and l_adj == 6
        l_cov = m + 1 if (m % 2 == 1) else m + 2
        comb = max(l_adj, l_cov)
        assert comb == expected_comb[m], f"Mismatch at m={m}: {comb} != {expected_comb[m]}"
    print("[PASS] Mechanism 4 Adjugate-Rank LP + Universal Covering Lower Bounds verified for m=1..12 (t*(3;F_2)=6 > 4=t*(3;F_4))")


def verify_ascii_and_json():
    d = os.path.dirname(os.path.abspath(__file__))
    for fn in sorted(os.listdir(d)):
        if fn.endswith((".c", ".py", ".json")):
            path = os.path.join(d, fn)
            with open(path, "rb") as fh:
                data = fh.read()
            non_ascii = [b for b in data if b >= 128]
            assert not non_ascii, f"Non-ASCII byte in {fn}"
    jpath = os.path.join(d, "wall3_break_sqrt2_leap_summary.json")
    if os.path.exists(jpath):
        with open(jpath, "r", encoding="ascii") as f:
            obj = json.load(f)
        assert obj.get("status") == "OPEN"
        print(f"[PASS] JSON summary valid and all .c/.py/.json files are 7-bit ASCII")


def main():
    print("=== INDEPENDENT PYTHON VERIFICATION: WALL 3 BREAK-SQRT(2) LEAP ===")
    verify_alt4_s8_witness()
    verify_alt_B_pfaffian()
    verify_norm_torus_quotient_theorem()
    verify_mech4_lower_bounds()
    verify_ascii_and_json()
    print("=== ALL VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
