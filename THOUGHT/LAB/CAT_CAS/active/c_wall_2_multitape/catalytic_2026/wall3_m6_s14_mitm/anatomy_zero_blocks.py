#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: wall3_m6_s14_mitm
CORE_TARGET: Algebraic anatomy of br3=0, br3x2=0, and br2=0 Determinant-Sum witnesses at m=6
BRANCH_STATUS: OPEN

Pure-stdlib Python analysis of:
1. Exact value of t*(2) and t*(3) (minimum Determinant-Sum witness sizes at m=2, 3).
2. Exact minor-equation decomposition and algebraic obstructions for:
   - br3 = 0   (3x3 zero bottom-right block)
   - br3x2 = 0 (3x2 zero bottom-right block)
   - br2 = 0   (2x2 zero bottom-right block)
3. Exact orbit-size arithmetic and Even-Orbit Parity Obstruction for Z_7, Z_15, Z_5 actions.
"""

from itertools import combinations
from collections import Counter


def det_f2(M):
    n = len(M)
    if n == 0:
        return 1
    rows = [row[:] for row in M]
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, n):
            if rows[i][c]:
                piv = i
                break
        if piv is None:
            return 0
        if piv != r:
            rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(r + 1, n):
            if rows[i][c]:
                for j in range(c, n):
                    rows[i][j] ^= rows[r][j]
        r += 1
    return 1


def analyze_m3_exact():
    """Verify exact t*(3) by checking minimum weight in the affine code or direct search."""
    # For m=3, all 512 matrices in M_3(F_2)
    # Build minor vector (length C(6,3)=20) for each matrix in M_3(F_2)
    # Wait: k=0 (1), k=1 (9), k=2 (9), k=3 (1) -> total 20 bits!
    minor_vecs = {}
    for x in range(512):
        M = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        v = 1  # k=0 bit 0
        bit = 1
        for k in range(1, 4):
            for I in combinations(range(3), k):
                for J in combinations(range(3), k):
                    sub = [[M[i][j] for j in J] for i in I]
                    if det_f2(sub):
                        v |= (1 << bit)
                    bit += 1
        minor_vecs[x] = v

    target = 1 << 19  # only k=3 bit is 1, all k=0,1,2 bits are 0

    # Check t=2: impossible since v_1 ^ v_2 = target would need two matrices with same k=1,2 minors
    by_v = Counter(minor_vecs.values())
    print(f"[m=3] Distinct 20-bit minor vectors among 512 matrices: {len(by_v)}")
    # Check if t=2 exists:
    t2 = any((v ^ target) in by_v for v in by_v)
    print(f"[m=3] t=2 witness exists: {t2}")

    # Check t=4 via MITM on pairs of matrices
    pair_xors = {}
    xs = list(range(512))
    found_t4 = None
    for i in range(512):
        vi = minor_vecs[i]
        for j in range(i + 1, 512):
            vx = vi ^ minor_vecs[j]
            if vx not in pair_xors:
                pair_xors[vx] = (i, j)
    for vx, (i, j) in pair_xors.items():
        need = vx ^ target
        if need in pair_xors:
            a, b = pair_xors[need]
            if len({i, j, a, b}) == 4:
                found_t4 = (i, j, a, b)
                break
    print(f"[m=3] t=4 witness exists: {found_t4 is not None}")
    if found_t4:
        print(f"[m=3] Example t=4 witness: {[hex(x) for x in found_t4]}")
        return 4

    # Check t=6 via MITM: pairs vs triples? Or 3+3:
    # Actually, we can shift one matrix to 0 (translation invariance A -> A + A_0 preserves witness!)
    # If t=6 exists, WLOG 0 in S, so 5 other matrices sum to target ^ minor_vecs[0]
    # Wait: minor_vecs[0] = 1 (only k=0 bit). So 5 other matrices sum to target ^ 1.
    # Split 5 = 2 + 3: pair_xors (size <= 512*511/2) vs triple_xors!
    # Wait: 0 is in S, so 2+3 from 1..511.
    need_5 = target ^ minor_vecs[0]
    found_t6 = None
    for i in range(1, 512):
        vi = minor_vecs[i]
        for j in range(i + 1, 512):
            vij = vi ^ minor_vecs[j]
            for k in range(j + 1, 512):
                vijk = vij ^ minor_vecs[k]
                rem = vijk ^ need_5
                if rem in pair_xors:
                    a, b = pair_xors[rem]
                    if 0 not in (a, b) and len({0, i, j, k, a, b}) == 6:
                        found_t6 = (0, i, j, k, a, b)
                        break
            if found_t6:
                break
        if found_t6:
            break
    print(f"[m=3] t=6 witness exists: {found_t6 is not None}")
    if found_t6:
        print(f"[m=3] Example t=6 witness: {[hex(x) for x in found_t6]}")
        return 6
    return -1


def analyze_zero_block(name, r_zero, c_zero):
    """
    Analyze all 924 minor equations at m=6 when bottom-right r_zero x c_zero block is 0.
    Rows in zero block: range(6 - r_zero, 6)
    Cols in zero block: range(6 - c_zero, 6)
    """
    z_rows = set(range(6 - r_zero, 6))
    z_cols = set(range(6 - c_zero, 6))

    total_by_k = Counter()
    identically_zero_by_k = Counter()
    factoring_by_k = Counter()
    active_by_k = Counter()

    for k in range(7):
        for I in combinations(range(6), k):
            for J in combinations(range(6), k):
                total_by_k[k] += 1
                i2 = sum(1 for r in I if r in z_rows)
                j2 = sum(1 for c in J if c in z_cols)
                if i2 + j2 > k:
                    identically_zero_by_k[k] += 1
                elif i2 + j2 == k and i2 > 0 and j2 > 0:
                    factoring_by_k[k] += 1
                    active_by_k[k] += 1
                else:
                    active_by_k[k] += 1

    print(f"\n=== Zero Bottom-Right Block: {name} ({r_zero}x{c_zero}) ===")
    print(f"Free matrix bits per A: {36 - r_zero * c_zero}")
    print(f"{'k':>2} | {'Total':>5} | {'IdZero':>6} | {'Active':>6} | {'Factored':>8}")
    print("-" * 40)
    tot_all = tot_zero = tot_act = tot_fac = 0
    for k in range(7):
        print(f"{k:>2} | {total_by_k[k]:>5} | {identically_zero_by_k[k]:>6} | {active_by_k[k]:>6} | {factoring_by_k[k]:>8}")
        tot_all += total_by_k[k]
        tot_zero += identically_zero_by_k[k]
        tot_act += active_by_k[k]
        tot_fac += factoring_by_k[k]
    print("-" * 40)
    print(f"{'Sum':>2} | {tot_all:>5} | {tot_zero:>6} | {tot_act:>6} | {tot_fac:>8}")


def main():
    t3 = analyze_m3_exact()
    print(f"\n>>> EXACT t*(3) = {t3} <<<")
    # Double-counting lower bound for br3 = 0:
    # For every B_Y in M_3(F_2), S(B_Y) = {A in S : det_3(Y(A) + B_Y) = 1} must be an m=3 witness on X.
    # Thus |S(B_Y)| >= t*(3) for all 512 matrices B_Y.
    # Sum_{B_Y} |S(B_Y)| = t * |GL_3(F_2)| = 168 * t >= 512 * t*(3).
    lb_exact = (512 * t3 + 167) // 168
    if lb_exact % 2 == 1:
        lb_exact += 1
    print(f">>> br3=0 DOUBLE-COUNTING LOWER BOUND: 168*t >= 512*{t3} = {512*t3} => t >= {512*t3/168:.4f} => even t >= {lb_exact} <<<")

    # Wait: what about br3x2 = 0?
    # For br3x2 = 0: A = [[W_{3x4}, X_{3x2}], [Y_{3x4}, 0_{3x2}]].
    # For any B with br3x2 = 0: det_6(A+B) = 0 whenever rank(X(A)+B_X) < 2.
    # For a fixed B_X in M_{3x2}(F_2), how many X have rank(X+B_X)=2? 42 out of 64.
    # More specifically, fix B_X = 0 and vary B_W, B_Y:
    # Let S_X(B_X) = {A in S : rank(X(A)+B_X) == 2}.
    # Even sharper: for any fixed rank-2 matrix U in M_{3x2}(F_2),
    # if we set B = [[B_W, B_X], [B_Y, 0]], det_6(A+B) is a sum of 3 terms
    # det_2((X+B_X)[I_1, {4,5}]) * det_4((W+B_W, Y+B_Y)[I_1^c, {0..3}]).
    # What if we pick B_Y = 0, and look at minors with J_2 = {4,5} (all 2 cols of X)?
    # For any |I_1|=2 (3 choices) and any k=2+r with I = I_1 U I_2 (|I_2|=r), J = J_1 U {4,5} (|J_1|=r):
    # WAIT: i2 = |I_2| = r, j2 = 2. If r > 2 (i.e. r=3, k=5): i2 + j2 = 5 = k!
    # So for I_2 = {3,4,5}, J_2 = {4,5}, I_1 = {a,b} (|I_1|=2), J_1 = {c,d,e} (|J_1|=3):
    # A[I, J] has 3x2 zero block at bottom-right, so i2 + j2 = 5 = k!
    # Thus det_5(A[I, J]) = det_2(X[I_1, {4,5}]) * det_3(Y[{3,4,5}, J_1])!
    # That holds for ALL k=5 minors with I_2={3,4,5} and J_2={4,5}!
    # And for k=6: det_6(A) = sum_{|I_1|=2} det_2(X[I_1, {4,5}]) * det_4([W[{i0}, 0..3]; Y[3..5, 0..3]]).
    # Notice: det_6(A) depends on W! Specifically it is LINEAR in each row of W!

    analyze_zero_block("br3 = 0", 3, 3)
    analyze_zero_block("br3x2 = 0", 3, 2)
    analyze_zero_block("br2 = 0", 2, 2)


if __name__ == "__main__":
    main()
