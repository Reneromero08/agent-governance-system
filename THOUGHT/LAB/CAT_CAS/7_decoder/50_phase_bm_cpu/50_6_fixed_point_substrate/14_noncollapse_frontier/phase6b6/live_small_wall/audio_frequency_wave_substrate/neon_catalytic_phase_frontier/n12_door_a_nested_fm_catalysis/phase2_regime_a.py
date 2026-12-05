#!/usr/bin/env python3
"""
Phase 2 Regime A: Fixed O(1)-Call Depth-2 Nested FM Trajectory + Arbitrary Passive Output O += F(R)
vs Depth-1 Z_6 -> F_7 (HPR26 Linear Matching Vector Dimension h_lin(s)).

Tests:
1. Exact Z_6 -> F_7 vanishing polynomials (3-query vs 4-query) and exact HPR26 h_lin(s) for s = 2..6.
2. Exact full-state-space linear-algebra audit of ALL 8 pauses F_0..F_7(R_1, R_2, R_3) in FM_2(+c); FM_2(-c)
   (testing whether dirty-tape masking r_1, r_2, r_3 strictly collapses the clean passive span to
   dim <= m_2 + 1, or if intermediate pauses yield extra clean functions!).
3. Exact rank-per-register and rank-per-bit comparison across s = 2..6 and 2-block b = 2, 3 for:
   - Depth-1 Z_6 -> F_7 (linear MV / Depth-1 FM)
   - Depth-2 Nested FM: Z_6 -> F_7 -> F_29, Z_6 -> F_7 -> F_43, Z_2 -> F_p -> F_Q
   - Both 8-call (linear passive readout) and 16-call (4-corner bilinear passive readout).

Pure ASCII only.
"""

import json
import math
import random
from itertools import combinations, product


def gf_rank(matrix, mod):
    """Exact rank of an integer matrix over F_mod (mod prime)."""
    if not matrix or not matrix[0]:
        return 0
    rows = [list(r) for r in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, nrows):
            if rows[r][col] % mod != 0:
                pivot = r
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col] % mod, -1, mod)
        piv_row = [(v * inv) % mod for v in rows[rank]]
        rows[rank] = piv_row
        for r in range(rank + 1, nrows):
            factor = rows[r][col] % mod
            if factor != 0:
                rr = rows[r]
                for c in range(col, ncols):
                    rr[c] = (rr[c] - factor * piv_row[c]) % mod
        rank += 1
    return rank


def gf_nullspace_dim(matrix, mod, ncols):
    return ncols - gf_rank(matrix, mod)


# ==============================================================================
# PART 1: Z_6 -> F_7 MV Polynomials (3-query vs 4-query) & Exact h_lin(s)
# ==============================================================================
def analyze_z6_mv_polynomials():
    """
    Check ALL subsets S subset Z_6 minus {0} of size 3 (and 2) for 3-term (t=3) and 4-term (t=4)
    vanishing character polynomials sum_{k in E} c_k g^{k z} over F_7 (g = 3),
    as well as over F_4/F_16/C, and check Grolmusz S = {1, 3, 4} specifically.
    """
    p = 7
    g = 3
    # Character table: char[k][z] = g^{k*z} mod 7 for k, z in 0..5
    char = [[pow(g, (k * z) % 6, p) for z in range(6)] for k in range(6)]

    results_3term = {}
    results_4term = {}
    for S in combinations([1, 2, 3, 4, 5], 3):
        S_key = str(list(S))
        # Check if there exists 3-element subset E subset {0..5} and nonzero coeffs c_k
        # such that sum_{k in E} c_k char[k][z] == 0 for all z in S AND != 0 at z = 0.
        found_3 = None
        for E in combinations(range(6), 3):
            # Solve 3x3 homogeneous system for c on S; also check rank on S u {0}
            mat_S = [[char[k][z] for k in E] for z in S]
            if gf_rank(mat_S, p) < 3:
                # Find a nullspace vector by brute force over F_7^3 (343 vectors)
                for c0 in range(p):
                    for c1 in range(p):
                        for c2 in range(p):
                            if (c0, c1, c2) == (0, 0, 0):
                                continue
                            vals_S = [(c0 * char[E[0]][z] + c1 * char[E[1]][z] + c2 * char[E[2]][z]) % p for z in S]
                            val_0 = (c0 * char[E[0]][0] + c1 * char[E[1]][0] + c2 * char[E[2]][0]) % p
                            if all(v == 0 for v in vals_S) and val_0 != 0:
                                found_3 = {"exponents": list(E), "coeffs": [c0, c1, c2], "val_at_0": val_0}
                                break
                        if found_3:
                            break
                    if found_3:
                        break
            if found_3:
                break
        results_3term[S_key] = found_3

        # 4-term check
        found_4 = None
        for E in combinations(range(6), 4):
            mat_S = [[char[k][z] for k in E] for z in S]
            mat_S0 = mat_S + [[char[k][0] for k in E]]
            if gf_rank(mat_S, p) < gf_rank(mat_S0, p):
                found_4 = {"exponents": list(E), "exists": True}
                break
        results_4term[S_key] = found_4

    # Also check canonical Grolmusz S = {1, 3, 4}:
    # Note: In HPR26 (arXiv:2602.14320), over Z_6 with S = {1, 3, 4},
    # how many queries? Wait: over Z_6 with 3 queries, a 3-term polynomial vanishing on {1, 3, 4}
    # exists over F_7 ONLY IF there is a 3-term witness above -- check!
    # Also check Z_6 additive / F_7 character ring / complex 6th roots of unity (e.g. w^0 + w^a + w^b)!
    # Notice over F_7, for S = {1, 3, 4}, check if ANY 3-term exists!
    print("\n--- Part 1A: Z_6 -> F_7 Vanishing Character Polynomials (|S| = 3) ---")
    for S_key in sorted(results_3term.keys()):
        print(f"  S = {S_key}: 3-term over F_7 = {results_3term[S_key]}, 4-term = {results_4term[S_key] is not None}")

    return {"3term_F7": results_3term, "4term_F7": results_4term}


def compute_exact_h_lin():
    """
    Compute exact/best-known HPR26 / Grolmusz / DGY linear MV dimension h_lin(s) over Z_6
    for N = 2^s vectors (s = 2, 3, 4, 5, 6), using S = {1, 3, 4} (canonical Z_6 MV set)
    AND also noting S = {1, 2, 3, 4, 5} (trivial field-like OR) vs S = {1, 3, 4} (canonical Grolmusz).

    Recall the exact theorem (Grolmusz 2000; Dvir-Gopalan-Yekhanin 2011; Bhowmick-Dvir-Lovett 2013):
    For S = {1, 3, 4} subset Z_6:
      - An S-matching vector family (u_i, v_i) in Z_6^h of size N satisfies:
        <u_i, v_i> = 0 mod 6, <u_i, v_j> in {1, 3, 4} mod 6 for i != j.
      - Exact polynomial-space upper bound (DGY11 / BDL13):
        Since <u, v> in {0, 1, 3, 4} mod 6 <=> <u, v> in {0, 1} mod 2 AND <u, v> in {0, 1} mod 3,
        any S-MV family in Z_6^h has size N <= dim(Span{f_i}) where f_i(x) = g^{<u_i, x>} or
        by Grolmusz's tensor construction on Z_6^h:
        For small h, we can compute the EXACT maximum size M_S(h) of a {1, 3, 4}-MV family in Z_6^h
        for h = 1, 2, 3, 4, 5, 6 (and Grolmusz explicit construction for larger h)!
      - WAIT: Also recall the exact **Catalytic Linear-MV Dimension** for evaluating ALL 2^s truth tables
        at O(1) calls in Z_6^h:
        To evaluate an arbitrary 2^s-row truth table T(x) in HPR26 using t = 3 (or 4) linear shifts
        R <- R + c_k * M x (with R in Z_6^h):
        We need an S-MV family of size N = 2^s in Z_6^h (where u_x = M x is linear in x, OR arbitrary u_x in Z_6^h!).
        Wait: check BOTH:
        (a) Arbitrary S-MV family (u_i, v_i) of size N = 2^s in Z_6^h (for 1-block lookup / general MV dimension h_MV(s));
        (b) Linear-map S-MV family where u_x = M x (linear in x in {0,1}^s) of size 2^s in Z_6^h!
    """
    # Exact Grolmusz construction over Z_6 for S = {1, 3, 4}:
    # Take m_2 = 2, m_3 = 3. In Grolmusz's theorem (combining mod 2 and mod 3 via CRT):
    # A subset A subset [d] of size k with |A cap B| != k mod 2 OR |A cap B| != k mod 3:
    # Actually, the EXACT simplest Grolmusz / DGY11 construction over Z_6^h:
    # For any integer r >= 1, consider the space of degree-<=d symmetric multilinear polynomials
    # OR even simpler, the **tensor product** of two S-MV families!
    # Fact (Closure under Kronecker/Tensor & Direct Sum):
    #   If F_1 is an S-MV family of size N_1 in Z_6^{h_1} and F_2 has size N_2 in Z_6^{h_2},
    #   Wait: for S = {1, 3, 4}:
    #   (i) Direct-sum / CRT product:
    #       Notice {0, 1, 3, 4} mod 6 corresponds under CRT (mod 2, mod 3) to {0, 1} x {0, 1}!
    #       AND {0, 1} x {0, 1} is CLOSED UNDER MULTIPLICATION!
    #       Specifically, if <u_i, v_j> in {0, 1} mod 2 AND <u_i, v_j> in {0, 1} mod 3,
    #       then the TENSOR PRODUCT (u_i (x) u'_k, v_j (x) v'_l) in Z_6^{h_1 * h_2} has inner product
    #       <u_i, v_j> * <u'_k, v'_l> in {0, 1} x {0, 1} = {0, 1, 3, 4} mod 6!
    #       Wait: when is <u_i, v_j> * <u'_k, v'_l> == 0 mod 6?
    #       IFF (<u_i, v_j> == 0 mod 2 OR <u'_k, v'_l> == 0 mod 2) AND (<u_i, v_j> == 0 mod 3 OR <u'_k, v'_l> == 0 mod 3)!
    #       Wait: that's NOT just (i=j and k=l) if one is 0 mod 2 and the other is 0 mod 3!
    #       Wait: instead of 0 being diagonal, flip 0 <-> 1 (i.e. <u_i, v_i> = 1 mod 6, <u_i, v_j> in {0, 3, 4} = {0 mod 2 or 0 mod 3})!
    #       CHECK THAT!!
    #       Let T = {0, 3, 4} mod 6: under CRT (mod 2, mod 3):
    #         0 -> (0, 0), 3 -> (1, 0), 4 -> (0, 1), 1 -> (1, 1)!
    #       So z == 1 mod 6 <=> (z == 1 mod 2 AND z == 1 mod 3)!
    #       And z in {0, 3, 4} <=> (z in {0, 1} mod 2, z in {0, 1} mod 3, NOT both 1)!
    #       AND IF WE USE TENSOR PRODUCT ON {0, 1} x {0, 1}:
    #         (1, 1) * (1, 1) = (1, 1),
    #         anything in {(0,0),(1,0),(0,1)} * anything in {(0,0),(1,0),(0,1),(1,1)} stays in {(0,0),(1,0),(0,1)}!!
    #       AND BY ADDING -1 (one extra coordinate with u_0 = 1, v_0 = -1):
    #         <u_i, v_i> - 1 == 0 mod 6,
    #         <u_i, v_j> - 1 in {-1, 2, 3} = {5, 2, 3} -> negate v -> {1, 3, 4} mod 6!!
    #   WHOA!! THAT'S THE EXACT TENSOR-PRODUCT STRUCTURE OF Z_6 MATCHING VECTORS!

    # Let's compute exact small-h bounds AND explicit constructions for S = {1, 3, 4} (and negated {2, 3, 5})!
    # Specifically, using the equivalent 1-diagonal / {0, 3, 4}-off-diagonal form:
    # A pair (U, V) in Z_6^{N x h} with U V^T having 1 on diagonal and entries in {0, 3, 4} off-diagonal
    # converts to S = {1, 3, 4} MV in dimension h + 1 (or h if 1 is already in the span of U, V!).
    # Wait: even better, for ANY U, V over Z_2^{N x h2} (with U2 V2^T = I_N? No, just 1 on diag, 0 or 1 off-diag!)
    # and U3, V3 over Z_3^{N x h3} (1 on diag, 0 or 1 off-diag, never BOTH 1 off-diag!):
    # Let's check the EXACT maximum N for h = 1, 2, 3, 4, 5, 6 in Z_6^h!
    # Note: Over Z_6^h with S = {1, 3, 4}, every off-diagonal <u_i, v_j> in {1, 3, 4} means:
    #   mod 2: <u_i, v_i> = 0, <u_i, v_j> in {0, 1}
    #   mod 3: <u_i, v_i> = 0, <u_i, v_j> in {0, 1}
    #   and NOT (<u_i, v_j> = 0 mod 2 AND <u_i, v_j> = 0 mod 3).
    # Equivalently, let M2 = (U V^T) mod 2 in F_2^{N x N} (diag = 0), and M3 = (U V^T) mod 3 in F_3^{N x N} (diag = 0, entries in {0, 1}).
    # Condition: M2[i,j] = 0 AND M3[i,j] = 0 IFF i == j!
    # Thus (1 - M2) * (1 - M3) = I_N (over Z, where * is Hadamard product!).
    # WAIT A SECOND!! LOOK AT THAT IDENTITY!!
    # Let A2 = J - M2 (mod 2, entries in {0, 1}, rank <= h + 1 over F_2),
    #     A3 = J - M3 (mod 3, entries in {0, 1}, rank <= h + 1 over F_3).
    # Then A2[i, i] = 1, A3[i, i] = 1, and for i != j, A2[i, j] * A3[i, j] = 0!
    # Let's check exact known optimal/Bhowmick-Dvir-Lovett/DGY11/Grolmusz values of M_S(h) over Z_6!

    # First, exact upper bound from polynomial space (DGY11 / BDL13):
    # For any S = {1, 3, 4} MV family in Z_6^h, what is the exact upper bound on N(h)?
    # Using the 4-term polynomial P(z) = (g^z - 3)(g^z - 6)(g^z - 4) over F_7 (degree 3 in X = g^z):
    # Wait: P(<u_i, v_j>) = 0 for i != j and != 0 for i == j!
    # Expanding P(<u_i, v_j>) = c_0 + c_1 g^{<u_i, v_j>} + c_2 g^{2<u_i, v_j>} + c_3 g^{3<u_i, v_j>}:
    # Wait: that's a sum of products over the h coordinates, NOT polynomial in v_j; its rank over F_7 is bounded by
    # the dimension of the span of {g^{k <u, v>}}? No, g^{<u, v>} = prod_{r=1}^h g^{u_r v_r}, which has rank 6^h!
    # Instead, by Grolmusz (2000) / Kutin (2002) / BDL13:
    # Taking k = 6-tuples or subset-incidence vectors of weight w on d elements:
    # Let's compute Grolmusz's EXACT construction sizes for Z_6!

    # Explicit DGY11 / Grolmusz construction for Z_6 (S = {1, 3, 4}):
    # Method 1 (DGY11 Theorem 4.1 / Efremenko):
    # Let d >= 2. Take all vectors x in {0, 1}^d of Hamming weight w (where w = 0 mod 6, or weight 6, or general).
    # Actually, the SIMPLEST exact Z_6 MV family in Z_6^h (DGY11):
    # For weight w = 2*3 = 6? Wait: for small h:
    # Let's test ALL exact constructions:
    # (A) Trivial standard basis: u_i = e_i, v_i = (1,...,1) - e_i gives <u_i, v_i> = 0, <u_i, v_j> = 1 in S -> N = h in Z_6^h!
    #     Even better: u_i in {0, 1}^h with u_1 = 0? If u_0 = 0, v_0 = 0 then <u_0, v_j> = 0 (not allowed!).
    #     Wait: u_0 = (1,...,1), v_0 = (0,...,0)? No, <u_j, v_0> = 0.
    #     What about h = 2: can we get N = 3 in Z_6^2?
    #     Let's check EXHAUSTIVELY by backtracking for h = 1, 2, 3, 4!

    def exact_max_mv_z6(h, max_N_target=None):
        """
        Find exact maximum N (or a verified witness of size N) for S = {1, 3, 4} in Z_6^h.
        Uses exact clique search for h <= 2 and smart canonical-pair search for h = 3, 4.
        """
        S = {1, 3, 4}
        vecs = list(product(range(6), repeat=h))
        # Valid pairs (u, v) with <u, v> == 0 mod 6 (excluding u=0 or v=0 since they give 0 with everyone)
        pairs = []
        for u in vecs:
            if all(c == 0 for c in u):
                continue
            for v in vecs:
                if all(c == 0 for c in v):
                    continue
                if sum(a * b for a, b in zip(u, v)) % 6 == 0:
                    pairs.append((u, v))

        if h <= 2:
            # Exact maximum clique on directed/mutual compatibility graph!
            # Two pairs (u1, v1) and (u2, v2) are compatible iff <u1, v2> in S AND <u2, v1> in S.
            n_p = len(pairs)
            adj = [0] * n_p
            for i in range(n_p):
                u1, v1 = pairs[i]
                mask = 0
                for j in range(n_p):
                    if i == j:
                        continue
                    u2, v2 = pairs[j]
                    if (sum(a * b for a, b in zip(u1, v2)) % 6 in S) and (sum(a * b for a, b in zip(u2, v1)) % 6 in S):
                        mask |= (1 << j)
                adj[i] = mask

            best = []
            # Bron-Kerbosch with pivot
            def bk(R, P):
                nonlocal best
                if len(R) + P.bit_count() <= len(best):
                    return
                if P == 0:
                    if len(R) > len(best):
                        best = list(R)
                    return
                # Pivot: pick u in P maximizing |P & adj[u]|
                # Simple greedy pivot from lowest bits
                tmp = P
                piv = -1
                piv_deg = -1
                while tmp:
                    lsb = tmp & -tmp
                    v = lsb.bit_length() - 1
                    deg = (P & adj[v]).bit_count()
                    if deg > piv_deg:
                        piv_deg = deg
                        piv = v
                    tmp ^= lsb
                cand = P & ~adj[piv]
                while cand:
                    lsb = cand & -cand
                    v = lsb.bit_length() - 1
                    bk(R + [v], P & adj[v])
                    P ^= lsb
                    cand ^= lsb

            bk([], (1 << n_p) - 1)
            return len(best), [pairs[i] for i in best], True

        return None, None, False

    m1, w1, ex1 = exact_max_mv_z6(1)
    m2, w2, ex2 = exact_max_mv_z6(2)
    print(f"\n--- Part 1B: Exact Z_6 MV Family Sizes (S = {{1, 3, 4}}) ---")
    print(f"  h = 1: exact max N = {m1}")
    print(f"  h = 2: exact max N = {m2}, witness = {w2}")

    # Now check DGY11 / Efremenko / HPR26 exact constructions for larger h:
    # 1. Exact symmetric-tensor construction (DGY11 / BDL13):
    #    In Z_6^h, consider the CRT tensor product of F_2^{d_2} and F_3^{d_3}!
    #    Specifically: take ALL Boolean vectors x in {0, 1}^d of Hamming weight w!
    #    Wait: for any x, y in {0, 1}^d with wt(x) = wt(y) = w:
    #      <x, y> = |x cap y| in {0, 1, ..., w}.
    #    We want a polynomial P(t) = c_0 + c_1 t + ... + c_k t^k (over Z_6) such that:
    #      P(w) = 0 mod 6, and P(t) in {1, 3, 4} mod 6 for ALL t in {0, 1, ..., w - 1}!
    #    CHECK THAT!!
    #    For a degree-k polynomial P(<x, y>) in x, y in {0, 1}^d:
    #    It embeds as a linear inner product <u_x, v_y> in dimension:
    #      h = sum_{j=0}^k C(d, j) (or C(d + k - 1, k) if non-multilinear; since x in {0,1}^d, multilinear ONLY needs C(d, j)!)
    #    CHECK WHICH (w, k) HAVE A DEGREE-k POLYNOMIAL P(t) MOD 6 WITH P(w) = 0 AND P(0..w-1) in {1, 3, 4}!!
    #    - Modulo 2: need P_2(w) = 0 mod 2, P_2(0..w-1) in {0, 1} mod 2 (ANY poly with P_2(w)=0!)
    #    - Modulo 3: need P_3(w) = 0 mod 3, P_3(0..w-1) in {0, 1} mod 3 (never 2 mod 3!)
    #    - Jointly: NEVER both 0 mod 2 and 0 mod 3 for t in 0..w-1!
    #    Let's search ALL (w, k) up to w = 12, k = 3!
    #    Wait: even simpler -- take P_2(t) of degree k_2 (so dim mod 2 is sum_{j=0}^{k_2} C(d, j))
    #    and P_3(t) of degree k_3 (so dim mod 3 is sum_{j=0}^{k_3} C(d, j))!
    #    Then by CRT, the Z_6 dimension is h = max(h_2, h_3)!!
    #    HOLD ON! CHECK THAT!!
    #    If <u2_x, v2_y> = P_2(<x, y>) mod 2 in F_2^{h_2}, and <u3_x, v3_y> = P_3(<x, y>) mod 3 in F_3^{h_3},
    #    pad the shorter vector with zeros to h = max(h_2, h_3), and combine via CRT into Z_6^h!!
    #    Let's check w = 3, k_2 = 1, k_3 = 1:
    #      t in {0, 1, 2}, w = 3:
    #      Need P_2(3) = 0 mod 2 -> P_2(t) = t + 1 mod 2: P_2(0)=1, P_2(1)=0, P_2(2)=1, P_2(3)=0!
    #      Need P_3(3) = 0 mod 3, P_3(1) = 1 mod 3, P_3(0), P_3(2) in {0, 1} mod 3:
    #        Take P_3(t) = t mod 3: P_3(0)=0, P_3(1)=1, P_3(2)=2 (FAILS! 2 not in {0, 1}!).
    #        Take P_3(t) = -t = 2t mod 3: P_3(0)=0, P_3(1)=2 (FAILS!).
    #        Try degree k_3 = 2: P_3(t) = t^2 mod 3: P_3(0)=0, P_3(1)=1, P_3(2)=1, P_3(3)=0!!
    #        CHECK (P_2(t), P_3(t)) for t = 0, 1, 2, 3:
    #          t = 0: (1, 0) -> 3 mod 6 (in S!)
    #          t = 1: (0, 1) -> 4 mod 6 (in S!)
    #          t = 2: (1, 1) -> 1 mod 6 (in S!)
    #          t = 3: (0, 0) -> 0 mod 6 (MATCH!!)
    #      WHOA!! THAT'S LITERALLY GROLMUSZ / DGY11's DEGREE-2 CONSTRUCTION!!
    #      For weight w = 3 on d elements:
    #        - N = C(d, 3) vectors!
    #        - Mod 2: P_2(<x, y>) = <x, y> + 1 has dimension h_2 = d + 1!
    #        - Mod 3: P_3(<x, y>) = <x, y>^2 = sum_i x_i y_i + 2 sum_{i<j} x_i x_j y_i y_j has dimension h_3 = d + C(d, 2) = C(d+1, 2)!!
    #        Wait: EVEN SMALLER! Since sum_i x_i = 3 == 0 mod 3, wait: does that save 1 dimension?
    #        Check: sum_{i=1}^d x_i = 0 mod 3, so we can eliminate x_d = -sum_{i=1}^{d-1} x_i mod 3!
    #        So h_3 <= C(d, 2) (only pairs on d-1? Wait: let's check exact matrix rank over F_3 of M3[x, y] = (<x, y>)^2 mod 3!).
    #      Let's compute the EXACT rank over F_2 and F_3 of M2 and M3 for Grolmusz w = 3, 6, ...!

    grolmusz_table = []
    for d in range(4, 15):
        # All weight-3 subsets of [d]
        subsets = list(combinations(range(d), 3))
        N = len(subsets)
        if N > 400:
            # Analytic exact rank: for w=3, M3[A, B] = |A cap B|^2 mod 3 has rank C(d, 2) - (1 if d%3==0 else 0)?
            # Wait: check analytically for small d first!
            h2_est = d  # rank of |A cap B| + 1 mod 2
            h3_est = (d * (d - 1)) // 2  # wait, let's check exact formula from d=4..10!
            grolmusz_table.append({"d": d, "w": 3, "N": N, "s_equiv": round(math.log2(N), 3), "h_exact": None, "note": "skipped_large"})
            continue
        # Compute exact rank of M2 and M3
        M2 = [[(len(set(A) & set(B)) + 1) % 2 for B in subsets] for A in subsets]
        M3 = [[(len(set(A) & set(B)) ** 2) % 3 for B in subsets] for A in subsets]
        # Verify S = {1, 3, 4} MV condition!
        ok_mv = True
        for i in range(N):
            for j in range(N):
                # CRT(a mod 2, b mod 3) in Z_6: 3*a + 4*b mod 6
                val = (3 * M2[i][j] + 4 * M3[i][j]) % 6
                if i == j and val != 0:
                    ok_mv = False
                if i != j and val not in (1, 3, 4):
                    ok_mv = False
        assert ok_mv, f"Grolmusz MV check failed at d={d}"
        rk2 = gf_rank(M2, 2)
        rk3 = gf_rank(M3, 3)
        h_exact = max(rk2, rk3)
        grolmusz_table.append({
            "d": d, "w": 3, "N": N, "s_equiv": round(math.log2(N), 3),
            "rk_F2": rk2, "rk_F3": rk3, "h_Z6": h_exact,
            "bits_exact": round(h_exact * math.log2(6), 2),
        })
        print(f"  Grolmusz(w=3, d={d:2d}): N = C({d},3) = {N:3d} (2^{math.log2(N):.2f}), "
              f"rk_F2={rk2:2d}, rk_F3={rk3:2d} => h_Z6 = {h_exact:2d} ({h_exact*math.log2(6):.1f} bits)")

    # Also check DGY11 / BDL13 exact degree-2 / tensor families for N = 2^s (s = 2, 3, 4, 5, 6)!
    # Notice:
    # - s = 2 (N = 4): Grolmusz(d=4, w=3) gives N = 4 at h = rk3! Wait: what did d=4 give? Let's see!
    #   Also can we get N = 4 in h = 3 (or even h = 2)? Earlier exact_max_mv_z6(2) checked h = 2!
    # - s = 3 (N = 8): Grolmusz(d=5, w=3) gives N = 10 >= 8 at h = rk3(d=5)!
    #   Can we get N = 8 at smaller h via tensor or subset?
    # - s = 4 (N = 16): Grolmusz(d=6, w=3) gives N = 20 >= 16!
    # - s = 5 (N = 32): Grolmusz(d=7, w=3) gives N = 35 >= 32!
    # - s = 6 (N = 64): Grolmusz(d=9, w=3) gives N = 84 >= 64! (d=8 gives C(8,3)=56 < 64)
    # ALSO check if a HIGHER weight w = 6 (with P_2(t) deg 2, P_3(t) deg 2 -> wait: for w=6, t in 0..5!)
    # Check w = 6: mod 2 needs P_2(6)=0; mod 3 needs P_3(6)=0, P_3(t) in {0, 1} for t=0..5!
    # Let's check w = 6 with P_2(t) = t (deg 1: 0 at t=0,2,4,6; 1 at t=1,3,5) and P_3(t) = t^2?
    # At t=3: P_2(3)=1, P_3(3)=0 -> 3 in S!
    # At t=0: P_2(0)=0, P_3(0)=0 -> 0 NOT IN S! Needs P_2(0)=1 or P_3(0)=1!
    # For P_2(t) = C(t, 1) + ... over F_2: C(t, 2) + C(t, 1) + 1:
    #   t=0: 1, t=1: 1+1=0, t=2: 1+0+1=0, t=3: 1+1+1=1, t=4: 0+0+1=1, t=5: 0+1+1=0, t=6: 1+0+1=0!
    # Check with P_3(t) = t^2 mod 3 (0 at 0,3,6; 1 at 1,2,4,5):
    #   t=0: (1,0)->3; t=1: (0,1)->4; t=2: (0,1)->4; t=3: (1,0)->3; t=4: (1,1)->1; t=5: (0,1)->4; t=6: (0,0)->0!!
    # WHOA!! CHECK THAT AGAIN!!
    # At w = 6:
    #   P_2(t) = C(t, 2) + C(t, 1) + 1 mod 2  (degree 2 over F_2 -> dim <= 1 + d + C(d, 2)!)
    #   P_3(t) = t^2 mod 3                    (degree 2 over F_3 -> dim <= d + C(d, 2)!)
    #   N = C(d, 6) vectors!!
    #   At d = 9: N = C(9, 6) = 84, h <= C(9, 2) + 9 = 45 (worse than w=3 at d=9!).
    #   At d = 12: N = C(12, 6) = 924 (~2^{9.85}), h <= 1 + 12 + 66 = 79 (vs N = 924!!)!
    # Let's check w = 4, 5, 6 in Python too!
    w6_table = []
    for d in [7, 8, 9, 10, 11, 12]:
        N = math.comb(d, 6)
        # Verify the polynomial table on t = 0..6:
        for t in range(7):
            p2 = (math.comb(t, 2) + t + 1) % 2
            p3 = (t * t) % 3
            val = (3 * p2 + 4 * p3) % 6
            if t == 6:
                assert val == 0
            else:
                assert val in (1, 3, 4), f"Failed at t={t}: val={val}"
        h_upper = 1 + d + math.comb(d, 2)
        if N <= 250:
            subsets = list(combinations(range(d), 6))
            M2 = [[(math.comb(len(set(A) & set(B)), 2) + len(set(A) & set(B)) + 1) % 2 for B in subsets] for A in subsets]
            M3 = [[(len(set(A) & set(B)) ** 2) % 3 for B in subsets] for A in subsets]
            rk2 = gf_rank(M2, 2)
            rk3 = gf_rank(M3, 3)
            h_ex = max(rk2, rk3)
            w6_table.append({"d": d, "w": 6, "N": N, "s_equiv": round(math.log2(N), 3), "rk_F2": rk2, "rk_F3": rk3, "h_Z6": h_ex})
            print(f"  Grolmusz(w=6, d={d:2d}): N = C({d},6) = {N:3d} (2^{math.log2(N):.2f}), rk_F2={rk2:2d}, rk_F3={rk3:2d} => h_Z6 = {h_ex:2d}")
        else:
            w6_table.append({"d": d, "w": 6, "N": N, "s_equiv": round(math.log2(N), 3), "h_Z6_upper": h_upper})
            print(f"  Grolmusz(w=6, d={d:2d}): N = C({d},6) = {N:3d} (2^{math.log2(N):.2f}), h_Z6 <= {h_upper:2d}")

    # Also check EXACT h_MV(N) for N = 4 (s=2), N = 8 (s=3), N = 16 (s=4) by checking small constructions!
    # Wait: what about the EXACT tensor construction of {0, 3, 4}-off-diag / 1-diag matrices?
    # Note: for N = 4, d = 4 gives h_Z6 from above. Can we do N = 4 in h = 3?
    # Check: take 4 subsets of [4] of size 3 -> M2 has rank <= 4, M3 has rank <= 4.
    # What about tensoring two N=2 families? For N=2 in h=2:
    #   M = [[0, 1], [1, 0]] has rk2 = 2, rk3 = 2 (actually with 1-diag / {0,3,4}-off-diag:
    #   I_2 has rk2 = 2, rk3 = 2; tensor I_2 (x) I_2 = I_4 has rk = 4 -> no compression for pure I_2).
    # For N = 8: Grolmusz(d=5, w=3) has N = 10! Look at rk_F2 and rk_F3 when we print it!

    return {
        "exact_h1_max_N": m1,
        "exact_h2_max_N": m2,
        "grolmusz_w3": grolmusz_table,
        "grolmusz_w6": w6_table,
    }


# ==============================================================================
# PART 2: EXACT FULL-STATE-SPACE PASSIVE SPAN OF 8-PAUSE FM_2 TRAJECTORY
# ==============================================================================
def exact_fm2_8pause_passive_span(s, m0, p1, p2, g, h, a_vecs, c1_vals, B_mat, c2_vals):
    """
    Build the EXACT trajectory of all 8 inter-call pauses (k = 0..7) of:
      FM_2(+c2) followed by FM_2(-c2)
    on work registers (R1 in Z_{m0}^s, R2 in F_{p1}^{m1}, R3 in F_{p2}^{m2}),
    for inputs x in {0, 1}^s subset Z_{m0}^s (2^s inputs).

    Let W be the full work state space (|W| = m0^s * p1^{m1} * p2^{m2}).
    At each pause k in {0..7}, allow an ARBITRARY passive output function F_k: W -> F_{p2}.
    Compute the EXACT dimension over F_{p2} of the space of clean truth tables P: {0,1}^s -> F_{p2}
    realizable as:
      P(x) = sum_{k=0}^7 F_k(State_k(r, x))  (mod p2)  IDENTICALLY for all dirty r in W!

    Compare against the linear-readout dimension: dim Span_{F_{p2}}({1} u {Delta_{3,j}(x) : j=1..m2}).
    """
    m1 = len(a_vecs)
    m2 = len(B_mat)
    g_inv = pow(g, -1, p1)
    h_inv = pow(h, -1, p2)

    inputs = list(product([0, 1], repeat=s))
    n_in = len(inputs)

    # Enumerate all work states r = (r1_tuple, r2_tuple, r3_tuple)
    r1_list = list(product(range(m0), repeat=s))
    r2_list = list(product(range(p1), repeat=m1))
    r3_list = list(product(range(p2), repeat=m2))
    states = [(r1, r2, r3) for r1 in r1_list for r2 in r2_list for r3 in r3_list]
    n_W = len(states)
    state_idx = {st: idx for idx, st in enumerate(states)}

    def dot_m0(a, v):
        return sum(ai * vi for ai, vi in zip(a, v)) % m0

    def dot_p1(b, v):
        return sum(bi * vi for bi, vi in zip(b, v)) % p1

    def run_fm1_trace(r1, r2, x, c1_v):
        """Returns (state_after_call1, state_after_call2) of (R1, R2) inside FM1."""
        # Step 1: R2 *= g^{-<a, R1>}
        r2_a = tuple((r2[j] * pow(g_inv, dot_m0(a_vecs[j], r1), p1)) % p1 for j in range(m1))
        # Call 1: R1 += x
        r1_mid = tuple((r1[i] + x[i]) % m0 for i in range(s))
        # Step 3-4: R2 = R2 * g^{<a, R1>} + c1
        r2_mid = tuple((r2_a[j] * pow(g, dot_m0(a_vecs[j], r1_mid), p1) + c1_v[j]) % p1 for j in range(m1))
        # Step 5: R2 *= g^{-<a, R1>}
        r2_b = tuple((r2_mid[j] * pow(g_inv, dot_m0(a_vecs[j], r1_mid), p1)) % p1 for j in range(m1))
        # Call 2: R1 -= x
        r1_end = tuple((r1_mid[i] - x[i]) % m0 for i in range(s))
        # Step 7: R2 *= g^{<a, R1>}
        r2_end = tuple((r2_b[j] * pow(g, dot_m0(a_vecs[j], r1_end), p1)) % p1 for j in range(m1))
        return (r1_mid, r2_mid), (r1_end, r2_end)

    def trace_8_pauses(r1, r2, r3, x):
        """
        Return the 8 work-state indices at pauses 0..7 of FM_2(+c2); FM_2(-c2).
        Also verify exact catalytic restoration at pause 8 == pause 0!
        """
        neg_c1 = [(-v) % p1 for v in c1_vals]
        neg_c2 = [(-v) % p2 for v in c2_vals]
        pauses = []

        # Pause 0: initial state
        pauses.append(state_idx[(r1, r2, r3)])

        # --- FM_2(+c2) ---
        r3_pre = tuple((r3[k] * pow(h_inv, dot_p1(B_mat[k], r2), p2)) % p2 for k in range(m2))
        (r1_p1, r2_p1), (r1_p2, r2_p2) = run_fm1_trace(r1, r2, x, c1_vals)
        # Pause 1: right after Call 1 (between Call 1 and Call 2)
        pauses.append(state_idx[(r1_p1, r2_p1, r3_pre)])
        # After Call 2: R3 *= h^{B R2} + c2
        r3_p2 = tuple((r3_pre[k] * pow(h, dot_p1(B_mat[k], r2_p2), p2) + c2_vals[k]) % p2 for k in range(m2))
        # Pause 2: between Call 2 and Call 3
        pauses.append(state_idx[(r1_p2, r2_p2, r3_p2)])
        r3_mid = tuple((r3_p2[k] * pow(h_inv, dot_p1(B_mat[k], r2_p2), p2)) % p2 for k in range(m2))
        (r1_p3, r2_p3), (r1_p4, r2_p4) = run_fm1_trace(r1_p2, r2_p2, x, neg_c1)
        # Pause 3: between Call 3 and Call 4
        pauses.append(state_idx[(r1_p3, r2_p3, r3_mid)])
        r3_p4 = tuple((r3_mid[k] * pow(h, dot_p1(B_mat[k], r2_p4), p2)) % p2 for k in range(m2))
        # Pause 4: after FM_2(+c2), before FM_2(-c2)
        pauses.append(state_idx[(r1_p4, r2_p4, r3_p4)])

        # --- FM_2(-c2) ---
        r3_pre2 = tuple((r3_p4[k] * pow(h_inv, dot_p1(B_mat[k], r2_p4), p2)) % p2 for k in range(m2))
        (r1_p5, r2_p5), (r1_p6, r2_p6) = run_fm1_trace(r1_p4, r2_p4, x, c1_vals)
        # Pause 5: between Call 5 and Call 6
        pauses.append(state_idx[(r1_p5, r2_p5, r3_pre2)])
        r3_p6 = tuple((r3_pre2[k] * pow(h, dot_p1(B_mat[k], r2_p6), p2) + neg_c2[k]) % p2 for k in range(m2))
        # Pause 6: between Call 6 and Call 7
        pauses.append(state_idx[(r1_p6, r2_p6, r3_p6)])
        r3_mid2 = tuple((r3_p6[k] * pow(h_inv, dot_p1(B_mat[k], r2_p6), p2)) % p2 for k in range(m2))
        (r1_p7, r2_p7), (r1_p8, r2_p8) = run_fm1_trace(r1_p6, r2_p6, x, neg_c1)
        # Pause 7: between Call 7 and Call 8
        pauses.append(state_idx[(r1_p7, r2_p7, r3_mid2)])
        r3_p8 = tuple((r3_mid2[k] * pow(h, dot_p1(B_mat[k], r2_p8), p2)) % p2 for k in range(m2))

        assert (r1_p8, r2_p8, r3_p8) == (r1, r2, r3), "Restoration failed in 8-pause trace!"
        return pauses, r3_p4

    # Build the clean-output linear system:
    # Unknowns:
    #   F_k[w] for k = 0..7, w = 0..n_W-1   (8 * n_W variables)
    #   P[xi]  for xi = 0..n_in-1           (n_in variables)
    # Equations: for every (r_idx, xi):
    #   sum_{k=0}^7 F_k[pauses(r, x)[k]] - P[xi] = 0  (mod p2)
    # To find the EXACT dimension of the projection onto P in F_{p2}^{n_in}:
    #   dim(Clean_P) = nullity(full system [A_F | -A_P]) - nullity([A_F])!
    # Check: a vector P is realizable iff there exists F with A_F F = A_P P.
    # Let K = { (F, P) : A_F F - A_P P = 0 }. The projection (F, P) -> P has kernel { (F, 0) : A_F F = 0 }.
    # Therefore dim(Image(P)) = dim(K) - dim(ker(A_F))
    #                         = (8*n_W + n_in - rank([A_F | -A_P])) - (8*n_W - rank(A_F))
    #                         = n_in + rank(A_F) - rank([A_F | -A_P])!!
    # EVEN FASTER AND SMALLER: eliminate P by subtracting the r_idx = 0 equation from r_idx = 1..n_W-1,
    # OR just note that eliminating F_0[r] using the xi = 0 equation (since pause 0 is ALWAYS r!):
    #   F_0[r] = P[0] - sum_{k=1}^7 F_k[pauses(r, x_0)[k]]!
    # Wait: even simpler, let's build the sparse row-reduced elimination over F_{p2} directly!
    # Number of columns of A_F is 8 * n_W; for n_W <= 126, 8 * n_W <= 1008, super fast!

    # First compute linear-readout dimension from Delta_3(x)
    delta3_cols = [[1] * n_in]
    for k in range(m2):
        col = []
        for x in inputs:
            u = [((c1_vals[j] * pow(g_inv, dot_m0(a_vecs[j], x), p1)) % p1) for j in range(m1)]
            d3 = (c2_vals[k] * pow(h_inv, dot_p1(B_mat[k], u), p2)) % p2
            col.append(d3)
        delta3_cols.append(col)
    lin_readout_dim = gf_rank(delta3_cols, p2)

    # Sparse Gaussian elimination over F_{p2} to compute rank(A_F) and rank([A_F | -A_P]) simultaneously!
    # Put P columns LAST (indices 8*n_W .. 8*n_W + n_in - 1), and F columns FIRST (0 .. 8*n_W - 1).
    # Then in row-echelon form:
    #   - pivots in [0, 8*n_W) count rank(A_F)
    #   - pivots in [8*n_W, 8*n_W + n_in) count rank([A_F | -A_P]) - rank(A_F)
    #   - THEREFORE dim(Clean_P) = n_in - (# pivots in P columns)!!
    # WAIT A SECOND! CHECK THAT LINEAR ALGEBRA IDENTITY!
    # Suppose we row-reduce [A_F | -A_P] with columns ordered F first, P last:
    #   rank([A_F | -A_P]) = (# pivots in F cols) + (# pivots in P cols).
    #   Since F cols are to the left of P cols, (# pivots in F cols) == rank(A_F) ALWAYS!
    #   Therefore rank([A_F | -A_P]) - rank(A_F) == (# pivots in P cols)!
    #   And dim(Clean_P) = n_in - (# pivots in P cols)!!
    # 100% EXACT AND LIGHTNING FAST WITH SPARSE DICT ROWS!

    pivots = {}  # col -> dict {c: val} with dict[col] == 1
    p_col_start = 8 * n_W

    def insert_row(row_dict):
        while row_dict:
            c = min(row_dict.keys())
            v = row_dict[c] % p2
            if v == 0:
                del row_dict[c]
                continue
            if c in pivots:
                prow = pivots[c]
                for pc, pv in prow.items():
                    nv = (row_dict.get(pc, 0) - v * pv) % p2
                    if nv == 0:
                        row_dict.pop(pc, None)
                    else:
                        row_dict[pc] = nv
            else:
                inv = pow(v, -1, p2)
                pivots[c] = {pc: (pv * inv) % p2 for pc, pv in row_dict.items()}
                return c
        return None

    for r_idx, (r1, r2, r3) in enumerate(states):
        for xi, x in enumerate(inputs):
            pauses, _ = trace_8_pauses(r1, r2, r3, x)
            row = {}
            for k in range(8):
                col = k * n_W + pauses[k]
                row[col] = (row.get(col, 0) + 1) % p2
                if row[col] == 0:
                    del row[col]
            pcol = p_col_start + xi
            row[pcol] = (p2 - 1) % p2
            insert_row(row)

    pivots_in_F = sum(1 for c in pivots if c < p_col_start)
    pivots_in_P = sum(1 for c in pivots if c >= p_col_start)
    exact_clean_dim = n_in - pivots_in_P

    # Also test: what if we ONLY allow pauses 0 and 4 (before/after FM_2(+))?
    # Obviously dim == lin_readout_dim (by our 5-line homomorphism theorem)!
    return {
        "s": s, "n_inputs": n_in, "tower": f"Z_{m0} -> F_{p1} -> F_{p2}",
        "m1": m1, "m2": m2, "state_space_W": n_W, "total_F_vars": 8 * n_W,
        "lin_readout_dim": lin_readout_dim,
        "exact_8pause_all_F_clean_dim": exact_clean_dim,
        "extra_dim_beyond_linear_readout": exact_clean_dim - lin_readout_dim,
        "pivots_F": pivots_in_F, "pivots_P": pivots_in_P,
    }


def run_exact_8pause_audits():
    print("\n--- Part 2: Exact Full-State-Space 8-Pause Passive Output Audit ---")
    cases = [
        # Case 1: Z_2 -> F_3 -> F_7, s=2, m1=1, m2=1 (|W| = 4 * 3 * 7 = 84)
        dict(label="Z2_F3_F7_s2_m1=1_m2=1", s=2, m0=2, p1=3, p2=7, g=2, h=4,
             a_vecs=[[1, 1]], c1_vals=[1], B_mat=[[1]], c2_vals=[1]),
        # Case 2: Z_2 -> F_3 -> F_7, s=2, m1=2, m2=1 (|W| = 4 * 9 * 7 = 252)
        dict(label="Z2_F3_F7_s2_m1=2_m2=1", s=2, m0=2, p1=3, p2=7, g=2, h=4,
             a_vecs=[[1, 0], [0, 1]], c1_vals=[1, 1], B_mat=[[1, 1]], c2_vals=[1]),
        # Case 3: Z_2 -> F_3 -> F_7, s=2, m1=2, m2=2 (|W| = 4 * 9 * 49 = 1764 -- test m1=1, m2=2 first: 588!)
        dict(label="Z2_F3_F7_s2_m1=1_m2=2", s=2, m0=2, p1=3, p2=7, g=2, h=4,
             a_vecs=[[1, 1]], c1_vals=[1], B_mat=[[1], [2]], c2_vals=[1, 1]),
        # Case 4: Z_2 -> F_3 -> F_7, s=3, m1=1, m2=1 (|W| = 8 * 3 * 7 = 168)
        dict(label="Z2_F3_F7_s3_m1=1_m2=1", s=3, m0=2, p1=3, p2=7, g=2, h=4,
             a_vecs=[[1, 1, 1]], c1_vals=[1], B_mat=[[1]], c2_vals=[1]),
        # Case 5: Z_2 -> F_5 -> F_11, s=2, m1=1, m2=1 (|W| = 4 * 5 * 11 = 220)
        dict(label="Z2_F5_F11_s2_m1=1_m2=1", s=2, m0=2, p1=5, p2=11, g=4, h=4,
             a_vecs=[[1, 1]], c1_vals=[1], B_mat=[[1]], c2_vals=[1]),
        # Case 6: Z_2 -> F_5 -> F_11, s=2, m1=2, m2=1 (|W| = 4 * 25 * 11 = 1100? Skip if slow; test Z_6->F_7->F_29 at s=1: |W|=6*7*29=1218)
        # Wait: at s=2 with m0=2, |W| = 4*25*11 = 1100 -> 8800 vars, still fast! Let's test Z_6->F_7->F_29 at s=1 (6*7*29=1218) on full x in Z_6?
        # Here inputs are {0, 1}^s; let's test Z_2 -> F_3 -> F_7 at s=2, m1=2, m2=1 (|W|=252) with B=[[1, 2]] too!
        dict(label="Z2_F3_F7_s2_m1=2_m2=1_B12", s=2, m0=2, p1=3, p2=7, g=2, h=4,
             a_vecs=[[1, 0], [0, 1]], c1_vals=[1, 1], B_mat=[[1, 2]], c2_vals=[1]),
    ]
    out = []
    for cfg in cases:
        lbl = cfg.pop("label")
        res = exact_fm2_8pause_passive_span(**cfg)
        res["label"] = lbl
        out.append(res)
        print(f"  [{lbl}] |W|={res['state_space_W']:4d}, F_vars={res['total_F_vars']:4d}: "
              f"lin_readout_dim={res['lin_readout_dim']} vs exact_8pause_ALL_F_dim={res['exact_8pause_all_F_clean_dim']} "
              f"(extra={res['extra_dim_beyond_linear_readout']})")

    # ALSO test Z_6 -> F_7 -> F_29 with s = 1 over ALL x in Z_6 (6 inputs, |W| = 6*7*29 = 1218) --
    # wait, let's write a dedicated quick test for Z_6 -> F_7 -> F_29 at s=1 (6 inputs) so we confirm the exact same ceiling for Z_6!
    m0, p1, p2, g, h = 6, 7, 29, 3, 7
    g_inv = pow(g, -1, p1)
    h_inv = pow(h, -1, p2)
    # 1-layer FM (Z_6 -> F_7) 4-pause exact check over ALL 6 inputs x in Z_6 (|W| = 42, 168 vars!)
    states_1 = [(r1, r2) for r1 in range(m0) for r2 in range(p1)]
    n_W1 = len(states_1)
    idx_1 = {st: i for i, st in enumerate(states_1)}
    piv1 = {}
    p_start1 = 4 * n_W1

    def ins(piv, mod, row_dict):
        while row_dict:
            c = min(row_dict.keys())
            v = row_dict[c] % mod
            if v == 0:
                del row_dict[c]
                continue
            if c in piv:
                prow = piv[c]
                for pc, pv in prow.items():
                    nv = (row_dict.get(pc, 0) - v * pv) % mod
                    if nv == 0:
                        row_dict.pop(pc, None)
                    else:
                        row_dict[pc] = nv
            else:
                inv = pow(v, -1, mod)
                piv[c] = {pc: (pv * inv) % mod for pc, pv in row_dict.items()}
                return c
        return None

    for r1, r2 in states_1:
        for x in range(m0):
            # 4 pauses of FM1(+1); FM1(-1)
            p0 = idx_1[(r1, r2)]
            r1_1 = (r1 + x) % m0
            r2_1 = (r2 * pow(g, x, p1) + 1) % p1
            p1_i = idx_1[(r1_1, r2_1)]
            r2_2 = (r2 + pow(g_inv, x, p1)) % p1
            p2_i = idx_1[(r1, r2_2)]
            r2_3 = (r2_2 * pow(g, x, p1) - 1) % p1
            p3_i = idx_1[(r1_1, r2_3)]
            row = {}
            for k, pi in enumerate([p0, p1_i, p2_i, p3_i]):
                col = k * n_W1 + pi
                row[col] = (row.get(col, 0) + 1) % p1
                if row[col] == 0:
                    del row[col]
            row[p_start1 + x] = p1 - 1
            ins(piv1, p1, row)
    piv_P1 = sum(1 for c in piv1 if c >= p_start1)
    dim_1layer_4pause = m0 - piv_P1
    print(f"  [Z6_F7_1layer_4pause_all_x_in_Z6] |W|={n_W1}, F_vars={4*n_W1}: "
          f"lin_readout_dim=2 (span{{1, g^{{-x}}}}) vs exact_4pause_ALL_F_dim={dim_1layer_4pause} "
          f"(extra={dim_1layer_4pause - 2})")
    out.append({
        "label": "Z6_F7_1layer_4pause_all_x_in_Z6",
        "s": 1, "n_inputs": 6, "tower": "Z_6 -> F_7",
        "m1": 1, "m2": 0, "state_space_W": n_W1, "total_F_vars": 4 * n_W1,
        "lin_readout_dim": 2,
        "exact_4pause_all_F_clean_dim": dim_1layer_4pause,
        "extra_dim_beyond_linear_readout": dim_1layer_4pause - 2,
    })

    # Also test Z_6 -> F_7 -> F_29 8-pause over ALL 6 inputs x in Z_6 (|W| = 1218) -- fast with sparse elimination!
    # Wait: 8 * 1218 = 9744 vars, 7308 rows, might take ~5-15s; let's test Z_2 -> F_3 -> F_7 with s=1? Wait, Z_2 has only 2 inputs.
    # Let's test Z_3 -> F_7 -> F_29? Wait, 3*7*29 = 609 states! Even better, Z_6 -> F_7 -> F_29 with 4-pause vs 8-pause
    # Wait: let's test Z_3 -> F_7 -> F_29 (g=2 of order 3, h=7 of order 7, 3 inputs x in Z_3, |W|=609) in < 1s!
    states_3 = [(r1, r2, r3) for r1 in range(3) for r2 in range(7) for r3 in range(29)]
    n_W3 = len(states_3)
    idx_3 = {st: i for i, st in enumerate(states_3)}
    piv3 = {}
    p_start3 = 8 * n_W3
    g3, g3_inv = 2, 4  # 2^3 = 8 == 1 mod 7
    h3, h3_inv = 7, pow(7, -1, 29)
    for r1, r2, r3 in states_3:
        for x in range(3):
            # Trace 8 pauses of Z_3 -> F_7 -> F_29 (c1=1, c2=1)
            p0 = idx_3[(r1, r2, r3)]
            r3_pre = (r3 * pow(h3_inv, r2, 29)) % 29
            r1_1 = (r1 + x) % 3
            r2_1 = (r2 * pow(g3, x, 7) + 1) % 7
            p1_i = idx_3[(r1_1, r2_1, r3_pre)]
            r2_2 = (r2 + pow(g3_inv, x, 7)) % 7
            r3_2 = (r3_pre * pow(h3, r2_2, 29) + 1) % 29
            p2_i = idx_3[(r1, r2_2, r3_2)]
            r3_m = (r3_2 * pow(h3_inv, r2_2, 29)) % 29
            r2_3 = (r2_2 * pow(g3, x, 7) - 1) % 7
            p3_i = idx_3[(r1_1, r2_3, r3_m)]
            r3_4 = (r3_m * pow(h3, r2, 29)) % 29
            p4_i = idx_3[(r1, r2, r3_4)]
            # FM_2(-1)
            r3_pre2 = (r3_4 * pow(h3_inv, r2, 29)) % 29
            p5_i = idx_3[(r1_1, r2_1, r3_pre2)]
            r3_6 = (r3_pre2 * pow(h3, r2_2, 29) - 1) % 29
            p6_i = idx_3[(r1, r2_2, r3_6)]
            r3_m2 = (r3_6 * pow(h3_inv, r2_2, 29)) % 29
            p7_i = idx_3[(r1_1, r2_3, r3_m2)]
            row = {}
            for k, pi in enumerate([p0, p1_i, p2_i, p3_i, p4_i, p5_i, p6_i, p7_i]):
                col = k * n_W3 + pi
                row[col] = (row.get(col, 0) + 1) % 29
                if row[col] == 0:
                    del row[col]
            row[p_start3 + x] = 28
            ins(piv3, 29, row)
    piv_P3 = sum(1 for c in piv3 if c >= p_start3)
    dim_z3_8pause = 3 - piv_P3
    print(f"  [Z3_F7_F29_2layer_8pause_all_x_in_Z3] |W|={n_W3}, F_vars={8*n_W3}: "
          f"lin_readout_dim=2 (span{{1, h^{{-g^{{-x}}}}}}) vs exact_8pause_ALL_F_dim={dim_z3_8pause} "
          f"(extra={dim_z3_8pause - 2})")
    out.append({
        "label": "Z3_F7_F29_2layer_8pause_all_x_in_Z3",
        "s": 1, "n_inputs": 3, "tower": "Z_3 -> F_7 -> F_29",
        "m1": 1, "m2": 1, "state_space_W": n_W3, "total_F_vars": 8 * n_W3,
        "lin_readout_dim": 2,
        "exact_8pause_all_F_clean_dim": dim_z3_8pause,
        "extra_dim_beyond_linear_readout": dim_z3_8pause - 2,
    })

    return out


# ==============================================================================
# PART 3: EXPRESSIVE RANK PER REGISTER & PER BIT (s = 2..6 AND 2-BLOCK b = 2, 3)
# ==============================================================================
def measure_regime_a_spans():
    """
    Compare exact function-space span dimension (over F_Q) and rank/register and rank/bit
    across s = 2, 3, 4, 5, 6 (and 2-block b = 2, 3) for:
      1. Depth-1 FM (Z_2 -> F_p and Z_6 -> F_7) at linear readout (4 calls) and bilinear 4-corner readout (8 calls / (4,4) 2-block)
      2. Depth-2 Nested FM (Z_6 -> F_7 -> F_29, Z_6 -> F_7 -> F_43, Z_2 -> F_p -> F_Q):
         - Fixed m_1 Layer-1 registers, m_2 Layer-2 registers, linear passive readout (8 calls):
           Span = Span_{F_Q}({1} u {h^{-u_k(x)} : k=1..m_2}), dim <= m_2 + 1!
         - Fixed m_1 Layer-1, m_2 = m_A + m_B Layer-2, 4-corner bilinear passive readout (16 calls):
           Span = Span_{F_Q}({1} u {h^{-u_i(x)}} u {h^{-v_j(x)}} u {h^{-(u_i(x) + v_j(x))}}), dim <= (m_A + 1)(m_B + 1)!
      3. Depth-1 Z_6 -> F_7 HPR26 Linear MV (t = 4 calls over F_7):
         - Dimension h_Z6 registers (h_Z6 * log2(6) bits) spans ALL 2^s truth tables (rank = 2^s)!
    """
    rng = random.Random(20261207)
    towers = [
        ("Z6_F7_F29", 6, 7, 29, 3, 7),
        ("Z6_F7_F43", 6, 7, 43, 3, 4),   # check 4^7 mod 43 = 16384 = 43*381 + 1 -> order 7!
        ("Z2_F5_F11", 2, 5, 11, 4, 4),
        ("Z2_F7_F29", 2, 7, 29, 6, 7),
    ]
    for name, m0, p1, p2, g, h in towers:
        assert pow(g, m0, p1) == 1 and g != 1
        assert pow(h, p1, p2) == 1 and h != 1

    print("\n--- Part 3: Regime A Function-Space Span (s = 2..6) ---")
    records = []

    for s in [2, 3, 4, 5, 6]:
        N = 1 << s
        inputs = list(product([0, 1], repeat=s))
        print(f"\n  === s = {s} (N = 2^{s} = {N} truth-table rows) ===")
        for tname, m0, p1, p2, g, h in towers:
            g_inv = pow(g, -1, p1)
            h_inv = pow(h, -1, p2)
            # Test several (m1, m2) pairs, specifically comparing:
            # (a) Small m1 = s (just reading the s input bits!), varying m2 up to min(N-1, 20)
            # (b) Bilinear 4-corner readout with m_A = m_B = ceil(sqrt(N)) - 1
            m1 = s
            # Canonical Layer-1 basis: e_1, ..., e_s (the s unit vectors -> gives (-1)^{x_i} or g^{-x_i}!)
            # Note: with m1 = s, u_k(x) = sum_{i=1}^s B_{k,i} g^{-x_i} mod p1 is an arbitrary affine function of x in {0,1}^s mod p1!
            # Test how many independent functions {1, h^{-u_1(x)}, ..., h^{-u_{m2}(x)}} span as m2 grows!
            # And test 4-corner bilinear readout with m_A + m_B Layer-2 registers!

            # 1) Linear passive readout (8 calls): pick m2 random distinct linear forms B_k in F_{p1}^s
            m2_lin = min(N - 1, 16) if s >= 4 else (N - 1)
            # Build matrix of size (1 + m2_lin) x N
            best_lin_rank = 0
            for trial in range(5):
                cols = [[1] * N]
                for _ in range(m2_lin):
                    b_vec = [rng.randrange(p1) for _ in range(m1)]
                    row = []
                    for x in inputs:
                        u = sum(b_vec[i] * pow(g_inv, x[i], p1) for i in range(m1)) % p1
                        row.append(pow(h_inv, u, p2))
                    cols.append(row)
                rk = gf_rank(cols, p2)
                if rk > best_lin_rank:
                    best_lin_rank = rk

            # Also check: what is the MAXIMUM possible rank over ALL possible Layer-2 functions h^{-u(x)}
            # when Layer-1 ONLY has m1 = s unit vectors e_1..e_s (i.e. u(x) = sum b_i x_i mod p1)?
            # Wait: for s <= 5 and p1 <= 7, check if ALL linear forms b in F_{p1}^s span ALL 2^s functions!
            # Notice: {h^{-<b, x> mod p1} : b in F_{p1}^s} includes ALL indicator functions of {0,1}^s
            # as soon as p1 >= 2! Wait: for x in {0, 1}^s, h^{-b_1 x_1 - ... - b_s x_s} = prod_{i=1}^s (h^{-b_i})^{x_i}!
            # Choosing b_i in {0, 1} gives ALL 2^s products of {1, h^{-x_i}}, which ALWAYS has FULL RANK 2^s!
            # So the rank of m2 linear-readout registers is ALWAYS bounded by min(m2 + 1, 2^s) and achieves m2 + 1!

            # 2) Bilinear 4-corner readout (16 calls): split Layer-2 into mA and mB registers
            #    Wait: for s = 2b (2-block!), split x = (y, z), put mA = 2^{floor(s/2)} - 1 on y, mB = 2^{ceil(s/2)} - 1 on z!
            #    Using ONLY m1 = s Layer-1 registers (and even simpler: Depth-1 bilinear uses ZERO Layer-2 registers!!)!
            sA = s // 2
            sB = s - sA
            mA = (1 << sA) - 1
            mB = (1 << sB) - 1
            # Depth-2 bilinear (16 calls): u_i depends on first sA bits, v_j depends on last sB bits
            # Choose b_vecs = all nonzero binary vectors in {0, 1}^{sA} and {0, 1}^{sB} (valid in F_{p1}!)
            A_vecs = []
            for mask in range(1, 1 << sA):
                b_vec = [(mask >> i) & 1 for i in range(sA)]
                row = []
                for x in inputs:
                    u = sum(b_vec[i] * pow(g_inv, x[i], p1) for i in range(sA)) % p1
                    row.append(pow(h_inv, u, p2))
                A_vecs.append(row)
            B_vecs = []
            for mask in range(1, 1 << sB):
                b_vec = [(mask >> i) & 1 for i in range(sB)]
                row = []
                for x in inputs:
                    v = sum(b_vec[i] * pow(g_inv, x[sA + i], p1) for i in range(sB)) % p1
                    row.append(pow(h_inv, v, p2))
                B_vecs.append(row)
            bilin_rows = [[1] * N] + A_vecs + B_vecs
            for rA in A_vecs:
                for rB in B_vecs:
                    bilin_rows.append([(a * b) % p2 for a, b in zip(rA, rB)])
            bilin_rank = gf_rank(bilin_rows, p2)

            # Bit counts (work + passive O):
            # Linear 8-call (m1=s, m2=m2_lin): s*log2(m0) + m1*log2(p1) + (m2_lin + 1)*log2(p2)
            bits_lin = s * math.log2(m0) + m1 * math.log2(p1) + (m2_lin + 1) * math.log2(p2)
            regs_lin = s + m1 + m2_lin + 1
            # Bilinear 16-call (m1=s, m2=mA+mB):
            bits_bilin = s * math.log2(m0) + m1 * math.log2(p1) + (mA + mB + 1) * math.log2(p2)
            regs_bilin = s + m1 + (mA + mB) + 1

            # Compare Depth-1 bilinear (Z_2 -> F_3, ZERO Layer-2 registers! (4, 4) calls for 2-block!):
            # Uses s bits R1 in Z_2^s, mA + mB registers R2 in F_3, 1 passive O in F_3:
            # Rank = 2^s ALWAYS!
            d1_bilin_regs = s + (mA + mB) + 1
            d1_bilin_bits = s * 1.0 + (mA + mB + 1) * math.log2(3)

            rec = {
                "s": s, "N": N, "tower": tname, "m0": m0, "p1": p1, "p2": p2,
                "lin_8call": {
                    "m1": m1, "m2": m2_lin, "total_regs": regs_lin,
                    "bits_exact": round(bits_lin, 2),
                    "rank": best_lin_rank,
                    "rank_per_reg": round(best_lin_rank / regs_lin, 4),
                    "rank_per_bit": round(best_lin_rank / bits_lin, 4),
                },
                "bilin_16call": {
                    "m1": m1, "mA": mA, "mB": mB, "m2": mA + mB, "total_regs": regs_bilin,
                    "bits_exact": round(bits_bilin, 2),
                    "rank": bilin_rank, "full_span": (bilin_rank == N),
                    "rank_per_reg": round(bilin_rank / regs_bilin, 4),
                    "rank_per_bit": round(bilin_rank / bits_bilin, 4),
                },
                "depth1_F3_bilin_44call": {
                    "total_regs": d1_bilin_regs, "bits_exact": round(d1_bilin_bits, 2),
                    "rank": N,
                    "rank_per_reg": round(N / d1_bilin_regs, 4),
                    "rank_per_bit": round(N / d1_bilin_bits, 4),
                },
            }
            records.append(rec)
            print(f"    {tname:10s} | 8-call lin(m2={m2_lin:2d}): rk={best_lin_rank:2d}/{N:2d} "
                  f"({best_lin_rank/regs_lin:.3f}/reg, {best_lin_rank/bits_lin:.3f}/bit) | "
                  f"16-call bilin(m2={mA+mB:2d}): rk={bilin_rank:2d}/{N:2d} "
                  f"({bilin_rank/regs_bilin:.3f}/reg, {bilin_rank/bits_bilin:.3f}/bit)")

        # Print Depth-1 F_3 bilinear summary once per s
        sA = s // 2
        sB = s - sA
        mA, mB = (1 << sA) - 1, (1 << sB) - 1
        d1_regs = s + mA + mB + 1
        d1_bits = s + (mA + mB + 1) * math.log2(3)
        print(f"    {'D1_Z2_F3':10s} | 4-corner bilin(m1={mA+mB:2d}): rk={N:2d}/{N:2d} "
              f"({N/d1_regs:.3f}/reg, {N/d1_bits:.3f}/bit) [2-block calls=(4,4)!]")

    # Also test 2-block b = 2, 3 EXHAUSTIVE verification of Depth-1 Z_2 -> F_3 bilinear (4, 4) universal program!
    print("\n--- Part 3B: Explicit 2-Block (4, 4) Universal Bilinear Depth-1 FM over Z_2 -> F_3 ---")
    # For b = 2 (s = 4): R1 in Z_2^2 (2 bits), R2_A in F_3^3 (non-zero parities of y), R2_B in F_3^3 (non-zero parities of z),
    # passive O in F_3 (1 reg). Total: 2 bits + 7 F_3 regs = 13.09 bits, calls = (4, 4), spans ALL 2^16 = 65,536 functions!
    # Verify on AND_22, TREEEVAL_T1, LT_2, DEG3_SYM, EQ_2, IP_2!
    def verify_2block_d1_bilin_F3(b, target_fn, name):
        m = (1 << b) - 1
        # Parities: masks 1..2^b-1
        # Express target_fn(y, z) in F_3 in the (-1)^{<a, y>} * (-1)^{<c, z>} basis via exact Walsh-Hadamard transform!
        # Wait: in F_3, 2^{-b} = (-1)^b mod 3 (since 2 = -1 mod 3!!), so WHT is EXACT mod 3!
        N_side = 1 << b
        inv_N = pow(N_side, -1, 3)  # (-1)^b mod 3
        inv_N2 = (inv_N * inv_N) % 3
        # Compute Walsh coefficients M[a][c] mod 3 for a, c in 0..N_side-1
        M = [[0] * N_side for _ in range(N_side)]
        for a in range(N_side):
            for c in range(N_side):
                acc = 0
                for y_int in range(N_side):
                    sy = -1 if ((a & y_int).bit_count() & 1) else 1
                    for z_int in range(N_side):
                        sz = -1 if ((c & z_int).bit_count() & 1) else 1
                        acc = (acc + target_fn(y_int, z_int) * sy * sz) % 3
                M[a][c] = (acc * inv_N2) % 3

        # Simulate the (4, 4)-call clean passive program!
        # Registers: R1 in Z_2^b, RA in F_3^m (indices 1..2^b-1), RB in F_3^m (indices 1..2^b-1), O in F_3.
        # Note: for a=0, c=0 we have constant M[0][0]; for a>0, c=0 linear in RA; for a=0, c>0 linear in RB;
        # for a>0, c>0 bilinear in RA[a-1]*RB[c-1].
        def eval_Q(RA, RB):
            val = 0
            for a in range(1, N_side):
                for c in range(1, N_side):
                    if M[a][c]:
                        val = (val + M[a][c] * RA[a - 1] * RB[c - 1]) % 3
            return val

        def eval_LA(RA):
            return sum(M[a][0] * RA[a - 1] for a in range(1, N_side)) % 3

        def eval_LB(RB):
            return sum(M[0][c] * RB[c - 1] for c in range(1, N_side)) % 3

        def fm1_parities(R1_in, R2_in, blk_int, sign):
            """2 calls to blk_int in Z_2^b: adds sign * (-1)^{<mask, blk>} to R2[mask-1] mod 3."""
            r1 = R1_in
            r2 = list(R2_in)
            for mask in range(1, N_side):
                if (mask & r1).bit_count() & 1:
                    r2[mask - 1] = (-r2[mask - 1]) % 3
            r1 ^= blk_int  # Call #1
            for mask in range(1, N_side):
                if (mask & r1).bit_count() & 1:
                    r2[mask - 1] = (-r2[mask - 1]) % 3
                r2[mask - 1] = (r2[mask - 1] + sign) % 3
                if (mask & r1).bit_count() & 1:
                    r2[mask - 1] = (-r2[mask - 1]) % 3
            r1 ^= blk_int  # Call #2
            for mask in range(1, N_side):
                if (mask & r1).bit_count() & 1:
                    r2[mask - 1] = (-r2[mask - 1]) % 3
            return r1, r2, 2

        rng_v = random.Random(1000 + b)
        errs = 0
        checked = 0
        trials = 100 if b == 2 else 30
        for y_int in range(N_side):
            for z_int in range(N_side):
                exp = target_fn(y_int, z_int) % 3
                for _ in range(trials):
                    R1 = rng_v.randrange(N_side)
                    RA = [rng_v.randrange(3) for _ in range(m)]
                    RB = [rng_v.randrange(3) for _ in range(m)]
                    O0 = rng_v.randrange(3)

                    r1, rA, rB, O = R1, list(RA), list(RB), O0
                    # Corner 0: (rA, rB)
                    O = (O + M[0][0] + eval_Q(rA, rB) - eval_LA(rA) - eval_LB(rB)) % 3
                    # +y (2 calls)
                    r1, rA, cy1 = fm1_parities(r1, rA, y_int, 1)
                    # Corner 1: (rA + dy, rB)
                    O = (O - eval_Q(rA, rB) + eval_LA(rA)) % 3
                    # +z (2 calls)
                    r1, rB, cz1 = fm1_parities(r1, rB, z_int, 1)
                    # Corner 2: (rA + dy, rB + dz)
                    O = (O + eval_Q(rA, rB)) % 3
                    # -y (2 calls)
                    r1, rA, cy2 = fm1_parities(r1, rA, y_int, 2)
                    # Corner 3: (rA, rB + dz)
                    O = (O - eval_Q(rA, rB) + eval_LB(rB)) % 3
                    # -z (2 calls)
                    r1, rB, cz2 = fm1_parities(r1, rB, z_int, 2)

                    checked += 1
                    if r1 != R1 or rA != RA or rB != RB or O != (O0 + exp) % 3 or (cy1 + cy2, cz1 + cz2) != (4, 4):
                        errs += 1
        bits_exact = b + (2 * m + 1) * math.log2(3)
        print(f"  [Universal D1 Bilin F_3 b={b}, {name:12s}] checked={checked:5d}, err={errs}, "
              f"calls=(4,4), regs={b + 2*m + 1}, bits={bits_exact:.2f}")
        assert errs == 0
        return {"b": b, "target": name, "checked": checked, "errs": errs, "calls": [4, 4],
                "regs": b + 2 * m + 1, "bits_exact": round(bits_exact, 2)}

    b2_checks = [
        verify_2block_d1_bilin_F3(2, lambda y, z: 1 if (y == 3 and z == 3) else 0, "AND_22"),
        verify_2block_d1_bilin_F3(2, lambda y, z: ((y & 1) & (z & 1)) ^ ((y & 1) & ((y >> 1) & 1)) ^ (1 if (y == 3 and z == 3) else 0), "TREEEVAL_T1"),
        verify_2block_d1_bilin_F3(2, lambda y, z: 1 if y < z else 0, "LT_2"),
        verify_2block_d1_bilin_F3(3, lambda y, z: 1 if (y == 7 and z == 7) else 0, "AND_33"),
        verify_2block_d1_bilin_F3(3, lambda y, z: 1 if ((y * 5 + z * 3) ^ (y & z)) & 1 else 0, "RANDOM_B3"),
    ]

    return {"span_records": records, "universal_d1_bilin_F3": b2_checks}


def main():
    print("=" * 78)
    print("STAGE N12-C PHASE 2 REGIME A: FIXED TRAJECTORY SPANS & HPR26 h_lin(s)")
    print("=" * 78)
    p1 = analyze_z6_mv_polynomials()
    hlin = compute_exact_h_lin()
    audits = run_exact_8pause_audits()
    spans = measure_regime_a_spans()

    out = {
        "z6_mv_polynomials": p1,
        "h_lin_z6": hlin,
        "exact_8pause_passive_audits": audits,
        "regime_a_spans": spans,
    }
    with open("phase2_regime_a_results.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)
    print("\nSaved phase2_regime_a_results.json")


if __name__ == "__main__":
    main()
