"""
Foundational algebraic exploration for Stage N12-A:
1. Exact decoding polynomial sparsity t over F_7 (Z_6), F_11 (Z_10), F_16 (Z_15).
2. Test of the 2*3 = 0 mod 6 CRT-coupling shear at t = 3 on Z_6^h with passive F_2 output.
3. Exact check of Average-Preservation and CRT-Marginal Collapse theorems.
"""

import itertools
import numpy as np


def check_decoding_polys_prime_field(m, q, gamma):
    """Find minimum sparsity t of D(X) = sum c_j X^{d_j} in F_q[X]/(X^m - 1)
    with D(1) != 0 and D(gamma^s) == 0 for all s in S, across subsets S of Z_m \ {0}."""
    assert pow(gamma, m, q) == 1
    assert all(pow(gamma, k, q) != 1 for k in range(1, m))

    # Build Vandermonde matrix M[a, d] = gamma^(a*d) mod q
    M = [[pow(gamma, (a * d) % m, q) for d in range(m)] for a in range(m)]

    def has_decoder_with_exps(S, exps):
        # Solve sum_{j} c_j * gamma^(s * exps[j]) = 0 for s in S,
        # and sum_{j} c_j = 1 for s = 0.
        rows = [0] + list(S)
        t = len(exps)
        A = [[M[r][d] for d in exps] + [1 if r == 0 else 0] for r in rows]
        # Gaussian elimination mod q
        nrows = len(rows)
        row_idx = 0
        for col in range(t):
            piv = None
            for r in range(row_idx, nrows):
                if A[r][col] % q != 0:
                    piv = r
                    break
            if piv is None:
                continue
            A[row_idx], A[piv] = A[piv], A[row_idx]
            inv = pow(A[row_idx][col], -1, q)
            A[row_idx] = [(v * inv) % q for v in A[row_idx]]
            for r in range(nrows):
                if r != row_idx and A[r][col] != 0:
                    fac = A[r][col]
                    A[r] = [(A[r][c] - fac * A[row_idx][c]) % q for c in range(t + 1)]
            row_idx += 1
        # Check consistency: no row [0, ..., 0 | nonzero]
        for r in range(nrows):
            if all(A[r][c] == 0 for c in range(t)) and A[r][t] != 0:
                return None
        # Back-substitute (set free vars to 0)
        sol = [0] * t
        for r in range(row_idx):
            piv_col = next(c for c in range(t) if A[r][c] != 0)
            sol[piv_col] = A[r][t]
        # Verify
        assert sum(sol) % q == 1
        for s in S:
            val = sum(sol[j] * M[s][exps[j]] for j in range(t)) % q
            assert val == 0
        return sol

    print(f"=== Decoding polynomials over F_{q} for Z_{m} (gamma={gamma}) ===")
    if m == 6:
        for sz in [1, 2, 3, 4, 5]:
            found_by_t = {}
            for S in itertools.combinations(range(1, m), sz):
                best = None
                for t in range(1, m + 1):
                    for exps in itertools.combinations(range(m), t):
                        sol = has_decoder_with_exps(S, exps)
                        if sol is not None:
                            best = (t, exps, sol)
                            break
                    if best is not None:
                        break
                t_min = best[0]
                found_by_t.setdefault(t_min, []).append((S, best[1], best[2]))
            print(f"  |S|={sz}: min t distribution = { {k: len(v) for k, v in sorted(found_by_t.items())} }")
            for k, items in sorted(found_by_t.items()):
                for S, exps, sol in items[:3]:
                    print(f"    t={k}: S={S}, exps={exps}, coeffs={sol}")
    else:
        # Check canonical composite sets S
        # For m = p*r, canonical S = {a != 0 : a mod p in {0,1} and a mod r in {0,1}}
        if m == 10:
            S_can = tuple(a for a in range(1, 10) if (a % 2 in (0, 1)) and (a % 5 in (0, 1)))
            S_list = [("canonical_{0,1}x{0,1}", S_can), ("{1,5,6}", (1, 5, 6)), ("{1,2,5,6,7}", (1, 2, 5, 6, 7))]
        elif m == 15:
            S_can = tuple(a for a in range(1, 15) if (a % 3 in (0, 1)) and (a % 5 in (0, 1)))
            S_list = [("canonical_{0,1}x{0,1}", S_can)]
        else:
            S_list = []
        for name, S in S_list:
            best = None
            for t in range(1, min(m, 8) + 1):
                for exps in itertools.combinations(range(m), t):
                    sol = has_decoder_with_exps(S, exps)
                    if sol is not None:
                        best = (t, exps, sol)
                        break
                if best is not None:
                    break
            print(f"  {name} S={S}: best={best}")


def check_f16_z15_decoders():
    """Check F_16 (char 2) decoding polynomials for Z_15 (15 = 3 * 5) with S closed under x2."""
    # F_16 = F_2[x] / (x^4 + x + 1); primitive root gamma = x
    def mul16(a, b):
        res = 0
        for _ in range(4):
            if b & 1:
                res ^= a
            b >>= 1
            a <<= 1
            if a & 16:
                a ^= 0b10011
        return res

    pows = [1]
    for _ in range(15):
        pows.append(mul16(pows[-1], 2))
    assert pows[15] == 1 and len(set(pows[:15])) == 15

    # Check 3-term D(X) = 1 + X^a + X^b over F_16!
    print("=== 3-term decoders over F_16 (char 2) for Z_15 (15 = 3*5) ===")
    for a in range(1, 15):
        for b in range(a + 1, 15):
            # Look for c0 + c1*gamma^(a*s) + c2*gamma^(b*s) = 0 with c0+c1+c2 = 1
            # Test c0=c1=c2=1 (Wait: 1+1+1 = 1 in F_2!)
            zeros = []
            for s in range(1, 15):
                val = 1 ^ pows[(a * s) % 15] ^ pows[(b * s) % 15]
                if val == 0:
                    zeros.append(s)
            if len(zeros) >= 3:
                # Check if zeros contains multiples of 3 AND multiples of 5 (composite!)
                has_div3 = any(z % 3 == 0 for z in zeros)
                has_div5 = any(z % 5 == 0 for z in zeros)
                has_unit = any(z % 3 != 0 and z % 5 != 0 for z in zeros)
                if has_div3 or has_div5 or len(zeros) >= 4:
                    print(f"  D(X)=1+X^{a}+X^{b}: zeros={zeros} (|S|={len(zeros)}, div3={has_div3}, div5={has_div5}, unit={has_unit})")


def test_crt_coupling_shear_t3():
    """
    Test our 2*3 = 0 mod 6 CRT-coupling shear at t = 3 on Z_6^h!
    Trajectory:
      State 0: R0
      Call 1 (+3 * A1 x): R1 = R0 + 3*A1*x
      Shear U1: R1' = R1 + 2*f(R1 mod 2)   (where f: Z_2^h -> Z_3^h is arbitrary!)
      Call 2 (+2 * A2 x): R2 = R1' + 2*A2*x = R0 + 3*A1*x + 2*A2*x + 2*f(R0 + A1*x mod 2)
      Shear U1^-1: R2' = R0 + 3*A1*x + 2*A2*x
      Call 3 (-(3*A1 + 2*A2) x): R3 = R0  [EXACT RESET!]

    Note: Because State 0 = R0, State 1 = R1 (and R1' is just a bijection of R1, so any F1(R1')
    is absorbed into F1(R1)), State 2 = R2 (and R2' = U1^-1(R2) is absorbed into F2(R2)),
    we check the exact linear span over F_2 of functions P(x) representable as:
      F0(R0) ^ F1(R1) ^ F2(R2) == P(x)  for ALL R0 in Z_6^h!
    """
    print("\n=== Testing 2*3=0 mod 6 CRT-coupling shear at t=3 on Z_6^h (passive O in F_2) ===")
    # Test h = 1, s = 3 (AND_3): R0 in Z_6 (6 states), x in {0,1}^3 (8 inputs)
    # A1*x mod 2 is linear in x (pick e.g. x0, or x0^x1), A2*x mod 3 is linear in x (pick e.g. x1 + 2*x2)
    # Wait: with h=1, A1*x mod 2 can only be 1 bit, A2*x mod 3 is 1 trit.
    # Let's test h = 2, s = 3 (6^2 = 36 states of R0, 8 inputs x)!
    # A1 in F_2^{2x3}, A2 in F_3^{2x3}, f: F_2^2 -> F_3^2.
    h = 2
    s = 3
    states = list(itertools.product(range(6), repeat=h))
    n_states = len(states)  # 36
    state_idx = {st: i for i, st in enumerate(states)}
    xs = list(itertools.product([0, 1], repeat=s))  # 8 inputs

    # Try random/structured (A1, A2, f) and check max Boolean degree achievable over F_2!
    rng = np.random.default_rng(42)
    max_deg_seen = 0
    best_span = 0
    # Compute ANF basis for s=3
    anf_mons = []
    for mask in range(1 << s):
        vec = []
        for x in xs:
            val = 1
            for b in range(s):
                if (mask >> b) & 1:
                    val &= x[b]
            vec.append(val)
        anf_mons.append((bin(mask).count("1"), mask, vec))

    # For a fixed (A1, A2, f), we want all P in F_2^8 such that there exist F0, F1, F2 in F_2^36
    # with F0[R0] ^ F1[R1(R0, x)] ^ F2[R2(R0, x)] = P[x] for all (R0, x).
    # Equivalently, M * [F0; F1; F2; P] = 0 mod 2 where M has 36*8 = 288 rows, 3*36 + 8 = 116 cols.
    # Project nullspace onto the last 8 coords (P)!
    def gf2_nullspace_P(A1, A2, f_map):
        # Build 288 x 116 matrix over GF(2)
        ncols = 3 * n_states + (1 << s)
        rows = []
        for xi, x in enumerate(xs):
            # a1 = A1 @ x mod 2, a2 = A2 @ x mod 3
            a1 = [(sum(A1[r][c] * x[c] for c in range(s))) % 2 for r in range(h)]
            a2 = [(sum(A2[r][c] * x[c] for c in range(s))) % 3 for r in range(h)]
            for si, r0 in enumerate(states):
                r1 = tuple((r0[i] + 3 * a1[i]) % 6 for i in range(h))
                r1_mod2 = tuple(r1[i] % 2 for i in range(h))
                fv = f_map[r1_mod2]
                r2 = tuple((r1[i] + 2 * a2[i] + 2 * fv[i]) % 6 for i in range(h))
                # Verify exact reset: U1^-1(r2) + (-(3*a1 + 2*a2)) == r0 mod 6
                r2_mod2 = tuple(r2[i] % 2 for i in range(h))
                assert r2_mod2 == r1_mod2
                fv2 = f_map[r2_mod2]
                r2p = tuple((r2[i] - 2 * fv2[i]) % 6 for i in range(h))
                r3 = tuple((r2p[i] - 3 * a1[i] - 2 * a2[i]) % 6 for i in range(h))
                assert r3 == r0

                # Row bitmask
                row = (1 << si) | (1 << (n_states + state_idx[r1])) | (1 << (2 * n_states + state_idx[r2])) | (1 << (3 * n_states + xi))
                rows.append(row)
        # Gaussian elimination on bitmasks from col 0 to 3*n_states - 1 first!
        # Any row eliminated in first 3*n_states cols leaves constraints ONLY on P (last 8 bits)!
        pivots = {}
        p_constraints = []
        for row in rows:
            cur = row
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb >= 3 * n_states:
                    p_constraints.append(cur >> (3 * n_states))
                    break
                if lsb in pivots:
                    cur ^= pivots[lsb]
                else:
                    pivots[lsb] = cur
                    break
        # Find basis of P orthogonal to p_constraints
        # Reduce p_constraints
        c_pivs = {}
        for c in p_constraints:
            cur = c
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in c_pivs:
                    cur ^= c_pivs[lsb]
                else:
                    c_pivs[lsb] = cur
                    break
        # Nullspace of c_pivs in F_2^8
        dim = (1 << s) - len(c_pivs)
        # Check if AND_3 (vector [0,0,0,0,0,0,0,1], i.e., bit 7) is orthogonal to all c_pivs
        and3_mask = 1 << 7
        and3_ok = all(bin(c & and3_mask).count("1") % 2 == 0 for c in c_pivs.values())
        return dim, and3_ok

    # Also test the REVERSE shear: Call 1 (+2*A2*x), Shear (+3*g(R1 mod 3)), Call 2 (+3*A1*x), Undo, Call 3!
    def gf2_nullspace_P_rev(A1, A2, g_map):
        rows = []
        for xi, x in enumerate(xs):
            a1 = [(sum(A1[r][c] * x[c] for c in range(s))) % 2 for r in range(h)]
            a2 = [(sum(A2[r][c] * x[c] for c in range(s))) % 3 for r in range(h)]
            for si, r0 in enumerate(states):
                r1 = tuple((r0[i] + 2 * a2[i]) % 6 for i in range(h))
                r1_mod3 = tuple(r1[i] % 3 for i in range(h))
                gv = g_map[r1_mod3]
                r2 = tuple((r1[i] + 3 * a1[i] + 3 * gv[i]) % 6 for i in range(h))
                # Verify exact reset
                r2_mod3 = tuple(r2[i] % 3 for i in range(h))
                assert r2_mod3 == r1_mod3
                r3 = tuple((r2[i] - 3 * g_map[r2_mod3][i] - 3 * a1[i] - 2 * a2[i]) % 6 for i in range(h))
                assert r3 == r0
                row = (1 << si) | (1 << (n_states + state_idx[r1])) | (1 << (2 * n_states + state_idx[r2])) | (1 << (3 * n_states + xi))
                rows.append(row)
        pivots = {}
        p_constraints = []
        for row in rows:
            cur = row
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb >= 3 * n_states:
                    p_constraints.append(cur >> (3 * n_states))
                    break
                if lsb in pivots:
                    cur ^= pivots[lsb]
                else:
                    pivots[lsb] = cur
                    break
        c_pivs = {}
        for c in p_constraints:
            cur = c
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in c_pivs:
                    cur ^= c_pivs[lsb]
                else:
                    c_pivs[lsb] = cur
                    break
        dim = (1 << s) - len(c_pivs)
        and3_mask = 1 << 7
        and3_ok = all(bin(c & and3_mask).count("1") % 2 == 0 for c in c_pivs.values())
        return dim, and3_ok

    mod2_keys = list(itertools.product(range(2), repeat=h))
    mod3_keys = list(itertools.product(range(3), repeat=h))
    best_fwd = (0, False)
    best_rev = (0, False)
    for trial in range(40):
        A1 = rng.integers(0, 2, size=(h, s)).tolist()
        A2 = rng.integers(0, 3, size=(h, s)).tolist()
        f_map = {k: tuple(int(v) for v in rng.integers(0, 3, size=h)) for k in mod2_keys}
        g_map = {k: tuple(int(v) for v in rng.integers(0, 2, size=h)) for k in mod3_keys}
        d1, ok1 = gf2_nullspace_P(A1, A2, f_map)
        d2, ok2 = gf2_nullspace_P_rev(A1, A2, g_map)
        if (d1, ok1) > best_fwd:
            best_fwd = (d1, ok1)
        if (d2, ok2) > best_rev:
            best_rev = (d2, ok2)
    print(f"  h=2, s=3, t=3 (fwd mod2->mod3 shear): max dim(P)={best_fwd[0]}/8, AND_3={best_fwd[1]}")
    print(f"  h=2, s=3, t=3 (rev mod3->mod2 shear): max dim(P)={best_rev[0]}/8, AND_3={best_rev[1]}")

    # Wait! Also try COMBINING a1, a2 where call 3 is NOT -(3a1+2a2), or where a1, a2 are arbitrary Z_6 matrices with
    # Call 1 = +A1 x, Shear U1 (depending on R mod 3? Only resets if Call 2 = 3*B2 x so R mod 3 unchanged!)
    # Let's test h=2, s=3 with A1 full in Z_6 (not just 2*A2), Call 2 = 3*B2, U1 = +3*g(R mod 3), Call 3 = -(A1 + 3*B2)!
    best_gen_rev = (0, False)
    for trial in range(40):
        A1_z6 = rng.integers(0, 6, size=(h, s)).tolist()
        B2_z2 = rng.integers(0, 2, size=(h, s)).tolist()
        g_map = {k: tuple(int(v) for v in rng.integers(0, 2, size=h)) for k in mod3_keys}
        rows = []
        for xi, x in enumerate(xs):
            a1 = [(sum(A1_z6[r][c] * x[c] for c in range(s))) % 6 for r in range(h)]
            b2 = [(sum(B2_z2[r][c] * x[c] for c in range(s))) % 2 for r in range(h)]
            for si, r0 in enumerate(states):
                r1 = tuple((r0[i] + a1[i]) % 6 for i in range(h))
                r1_mod3 = tuple(r1[i] % 3 for i in range(h))
                gv = g_map[r1_mod3]
                r2 = tuple((r1[i] + 3 * b2[i] + 3 * gv[i]) % 6 for i in range(h))
                r2_mod3 = tuple(r2[i] % 3 for i in range(h))
                assert r2_mod3 == r1_mod3
                r3 = tuple((r2[i] - 3 * g_map[r2_mod3][i] - a1[i] - 3 * b2[i]) % 6 for i in range(h))
                assert r3 == r0
                row = (1 << si) | (1 << (n_states + state_idx[r1])) | (1 << (2 * n_states + state_idx[r2])) | (1 << (3 * n_states + xi))
                rows.append(row)
        pivots = {}
        p_constraints = []
        for row in rows:
            cur = row
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb >= 3 * n_states:
                    p_constraints.append(cur >> (3 * n_states))
                    break
                if lsb in pivots:
                    cur ^= pivots[lsb]
                else:
                    pivots[lsb] = cur
                    break
        c_pivs = {}
        for c in p_constraints:
            cur = c
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in c_pivs:
                    cur ^= c_pivs[lsb]
                else:
                    c_pivs[lsb] = cur
                    break
        dim = (1 << s) - len(c_pivs)
        and3_ok = all(bin(c & (1 << 7)).count("1") % 2 == 0 for c in c_pivs.values())
        if (dim, and3_ok) > best_gen_rev:
            best_gen_rev = (dim, and3_ok)
    print(f"  h=2, s=3, t=3 (general A1 in Z_6 + 3*g(R mod 3) + 3*B2): max dim(P)={best_gen_rev[0]}/8, AND_3={best_gen_rev[1]}")


if __name__ == "__main__":
    check_decoding_polys_prime_field(6, 7, 3)
    check_decoding_polys_prime_field(10, 11, 2)
    check_decoding_polys_prime_field(15, 31, 9)
    check_f16_z15_decoders()
    test_crt_coupling_shear_t3()
