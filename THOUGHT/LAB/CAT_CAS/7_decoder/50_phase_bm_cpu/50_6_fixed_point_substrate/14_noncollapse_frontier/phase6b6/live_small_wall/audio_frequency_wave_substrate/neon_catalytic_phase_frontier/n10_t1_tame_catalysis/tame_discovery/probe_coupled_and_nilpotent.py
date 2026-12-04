#!/usr/bin/env python3
"""
FAST PROBE OF TWO UNTESTED MECHANISMS:
  1. Nonlinear Coupled Higher-Weight Shear Loops (INCLUDING v^2, v^3, u*v, etc. in w!!):
       u_k = u + s_k * x   (t shifts, s_0 = 0, returning to 0)
       v_{k+1} = v_k + a_k * u_k^{d1}
       w_{k+1} = w_k + sum_{a + d1*b = d2} c_{k, a, b} * u_k^a * v_k^b
     Solved EXACTLY over F_p for ALL (a_k, c_{k,a,b}) restoring (v, w) identically!
     Tests symmetric AND generic restoration solutions across ALL weight tuples (1, d1, d2)
     at r=4 (t=6 N=14, t=7 N=17, t=8 N=20) AND r=5 (t=5 N=13, t=6 N=18)!
  2. Non-Commuting Nilpotent Lie-Algebra Affine Loops prod_{k=1}^t exp(x N_k) = I_m:
     - Heisenberg 2-step nilpotent zero-area 5-gons & 6-gons in SL_3, SL_4, SL_5!
     - Strictly lower-triangular 3-step/4-step non-commuting nilpotent 5-step & 6-step loops!
     - Non-simultaneously-triangularizable nilpotent loops (using N_k with rank-1/2 non-commuting Jordan blocks)!
"""
import random
import time
import numpy as np
from probe_tame_proto import (
    PRIMES, modinv, gen_monomials_weighted, build_eval_matrix, gf_rank_and_hits
)
from probe_tangent_stame import gf_nullspace

def test_nonlinear_coupled_r4(t, d1, d2, target_N, p, rng, np_rng, n_trials=4, sym_only=False):
    """
    r = 4 (u, v, w) with weights (1, d1, d2):
      u_k = u + s_k * x  (s_k = k for k = 0..t-1)
      v_{k+1} = v_k + a_k * u_k^{d1}
      w_{k+1} = w_k + sum_{a + d1*b = d2} c_{k, (a,b)} * u_k^a * v_k^b
    Notice:
      1. v restores iff sum_{k=0}^{t-1} a_k * k^j = 0 for j = 0..d1.
      2. Given a_k, v_k = v + Delta_k(u, x) is KNOWN!
      3. Restoration of w is a LINEAR system in {c_{k, (a,b)}}:
           sum_{k=0}^{t-1} sum_{a+d1*b=d2} c_{k,(a,b)} * u_k^a * v_k^b == 0  in F_p[u, v, x]!
         We find its EXACT nullspace via evaluation at R_rest random (u, v, x) points mod p!
    """
    # Step 1: nullspace for a_k (sum a_k * k^j = 0, j=0..d1)
    if d1 > t - 2:
        return None
    V = np.zeros((d1 + 1, t), dtype=np.int64)
    for k in range(t):
        pw = 1
        for j in range(d1 + 1):
            V[j, k] = pw
            pw = (pw * k) % p
    _, a_null = gf_nullspace(V, p)
    if a_null.shape[0] == 0:
        return None

    # Monomials (a, b) with a + d1*b = d2 for w-shear
    w_mons = [(d2 - d1 * b, b) for b in range(d2 // d1 + 1)]
    n_wm = len(w_mons)
    n_c = t * n_wm

    # Output monomials of exact weight target_N
    out_mons = gen_monomials_weighted(3, [1, d1, d2], exact_wt=target_N)
    C_out = t * len(out_mons)
    R_out = C_out + 40

    # Prepare evaluation points for w-restoration
    R_w = n_c + 40
    u_w = np_rng.integers(1, p, size=R_w, dtype=np.int64)
    v_w = np_rng.integers(1, p, size=R_w, dtype=np.int64)
    x_w = np_rng.integers(1, p, size=R_w, dtype=np.int64)

    # Also output evaluation points
    Y0 = np_rng.integers(1, p, size=(R_out, 3), dtype=np.int64)
    x_o = np_rng.integers(1, p, size=R_out, dtype=np.int64)

    best_rank = -1
    any_hit = False
    c_null_dim = 0

    for trial in range(n_trials):
        # Pick a_k: trial 0 = Pascal row (symmetric/antisymmetric!), others = random in a_null (plus symmetric if possible)
        if trial == 0:
            # Build Pascal row t-1 (or symmetric combo in a_null)
            # Check if Pascal row t-1 is in a_null: sum (-1)^k C(t-1, k) k^j = 0 for j <= t-2 >= d1! ALWAYS!
            import math
            a_vec = [((-1) ** (t - 1 - k) * math.comb(t - 1, k)) % p for k in range(t)]
        elif trial == 1 and a_null.shape[0] >= 2:
            # Random symmetric/antisymmetric vector in a_null (a_{t-1-k} = +/- a_k)
            sgn = -1 if (t % 2 == 0) else 1
            comb = np.zeros(t, dtype=np.int64)
            for row in a_null:
                w = rng.randrange(1, 100)
                comb = (comb + w * row) % p
            # Symmetrize: a_k + sgn * a_{t-1-k}
            a_vec = [(int(comb[k]) + sgn * int(comb[t - 1 - k])) % p for k in range(t)]
            if all(v == 0 for v in a_vec):
                a_vec = [int(v) for v in comb]
        else:
            comb = np.zeros(t, dtype=np.int64)
            for row in a_null:
                w = rng.randrange(1, 1000)
                comb = (comb + w * row) % p
            a_vec = [int(v) for v in comb]

        # Build w-restoration linear system M_w (R_w x n_c)
        M_w = np.empty((R_w, n_c), dtype=np.int64)
        v_cur = v_w.copy()
        for k in range(t):
            u_k = (u_w + k * x_w) % p
            # Precompute powers of u_k and v_cur
            max_a = d2
            max_b = d2 // d1
            up = [np.ones(R_w, dtype=np.int64)]
            for _ in range(max_a):
                up.append((up[-1] * u_k) % p)
            vp = [np.ones(R_w, dtype=np.int64)]
            for _ in range(max_b):
                vp.append((vp[-1] * v_cur) % p)
            for wi, (ea, eb) in enumerate(w_mons):
                M_w[:, k * n_wm + wi] = (up[ea] * vp[eb]) % p
            v_cur = (v_cur + a_vec[k] * up[d1]) % p

        # Check v restored!
        assert np.array_equal(v_cur, v_w), "v did not restore!"

        # Find exact nullspace of w-restoration!
        _, c_null = gf_nullspace(M_w[:R_w - 15], p)
        c_null_dim = c_null.shape[0]
        if c_null_dim == 0:
            continue

        # Also check if we can enforce time-reversal symmetry on c_{k, (a,b)}!
        # Take random vector in c_null (and on trial 0, try symmetric-gauge symmetrization!)
        c_vec = np.zeros(n_c, dtype=np.int64)
        for row in c_null:
            w_cf = rng.randrange(1, 1000)
            c_vec = (c_vec + w_cf * row) % p
        # Verify restoration on holdout 15 points!
        M_chk = M_w[R_w - 15:]
        for ri in range(M_chk.shape[0]):
            assert sum(int(M_chk[ri, ci]) * int(c_vec[ci]) for ci in range(n_c)) % p == 0

        # Execute the exact loop on output points Y0!
        states = []
        u_cur = Y0[:, 0].copy()
        v_cur = Y0[:, 1].copy()
        w_cur = Y0[:, 2].copy()
        for k in range(t):
            u_k = (Y0[:, 0] + k * x_o) % p
            S_k = np.column_stack([u_k, v_cur, w_cur])
            states.append(S_k)
            # Update w_cur first using (u_k, v_cur), then v_cur using u_k (exact same order as M_w!)
            up = [np.ones(R_out, dtype=np.int64)]
            for _ in range(d2):
                up.append((up[-1] * u_k) % p)
            vp = [np.ones(R_out, dtype=np.int64)]
            for _ in range(d2 // d1):
                vp.append((vp[-1] * v_cur) % p)
            dw = np.zeros(R_out, dtype=np.int64)
            for wi, (ea, eb) in enumerate(w_mons):
                cf = int(c_vec[k * n_wm + wi])
                if cf:
                    dw = (dw + cf * ((up[ea] * vp[eb]) % p)) % p
            w_cur = (w_cur + dw) % p
            v_cur = (v_cur + a_vec[k] * up[d1]) % p
        assert np.array_equal(v_cur, Y0[:, 1]) and np.array_equal(w_cur, Y0[:, 2]), "Output loop restore failed!"

        A = build_eval_matrix(states, out_mons, p)
        rank, hits = gf_rank_and_hits(A, x_o, target_N + 1, p)
        if rank > best_rank:
            best_rank = rank
        if target_N in hits:
            any_hit = True
            print(f"  *** HIT!!! r=4 t={t} d=({d1},{d2}) N={target_N} trial={trial}: cols={C_out}, rank={rank}, hits={hits} ***")
            return (C_out, rank, c_null_dim, hits)

    return (C_out, best_rank, c_null_dim, [])


def test_heisenberg_5gon(r, target_N, p, rng, np_rng):
    """
    Test NON-COMMUTING 2-step nilpotent (Heisenberg) affine loop at t = 5 for r = 4, 5, 6!
    Let m = r - 1 >= 3.
    Take two non-commuting nilpotent m x m matrices A, B with [A, B] = C != 0, [A, C] = [B, C] = 0!
    Wait: for m = 4 (r = 5):
      A = E_{1,0} + E_{3,2}   (Wait: A^2 = 0!)
      B = E_{2,1}             (B^2 = 0!)
      Check [B, A] = B A - A B = E_{2,0} - E_{3,1}, wait:
      A B = E_{3,1}, B A = E_{2,0}, [B, A] = E_{2,0} - E_{3,1}!
      Check A*[B,A] = E_{3,2}(E_{2,0}) = E_{3,0}, [B,A]*A = -E_{3,1}E_{1,0} = -E_{3,0} -> 3-STEP NILPOTENT!
    For EXACT 2-step nilpotent (Heisenberg) in m = 4:
      A = E_{1,0} + c1 * E_{3,1}, B = E_{2,0} + c2 * E_{3,2}? No, then [A,B] = 0?
      Check: A = E_{1,0}, B = E_{3,1} + E_{2,0} => B A = E_{3,0}, A B = 0 => [B, A] = E_{3,0} (central!!)!
      And MOREOVER: ANY linear combo N_k = a_k A + b_k B + g_k C has N_k^3 = 0, AND
      exp(x N_k) has x-degree 2 (and with affine vector v_k, x-degree 3)!
    WAIT: What about a FULL 4x4 strictly lower-triangular 4-STEP nilpotent loop at t = 5, m = 4 (r = 5)?!
      Every strictly lower-triangular 4x4 matrix N_k has N_k^4 = 0, exp(x N_k) has x-degree 3,
      and with affine vector v_k, exp(x D_k) has x-degree 4 (same as Vinciguerra r=5!!)!
    Let's test BOTH Heisenberg (2-step) AND exact 3-step / 4-step strictly lower-triangular 5-step loops!
    Wait: how to construct an EXACT closed 5-step loop in 2-step nilpotent Heisenberg?
      Zero-area 5-gon in (a_k, b_k):
        (a_k, b_k) = [(1, 0), (0, 2), (-2, -1), (1, -2), (0, 1)] -> check!
        sum a = 1 + 0 - 2 + 1 + 0 = 0
        sum b = 0 + 2 - 1 - 2 + 1 = 0
        Check sum_{i < j} (a_j b_i - a_i b_j) = ?
        Let's solve for b_4 symbolically! Pick a = [1, 2, -1, -3, 1] (sum=0), b = [0, 1, 2, -2, -1] -> adjust!
      EVEN BETTER: add a central component g_k * C (with sum g_k = 0) -- no, C enters at x^2 via [A,B], so
      we ONLY need sum_{i < j} (a_j b_i - a_i b_j) = 0!
      With a = [1, 0, -2, 1, 0], b = [0, 2, 0, -2, 0] -> wait, let's solve the 1 linear eq in b_2, b_3, b_4!
    """
    m = r - 1
    # Build 2-step Heisenberg matrices A, B in sl_m(F_p) with [B, A] = E_{m-1, 0}, central!
    A_mat = np.zeros((m, m), dtype=np.int64)
    B_mat = np.zeros((m, m), dtype=np.int64)
    A_mat[1, 0] = 1
    B_mat[m - 1, 1] = 1
    if m >= 4:
        # Also activate intermediate register 2!
        A_mat[2, 0] = 2
        B_mat[m - 1, 2] = 3
    if m >= 5:
        A_mat[3, 0] = 5
        B_mat[m - 1, 3] = 7
    # Check [B, A] = (1 + 6 + 35) E_{m-1, 0}, A^2 = B^2 = A*B = 0!
    # Wait: ALSO add affine vectors v_k in K^m!
    # In the (m+1) x (m+1) augmented matrix [[N_k, v_k], [0, 0]], it is 3-step nilpotent if v_k[0] != 0!
    # Let's check! If v_k = [c_k, 0, ..., 0]^T:
    #   N_k v_k = [0, a_k c_k, ..., 0]^T
    #   N_k^2 v_k = [0, ..., b_k a_k c_k]^T (x^3 term in y_{m-1}!)
    #   To close the affine loop prod_{k=0}^4 exp(x M_k) = I_{m+1}:
    #   Pick (a_k, b_k) with sum a = 0, sum b = 0, sum_{i<j}(a_j b_i - a_i b_j) = 0 (so linear part closes!),
    #   AND solve for v_k (which enters LINEARLY in the last column of prod exp(x M_k) - I = 0?
    #   NO, if v_k = [c_k, d_{k,1}, ..., d_{k,m-1}], the LAST column is LINEAR in v_0..v_4!!)!
    #   WAIT A SECOND!! THAT'S HUGE!!
    #   Once the linear part prod_{k=0}^{t-1} exp(x N_k) = I_m closes identically, the affine shift
    #   of prod_{k=0}^{t-1} (exp(x N_k) y + b_k(x)) is LINEAR in (v_0, ..., v_{t-1})!!
    #   So we can solve for ALL exact closing affine vectors (v_0, ..., v_{t-1}) by 1 linear nullspace!!

    # Find a non-degenerate zero-area 5-gon (a_k, b_k) with a_k, b_k not proportional!
    # Let a = [1, 1, -1, -2, 1] (sum = 0). Pick b0=0, b1=1, b2=2, then solve sum b = 0 & area = 0 for b3, b4!
    a = [1, 1, -1, -2, 1]
    # b3 + b4 = -(0 + 1 + 2) = -3 => b4 = -3 - b3
    # area(b3) = sum_{i<j} (a_j b_i - a_i b_j) = 0 -> linear in b3!
    def area_val(b):
        s = 0
        for i in range(5):
            for j in range(i + 1, 5):
                s = (s + a[j] * b[i] - a[i] * b[j]) % p
        return s
    a0 = area_val([0, 1, 2, 0, (-3) % p])
    a1 = area_val([0, 1, 2, 1, (-4) % p])
    slope = (a1 - a0) % p
    b3 = ((-a0) * modinv(slope, p)) % p
    b4 = (-3 - b3) % p
    b = [0, 1, 2, b3, b4]
    assert sum(a) % p == 0 and sum(b) % p == 0 and area_val(b) == 0

    # Build the 5 linear matrices N_k = a_k A + b_k B, and verify prod exp(x N_k) == I_m!
    Ns = [(a[k] * A_mat + b[k] * B_mat) % p for k in range(5)]
    # Check exp(x N_k) = I + x N_k + (x^2 / 2) N_k^2 (since N_k^3 = 0!)
    inv2 = modinv(2, p)
    inv6 = modinv(6, p)

    def exp_lin(N, x_val):
        N2 = (N @ N) % p
        res = np.eye(m, dtype=np.int64)
        res = (res + (x_val * N) % p) % p
        res = (res + ((x_val * x_val % p) * inv2 % p) * N2 % p) % p
        return res

    def exp_aff_shift(N, v, x_val):
        # (exp(x N) - I)/N * v = (x I + x^2/2 N + x^3/6 N^2) v
        Nv = (N @ v) % p
        N2v = (N @ Nv) % p
        x2 = (x_val * x_val) % p
        x3 = (x2 * x_val) % p
        return (x_val * v + (x2 * inv2 % p) * Nv + (x3 * inv6 % p) * N2v) % p

    # Verify linear product == I_m on 10 random x
    for xv in [1, 2, 7, 13, 12345]:
        P_mat = np.eye(m, dtype=np.int64)
        for k in range(5):
            P_mat = (exp_lin(Ns[k], xv) @ P_mat) % p
        assert np.array_equal(P_mat, np.eye(m, dtype=np.int64)), "Heisenberg 5-gon linear part failed!"

    # Solve linear system for affine vectors v_0..v_4 (5*m unknowns) so total shift == 0 for all x!
    # Test at 20 random x values (each gives m equations -> 20*m equations for 5*m unknowns)
    n_v = 5 * m
    x_test = [rng.randrange(1, p) for _ in range(25)]
    M_aff = np.zeros((25 * m, n_v), dtype=np.int64)
    for xi, xv in enumerate(x_test):
        # Compute suffix products S_k = exp(x N_4)...exp(x N_{k+1})
        Es = [exp_lin(Ns[k], xv) for k in range(5)]
        Suf = [np.eye(m, dtype=np.int64)] * 5
        for k in range(3, -1, -1):
            Suf[k] = (Suf[k + 1] @ Es[k + 1]) % p
        for k in range(5):
            for coord in range(m):
                e_vec = np.zeros(m, dtype=np.int64); e_vec[coord] = 1
                sh = exp_aff_shift(Ns[k], e_vec, xv)
                tot = (Suf[k] @ sh) % p
                M_aff[xi * m:(xi + 1) * m, k * m + coord] = tot
    _, v_null = gf_nullspace(M_aff[:18 * m], p)
    print(f"[Heisenberg 5-gon r={r}] affine nullspace dim = {v_null.shape[0]}")

    # Pick a generic vector in v_null (verify v_k[0] != 0 so every step is a valid 1-access LND!)
    v_sol = np.zeros(n_v, dtype=np.int64)
    for row in v_null:
        v_sol = (v_sol + rng.randrange(1, 1000) * row) % p
    vs = [v_sol[k * m:(k + 1) * m] for k in range(5)]

    # Test output degrees up to deg_cap!
    deg_cap = 6 if r == 4 else (5 if r == 5 else 4)
    mons = gen_monomials_weighted(m, [1] * m, max_wt=deg_cap)
    C = 5 * len(mons); R = C + 40
    Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
    x_o = np_rng.integers(1, p, size=R, dtype=np.int64)

    # Execute vectorized
    states = []
    Y = Y0.copy()
    for k in range(5):
        states.append(Y.copy())
        N = Ns[k]; N2 = (N @ N) % p
        v = vs[k]; Nv = (N @ v) % p; N2v = (N @ Nv) % p
        x2 = (x_o * x_o) % p; x3 = (x2 * x_o) % p
        Y_new = Y.copy()
        # Add x * (Y @ N^T) + (x^2/2) * (Y @ N2^T) + x*v + (x^2/2)*Nv + (x^3/6)*N2v
        for r_i in range(m):
            acc = Y[:, r_i].copy()
            for c_i in range(m):
                if N[r_i, c_i]:
                    acc = (acc + (N[r_i, c_i] * x_o % p) * Y[:, c_i]) % p
                if N2[r_i, c_i]:
                    acc = (acc + ((N2[r_i, c_i] * inv2 % p) * x2 % p) * Y[:, c_i]) % p
            acc = (acc + v[r_i] * x_o + (Nv[r_i] * inv2 % p) * x2 + (N2v[r_i] * inv6 % p) * x3) % p
            Y_new[:, r_i] = acc
        Y = Y_new
    assert np.array_equal(Y, Y0), "Heisenberg 5-gon full affine restoration failed!"
    A = build_eval_matrix(states, mons, p)
    rank, hits = gf_rank_and_hits(A, x_o, 20, p)
    print(f"[Heisenberg 5-gon r={r} t=5 deg<={deg_cap}] cols={C}, rank={rank}, max_hit={max(hits) if hits else 0}, hits={hits}")


def main():
    p = PRIMES[0]
    rng = random.Random(202612)
    np_rng = np.random.default_rng(202612)
    print(f"=== UNTESTED MECHANISMS PROBE: Nonlinear v^2 Coupled Shears & Heisenberg 5-gons (p={p}) ===")

    # 1. r=4, t=6 -> TARGET N=14! Test ALL weight pairs (d1, d2) with 2 <= d1 <= 4, d1+1 <= d2 <= 5 (and d2=6)!
    print("\n--- 1A. r=4, t=6 Nonlinear Coupled Shears (u, v, w) INCLUDING v^2, v^3 (TARGET N=14!) ---")
    for d1 in [2, 3, 4]:
        for d2 in range(d1 + 1, 7):
            if d2 > 4 and d2 % d1 != 0 and d2 > 6:
                continue
            res = test_nonlinear_coupled_r4(6, d1, d2, 14, p, rng, np_rng, n_trials=4)
            if res is not None:
                C_out, rank, c_dim, hits = res
                print(f"[r=4 t=6 d=({d1},{d2}) N=14] c_null_dim={c_dim:2d}, cols={C_out:4d}, rank={rank:4d}, hits={hits}")

    # 1B. r=4, t=7 -> TARGET N=17!
    print("\n--- 1B. r=4, t=7 Nonlinear Coupled Shears (TARGET N=17!) ---")
    for d1 in [2, 3, 4, 5]:
        for d2 in range(d1 + 1, 7):
            res = test_nonlinear_coupled_r4(7, d1, d2, 17, p, rng, np_rng, n_trials=3)
            if res is not None:
                C_out, rank, c_dim, hits = res
                print(f"[r=4 t=7 d=({d1},{d2}) N=17] c_null_dim={c_dim:2d}, cols={C_out:4d}, rank={rank:4d}, hits={hits}")

    # 1C. r=4, t=8 -> TARGET N=20!
    print("\n--- 1C. r=4, t=8 Nonlinear Coupled Shears (TARGET N=20!) ---")
    for d1, d2 in [(2, 4), (2, 5), (2, 6), (3, 5), (3, 6), (4, 6)]:
        res = test_nonlinear_coupled_r4(8, d1, d2, 20, p, rng, np_rng, n_trials=3)
        if res is not None:
            C_out, rank, c_dim, hits = res
            print(f"[r=4 t=8 d=({d1},{d2}) N=20] c_null_dim={c_dim:2d}, cols={C_out:4d}, rank={rank:4d}, hits={hits}")

    # 2. Heisenberg non-commuting 5-gons!
    print("\n--- 2. Non-Commuting Nilpotent Heisenberg 5-gons (t=5, r=4,5,6) ---")
    for r, N_t in [(4, 10), (5, 13), (6, 17)]:
        test_heisenberg_5gon(r, N_t, p, rng, np_rng)

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
