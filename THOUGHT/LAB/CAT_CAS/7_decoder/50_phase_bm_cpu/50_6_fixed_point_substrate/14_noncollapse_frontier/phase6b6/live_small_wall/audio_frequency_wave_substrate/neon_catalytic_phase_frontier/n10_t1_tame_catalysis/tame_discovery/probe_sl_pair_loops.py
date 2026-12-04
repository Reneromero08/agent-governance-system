#!/usr/bin/env python3
"""
BREAKTHROUGH PROBE: Exact Non-Triangular SL_{r-1}-Twisted Strang-Pair Loops!

For ANY r >= 3 (m = r - 1) and ANY even t = 2*p >= 6:
  Each 2-access pair Q_j(alpha_j * x) = exp(-alpha_j x B) o exp(alpha_j x A_{lam_j})
  is a PURE TRANSLATION:  y -> y + lam_j * v(alpha_j * x) = y + lam_j * Lambda(alpha_j) * v(x),
  where v_k(x) = -(-1)^k C(m, k) x^k (k = 1..m) and Lambda(a) = diag(a, a^2, ..., a^m).

  Conjugating each pair j by an ARBITRARY NON-TRIANGULAR matrix G_j in SL_m(K)
  (which is a product of elementary linear shears = 0-access basic instructions in Vinciguerra Def. 2.2!):
    (G_j^{-1} o Q_j o G_j)(y) = y + lam_j * G_j^{-1} * Lambda(alpha_j) * v(x).

  Exact closure identity (t = 2p accesses, ZERO workspace, STRICTLY PASSIVE):
    sum_{j=1}^p  lam_j * G_j^{-1} * Lambda(alpha_j) = 0   (exact m x m matrix equation!).

  Because G_j in SL_m(K) is NON-TRIANGULAR (e.g. mixes y_m into y_1!), the intermediate
  states s_{2j+1} = G_j^{-1} exp(alpha_j x A_{lam_j}) G_j s_{2j} achieve x-DEGREE 2m - 1
  (5 for r=4, 7 for r=5, 9 for r=6) -- SHATTERING the triangular weight-(1..m) ceiling!!

Let's test r=3 (t=6), r=4 (t=6, 8), r=5 (t=6), r=6 (t=6) mod F_p RIGHT NOW!
"""
import random
import time
import numpy as np
from probe_tame_proto import (
    PRIMES, modinv, poly_shift_step_vec, gen_monomials_weighted,
    build_eval_matrix, gf_rank_and_hits
)

def mat_det_modp(M, p):
    m = M.shape[0]
    A = (M % p).astype(np.int64).copy()
    det = 1
    for c in range(m):
        piv = -1
        for r in range(c, m):
            if A[r, c] != 0:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != c:
            A[[c, piv]] = A[[piv, c]]
            det = (-det) % p
        det = (det * int(A[c, c])) % p
        inv = modinv(int(A[c, c]), p)
        for r in range(c + 1, m):
            if A[r, c] != 0:
                f = (int(A[r, c]) * inv) % p
                A[r, c:] = (A[r, c:] - f * A[c, c:]) % p
    return det

def mat_inv_modp(M, p):
    m = M.shape[0]
    A = np.hstack([(M % p).astype(np.int64), np.eye(m, dtype=np.int64)])
    for c in range(m):
        piv = -1
        for r in range(c, m):
            if A[r, c] != 0:
                piv = r
                break
        assert piv != -1, "Singular matrix!"
        if piv != c:
            A[[c, piv]] = A[[piv, c]]
        inv = modinv(int(A[c, c]), p)
        A[c, :] = (A[c, :] * inv) % p
        for r in range(m):
            if r != c and A[r, c] != 0:
                A[r, :] = (A[r, :] - A[r, c] * A[c, :]) % p
    return A[:, m:] % p

def random_sl_matrix(m, rng, p):
    """Generate a random dense matrix in SL_m(F_p) via random elementary transvections."""
    M = np.eye(m, dtype=np.int64)
    for _ in range(4 * m * m):
        i = rng.randrange(m)
        j = rng.randrange(m)
        while j == i:
            j = rng.randrange(m)
        c = rng.randrange(1, p)
        M[i, :] = (M[i, :] + c * M[j, :]) % p
    assert mat_det_modp(M, p) == 1
    return M

def make_sl_pair_loop(m, n_pairs, rng, p, mode="dense_sl"):
    """
    Construct G_0, ..., G_{n_pairs-1} in SL_m(F_p) and alphas, lams such that:
      sum_{j=0}^{n_pairs-1} lam_j * G_j^{-1} * Lambda(alpha_j) = 0  (mod p)!
    Note: for p_i = n_pairs >= 3, we pick G_0 = I, random G_1 .. G_{n_pairs-2} in SL_m,
    compute S = sum_{j=0}^{n_pairs-2} lam_j * G_j^{-1} * Lambda(alpha_j),
    let det_S = det(-S * Lambda(alpha_{last})^{-1}).
    We need det_S = lam_{last}^m (mod p) -- OR simply absorb scalar factor by setting
    H_{last} = -S * Lambda(alpha_{last})^{-1} / lam_{last}, which has det = 1 iff
    lam_{last}^m == det(-S * Lambda(alpha_{last})^{-1})!
    EVEN SIMPLER: choose alpha_{last} = 1, pick random G_0..G_{n_pairs-2} and lams until
    det(-S) is an m-th power mod p -- OR pick lam_{last} FIRST, scale the last row of S?
    No, easiest of ALL:
      Let H_j = G_j^{-1} in SL_m(F_p) (so det(H_j) = 1).
      Set alpha_j = 1 for all j (or general alpha_j with det(Lambda(alpha_j)) = alpha_j^{m(m+1)/2}).
      Choose H_0 = I, H_1..H_{n_pairs-2} in SL_m, and adjust ONE scalar c in H_{n_pairs-2}
      or simply pick random (H_1, ..., lam_0, ...) until det(-S) has an m-th root mod p
      (prob >= 1/m, takes ~3 tries!), then set lam_{last} = m-th root of det(-S) and
      H_{last} = (-S) * inv(lam_{last}), so det(H_{last}) = 1!!
    Wait: ALSO support structured modes:
      - "diag_sl": G_j are non-unipotent diagonal SL_m matrices!
      - "upper_sl": G_j are REVERSE-TRIANGULAR (upper triangular) SL_m matrices!
      - "swap_sl": G_j include coordinate swaps / cyclic permutations + shears!
      - "dense_sl": G_j are completely dense general SL_m(F_p) matrices!
    """
    for attempt in range(500):
        Hs = [np.eye(m, dtype=np.int64)]
        alphas = [1] * n_pairs
        lams = [rng.randrange(2, 50) for _ in range(n_pairs - 1)]
        for j in range(1, n_pairs - 1):
            if mode == "diag_sl":
                d = [rng.randrange(2, 100) for _ in range(m - 1)]
                prod = 1
                for v in d:
                    prod = (prod * v) % p
                d.append(modinv(prod, p))
                H = np.diag(np.array(d, dtype=np.int64))
            elif mode == "upper_sl":
                H = np.eye(m, dtype=np.int64)
                for r_i in range(m):
                    for c_i in range(r_i + 1, m):
                        H[r_i, c_i] = rng.randrange(1, 50)
            elif mode == "swap_sl":
                # Cyclic / signed permutation + upper shear
                H = np.zeros((m, m), dtype=np.int64)
                # Cyclic shift (y1, y2, ..., ym) -> (ym, y1, ..., y_{m-1}) with sign (-1)^{m-1}
                for r_i in range(m):
                    H[r_i, (r_i + j) % m] = 1
                if mat_det_modp(H, p) == p - 1:
                    H[0, :] = (-H[0, :]) % p
                # Add a random transvection
                i1 = rng.randrange(m); i2 = (i1 + 1) % m
                H[i1, :] = (H[i1, :] + rng.randrange(1, 20) * H[i2, :]) % p
            else:
                H = random_sl_matrix(m, rng, p)
            Hs.append(H)

        # Compute S = sum_{j=0}^{n_pairs-2} lam_j * H_j (with alpha_j = 1)
        S = np.zeros((m, m), dtype=np.int64)
        for j in range(n_pairs - 1):
            S = (S + lams[j] * Hs[j]) % p
        negS = (-S) % p
        det_negS = mat_det_modp(negS, p)
        if det_negS == 0:
            continue
        # Find an m-th root of det_negS mod p!
        # Since p = 1000000007: p-1 = 2 * 500000003!
        # Notice gcd(m, p-1): for m=3, gcd(3, p-1)=1 => unique cube root pow(det, inv(3, p-1), p)!
        # For m=5, gcd(5, p-1)=1 => unique 5th root!
        # For m=2 or m=4: gcd(m, p-1)=2 => need quadratic residue (prob 1/2), sqrt = pow(a, (p+1)//4, p)!
        g = np.gcd(m, p - 1)
        if pow(det_negS, (p - 1) // int(g), p) != 1:
            continue
        if g == 1:
            e = pow(m, -1, p - 1)
            lam_last = pow(det_negS, e, p)
        elif g == 2:
            # First take sqrt (p % 4 == 3 for 1000000007!), then (m//2)-th root
            sq = pow(det_negS, (p + 1) // 4, p)
            assert (sq * sq) % p == det_negS
            m2 = m // 2
            if m2 == 1:
                lam_last = sq
            else:
                # For m=4, m2=2, need sq itself to be a QR!
                if pow(sq, (p - 1) // 2, p) != 1:
                    sq = (-sq) % p
                    if pow(sq, (p - 1) // 2, p) != 1:
                        continue
                lam_last = pow(sq, (p + 1) // 4, p)
        else:
            continue
        if pow(lam_last, m, p) != det_negS:
            continue
        if (lam_last + 1) % p == 0:
            continue
        H_last = (negS * modinv(lam_last, p)) % p
        assert mat_det_modp(H_last, p) == 1
        Hs.append(H_last)
        lams.append(lam_last)
        # G_j = H_j^{-1} in SL_m(F_p)
        Gs = [mat_inv_modp(H, p) for H in Hs]
        return Gs, Hs, alphas, lams
    raise RuntimeError(f"Failed to sample SL_{m} pair loop!")


def run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p, local_frame=True):
    """
    Execute the 2*n_pairs-access SL_m-twisted Strang-pair loop!
    At pair j:
      Step 2j:   state = Y (or G_j Y in local frame), then apply G_j^{-1} exp(alpha_j x A_{lam_j}) G_j
      Step 2j+1: state = Y_mid (or G_j Y_mid in local frame), then apply G_j^{-1} exp(-alpha_j x B) G_j
    Notice:
      - In GLOBAL frame: state is Y_k (same basis everywhere).
      - In LOCAL frame: state right before each access is W_k = G_j Y_k (remember F_k(W_k) is valid because
        G_j is ALREADY applied before the access!).
      Wait: both frames are related by linear automorphism G_j, so for TOTAL DEGREE <= M they span the
      EXACT SAME SPACE of polynomials!! (That's another huge advantage of linear SL_m conjugators!)
    """
    R, m = Y0.shape
    Y = Y0.copy()
    states = []
    for j in range(len(Gs)):
        G = Gs[j]
        H = Hs[j]
        al = alphas[j]
        lm = lams[j]
        states.append(Y.copy())
        # W = Y @ G^T (row-vector convention: each row y -> G y)
        W = np.empty_like(Y)
        for r_i in range(m):
            acc = np.zeros(R, dtype=np.int64)
            for c_i in range(m):
                if G[r_i, c_i]:
                    acc = (acc + G[r_i, c_i] * Y[:, c_i]) % p
            W[:, r_i] = acc
        # Step 2j: exp(al * x * A_lm)
        W1 = poly_shift_step_vec(W, x, al, lm, p)
        # Map back Y1 = H W1
        Y1 = np.empty_like(Y)
        for r_i in range(m):
            acc = np.zeros(R, dtype=np.int64)
            for c_i in range(m):
                if H[r_i, c_i]:
                    acc = (acc + H[r_i, c_i] * W1[:, c_i]) % p
            Y1[:, r_i] = acc
        states.append(W1.copy() if local_frame else Y1.copy())
        # Step 2j+1: exp(-al * x * B) = T(-al, 0)
        W2 = poly_shift_step_vec(W1, x, -al, 0, p)
        Y2 = np.empty_like(Y)
        for r_i in range(m):
            acc = np.zeros(R, dtype=np.int64)
            for c_i in range(m):
                if H[r_i, c_i]:
                    acc = (acc + H[r_i, c_i] * W2[:, c_i]) % p
            Y2[:, r_i] = acc
        Y = Y2
    ok = np.array_equal(Y, Y0)
    return states, ok


def main():
    p = PRIMES[0]
    rng = random.Random(314159)
    np_rng = np.random.default_rng(314159)
    print(f"=== SL_{{r-1}}-Twisted Non-Triangular Pair-Loop Probe (p={p}) ===")

    # 1. r=3, t=6 (m=2): Can SL_2-twisted pair loop beat N(3, 6) = 9?! (total deg <= 12 -> C = 6*91 = 546!)
    print("\n--- r=3, t=6 (target: beat N=9 -> N>=10!) ---")
    r = 3; m = 2; t = 6
    for mode in ["diag_sl", "upper_sl", "swap_sl", "dense_sl"]:
        Gs, Hs, alphas, lams = make_sl_pair_loop(m, 3, rng, p, mode=mode)
        for deg_cap in [8, 12]:
            mons = gen_monomials_weighted(m, [1, 1], max_wt=deg_cap)
            C = t * len(mons)
            R = C + 40
            Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
            x = np_rng.integers(1, p, size=R, dtype=np.int64)
            states, ok = run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p)
            assert ok, f"Restoration failed for r=3 {mode}!"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, 20, p)
            print(f"[r=3 t=6 {mode:8s} deg<={deg_cap:2d}] cols={C:4d}, rank={rank:4d}, max_hit={max(hits) if hits else 0}, hits={hits}")

    # 2. r=4, t=6 (m=3): TARGET N(4, 6) >= 14!!
    print("\n--- r=4, t=6 (TARGET: N >= 14!) ---")
    r = 4; m = 3; t = 6
    for mode in ["diag_sl", "upper_sl", "swap_sl", "dense_sl"]:
        Gs, Hs, alphas, lams = make_sl_pair_loop(m, 3, rng, p, mode=mode)
        for deg_cap in [5, 7, 9]:
            mons = gen_monomials_weighted(m, [1, 1, 1], max_wt=deg_cap)
            C = t * len(mons)
            R = C + 40
            Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
            x = np_rng.integers(1, p, size=R, dtype=np.int64)
            states, ok = run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p)
            assert ok, f"Restoration failed for r=4 {mode}!"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, 24, p)
            print(f"[r=4 t=6 {mode:8s} deg<={deg_cap:2d}] cols={C:4d}, rank={rank:4d}, max_hit={max(hits) if hits else 0}, hits={hits}")

    # 3. r=5, t=6 (m=4): TARGET N(5, 6) >= 18!!
    print("\n--- r=5, t=6 (TARGET: N >= 18!) ---")
    r = 5; m = 4; t = 6
    for mode in ["diag_sl", "upper_sl", "swap_sl", "dense_sl"]:
        Gs, Hs, alphas, lams = make_sl_pair_loop(m, 3, rng, p, mode=mode)
        for deg_cap in [4, 6]:
            mons = gen_monomials_weighted(m, [1, 1, 1, 1], max_wt=deg_cap)
            C = t * len(mons)
            R = C + 40
            Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
            x = np_rng.integers(1, p, size=R, dtype=np.int64)
            states, ok = run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p)
            assert ok, f"Restoration failed for r=5 {mode}!"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, 26, p)
            print(f"[r=5 t=6 {mode:8s} deg<={deg_cap:2d}] cols={C:4d}, rank={rank:4d}, max_hit={max(hits) if hits else 0}, hits={hits}")

    # 4. r=4, t=8 (m=3, 4 pairs): TARGET N(4, 8) >= 20!!
    print("\n--- r=4, t=8 (TARGET: N >= 20!) ---")
    r = 4; m = 3; t = 8
    for mode in ["diag_sl", "upper_sl", "dense_sl"]:
        Gs, Hs, alphas, lams = make_sl_pair_loop(m, 4, rng, p, mode=mode)
        mons = gen_monomials_weighted(m, [1, 1, 1], max_wt=7)
        C = t * len(mons)
        R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        states, ok = run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p)
        assert ok
        A = build_eval_matrix(states, mons, p)
        rank, hits = gf_rank_and_hits(A, x, 28, p)
        print(f"[r=4 t=8 {mode:8s} deg<= 7] cols={C:4d}, rank={rank:4d}, max_hit={max(hits) if hits else 0}, hits={hits}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
