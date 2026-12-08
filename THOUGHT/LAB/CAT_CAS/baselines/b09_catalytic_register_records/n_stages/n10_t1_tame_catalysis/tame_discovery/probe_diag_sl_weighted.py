#!/usr/bin/env python3
"""
LASER TEST: Weight-Preserving Non-Unipotent Diagonal SL_{r-1}-Twisted Strang-Pair Loops!

For weights w = (1, 2, ..., m) (m = r - 1):
  G_j = diag(d_{j,1}, ..., d_{j,m}) in SL_m(K) (prod d_{j,i} = 1)
  PRESERVES weighted homogeneity identically (ZERO secular monomial blowup!)
  while introducing (m - 1) genuinely non-unipotent SL_m parameters per pair!

Also tests:
  1. Generic random diag_sl pair loops (with exact_wt = N and with NO cdeg cap!)
  2. Symmetric diag_sl pair loops (e.g. G_2 = G_0 or palidromic G_j!)
  3. General weighted-homogeneous alpha_j != 1 (so sum lam_j * H_j * Lambda(alpha_j) = 0)
  4. ALSO: what if the base 2-step pair is NOT Strang's P(u+x), but a GENERAL weighted-homogeneous
     pair Q_j(x) = E_{2j+1}(x) o E_{2j}(x) that acts as a PURE TRANSLATION y -> y + v_j(x)?!
     WAIT A SECOND!! Let's check that too!
"""
import random
import time
import numpy as np
from probe_tame_proto import (
    PRIMES, modinv, poly_shift_step_vec, gen_monomials_weighted,
    build_eval_matrix, gf_rank_and_hits
)
from probe_sl_pair_loops import run_sl_pair_loop, mat_inv_modp, mat_det_modp

def make_diag_sl_pair_loop(m, n_pairs, rng, p, symmetric=False, use_alphas=True):
    """
    Find diag H_0, ..., H_{n_pairs-1} in SL_m(F_p), alphas, lams such that
      sum_{j=0}^{n_pairs-1} lam_j * H_j * Lambda(alpha_j) = 0  (mod p)!
    Since every matrix is DIAGONAL:
      For each coordinate i = 0..m-1 (weight k = i + 1):
        sum_{j=0}^{n_pairs-1} lam_j * h_{j,i} * alpha_j^{i+1} = 0
      and for each j: prod_{i=0}^{m-1} h_{j,i} = 1!
    Super easy to solve EXACTLY for n_pairs >= 3!
      Pick H_0 = I, random diag H_1..H_{n_pairs-2} in SL_m, random lams[0..n_pairs-2],
      random alphas[0..n_pairs-1] (alpha_last = 1).
      Then for each i = 0..m-1, s_i = -sum_{j=0}^{n_pairs-2} lam_j * h_{j,i} * alpha_j^{i+1}.
      Need prod_i s_i = lam_last^m! (Take m-th root mod p -> instant exact solution!)
    If symmetric and n_pairs == 3:
      Set H_2 = H_0 = I, alpha_0 = alpha_2 = 1, lam_0 = lam_2 = a, alpha_1 = b, lam_1 = c, H_1 = diag(h_1..h_m):
      Need 2*a + c * h_i * b^{i+1} = 0 => h_i = (-2a/c) * b^{-(i+1)}!
      Then prod h_i = (-2a/c)^m * b^{-m(m+1)/2} = 1 => choose c = -2a * b^{-(m+1)/2} (when m+1 even, or pick b=u^2)!
      WAIT A SECOND! That gives h_i = b^{(m+1)/2 - (i+1)} -- which is a GENUINE NON-TRIVIAL diag SL_m!!
      CHECK r=4 (m=3): (m+1)/2 = 2, so h = (b^1, b^0, b^{-1}) = diag(b, 1, 1/b) in SL_3!!
      CHECK r=5 (m=4): pick b = u^2, then (m+1)/2 = 5/2, so h = (u^3, u^1, u^{-1}, u^{-3}) in SL_4!!
    """
    if symmetric and n_pairs == 3:
        u = rng.randrange(2, 50)
        b = (u * u) % p
        a = 2
        # h_i * b^{i+1} must be CONSTANT across i!
        # Let h_i = u^{m + 1 - 2*(i+1)} = u^{m - 1 - 2i}!
        # Check product: sum_{i=0}^{m-1} (m - 1 - 2i) = m(m-1) - m(m-1) = 0 => prod h_i = 1!!
        # Check h_i * b^{i+1} = u^{m - 1 - 2i} * u^{2i + 2} = u^{m + 1} (INDEPENDENT OF i!!)!
        # So c = -2*a / u^{m+1} (mod p)!
        h1 = [pow(u, (m - 1 - 2 * i) % (p - 1), p) for i in range(m)]
        # Wait: negative exponent: use modinv!
        h1 = []
        for i in range(m):
            exp = m - 1 - 2 * i
            if exp >= 0:
                h1.append(pow(u, exp, p))
            else:
                h1.append(modinv(pow(u, -exp, p), p))
        c = ((-2 * a) * modinv(pow(u, m + 1, p), p)) % p
        assert (c + 1) % p != 0
        H0 = np.eye(m, dtype=np.int64)
        H1 = np.diag(np.array(h1, dtype=np.int64))
        H2 = np.eye(m, dtype=np.int64)
        Hs = [H0, H1, H2]
        Gs = [mat_inv_modp(H, p) for H in Hs]
        return Gs, Hs, [1, b, 1], [a, c, a]

    for attempt in range(500):
        Hs = [np.eye(m, dtype=np.int64)]
        alphas = [1] + ([rng.randrange(2, 30) for _ in range(n_pairs - 2)] if use_alphas else [1] * (n_pairs - 2)) + [1]
        lams = [rng.randrange(2, 50) for _ in range(n_pairs - 1)]
        for j in range(1, n_pairs - 1):
            d = [rng.randrange(2, 100) for _ in range(m - 1)]
            pr = 1
            for v in d:
                pr = (pr * v) % p
            d.append(modinv(pr, p))
            Hs.append(np.diag(np.array(d, dtype=np.int64)))

        s_vec = []
        ok_nz = True
        for i in range(m):
            acc = 0
            for j in range(n_pairs - 1):
                acc = (acc + lams[j] * int(Hs[j][i, i]) % p * pow(alphas[j], i + 1, p)) % p
            sv = (-acc) % p
            if sv == 0:
                ok_nz = False
                break
            s_vec.append(sv)
        if not ok_nz:
            continue
        det_s = 1
        for sv in s_vec:
            det_s = (det_s * sv) % p
        g = int(np.gcd(m, p - 1))
        if pow(det_s, (p - 1) // g, p) != 1:
            continue
        if g == 1:
            lam_last = pow(det_s, pow(m, -1, p - 1), p)
        elif g == 2:
            sq = pow(det_s, (p + 1) // 4, p)
            if m == 2:
                lam_last = sq
            else:
                if pow(sq, (p - 1) // 2, p) != 1:
                    sq = (-sq) % p
                    if pow(sq, (p - 1) // 2, p) != 1:
                        continue
                lam_last = pow(sq, (p + 1) // 4, p)
        else:
            continue
        if pow(lam_last, m, p) != det_s or (lam_last + 1) % p == 0:
            continue
        inv_l = modinv(lam_last, p)
        h_last = [(sv * inv_l) % p for sv in s_vec]
        H_last = np.diag(np.array(h_last, dtype=np.int64))
        assert mat_det_modp(H_last, p) == 1
        Hs.append(H_last)
        lams.append(lam_last)
        Gs = [mat_inv_modp(H, p) for H in Hs]
        return Gs, Hs, alphas, lams
    raise RuntimeError("Failed to construct diag_sl pair loop")


def main():
    p = PRIMES[0]
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    print(f"=== Weight-Preserving Non-Unipotent Diagonal SL_{{r-1}} Pair-Loop Probe (p={p}) ===")

    tests = [
        # (r, n_pairs, N_list)
        (4, 3, [13, 14, 15]),
        (4, 4, [19, 20, 21]),
        (5, 3, [17, 18, 19]),
        (6, 3, [21, 22, 23]),
    ]
    for r, n_pairs, N_list in tests:
        m = r - 1
        t = 2 * n_pairs
        weights = list(range(1, m + 1))
        print(f"\n--- r={r}, t={t} ---")
        configs = [
            ("asym_a1", False, False),
            ("asym_aGen", False, True),
        ]
        if n_pairs == 3:
            configs.append(("sym_u", True, True))
        for label, sym, use_a in configs:
            Gs, Hs, alphas, lams = make_diag_sl_pair_loop(m, n_pairs, rng, p, symmetric=sym, use_alphas=use_a)
            for N in N_list:
                mons = gen_monomials_weighted(m, weights, exact_wt=N)
                C = t * len(mons)
                R = C + 40
                Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
                x = np_rng.integers(1, p, size=R, dtype=np.int64)
                states, ok = run_sl_pair_loop(Y0, x, Gs, Hs, alphas, lams, p, local_frame=False)
                assert ok, f"Restoration failed for r={r} t={t} {label}!"
                A = build_eval_matrix(states, mons, p)
                rank, hits = gf_rank_and_hits(A, x, N + 1, p)
                print(f"[r={r} t={t} {label:10s} wt={N:2d}] cols={C:4d}, rank={rank:4d}, hits={hits}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
