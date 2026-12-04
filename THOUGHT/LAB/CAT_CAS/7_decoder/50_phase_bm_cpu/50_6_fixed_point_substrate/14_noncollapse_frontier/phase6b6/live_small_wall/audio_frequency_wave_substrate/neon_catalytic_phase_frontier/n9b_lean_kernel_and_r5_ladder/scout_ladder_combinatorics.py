#!/usr/bin/env python3
"""
Exact combinatorial dimension-counting scout for the general r-register passive
catalytic powering ladder (r = 3, 4, 5, 6, 7; t = 4..14).

Computes for each (r, t, d_vec, N, symmetry_signs):
  - M_total(N, d_vec): number of weighted-degree N monomials in (x, u, v_1..v_{r-2})
  - C_total(t, N, d_vec): effective independent output columns across t steps
  - M_sector, C_sector under exact time-reversal involution (x -> -x, u -> u + S*x, v_i^{sym} -> s_i v_i^{sym})
  - Exact comparison against Vinciguerra's published baseline log_{2r-1}(4)
    (and for r=4, against Stage N8-B's record log_{19}(8) = 0.706227).
"""
import math
from itertools import product, combinations_with_replacement

def enum_v_tuples(N, d_vec):
    """Yield all (j_1, ..., j_k) with sum(d_i * j_i) <= N."""
    k = len(d_vec)
    def rec(idx, rem, cur):
        if idx == k:
            yield tuple(cur), rem
            return
        d = d_vec[idx]
        for j in range(rem // d + 1):
            cur.append(j)
            yield from rec(idx + 1, rem - d * j, cur)
            cur.pop()
    yield from rec(0, N, [])

def counts_no_sym(t, N, d_vec):
    """Unsymmetrized counts (accounting for telescoping at ju = 0: rem == 0)."""
    M = 0
    C = 0
    n_zero_u = 0
    for jtup, rem in enum_v_tuples(N, d_vec):
        M += rem + 1
        if rem == 0:
            # v_k^j - v_{k+1}^j telescopes if highest-weight, wait:
            # at ju=0, u^0 v_0^j + ... still has sum_{k} c_k v_k^j, only pure-v term telescopes by 1?
            # Actually for any fixed jtup with rem=0, sum_k c_k = 0 is needed to cancel v^j,
            # Wait: v^j is a monomial in M (already counted!), so c_0..c_{t-1} are ALL t independent columns
            # EXCEPT when v_{k} == v_0 (no wait, at k=0 and k=t-1? No, t columns unless telescoping removes 1).
            # Actually for r=3, V_eff = (t-1)*(floor(N/d)+1) + 1 because sum_k F_k(u_k, v_k) has
            # telescoping ONLY if v_k^{j} at k=0..t-1 has a linear relation; wait: for N=dj (rem=0),
            # v_k^j is NOT multiplied by u_k, so the constant (0,0,j) appears with coeff sum c_k.
            # Let's count raw t per tuple AND note how many have rem==0.
            n_zero_u += 1
        C += t
    return M, C, n_zero_u

def counts_with_sym(t, N, d_vec, v_rev_signs):
    """
    Time-reversal involution tau:
      x -> -x, u -> u + S*x (so u_k <-> u_{t-1-k}),
      v_i^{sym} -> v_rev_signs[i] * v_i^{sym} (so v_{i,k}^{sym} -> s_i * v_{i, t-1-k}^{sym}).
    Wait:
      If a_{i, t-1-k} = -a_{i, k} (antisymmetric shear), then v_{i,k}^{sym} -> +v_{i, t-1-k}^{sym} (v_rev_sign = +1).
      If a_{i, t-1-k} = +a_{i, k} (symmetric shear), then v_{i,k}^{sym} -> -v_{i, t-1-k}^{sym} (v_rev_sign = -1).

    We want the output sum sum_{k=0}^{t-1} F_k(u_k, v_k^{sym}) = D * x^N.
    Under tau, x^N -> (-1)^N x^N!
    So we project onto the tau-eigenspace with eigenvalue eps_target = (-1)^N:
      * Monomials in (x, u_mid, v^{sym}) where u_mid = u + (S/2) x (so tau(u_mid) = +u_mid!):
        A monomial x^a * u_mid^b * prod_i (v_i^{sym})^{j_i} has tau-eigenvalue:
          (-1)^a * prod_i (v_rev_signs[i])^{j_i}.
        It lies in the target eigenspace iff (-1)^a * prod_i s_i^{j_i} == (-1)^N.
      * Output columns (k, j_1, ..., j_{r-2}):
        Under tau, (k, j) maps to (prod_i s_i^{j_i}) * (t-1-k, j).
        - For each pair {k, t-1-k} with k < t-1-k (there are floor(t/2) pairs):
          ALWAYS contributes 1 symmetrized column in the target eigenspace!
        - If t is odd, the middle step k = (t-1)//2 maps to itself with sign prod_i s_i^{j_i}.
          So it survives in the target eigenspace iff prod_i s_i^{j_i} == (-1)^N!
    """
    target_sign = -1 if (N % 2 == 1) else 1
    M_sec = 0
    C_sec = 0
    n_pairs = t // 2
    has_mid = (t % 2 == 1)
    n_zero_u_sec = 0

    for jtup, rem in enum_v_tuples(N, d_vec):
        v_par = 1
        for s, j in zip(v_rev_signs, jtup):
            if s == -1 and (j % 2 == 1):
                v_par = -v_par
        # Count a in 0..rem such that (-1)^a * v_par == target_sign
        need_a_odd = (v_par != target_sign)
        if need_a_odd:
            # odd a in 0..rem: 1, 3, ..., <= rem => (rem + 1) // 2
            m_add = (rem + 1) // 2
        else:
            # even a in 0..rem: 0, 2, ..., <= rem => rem // 2 + 1
            m_add = rem // 2 + 1
        M_sec += m_add

        c_add = n_pairs
        if has_mid and (v_par == target_sign):
            c_add += 1
        C_sec += c_add
        if rem == 0:
            n_zero_u_sec += 1
    return M_sec, C_sec, n_zero_u_sec

print("=== VINCIGUERRA BASELINE TARGETS ===")
for r in [3, 4, 5, 6, 7]:
    vinc_N = 2 * r - 1
    vinc_eps = math.log(4) / math.log(vinc_N)
    print(f"r={r}: Vinciguerra t=4 -> N={vinc_N}, eps=log_{vinc_N}(4)={vinc_eps:.6f}")
    beats = []
    for t in range(5, 13):
        N_min = int(math.floor(t ** (1.0 / vinc_eps))) + 1
        while math.log(t) / math.log(N_min) >= vinc_eps:
            N_min += 1
        beats.append(f"t={t}:N>={N_min}({math.log(t)/math.log(N_min):.4f})")
    print("   Need: " + ", ".join(beats))

print("\n=== COMBINATORIAL FEASIBILITY SCAN (C_sec >= M_sec) ===")
for r in [4, 5, 6]:
    vinc_eps = math.log(4) / math.log(2 * r - 1)
    thresh_eps = math.log(8) / math.log(19) if r == 4 else vinc_eps
    label = f"N8-B r=4 ({thresh_eps:.6f})" if r == 4 else f"Vinciguerra r={r} ({thresh_eps:.6f})"
    print(f"\n--- r = {r} (beating {label}) ---")
    k = r - 2
    # Test t = 4..12
    for t in range(4, 13):
        N_min = int(math.floor(t ** (1.0 / thresh_eps))) + 1
        while math.log(t) / math.log(N_min) >= thresh_eps - 1e-12:
            N_min += 1
        # Search candidate d_vecs:
        # Parallel requires d_i <= t - 2; nested/general allows larger d_i!
        # Let's check d_1 >= 2, d_1 < d_2 < ... <= max_d
        max_d = min(N_min - 1, max(t + 2, 12))
        if r == 6:
            max_d = min(N_min - 1, 10)
        best_parallel = []
        best_general = []
        # Generate strictly increasing d_vecs
        def gen_d(idx, start, cur):
            if idx == k:
                yield tuple(cur)
                return
            for d in range(start, max_d + 1):
                cur.append(d)
                yield from gen_d(idx + 1, d + 1, cur)
                cur.pop()

        for d_vec in gen_d(0, 2, []):
            is_parallel = (d_vec[-1] <= t - 2)
            # Check symmetry signs
            # Note: for parallel Pascal-row (t-1), all shears have the SAME symmetry:
            #   even t => antisymmetric a_k => v_rev_sign = +1 for all i
            #   odd t  => symmetric a_k     => v_rev_sign = -1 for all i
            # With extra nullspace dims (d_i < t - 2) or nested shears, ANY sign combination is possible!
            for N in range(N_min, N_min + 6):
                best_surplus = -10**9
                best_signs = None
                best_MC = None
                for signs in product([1, -1], repeat=k):
                    # Wait: for t even, can d_i = t - 2 have v_rev_sign = -1?
                    # For d = t - 2, nullspace of Vandermonde is 1D (Pascal row t-1),
                    # which has sign (-1)^{t-1}: antisymmetric for even t (v_rev=+1), symmetric for odd t (v_rev=-1).
                    if is_parallel:
                        ok_s = True
                        for d, s in zip(d_vec, signs):
                            if d == t - 2:
                                req = 1 if (t % 2 == 0) else -1
                                if s != req:
                                    ok_s = False
                                    break
                        if not ok_s:
                            continue
                    M_s, C_s, n0 = counts_with_sym(t, N, d_vec, signs)
                    surplus = C_s - M_s
                    if surplus >= 0 and surplus > best_surplus:
                        best_surplus = surplus
                        best_signs = signs
                        best_MC = (M_s, C_s, n0)
                if best_signs is not None:
                    rec = (math.log(t)/math.log(N), N, d_vec, best_signs, best_MC[0], best_MC[1], best_MC[2], is_parallel)
                    if is_parallel:
                        best_parallel.append(rec)
                    else:
                        best_general.append(rec)
        best_parallel.sort()
        best_general.sort()
        if best_parallel:
            print(f"  t={t:2d} (need N>={N_min:2d}) PARALLEL hits ({len(best_parallel)}): top 5:")
            for rec in best_parallel[:5]:
                print(f"    eps={rec[0]:.6f} N={rec[1]:2d} d={rec[2]} v_rev={rec[3]} M_sec={rec[4]:3d} C_sec={rec[5]:3d} (surplus={rec[5]-rec[4]:+d}, zero_u={rec[6]})")
        else:
            print(f"  t={t:2d} (need N>={N_min:2d}) PARALLEL: NONE (0 tuples with C_sec >= M_sec)")
        if best_general:
            print(f"  t={t:2d} (need N>={N_min:2d}) NESTED/GEN hits ({len(best_general)}): top 5:")
            for rec in best_general[:5]:
                print(f"    eps={rec[0]:.6f} N={rec[1]:2d} d={rec[2]} v_rev={rec[3]} M_sec={rec[4]:3d} C_sec={rec[5]:3d} (surplus={rec[5]-rec[4]:+d}, zero_u={rec[6]})")
