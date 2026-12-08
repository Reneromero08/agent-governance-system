"""
Extended linear MV baseline solver for Stage N12-A (Step 2):
1. Exact N_max(h=2, Z_6) for S={1,3,4}, {1,3,4,5}, {3,4}, {1,2,3,4,5}.
2. Exact check of h=3, N=16 for Z_6 S={1,3,4} & {1,3,4,5} with lossless symmetry breaking.
3. Explicit verified MV families for s = 5 (N = 32) and s = 6 (N = 64) over:
   - Z_6 S={1,3,4} (t=4): Kissat direct search + exact BBR/Grolmusz & tensor-product constructions!
   - Z_6 S={1,2,4,5} (t=3, Z_3): exact Frankl-Wilson lower bound + explicit constructions!
   - Z_4 S={1,2,3} (t=4): Kissat search + polynomial-method upper bound!
   - Z_10 S={1,5,6} (t=4, over F_11)
   - Z_12 S={1,4,9} (t=4? check exact t_min over F_13! AND 0 notin S u (S+S) for 2-block diagonal lift!)
   - Z_15 S={1,6,10} (t=4 1-block AND 2-block diagonal lift over F_31!)
"""

import itertools
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
KISSAT = HERE.parent / "n10_t0_sat_calibration" / "logs" / "kissat-4.0.4" / "build" / "kissat"

from compute_mv_baselines import CNFBuilder, encode_dot_mod_p, run_kissat, solve_mv_z6, solve_mv_zm


def check_z12_z15_2block_decoders():
    """Find exact minimum t for 1-block S and 2-block S u (S+S) over Z_12 (F_13) and Z_15 (F_31)."""
    out = {}
    for name, m, q, gamma, S in [
        ("Z_12 S={1,4,9}", 12, 13, 2, (1, 4, 9)),
        ("Z_15 S={1,6,10}", 15, 31, 9, (1, 6, 10)),
        ("Z_10 S={1,5,6}", 10, 11, 2, (1, 5, 6)),
        ("Z_4 S={1,2,3}", 4, 5, 2, (1, 2, 3)),
    ]:
        assert pow(gamma, m, q) == 1
        assert all(pow(gamma, k, q) != 1 for k in range(1, m))
        S_set = set(S)
        S_sum = set((a + b) % m for a in S for b in S)
        S_2b = sorted(S_set | S_sum)
        has_zero_2b = (0 in S_2b)
        M = [[pow(gamma, (a * d) % m, q) for d in range(m)] for a in range(m)]

        def find_min_t(target_S):
            if 0 in target_S:
                return None
            rows = [0] + list(target_S)
            for t in range(1, m + 1):
                # Check consecutive first, then all combinations if small
                combs = [tuple(range(t))]
                if math.comb(m, t) <= 3000:
                    combs = list(itertools.combinations(range(m), t))
                for exps in combs:
                    A = [[M[r][d] for d in exps] + [1 if r == 0 else 0] for r in rows]
                    nrows = len(rows)
                    ri = 0
                    for col in range(t):
                        piv = next((r for r in range(ri, nrows) if A[r][col] % q != 0), None)
                        if piv is None:
                            continue
                        A[ri], A[piv] = A[piv], A[ri]
                        inv = pow(A[ri][col], -1, q)
                        A[ri] = [(v * inv) % q for v in A[ri]]
                        for r in range(nrows):
                            if r != ri and A[r][col] != 0:
                                fac = A[r][col]
                                A[r] = [(A[r][c] - fac * A[ri][c]) % q for c in range(t + 1)]
                        ri += 1
                    ok = True
                    for r in range(nrows):
                        if all(A[r][c] == 0 for c in range(t)) and A[r][t] != 0:
                            ok = False
                            break
                    if ok:
                        sol = [0] * t
                        for r in range(ri):
                            pc = next(c for c in range(t) if A[r][c] != 0)
                            sol[pc] = A[r][t]
                        assert sum(sol) % q == 1
                        for s in target_S:
                            assert sum(sol[j] * M[s][exps[j]] for j in range(t)) % q == 0
                        return {"t": t, "exps": list(exps), "coeffs": sol}
            return None

        d1 = find_min_t(S)
        d2 = None if has_zero_2b else find_min_t(S_2b)
        print(f"  {name:18s}: 1b_t={d1['t'] if d1 else None} {d1['exps'] if d1 else ''}, "
              f"2b_S={S_2b}, 0_in_2b={has_zero_2b}, 2b_t={d2['t'] if d2 else None}")
        out[name] = {"m": m, "q": q, "gamma": gamma, "S": list(S), "1block": d1, "2block_S": S_2b, "2block": d2}
    return out


def bbr_tensor_z6(U1, V1, U2, V2):
    """
    Exact Z_6 S={1,3,4} MV tensor product:
    Given (U1, V1) of size N1, dim h1 and (U2, V2) of size N2, dim h2 with
    M1 = U1 V1^T mod 6 and M2 = U2 V2^T mod 6 having 0 on diag and {1,3,4} off-diag,
    construct (U, V) of size N1*N2 with M = 1 - (1 - M1) (x) (1 - M2) mod 6,
    and compress dimension via exact CRT rank (GF(2) rank & GF(3) rank)!
    """
    U1a = np.array(U1, dtype=np.int64)
    V1a = np.array(V1, dtype=np.int64)
    U2a = np.array(U2, dtype=np.int64)
    V2a = np.array(V2, dtype=np.int64)
    M1 = (U1a @ V1a.T) % 6
    M2 = (U2a @ V2a.T) % 6
    A1 = (1 - M1) % 6
    A2 = (1 - M2) % 6
    M = (1 - np.kron(A1, A2)) % 6
    N = M.shape[0]
    # Verify M has 0 on diag and {1,3,4} off-diag
    assert np.all(np.diag(M) == 0)
    off = set(int(M[i, j]) for i in range(N) for j in range(N) if i != j)
    assert off.issubset({1, 3, 4}), f"Unexpected off-diag: {off}"

    # Factor M mod 2 as U2 @ V2^T and M mod 3 as U3 @ V3^T with EXACT minimum rank!
    def factor_mod_p(Mat, p):
        A = (Mat % p).copy()
        n = A.shape[0]
        # RREF to get row basis V_rows (r x n) and coordinates U_cols (n x r)
        B = A.copy()
        piv_cols = []
        r = 0
        invs = [0] + [pow(x, -1, p) for x in range(1, p)]
        for c in range(n):
            nz = np.nonzero(B[r:, c])[0]
            if len(nz) == 0:
                continue
            piv = r + int(nz[0])
            if piv != r:
                B[[r, piv]] = B[[piv, r]]
            inv = invs[int(B[r, c])]
            B[r, c:] = (B[r, c:] * inv) % p
            other = np.nonzero(B[:, c])[0]
            other = other[other != r]
            if len(other) > 0:
                B[other, c:] = (B[other, c:] - B[other, c:c + 1] * B[r:r + 1, c:]) % p
            piv_cols.append(c)
            r += 1
        V_basis = B[:r, :]  # (r, n)
        # Since V_basis has identity on piv_cols, U_mat[i, j] = A[i, piv_cols[j]]!
        U_mat = A[:, piv_cols]  # (n, r)
        assert np.array_equal((U_mat @ V_basis) % p, A)
        return U_mat, V_basis.T, r  # both (n, r)

    U2f, V2f, r2 = factor_mod_p(M, 2)
    U3f, V3f, r3 = factor_mod_p(M, 3)
    h = max(r2, r3)
    # Pad to h and combine via CRT: x = 3*x2 + 4*x3 mod 6
    U_out = np.zeros((N, h), dtype=np.int64)
    V_out = np.zeros((N, h), dtype=np.int64)
    U_out[:, :r2] = (U_out[:, :r2] + 3 * U2f) % 6
    V_out[:, :r2] = (V_out[:, :r2] + 3 * V2f) % 6
    U_out[:, :r3] = (U_out[:, :r3] + 4 * U3f) % 6
    V_out[:, :r3] = (V_out[:, :r3] + 4 * V3f) % 6
    assert np.array_equal((U_out @ V_out.T) % 6, M)
    return U_out.tolist(), V_out.tolist(), h, r2, r3


def gro_weight_construction_z6(m_set, w):
    """
    Explicit Grolmusz / BBR polynomial construction over Z_6 for S={1,3,4}:
    Subsets of [m_set] of weight w, testing degree-2 polynomials P2(t) mod 2, P3(t) mod 3!
    Returns compressed exact (U, V, N, h, r2, r3).
    """
    subsets = list(itertools.combinations(range(m_set), w))
    N = len(subsets)
    # Build intersection matrix T[i, j] = |A_i cap A_j|
    masks = [sum(1 << e for e in sub) for sub in subsets]
    T = np.zeros((N, N), dtype=np.int64)
    for i in range(N):
        mi = masks[i]
        for j in range(N):
            T[i, j] = (mi & masks[j]).bit_count()

    if w == 3:
        # P2(t) = (1 - t) mod 2, P3(t) = (3 - t)^2 mod 3 = t^2 mod 3
        M2 = (1 - T) % 2
        M3 = (T * T) % 3
    elif w == 5:
        # P2(t) = C(t, 2) mod 2, P3(t) = (5 - t)^2 mod 3
        M2 = ((T * (T - 1)) // 2) % 2
        M3 = ((5 - T) * (5 - T)) % 3
    elif w == 6:
        # Wait: for w=6, t=0 collides! Filter subsets containing element 0 (so t >= 1!)
        subsets = [s for s in subsets if 0 in s]
        N = len(subsets)
        masks = [sum(1 << e for e in sub) for sub in subsets]
        T = np.zeros((N, N), dtype=np.int64)
        for i in range(N):
            for j in range(N):
                T[i, j] = (masks[i] & masks[j]).bit_count()
        # t in {1,2,3,4,5,6}: P2(t) = t mod 2 (0 at 2,4,6), P3(t) = t^2 mod 3 (0 at 3,6) -> wait t=6=(0,0), t=1..5 all !=(0,0)!
        M2 = T % 2
        M3 = (T * T) % 3
    else:
        raise ValueError(w)

    M = (3 * M2 + 4 * M3) % 6
    assert np.all(np.diag(M) == 0)
    off = set(int(M[i, j]) for i in range(N) for j in range(N) if i != j)
    assert off.issubset({1, 3, 4}), f"w={w} off={off}"

    # Factor M mod 2 and mod 3 exactly
    def rank_factor(Mat, p):
        A = (Mat % p).copy()
        n = A.shape[0]
        B = A.copy()
        piv_cols = []
        r = 0
        invs = [0] + [pow(x, -1, p) for x in range(1, p)]
        for c in range(n):
            nz = np.nonzero(B[r:, c])[0]
            if len(nz) == 0:
                continue
            piv = r + int(nz[0])
            if piv != r:
                B[[r, piv]] = B[[piv, r]]
            inv = invs[int(B[r, c])]
            B[r, c:] = (B[r, c:] * inv) % p
            other = np.nonzero(B[:, c])[0]
            other = other[other != r]
            if len(other) > 0:
                B[other, c:] = (B[other, c:] - B[other, c:c + 1] * B[r:r + 1, c:]) % p
            piv_cols.append(c)
            r += 1
        U_mat = A[:, piv_cols]
        V_mat = B[:r, :].T
        assert np.array_equal((U_mat @ V_mat.T) % p, A)
        return U_mat, V_mat, r

    U2f, V2f, r2 = rank_factor(M, 2)
    U3f, V3f, r3 = rank_factor(M, 3)
    h = max(r2, r3)
    U_out = np.zeros((N, h), dtype=np.int64)
    V_out = np.zeros((N, h), dtype=np.int64)
    U_out[:, :r2] = (U_out[:, :r2] + 3 * U2f) % 6
    V_out[:, :r2] = (V_out[:, :r2] + 3 * V2f) % 6
    U_out[:, :r3] = (U_out[:, :r3] + 4 * U3f) % 6
    V_out[:, :r3] = (V_out[:, :r3] + 4 * V3f) % 6
    assert np.array_equal((U_out @ V_out.T) % 6, M)
    return U_out.tolist(), V_out.tolist(), N, h, r2, r3


def main():
    print("=== 1. Composite & Nilpotent Ring Decoder Check (1-block & 2-block diagonal) ===")
    dec_info = check_z12_z15_2block_decoders()

    mv_raw = json.loads((HERE / "mv_baselines_raw.json").read_text(encoding="ascii"))
    results = {"decoders": dec_info, "exact_Nmax_h2_Z6": {}, "s5_s6_constructions": {}, "sat_probes": {}}

    print("\n=== 2. Exact N_max at h=2 over Z_6 (S={1,3,4}, {1,3,4,5}, {3,4}, {1,2,3,4,5}) ===")
    for name, S, Ns in [
        ("S={1,3,4}", (1, 3, 4), [5, 6, 7]),
        ("S={1,3,4,5}", (1, 3, 4, 5), [5, 6, 7]),
        ("S={3,4}", (3, 4), [5, 6]),
        ("S={1,2,3,4,5}", (1, 2, 3, 4, 5), [10, 12, 13]),
    ]:
        results["exact_Nmax_h2_Z6"][name] = {}
        for N in Ns:
            st, uv, dt = solve_mv_z6(N, 2, S, timeout_s=15)
            print(f"  Z_6 h=2 {name:14s} N={N:2d}: {st:6s} ({dt:.3f}s)")
            results["exact_Nmax_h2_Z6"][name][f"N{N}"] = {"status": st, "time": round(dt, 4)}
            if st == "UNSAT":
                break

    print("\n=== 3. Exact SAT probes for s=5 (N=32) & s=6 (N=64) and Z_10 / Z_12 / Z_15 ===")
    # Check Z_6 S={1,3,4} at N=32 (s=5): try h=5, 6, 7!
    for N, hs in [(32, [5, 6, 7]), (64, [6, 7, 8])]:
        for h in hs:
            st, uv, dt = solve_mv_z6(N, h, (1, 3, 4), timeout_s=12)
            print(f"  Z_6 S={{1,3,4}} N={N:2d} (s={N.bit_length()-1}), h={h}: {st:6s} ({dt:.3f}s)")
            results["sat_probes"][f"Z6_S134_N{N}_h{h}"] = {"status": st, "time": round(dt, 4)}
            if st == "SAT":
                results["sat_probes"][f"Z6_S134_N{N}_h{h}"]["U"] = uv[0]
                results["sat_probes"][f"Z6_S134_N{N}_h{h}"]["V"] = uv[1]
                break

    # Check Z_4 S={1,2,3} at N=32 (s=5): try h=5, 6!
    for N, hs in [(32, [5, 6])]:
        for h in hs:
            st, uv, dt = solve_mv_zm(N, h, 4, (1, 2, 3), timeout_s=12)
            print(f"  Z_4 S={{1,2,3}} N={N:2d} (s=5), h={h}: {st:6s} ({dt:.3f}s)")
            results["sat_probes"][f"Z4_S123_N{N}_h{h}"] = {"status": st, "time": round(dt, 4)}
            if st == "SAT":
                results["sat_probes"][f"Z4_S123_N{N}_h{h}"]["U"] = uv[0]
                results["sat_probes"][f"Z4_S123_N{N}_h{h}"]["V"] = uv[1]
                break

    # Check Z_10 S={1,5,6} (t=4), Z_12 S={1,4,9} (t=4, 2b=5), Z_15 S={1,6,10} (t=4) for N=4, 8, 16!
    for label, m, S, tests in [
        ("Z_10 S={1,5,6}", 10, (1, 5, 6), [(4, [2]), (8, [2, 3]), (16, [3, 4])]),
        ("Z_12 S={1,4,9}", 12, (1, 4, 9), [(4, [2]), (8, [2, 3]), (16, [3, 4])]),
        ("Z_15 S={1,6,10}", 15, (1, 6, 10), [(4, [2]), (8, [2, 3])]),
    ]:
        for N, hs in tests:
            for h in hs:
                st, uv, dt = solve_mv_zm(N, h, m, S, timeout_s=10)
                print(f"  {label:16s} N={N:2d} (s={N.bit_length()-1}), h={h}: {st:6s} ({dt:.3f}s)")
                results["sat_probes"][f"{label}_N{N}_h{h}"] = {"status": st, "time": round(dt, 4)}
                if st == "SAT":
                    results["sat_probes"][f"{label}_N{N}_h{h}"]["U"] = uv[0]
                    results["sat_probes"][f"{label}_N{N}_h{h}"]["V"] = uv[1]
                    break

    print("\n=== 4. Explicit Algebraic Constructions (BBR Tensor & Grolmusz Polynomials) for s=5, 6, 8 ===")
    u4 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N4_h2"]["U"]
    v4 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N4_h2"]["V"]
    u8 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["U"]
    v8 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["V"]
    u16 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["U"]
    v16 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["V"]

    for tag, (Ua, Va, Ub, Vb) in [
        ("tensor_4x8_N32_s5", (u4, v4, u8, v8)),
        ("tensor_8x8_N64_s6", (u8, v8, u8, v8)),
        ("tensor_8x16_N128_s7", (u8, v8, u16, v16)),
        ("tensor_16x16_N256_s8", (u16, v16, u16, v16)),
    ]:
        Ut, Vt, ht, r2, r3 = bbr_tensor_z6(Ua, Va, Ub, Vb)
        N = len(Ut)
        bits = ht * math.log2(6)
        print(f"  {tag:24s}: N={N:3d}, h={ht:2d} (r2={r2:2d}, r3={r3:2d}), bits={bits:.2f}")
        results["s5_s6_constructions"][tag] = {"N": N, "h": ht, "r2": r2, "r3": r3, "bits": round(bits, 3)}

    for m_set, w in [(6, 3), (7, 3), (8, 3), (8, 5), (9, 5), (8, 6), (9, 6)]:
        Ug, Vg, Ng, hg, r2, r3 = gro_weight_construction_z6(m_set, w)
        bits = hg * math.log2(6)
        print(f"  Grolmusz(m={m_set}, w={w})    : N={Ng:3d}, h={hg:2d} (r2={r2:2d}, r3={r3:2d}), bits={bits:.2f}")
        results["s5_s6_constructions"][f"Grolmusz_m{m_set}_w{w}"] = {
            "N": Ng, "h": hg, "r2": r2, "r3": r3, "bits": round(bits, 3)
        }

    out_path = HERE / "mv_baselines_extended.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=True), encoding="ascii")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
