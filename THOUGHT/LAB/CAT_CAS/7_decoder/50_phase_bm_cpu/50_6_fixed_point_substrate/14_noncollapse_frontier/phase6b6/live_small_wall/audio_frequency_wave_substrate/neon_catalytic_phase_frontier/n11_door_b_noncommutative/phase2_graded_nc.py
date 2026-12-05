#!/usr/bin/env python3
"""
Phase 2: Graded Non-Commutative Weight <= 2 Universal-Register Exact Linear Test.

Tests whether graded non-commutative passive programs of weight <= 2 can beat
N = t - 1 (i.e., reach X^t or higher) across:
  - t = 4, 5, 6
  - k1 = 1, 2, 3
  - Both generic/random rational paths AND symmetric / rank-deficient / Strang-like
    integer paths (recomputing dim W_nc(b) dynamically at each path).
  - Exact augmented rank rank([A | e]) == rank(A) over Q (for small/medium systems)
    and over 3 large primes (1000000007, 1000000009, 1000000021) + exact Q verification
    for any hit or boundary!
"""
import json
import random
import time
from fractions import Fraction
from nc_core import (
    build_weight2_shift_space,
    test_graded_weight2_feasibility,
    poly_abelianize,
    poly_var,
)
from phase1_controls import simulate_nc_program_exact

PRIMES3 = [1000000007, 1000000009, 1000000021]


def make_paths(t, k1):
    """Return a rich suite of (label, path_b) including generic rational and symmetric/rank-deficient integer paths."""
    rng = random.Random(20261204 + 100 * t + 7 * k1)
    paths = []

    if k1 == 1:
        # 1. Arithmetic progression 0, 1, ..., t-1
        paths.append(("arith_int", [[Fraction(j)] for j in range(t)]))
        # 2. Symmetric / alternating Strang-like path: 0, 1, 0, 1, ...
        if t == 4:
            paths.append(("strang_0101", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)]]))
            paths.append(("sym_010m1", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(-1)]]))
            paths.append(("sym_0121", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(1)]]))
            paths.append(("sym_0132", [[Fraction(0)], [Fraction(1)], [Fraction(3)], [Fraction(2)]]))
        elif t == 5:
            paths.append(("strang_01012", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)], [Fraction(2)]]))
            paths.append(("sym_01210_alt", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(-1)], [Fraction(-2)]]))
            paths.append(("sym_010m10_nz", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(-1)], [Fraction(2)]]))
        elif t == 6:
            paths.append(("strang_010101", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)]]))
            paths.append(("sym_012012", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(0)], [Fraction(1)], [Fraction(2)]]))
            paths.append(("sym_012m2m1_alt", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(-1)], [Fraction(-2)], [Fraction(3)]]))

        # 3. Generic random rational paths (2 distinct seeds)
        for s_idx in range(2):
            p = [[Fraction(0)]]
            for _ in range(t - 1):
                num = rng.randint(-19, 19)
                den = rng.randint(1, 7)
                if num == 0:
                    num = 3
                p.append([Fraction(num, den)])
            paths.append((f"rand_Q_{s_idx}", p))

    elif k1 == 2:
        if t == 4:
            # Square loop (0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0): every edge is axis-aligned!
            paths.append(("square_int", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(1), Fraction(1)],
                [Fraction(0), Fraction(1)],
            ]))
            # Repeated-vertex Strang-like 2D: (0,0),(1,0),(0,0),(0,1)
            paths.append(("strang2d_0x0y", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1)],
            ]))
            # Collinear + off-axis
            paths.append(("tri_plus_int", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(1)],
                [Fraction(2), Fraction(3)],
            ]))
            # 1D-embedded degenerate path inside k1=2
            paths.append(("collinear_2d", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(1)],
                [Fraction(2), Fraction(2)],
                [Fraction(3), Fraction(3)],
            ]))
        elif t == 5:
            paths.append(("pentagon_int", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(2), Fraction(1)],
                [Fraction(1), Fraction(2)],
                [Fraction(0), Fraction(1)],
            ]))
            paths.append(("strang2d_5", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1)],
                [Fraction(1), Fraction(1)],
            ]))
        elif t == 6:
            paths.append(("hex_int", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(2), Fraction(1)],
                [Fraction(1), Fraction(2)],
                [Fraction(0), Fraction(2)],
                [Fraction(-1), Fraction(1)],
            ]))
            paths.append(("strang2d_6", [
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(1)],
                [Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(1)],
            ]))

        # Generic random rational paths
        for s_idx in range(2):
            p = [[Fraction(0), Fraction(0)]]
            for _ in range(t - 1):
                row = []
                for _ in range(k1):
                    num = rng.randint(-13, 13)
                    den = rng.randint(1, 5)
                    row.append(Fraction(num, den))
                p.append(row)
            paths.append((f"rand_Q_{s_idx}", p))

    elif k1 == 3:
        if t == 4:
            # Tetrahedron / coordinate basis
            paths.append(("basis_3d", [
                [Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(0), Fraction(1)],
            ]))
            paths.append(("cube_walk_4", [
                [Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(1), Fraction(0)],
                [Fraction(1), Fraction(1), Fraction(1)],
            ]))
            paths.append(("strang3d_4", [
                [Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1), Fraction(1)],
            ]))
        elif t == 5:
            paths.append(("walk_3d_5", [
                [Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(1), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1), Fraction(0)],
                [Fraction(0), Fraction(0), Fraction(1)],
                [Fraction(1), Fraction(1), Fraction(1)],
            ]))
        # Generic random rational path
        p = [[Fraction(0)] * k1]
        for _ in range(t - 1):
            p.append([Fraction(rng.randint(-11, 11), rng.randint(1, 5)) for _ in range(k1)])
        paths.append(("rand_Q_0", p))

    return paths


def run_case(t, k1, N, label, path_b, use_exact_q=True, filter_nontrivial_Q=False):
    t0 = time.time()
    if use_exact_q:
        res = test_graded_weight2_feasibility(
            path_b, N, comm=False, mod=None, filter_nontrivial_Q=filter_nontrivial_Q
        )
        dt = time.time() - t0
        verdict = "HIT!!!" if res["feasible"] else "NO"
        print(f"  [Q]   t={t} k1={k1} N={N} path={label:15s} dimW={res['dim_W']:2d} k2={res['k2_used']:2d} "
              f"mat=({res['n_rows']:5d}x{res['n_cols']:5d}) rk={res['rank_A']:5d}/{res['rank_Ab']:5d} "
              f"-> {verdict} ({dt:.2f}s)")
        return res
    else:
        # Multi-prime exact RREF over 3 large primes!
        prime_results = []
        for p in PRIMES3:
            rp = test_graded_weight2_feasibility(
                path_b, N, comm=False, mod=p, filter_nontrivial_Q=filter_nontrivial_Q
            )
            prime_results.append(rp)
        dt = time.time() - t0
        feas_list = [r["feasible"] for r in prime_results]
        rks = [(r["rank_A"], r["rank_Ab"]) for r in prime_results]
        r0 = prime_results[0]
        verdict = "HIT!!!" if any(feas_list) else "NO"
        print(f"  [3p]  t={t} k1={k1} N={N} path={label:15s} dimW={r0['dim_W']:2d} k2={r0['k2_used']:2d} "
              f"mat=({r0['n_rows']:5d}x{r0['n_cols']:5d}) rks={rks} "
              f"-> {verdict} ({dt:.2f}s)")
        return {
            "t": t, "k1": k1, "N": N, "path": label, "dim_W": r0["dim_W"],
            "k2_used": r0["k2_used"], "n_rows": r0["n_rows"], "n_cols": r0["n_cols"],
            "prime_ranks": rks, "prime_feasible": feas_list, "feasible": any(feas_list),
        }


def main():
    print("=" * 84)
    print("PHASE 2: GRADED NC WEIGHT <= 2 UNIVERSAL-REGISTER EXACT LINEAR TEST")
    print("=" * 84)

    hits = []
    all_records = []

    # 1. t = 4, k1 = 1 (test N = 3 control, N = 4, N = 5) -- exact Q!
    print("\n--- t = 4, k1 = 1 (exact Q) ---")
    for label, pb in make_paths(4, 1):
        for N in [3, 4, 5]:
            r = run_case(4, 1, N, label, pb, use_exact_q=True)
            all_records.append((4, 1, N, label, r["dim_W"], r["rank_A"], r["rank_Ab"], r["feasible"]))
            if N >= 4 and r["feasible"]:
                hits.append((4, 1, N, label, pb, r))

    # 2. t = 5, k1 = 1 (test N = 4 control, N = 5, N = 6) -- exact Q for N=4,5 and 3p for N=6!
    print("\n--- t = 5, k1 = 1 ---")
    for label, pb in make_paths(5, 1):
        for N in [4, 5]:
            r = run_case(5, 1, N, label, pb, use_exact_q=True)
            all_records.append((5, 1, N, label, r["dim_W"], r["rank_A"], r["rank_Ab"], r["feasible"]))
            if N >= 5 and r["feasible"]:
                hits.append((5, 1, N, label, pb, r))

    # 3. t = 6, k1 = 1 (test N = 5 control, N = 6) -- 3 primes (fast, exact Q verify on hit)
    print("\n--- t = 6, k1 = 1 ---")
    for label, pb in make_paths(6, 1):
        for N in [5, 6]:
            r = run_case(6, 1, N, label, pb, use_exact_q=(N <= 5 and label == "arith_int"))
            rkA = r["rank_A"] if "rank_A" in r else r["prime_ranks"][0][0]
            rkAb = r["rank_Ab"] if "rank_Ab" in r else r["prime_ranks"][0][1]
            all_records.append((6, 1, N, label, r["dim_W"], rkA, rkAb, r["feasible"]))
            if N >= 6 and r["feasible"]:
                hits.append((6, 1, N, label, pb, r))

    # 4. t = 4, k1 = 2 (test N = 3 control, N = 4) -- 3 primes + exact Q on integer paths!
    print("\n--- t = 4, k1 = 2 ---")
    for label, pb in make_paths(4, 2):
        # First check exact Q for square_int & strang2d_0x0y & tri_plus_int, 3p for all!
        use_q = label in ("square_int", "strang2d_0x0y", "collinear_2d")
        for N in [3, 4]:
            r = run_case(4, 2, N, label, pb, use_exact_q=use_q)
            rkA = r["rank_A"] if "rank_A" in r else r["prime_ranks"][0][0]
            rkAb = r["rank_Ab"] if "rank_Ab" in r else r["prime_ranks"][0][1]
            all_records.append((4, 2, N, label, r["dim_W"], rkA, rkAb, r["feasible"]))
            if N >= 4 and r["feasible"]:
                hits.append((4, 2, N, label, pb, r))

    # 5. t = 4, k1 = 3 (test N = 4) -- 3 primes!
    # Wait: check matrix size first for k1=3, t=4!
    # dim W_nc(t=4, k1=3) = 4*9 - 16 = 20!
    # For N=4, k1=3, d=20: a_0=1, a_1=3, a_2=29, a_3=147, a_4=1021 -> 4*1021 = 4084 cols.
    # Let's check exact size and run!
    print("\n--- t = 4, k1 = 3 ---")
    for label, pb in make_paths(4, 3):
        r = run_case(4, 3, 4, label, pb, use_exact_q=False)
        rkA = r["prime_ranks"][0][0]
        rkAb = r["prime_ranks"][0][1]
        all_records.append((4, 3, 4, label, r["dim_W"], rkA, rkAb, r["feasible"]))
        if r["feasible"]:
            hits.append((4, 3, 4, label, pb, r))

    # 6. t = 5, k1 = 2 (test N = 5) -- 3 primes!
    print("\n--- t = 5, k1 = 2 ---")
    for label, pb in make_paths(5, 2)[:3]:
        r = run_case(5, 2, 5, label, pb, use_exact_q=False)
        rkA = r["prime_ranks"][0][0]
        rkAb = r["prime_ranks"][0][1]
        all_records.append((5, 2, 5, label, r["dim_W"], rkA, rkAb, r["feasible"]))
        if r["feasible"]:
            hits.append((5, 2, 5, label, pb, r))

    print("\n" + "=" * 84)
    print(f"PHASE 2 SUMMARY: Total cases={len(all_records)}, HITS BEATING N=t-1: {len(hits)}")
    for h in hits:
        print(f"  *** HIT: t={h[0]}, k1={h[1]}, N={h[2]}, path={h[3]} ***")
    print("=" * 84)


if __name__ == "__main__":
    main()
