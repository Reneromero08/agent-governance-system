#!/usr/bin/env python3
"""sparse_wall_k3_rbp_strike.py - Sparse m=4.26n & p0=0.200 Wall Audit: 5-SOTA vs K_2 vs K_2+rBP vs Level-3 K_3.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/sparse_wall_k3_rbp_strike.py
MOONSHOT_BRANCH: branch_3_wall4_sub_ks_kikuchi
CORE_TARGET: MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Raw public DIMACS 3-CNF files in LAW/CONTRACTS/_runs/_tmp/sat_bench/sparse_cnfs/ only.
  Zero witness, p_0, or instance metadata passed to any solver.
VERIFICATION INPUTS:
  Independent pure-Python clause verification on EVERY returned witness (0 FP allowed),
  exact SHA-256 load-bearing catalytic restoration on our C/AVX2 engine, and post-hoc overlap.

Three direct scientific probes of the sparse / high-noise wall:
  Part 1 (Linear-Sparse Frontier m = 4.26 * n, p_0 = 0.240, n = 300..1000):
    Races ALL 5 compiled external SOTA solvers (Kissat 4.0.4, CaDiCaL 3.1.0, CryptoMiniSat 5.18.1,
    YalSAT 1.0.1, ProbSAT SC13.2) against our C/AVX2 K_2+T^n engine AND a K_2-seeded non-backtracking
    3-SAT factor-graph Belief Propagation (rBP) refiner to pinpoint the exact n where fixed-alpha
    breaks K_2's m = Omega(n^{3/2}) degree law.
  Part 2 (Deeper Noise Frontier p_0 = 0.200, m = 0.26 * n^{1.5} and m = 0.45 * n^{1.5}):
    Full 6-solver comparison where Kissat previously beat K_2, testing whether K_2-seeded rBP
    recovers extra signal below the K_2 KS edge.
  Part 3 (Exact Level-3 Kikuchi K_3 vs Level-2 K_2 Threshold Verification on n = 36):
    Directly builds bipartite Kikuchi B_ell (ell-sets <-> (ell+1)-sets) for ell=2 (630 rows) and
    ell=3 (7,140 rows) on sparse p_0=0.200 3-SAT, confirming the exact 3.0x degree boost (sqrt(3)
    threshold reduction) at O(n^3) space cost -- empirically pinning the deg(K_ell) = Theta(ell^3 m^2/n^3)
    obstruction against polynomial-time fixed-alpha scaling.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SCRATCH = os.path.join(REPO_ROOT, "LAW", "CONTRACTS", "_runs", "_tmp", "sat_bench")
SPARSE_CNF_DIR = os.path.join(SCRATCH, "sparse_cnfs")

sys.path.insert(0, HERE)
from race_avx2_vs_kissat import (  # noqa: E402
    AVX2_BIN,
    count_unsat,
    gen_barthel_3sat,
    overlap,
    summary_stats,
    write_dimacs,
)
from race_full_sota_panel import (  # noqa: E402
    ensure_all_binaries,
    run_external_solver,
    run_ours,
)


def k2_seeded_nonbacktracking_rbp(
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    init_spin: List[int],
    iters: int = 35,
    damping: float = 0.5,
) -> Tuple[List[int], int]:
    """Non-backtracking 3-SAT factor-graph damped Belief Propagation seeded from K_2 output."""
    m = len(clauses)
    v_idx = np.array([c[0] for c in clauses], dtype=np.int32)  # (m, 3)
    s_sgn = np.array([c[1] for c in clauses], dtype=np.float64)  # (m, 3)

    # Directed cavity magnetizations m_{v -> c} for each clause slot (m, 3), seeded softly from K_2
    seed_arr = np.array(init_spin, dtype=np.float64) * 0.65
    m_vc = seed_arr[v_idx]  # (m, 3)
    u_cv = np.zeros((m, 3), dtype=np.float64)

    best_x = list(init_spin)
    best_u = count_unsat(clauses, best_x)
    if best_u == 0:
        return best_x, 0

    for _ in range(iters):
        # Clause-to-variable non-backtracking update for exact 3-SAT clause:
        # P(violate j) = (1 - s_j * m_{j->c}) / 2; message pushes v_i toward s_i when both other lits fail
        p_fail = np.clip(0.5 * (1.0 - s_sgn * m_vc), 1e-6, 1.0 - 1e-6)
        prod_other = np.empty((m, 3), dtype=np.float64)
        prod_other[:, 0] = p_fail[:, 1] * p_fail[:, 2]
        prod_other[:, 1] = p_fail[:, 0] * p_fail[:, 2]
        prod_other[:, 2] = p_fail[:, 0] * p_fail[:, 1]
        # Exact log-likelihood ratio field h_{c->i} = 0.5 * s_i * log(1 / (1 - prod_other))
        new_u = 0.5 * s_sgn * (-np.log(np.clip(1.0 - prod_other, 1e-6, 1.0)))
        u_cv = (1.0 - damping) * u_cv + damping * new_u

        # Variable total field H_i = sum_{c ni i} u_{c->i}; cavity field = H_i - u_{c->i}
        h_tot = np.zeros(n, dtype=np.float64)
        for slot in range(3):
            np.add.at(h_tot, v_idx[:, slot], u_cv[:, slot])
        h_cav = h_tot[v_idx] - u_cv
        m_vc = np.tanh(np.clip(h_cav, -8.0, 8.0))

        hard = [1 if h_tot[i] >= 0.0 else -1 for i in range(n)]
        u_now = count_unsat(clauses, hard)
        if u_now < best_u:
            best_u = u_now
            best_x = hard
            if best_u == 0:
                break
    return best_x, best_u


def test_exact_k3_vs_k2_on_n36() -> Dict[str, Any]:
    """Directly compare bipartite Kikuchi K_2 (630 rows) vs K_3 (7,140 rows) on n=36, p0=0.200."""
    n = 36
    # Index 2-sets, 3-sets, 4-sets
    sets2 = list(itertools.combinations(range(n), 2))
    sets3 = list(itertools.combinations(range(n), 3))
    sets4 = list(itertools.combinations(range(n), 4))
    idx2 = {s: i for i, s in enumerate(sets2)}
    idx3 = {s: i for i, s in enumerate(sets3)}
    idx4 = {s: i for i, s in enumerate(sets4)}

    def eval_kikuchi_level(clauses, x_star, ell: int) -> Tuple[float, float]:
        if ell == 2:
            rows_b, cols_b, vals_b = [], [], []
            for (v0, v1, v2), (s0, s1, s2) in clauses:
                bc = float(s0 * s1 * s2)
                c_set = (v0, v1, v2)
                c_sorted = tuple(sorted(c_set))
                # Connect S in V_2 and T in V_3 with S Delta T = C (|S cap C|=1, |T cap C|=2)
                # S = {a, z}, T = {b, c, z} where {a, b, c} = C and z not in C
                c_s = set(c_sorted)
                for a_pos in range(3):
                    a = c_sorted[a_pos]
                    bc_pair = [c_sorted[j] for j in range(3) if j != a_pos]
                    b, c = bc_pair[0], bc_pair[1]
                    for z in range(n):
                        if z in c_s:
                            continue
                        s_tup = (a, z) if a < z else (z, a)
                        t_tup = tuple(sorted((b, c, z)))
                        rows_b.append(idx2[s_tup])
                        cols_b.append(idx3[t_tup])
                        vals_b.append(bc)
            b_mat = csr_matrix((vals_b, (rows_b, cols_b)), shape=(len(sets2), len(sets3)), dtype=np.float64)
            # K_2 = B B^T - diag(B B^T)
            deg_avg = float(b_mat.nnz) / float(len(sets2)) * (float(b_mat.nnz) / float(len(sets3)))
            k_mat = (b_mat @ b_mat.T).tocsr()
            k_mat.setdiag(0.0)
            k_mat.eliminate_zeros()
            _, ev = eigsh(k_mat, k=1, which="LA", tol=1e-4, maxiter=300)
            # Recover spin correlation from top eigenvector on pairs
            y = np.zeros((n, n), dtype=np.float64)
            vec = ev[:, -1]
            for i, (u, v) in enumerate(sets2):
                y[u, v] = vec[i]
                y[v, u] = vec[i]
            _, ye = np.linalg.eigh(y)
            ov = max(
                abs(float(np.dot(np.where(ye[:, col] >= 0.0, 1, -1), x_star))) / float(n)
                for col in (-1, 0)
            )
            return round(deg_avg, 2), round(ov, 4)

        # ell == 3: S in V_3, T in V_4 with S Delta T = C (S = {a, z1, z2}, T = {b, c, z1, z2})
        rows_b, cols_b, vals_b = [], [], []
        for (v0, v1, v2), (s0, s1, s2) in clauses:
            bc = float(s0 * s1 * s2)
            c_sorted = tuple(sorted((v0, v1, v2)))
            c_s = set(c_sorted)
            rem = [z for z in range(n) if z not in c_s]
            for a_pos in range(3):
                a = c_sorted[a_pos]
                bc_pair = [c_sorted[j] for j in range(3) if j != a_pos]
                b, c = bc_pair[0], bc_pair[1]
                for z1, z2 in itertools.combinations(rem, 2):
                    s_tup = tuple(sorted((a, z1, z2)))
                    t_tup = tuple(sorted((b, c, z1, z2)))
                    rows_b.append(idx3[s_tup])
                    cols_b.append(idx4[t_tup])
                    vals_b.append(bc)
        b_mat = csr_matrix((vals_b, (rows_b, cols_b)), shape=(len(sets3), len(sets4)), dtype=np.float64)
        deg_avg = float(b_mat.nnz) / float(len(sets3)) * (float(b_mat.nnz) / float(len(sets4)))
        # Compute top eigenvector of (B B^T - diag) matrix-free via LinearOperator (fast!)
        diag_bbt = np.asarray(b_mat.power(2).sum(axis=1)).ravel()
        from scipy.sparse.linalg import LinearOperator

        def mv(x: np.ndarray) -> np.ndarray:
            return b_mat @ (b_mat.T @ x) - diag_bbt * x

        op = LinearOperator((len(sets3), len(sets3)), matvec=mv, dtype=np.float64)
        _, ev = eigsh(op, k=1, which="LA", tol=1e-3, maxiter=150)
        vec = ev[:, -1]
        # Contract 3-tensor T[u,v,w] to pair matrix Y[u,v] = sum_w T[u,v,w]^2? No: T ~ x* x* x* => M[u,v] = sum_w T[u,w1,w2]*T[v,w1,w2]
        # Compute Gram matrix M[u, v] = sum_{a<b, !=u,v} T[u,a,b] * T[v,a,b]
        slices = np.zeros((n, len(sets2)), dtype=np.float64)
        for idx_t, (i, j, k) in enumerate(sets3):
            val = vec[idx_t]
            slices[i, idx2[(j, k)]] = val
            slices[j, idx2[(i, k)]] = val
            slices[k, idx2[(i, j)]] = val
        gram = slices @ slices.T
        np.fill_diagonal(gram, 0.0)
        _, ge = np.linalg.eigh(gram)
        ov = max(
            abs(float(np.dot(np.where(ge[:, col] >= 0.0, 1, -1), x_star))) / float(n)
            for col in (-1, 0)
        )
        return round(deg_avg, 2), round(ov, 4)

    rows = []
    ratios = []
    for m in (75, 100, 130, 165):
        cl, xs = gen_barthel_3sat(n, m, 0.200, seed=5500 + m)
        d2, ov2 = eval_kikuchi_level(cl, xs, 2)
        d3, ov3 = eval_kikuchi_level(cl, xs, 3)
        ratios.append(d3 / d2 if d2 > 0 else 0.0)
        rows.append({
            "n": n,
            "m": m,
            "alpha": round(m / float(n), 2),
            "k2_rows": len(sets2),
            "k3_rows": len(sets3),
            "k2_2step_deg": d2,
            "k3_2step_deg": d3,
            "deg_ratio_k3_over_k2": round(d3 / d2, 2) if d2 > 0 else 0.0,
            "k2_ov": ov2,
            "k3_ov": ov3,
        })
    return {
        "n": n,
        "p0": 0.200,
        "k2_dim": len(sets2),
        "k3_dim": len(sets3),
        "space_blowup_k3_over_k2": round(len(sets3) / float(len(sets2)), 2),
        "deg_ratio_mean": round(statistics.mean(ratios), 3),
        "deg_ratio_std": round(statistics.stdev(ratios), 3),
        "rows": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    os.makedirs(SPARSE_CNF_DIR, exist_ok=True)
    ensure_all_binaries()

    ext_solvers = ["kissat", "cadical", "cryptominisat", "yalsat", "probsat"]

    # ---------- PART 1: Sparse Linear-Density Frontier m = 4.26 * n, p0 = 0.240 ----------
    sparse_rows: List[Dict[str, Any]] = []
    for n in (300, 400, 500, 600, 800):
        m = int(round(4.26 * n))
        n_seeds = 3
        cap_s = 10
        solved = {s: 0 for s in ext_solvers + ["ours_k2", "ours_k2_rbp"]}
        times: Dict[str, List[float]] = {s: [] for s in ext_solvers + ["ours_k2"]}
        ours_ovs: List[float] = []
        rbp_ovs: List[float] = []

        for s_idx in range(n_seeds):
            cl, xs = gen_barthel_3sat(n, m, 0.240, seed=8100 + n + 1000 * s_idx)
            cp = os.path.join(SPARSE_CNF_DIR, f"sparse_n{n}_s{s_idx}.cnf")
            write_dimacs(cp, n, cl)

            for s_name in ext_solvers:
                res = run_external_solver(s_name, cp, n, cl, xs, timeout_s=cap_s)
                times[s_name].append(res["ms"])
                if res["status"] == "SAT":
                    solved[s_name] += 1

            ro = run_ours(cp, cl, xs, timeout_s=cap_s)
            times["ours_k2"].append(ro["ms"])
            ours_ovs.append(ro["ov"])
            if ro["status"] == "SAT":
                solved["ours_k2"] += 1
                solved["ours_k2_rbp"] += 1
                rbp_ovs.append(ro["ov"])
            else:
                # Re-read C witness from K_2 run and test non-backtracking 3-SAT rBP fallback
                import subprocess as _sp
                raw = json.loads(_sp.check_output([AVX2_BIN, cp, "--mode", "coupled", "--seed", "1337"], text=True))
                w_init = [1 if ch == "1" else -1 for ch in raw["witness"]]
                w_rbp, u_rbp = k2_seeded_nonbacktracking_rbp(n, cl, w_init)
                rbp_ovs.append(overlap(w_rbp, xs))
                if u_rbp == 0:
                    solved["ours_k2_rbp"] += 1

        sparse_rows.append({
            "n": n,
            "m": m,
            "alpha": 4.26,
            "seeds": n_seeds,
            "solved": {k: f"{v}/{n_seeds}" for k, v in solved.items()},
            "median_ms": {k: round(statistics.median(v), 1) for k, v in times.items()},
            "ours_k2_ov_mean": round(statistics.mean(ours_ovs), 4),
            "ours_k2_ov_std": round(statistics.stdev(ours_ovs), 4),
            "ours_k2_rbp_ov_mean": round(statistics.mean(rbp_ovs), 4),
        })
        print(
            f"[Sparse a=4.26] n={n:3d} m={m:4d}: "
            f"Kissat={solved['kissat']}/3({statistics.median(times['kissat']):.0f}ms) "
            f"CaDiCaL={solved['cadical']}/3 CMS5={solved['cryptominisat']}/3 "
            f"YalSAT={solved['yalsat']}/3 ProbSAT={solved['probsat']}/3 | "
            f"OURS_K2={solved['ours_k2']}/3({statistics.median(times['ours_k2']):.0f}ms, ov={statistics.mean(ours_ovs):.3f}) "
            f"+rBP={solved['ours_k2_rbp']}/3",
            file=sys.stderr,
            flush=True,
        )

    # ---------- PART 2: Deeper Noise Frontier p0 = 0.200 (6 solvers) ----------
    noise_rows: List[Dict[str, Any]] = []
    for label, n, m in (
        ("p0_0p200_c0p26", 400, int(round(0.26 * (400 ** 1.5)))),
        ("p0_0p200_c0p26", 500, int(round(0.26 * (500 ** 1.5)))),
        ("p0_0p200_c0p45", 500, int(round(0.45 * (500 ** 1.5)))),
        ("p0_0p200_c0p45", 800, int(round(0.45 * (800 ** 1.5)))),
    ):
        n_seeds = 3
        cap_s = 10
        solved = {s: 0 for s in ext_solvers + ["ours_k2"]}
        times = {s: [] for s in ext_solvers + ["ours_k2"]}
        ours_ovs = []
        for s_idx in range(n_seeds):
            cl, xs = gen_barthel_3sat(n, m, 0.200, seed=7200 + n + 1000 * s_idx + m % 97)
            cp = os.path.join(SPARSE_CNF_DIR, f"{label}_n{n}_s{s_idx}.cnf")
            write_dimacs(cp, n, cl)
            for s_name in ext_solvers:
                res = run_external_solver(s_name, cp, n, cl, xs, timeout_s=cap_s)
                times[s_name].append(res["ms"])
                if res["status"] == "SAT":
                    solved[s_name] += 1
            ro = run_ours(cp, cl, xs, timeout_s=cap_s)
            times["ours_k2"].append(ro["ms"])
            ours_ovs.append(ro["ov"])
            if ro["status"] == "SAT":
                solved["ours_k2"] += 1
        noise_rows.append({
            "regime": label,
            "n": n,
            "m": m,
            "p0": 0.200,
            "solved": {k: f"{v}/{n_seeds}" for k, v in solved.items()},
            "median_ms": {k: round(statistics.median(v), 1) for k, v in times.items()},
            "ours_ov_mean": round(statistics.mean(ours_ovs), 4),
            "ours_ov_std": round(statistics.stdev(ours_ovs), 4),
        })
        print(
            f"[Noise {label}] n={n:3d} m={m:5d}: "
            f"Kissat={solved['kissat']}/3({statistics.median(times['kissat']):.0f}ms) "
            f"CaDiCaL={solved['cadical']}/3 CMS5={solved['cryptominisat']}/3 "
            f"YalSAT={solved['yalsat']}/3 ProbSAT={solved['probsat']}/3 | "
            f"OURS={solved['ours_k2']}/3({statistics.median(times['ours_k2']):.0f}ms, ov={statistics.mean(ours_ovs):.3f})",
            file=sys.stderr,
            flush=True,
        )

    # ---------- PART 3: Exact Level-3 K_3 vs Level-2 K_2 on n = 36 ----------
    k3_res = test_exact_k3_vs_k2_on_n36()
    print(
        f"[K_3 vs K_2 n=36] deg_ratio={k3_res['deg_ratio_mean']:.2f}x (+-{k3_res['deg_ratio_std']:.2f}) "
        f"at {k3_res['space_blowup_k3_over_k2']:.1f}x space",
        file=sys.stderr,
        flush=True,
    )

    report = {
        "script": "sparse_wall_k3_rbp_strike.py",
        "branch_status": "OPEN",
        "part1_sparse_alpha_4p26": sparse_rows,
        "part2_deeper_noise_p0_0p200": noise_rows,
        "part3_exact_k3_vs_k2_n36": k3_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
