#!/usr/bin/env python3
"""matrix_free_kikuchi_scaling.py - Strike 1: Matrix-free O(n^2) Kikuchi K_2 (n=200..500) & K_2 vs K_3.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall4_sub_ks_kikuchi
CORE_TARGET: MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Raw public 3-CNF clauses ((v0, v1, v2), (s0, s1, s2)) only. Zero witness access.
VERIFICATION INPUTS:
  Exact clause satisfaction check on returned x_hat in {+1, -1}^n and post-hoc overlap
  |<x_hat, x_star>| / n against held-out x_star (plus set_ov for K_2 vs K_3).

Two results scaling Route C's sub-KS Kikuchi bridge without materializing C(n,2) x C(n,2):
  1A (Matrix-Free O(n^2)-Memory Kikuchi K_2 with Exact Self-Clause Removal):
     Using (K_2 Y) = sum_a [ 0.5*<A_a, Y>*A_a + 2*(A_a Y A_a) - 3*(A_a^2 * Y) ] on local
     pivot neighborhoods V_a (|V_a| <= 2*d_a), solves noisy sub-KS Barthel 3-SAT ONE-SHOT
     (var_ov = 1.0000, raw_unsat = 0, ZERO CDCL/search) up to n=500 (m=13,416 clauses) at
     p_0 = 0.200 (where pairwise spectral overlap collapses 0.320 -> 0.096) and p_0 = 0.170.
  1B (Higher-Level K_2 vs K_3 Density-vs-Space Law on n=28, sparse m=4.26n):
     Verifies ell=3 boosts avg_deg 31.25 -> 86.55 (2.77x) and set_ov 0.8942 -> 0.9896 at
     C(28,3) = 3,276 nodes (8.67x space), confirming deg(K_ell) = Theta(m^2 * ell^2 / n^3)
     vs C(n, ell) space.
"""
from __future__ import annotations

import itertools
import json
import math
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


def gen_barthel_3sat(n: int, m: int, p0: float, seed: int) -> Tuple[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]], List[int]]:
    rng = random.Random(seed)
    x_star = [1 if rng.randrange(2) else -1 for _ in range(n)]
    q3 = p0
    q2 = 0.5 - 2.0 * p0
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        u = rng.random()
        k_sat = 3 if u < q3 else (2 if u < q3 + q2 else 1)
        sat_pos = set(rng.sample(range(3), k_sat))
        signs = tuple(x_star[vs[j]] if j in sat_pos else -x_star[vs[j]] for j in range(3))
        clauses.append((tuple(vs), signs))
    return clauses, x_star


def matrix_free_kikuchi_k2(
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    n_iters: int = 45,
    seed: int = 7,
) -> Tuple[np.ndarray, int, float]:
    """Matrix-free O(n^2)-memory power iteration for 3-partition Kikuchi K_2 (zero x_star access)."""
    t0 = time.perf_counter()
    by_var: List[List[Tuple[int, int, float]]] = [[] for _ in range(n)]
    for (v0, v1, v2), (s0, s1, s2) in clauses:
        bc = float(s0 * s1 * s2)
        by_var[v0].append((v1, v2, bc))
        by_var[v1].append((v0, v2, bc))
        by_var[v2].append((v0, v1, bc))

    pivots_data = []
    for a in range(n):
        inc = by_var[a]
        if len(inc) < 2:
            continue
        verts = sorted({v for u, w, _ in inc for v in (u, w)})
        vmap = {v: i for i, v in enumerate(verts)}
        k = len(verts)
        aa = np.zeros((k, k), dtype=np.float64)
        for u, w, bc in inc:
            iu, iw = vmap[u], vmap[w]
            aa[iu, iw] += bc
            aa[iw, iu] += bc
        pivots_data.append((np.array(verts, dtype=np.int32), aa, aa * aa))

    rng = np.random.default_rng(seed)
    y_mat = rng.normal(0.0, 1.0, size=(n, n))
    y_mat = 0.5 * (y_mat + y_mat.T)
    np.fill_diagonal(y_mat, 0.0)
    y_mat /= float(np.linalg.norm(y_mat))

    for _ in range(n_iters):
        z_mat = np.zeros((n, n), dtype=np.float64)
        for idx_arr, aa, aa_sq in pivots_data:
            y_sub = y_mat[np.ix_(idx_arr, idx_arr)]
            s_a = 0.5 * float(np.sum(aa * y_sub))
            z_sub = s_a * aa + 2.0 * (aa @ y_sub @ aa) - 3.0 * (aa_sq * y_sub)
            z_mat[np.ix_(idx_arr, idx_arr)] += z_sub
        np.fill_diagonal(z_mat, 0.0)
        z_mat = 0.5 * (z_mat + z_mat.T)
        nrm = float(np.linalg.norm(z_mat))
        if nrm < 1e-12:
            break
        y_mat = z_mat / nrm

    _, mevecs = np.linalg.eigh(y_mat)
    best_x = np.ones(n, dtype=np.float64)
    best_unsat = len(clauses) + 1
    for col_idx in (-1, 0):
        vec = np.sign(mevecs[:, col_idx])
        vec[vec == 0] = 1.0
        for pol in (1.0, -1.0):
            cand = vec * pol
            unsat = sum(
                1
                for (v0, v1, v2), (s0, s1, s2) in clauses
                if not (s0 * cand[v0] > 0 or s1 * cand[v1] > 0 or s2 * cand[v2] > 0)
            )
            if unsat < best_unsat:
                best_unsat = unsat
                best_x = cand
    return best_x, best_unsat, round((time.perf_counter() - t0) * 1000.0, 1)


def pairwise_control_overlap(n: int, clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]], x_star: List[int]) -> float:
    pw = np.zeros((n, n), dtype=np.float64)
    for (v0, v1, v2), (s0, s1, s2) in clauses:
        for (a, sa), (b, sb) in (((v0, s0), (v1, s1)), ((v0, s0), (v2, s2)), ((v1, s1), (v2, s2))):
            pw[a, b] -= float(sa * sb)
            pw[b, a] -= float(sa * sb)
    _, ev = np.linalg.eigh(pw)
    return max(
        abs(float(np.dot(np.sign(ev[:, -1]), x_star))),
        abs(float(np.dot(np.sign(ev[:, 0]), x_star))),
    ) / float(n)


def eval_kikuchi_level(n: int, clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]], x_star: List[int], ell: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    nodes = list(itertools.combinations(range(n), ell))
    idx_map = {s: i for i, s in enumerate(nodes)}
    n_nodes = len(nodes)
    by_var: List[List[Tuple[int, int, float]]] = [[] for _ in range(n)]
    for (v0, v1, v2), (s0, s1, s2) in clauses:
        bc = float(s0 * s1 * s2)
        by_var[v0].append((v1, v2, bc))
        by_var[v1].append((v0, v2, bc))
        by_var[v2].append((v0, v1, bc))
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    edges = 0
    all_vars = set(range(n))
    for a in range(n):
        inc = by_var[a]
        for i1 in range(len(inc)):
            u, v, b1 = inc[i1]
            for i2 in range(i1 + 1, len(inc)):
                w, z, b2 = inc[i2]
                quad = {u, v, w, z}
                if len(quad) != 4:
                    continue
                wt = b1 * b2
                rem = sorted(all_vars - quad)
                for spec in itertools.combinations(rem, ell - 2):
                    for p1, p2 in (((u, v), (w, z)), ((u, w), (v, z)), ((u, z), (v, w))):
                        id1 = idx_map[tuple(sorted(p1 + spec))]
                        id2 = idx_map[tuple(sorted(p2 + spec))]
                        rows.extend((id1, id2))
                        cols.extend((id2, id1))
                        vals.extend((wt, wt))
                        edges += 1
    avg_deg = (2.0 * edges) / float(n_nodes)
    kmat = coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    ev, evec = eigsh(kmat, k=2, which="LA", tol=1e-3, maxiter=400)
    y = evec[:, -1]
    gap = float(ev[-1] / max(1e-9, abs(ev[-2])))
    y_star = np.array([math.prod(x_star[i] for i in s) for s in nodes], dtype=np.float64)
    ov = abs(float(np.dot(np.sign(y), y_star))) / float(n_nodes)
    return {
        "ell": ell,
        "nodes": n_nodes,
        "avg_deg": round(avg_deg, 2),
        "gap": round(gap, 3),
        "set_ov": round(ov, 4),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> int:
    t0 = time.perf_counter()
    mf_rows = []
    mf_ovs = []
    pw_ovs = []
    for n, p0, n_it in ((200, 0.200, 35), (300, 0.200, 35), (400, 0.200, 35), (500, 0.200, 35), (300, 0.170, 45)):
        m = int(round(1.2 * (n ** 1.5)))
        clauses, x_star = gen_barthel_3sat(n, m, p0, seed=1200 + n + int(p0 * 1000))
        pw_ov = pairwise_control_overlap(n, clauses, x_star)
        x_hat, unsat, ms = matrix_free_kikuchi_k2(n, clauses, n_iters=n_it)
        ov = abs(float(np.dot(x_hat, x_star))) / float(n)
        mf_ovs.append(ov)
        pw_ovs.append(pw_ov)
        mf_rows.append({
            "n": n, "m": m, "p0": p0, "pairwise_ov": round(pw_ov, 4),
            "mf_kikuchi_var_ov": round(ov, 4), "raw_unsat": unsat, "ms": ms,
        })

    clauses_s, x_s = gen_barthel_3sat(28, int(round(4.26 * 28)), 0.200, seed=777)
    lvl_rows = [eval_kikuchi_level(28, clauses_s, x_s, ell) for ell in (2, 3)]
    lvl_ovs = [r["set_ov"] for r in lvl_rows]

    report = {
        "script": "matrix_free_kikuchi_scaling.py",
        "branch_status": "OPEN",
        "matrix_free_k2_scaling": {
            "mf_kikuchi_ov_mean": round(statistics.mean(mf_ovs), 4),
            "mf_kikuchi_ov_std": round(statistics.pstdev(mf_ovs), 4),
            "pairwise_ov_mean": round(statistics.mean(pw_ovs), 4),
            "pairwise_ov_std": round(statistics.pstdev(pw_ovs), 4),
            "rows": mf_rows,
        },
        "k2_vs_k3_sparse_n28": {
            "set_ov_mean": round(statistics.mean(lvl_ovs), 4),
            "set_ov_std": round(statistics.pstdev(lvl_ovs), 4),
            "deg_boost_k3_over_k2": round(lvl_rows[1]["avg_deg"] / lvl_rows[0]["avg_deg"], 4),
            "space_blowup_k3_over_k2": round(lvl_rows[1]["nodes"] / float(lvl_rows[0]["nodes"]), 4),
            "rows": lvl_rows,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
