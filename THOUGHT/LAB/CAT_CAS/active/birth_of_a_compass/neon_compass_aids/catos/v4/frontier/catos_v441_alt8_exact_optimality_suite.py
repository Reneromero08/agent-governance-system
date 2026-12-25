#!/usr/bin/env python3
"""CatOS v4.41 - Exact Global Optimality of Alt_8 (7/8) & Independent GPU-Free Proof of t*(M_4)=7/8,
Odd-Rank Non-F_q-Linear Map (M_4..M_8, Alt_10), Honest v4.40 RREF Repair, & Pure Lean 4.37.1 (8/8).

Pure CPU (.venv-linux), zero PyTorch/Triton, pure 7-bit ASCII, fail-closed assertions on every claim.

Three verified pillars:
  Pillar 1 (Headline Breakthrough - Exact Optimality t_even*(Alt_8) = 8 & GPU-Free t_even*(M_4) = 8):
    - Exhaustive Sp_4(F_2) BFS on all 64 Alt_4 mats (6 == 6, 0 splits) & Sp_6(F_2) BFS on all
      32,768 Alt_6 mats (14 == 14, 0 splits), confirming 1-to-1 bijection in char = 2.
    - Exact Sp_{2n}(F_2) centralizer orbit-size sums: m=4 (6 -> 64), m=6 (14 -> 32,768),
      m=8 (34 -> 268,435,456 = 2^28 exact!), plus 5,000 random Alt_8 mats (0 unmatched).
    - Deduplication under 2-plane symmetry A_3 <-> A_3 + J_8: 34 -> 20 cases (Case [1/20]
      A_3 in {0, J_8} proved impossible in pure Lean via ker(L_{J_8}) = {0, J_8}).
    - Exhaustive Tseitin Z3 proof on ALL 19/19 nontrivial Sp_8(F_2) 2-plane orbits:
      19/19 UNSAT for (Q(U,W)=Q_0, L(U,W)=L_0, Phi(U,W)=1^Phi_0), PLUS 19/19 positive controls
      (dropping Phi != Phi_0 returns SAT with exact rank-verified Q=Q_0, L=L_0, Phi=Phi_0).
    - 2-plane non-rigidity with Phi-invariance: x^4+x+1 and (x^2+x+1)^2 are rigid (UNSAT for
      distinct plane), whereas x*x*(x+1)*(x+1) and x*x*x*(x+1) allow distinct 2-planes sharing
      (Q_0, L_0) yet STILL force Phi(U, W) = Phi_0!
    - Universal bipartite lift M_4 -> Alt_8 (proved in Lean 4.37.1 + verified on non-symmetric
      twisted P*M4_STELLA*Q: 0/7 sym, 0/69 M_4 minors, 0/128 Alt_8 Pfaffians, 0/10,000 random
      non-bipartite Alt_8 parity tests): t_even*(Alt_8)=8 => t_even*(M_4)=8 unconditionally
      without GPU pruning heuristics, closing external Caveat #2 AND proving
      catos_alt8_bipartite_stella_t8_exact (7/8) is globally optimal!

  Pillar 2 (Odd-Rank Non-F_q-Linear Map + Honest v4.40 TRUE-RREF Repair):
    - Honest v4.40 RREF erratum audit: 3 of 4 v4.40 Z3 calls invariant under TRUE-RREF; 4th
      (2coset c_4 in {0,1} Frob C_8, nullity 10 = 1,024 solutions) has exact global optimum
      255/256 (0/12,869 exact minors), repaired in v4.40 from spurious 159/160.
    - M_4 Sym_2(F_4) U (D + Sym_2(F_4)) (N=128, rk(D)=1,2,3): exhaustive <= 7 MITM 0 hits.
    - M_5 Alt_5 U (I_5 + Alt_5) / A_5 icosahedral all-symmetric 15/16 witness (0/251 exact minors,
      containing rank-1 J_5, disproving v4.36 zero-rank-1 heuristic, decoded as 1^perp + <1>
      corner lift of M4_STELLA; S_5 attains 23/24) + full M_5 orbit map.
    - M_6 Alt_6 U (e_5/I_6 + Alt_6) feasibility table + C_5 quotient-MITM <= 19 (0 hits, <= 2 big).
    - M_8 Alt_4(F_4) U (I + Alt_4(F_4)) TRUE-RREF Z3: A_4 x Frob <= 45 UNSAT,
      A_4 x C_3(w) <= 55 UNSAT, A_4 x Frob x C_3(w) <= 95 UNSAT.
    - Alt_10 Petersen (15 edges, 32,768 mats, 512 Pfaffians) & 13 C_5 15-edge subspaces:
      feasibility map + <= 13 MITM 0 hits (<= 2 size-5 orbs).

  Pillar 3 (Manifest Upgrade, Live Neon Phase-21 Poly Walsh Audit, Strict Closure, Lean 4.37.1 8/8):
    - Upgrade catos_alt8_bipartite_stella_t8_exact in catos_witness_pool_manifest.json to
      exact_optimal = true (+ record GPU-free M_4 proof on catos_m4_stella_t8_exact).
    - Live Neon Phase-21 score_polynomial_unbiased_walsh_compass audit on Alt_8 (T=8) and M_5 A_5
      (T=16) with random-null and cloned-decoy 0.0 controls.
    - Verify 6/6 .holo cartridges, board-brief, holo closure-audit --strict (rc=0), and
      catos_v441_alt8_exact_optimality_and_lift_theorems.lean (8/8, 0 warnings, 0 sorryAx).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import z3

THIS_FILE = Path(__file__).resolve()
FRONTIER_DIR = THIS_FILE.parent
LAB_ROOT = next(p for p in THIS_FILE.parents if (p / "EIGEN_HOLO").exists())
REPO_ROOT = LAB_ROOT.parent.parent
EIGEN_HOLO = LAB_ROOT / "EIGEN_HOLO"
CARTRIDGE_DIR = FRONTIER_DIR / "witness_cartridges"
MANIFEST_JSON = FRONTIER_DIR / "catos_witness_pool_manifest.json"
LEAN_FILE = FRONTIER_DIR / "catos_v441_alt8_exact_optimality_and_lift_theorems.lean"
OUT_JSON = FRONTIER_DIR / "catos_v441_alt8_exact_optimality_results.json"

for _p in (str(FRONTIER_DIR), str(LAB_ROOT), str(EIGEN_HOLO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catos_v440_universal_3flat_and_barriers_suite as s440  # noqa: E402
from holo.container.witness_compass_v5 import (  # noqa: E402
    index_witness_cartridges,
    load_witness_cartridge,
    score_polynomial_unbiased_walsh_compass,
)
from holo.container.atg_smith_plucker_v5 import generate_board_brief  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED ASSERTION: {msg}")


# =============================================================================
# SHARED F_2 MATRIX & PFAFFIAN PRIMITIVES
# =============================================================================

EDGES8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
EIDX8 = {e: k for k, e in enumerate(EDGES8)}
QUADS8 = list(itertools.combinations(range(8), 4))
HEXES8 = list(itertools.combinations(range(8), 6))
QIDX8 = {q: qi for qi, q in enumerate(QUADS8)}
HIDX8 = {h: hi for hi, h in enumerate(HEXES8)}


def pf4_pairs(q: Tuple[int, int, int, int]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    a, b, c, d = q
    return [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]


def mat_mul_f2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A @ B) & 1


def det_f2(M: np.ndarray) -> int:
    return 1 if s440.mat_rank_f2(M) == M.shape[0] else 0


def vec8_to_mat(v: Sequence[int]) -> np.ndarray:
    M = np.zeros((8, 8), dtype=np.uint8)
    for k, (i, j) in enumerate(EDGES8):
        if v[k]:
            M[i, j] = M[j, i] = 1
    return M


def mat8_to_vec(M: np.ndarray) -> List[int]:
    return [int(M[i, j]) for (i, j) in EDGES8]


def bitslice_all_pfaffians_f2(mats_u8: np.ndarray) -> np.ndarray:
    N, m, _ = mats_u8.shape
    _req(m % 2 == 0, f"Pfaffian requires even m, got {m}")
    n_words = (N + 63) // 64
    E = np.zeros((m, m, n_words), dtype=np.uint64)
    for idx in range(N):
        w = idx >> 6
        b = np.uint64(1 << (idx & 63))
        mat = mats_u8[idx]
        for i in range(m):
            for j in range(i + 1, m):
                if mat[i, j]:
                    E[i, j, w] |= b
                    E[j, i, w] |= b
    ones = np.zeros(n_words, dtype=np.uint64)
    for idx in range(N):
        ones[idx >> 6] |= np.uint64(1 << (idx & 63))
    cache: Dict[int, np.ndarray] = {0: ones}
    rows = [ones]
    for r in range(2, m + 1, 2):
        for comb in itertools.combinations(range(m), r):
            mask = sum(1 << v for v in comb)
            u0 = comb[0]
            acc = np.zeros(n_words, dtype=np.uint64)
            for v in comb[1:]:
                acc ^= E[u0, v] & cache[mask ^ (1 << u0) ^ (1 << v)]
            cache[mask] = acc
            rows.append(acc)
    return np.stack(rows, axis=0)


def check_exact_alt_odd_pfaffians(mats_u8: np.ndarray) -> Tuple[int, int]:
    pf = bitslice_all_pfaffians_f2(mats_u8)
    R, n_w = pf.shape
    fails = 0
    for r in range(R):
        par = 0
        for w in range(n_w):
            par ^= bin(int(pf[r, w])).count("1") & 1
        want = 1 if (r == 0 or r == R - 1) else 0
        if par != want:
            fails += 1
    return fails, R


# =============================================================================
# PILLAR 1: EXACT OPTIMALITY t_even*(Alt_8) = 8 & GPU-FREE t_even*(M_4) = 8
# =============================================================================

def sp_order(two_m: int, q: int) -> int:
    m = two_m // 2
    res = q ** (m * m)
    for i in range(1, m + 1):
        res *= (q ** (2 * i) - 1)
    return res


def cent_order_single_primary(mults_by_size: Dict[int, int], q: int) -> int:
    sizes = sorted(mults_by_size.keys())
    red = 1
    u_dim = 0
    for i in sizes:
        mi = mults_by_size[i]
        red *= sp_order(2 * mi, q)
        u_dim += (i - 1) * mi * (2 * mi + 1)
    for ia in range(len(sizes)):
        for ib in range(ia + 1, len(sizes)):
            i, j = sizes[ia], sizes[ib]
            u_dim += 4 * i * mults_by_size[i] * mults_by_size[j]
    return red * (q ** u_dim)


def integer_partitions(n: int, max_part: int | None = None):
    if max_part is None:
        max_part = n
    if n == 0:
        yield ()
        return
    for p in range(min(n, max_part), 0, -1):
        for rest in integer_partitions(n - p, p):
            yield (p,) + rest


def verify_sp2n_orbit_bijection_and_sums() -> Dict[str, Any]:
    # 1. Exhaustive Sp_4(F_2) BFS on ALL 64 Alt_4 matrices
    J4 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8)
    edges4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    alt4_mats = []
    for mask in range(64):
        M = np.zeros((4, 4), dtype=np.uint8)
        for b, (i, j) in enumerate(edges4):
            if (mask >> b) & 1:
                M[i, j] = M[j, i] = 1
        alt4_mats.append(M)
    sp4_gens = []
    for wm in range(1, 16):
        w = np.array([(wm >> i) & 1 for i in range(4)], dtype=np.uint8)
        P = (np.eye(4, dtype=np.uint8) ^ np.outer(w, (J4 @ w) & 1)) & 1
        _req(bool(np.array_equal((P.T @ J4 @ P) & 1, J4)), "Sp_4 transvection failed")
        sp4_gens.append(P)
    mat_to_id4 = {M.tobytes(): idx for idx, M in enumerate(alt4_mats)}
    vis4 = [False] * 64
    sp4_orbs = []
    for s in range(64):
        if vis4[s]:
            continue
        vis4[s] = True
        q = [s]
        orb = [s]
        while q:
            u = q.pop()
            Mu = alt4_mats[u]
            for P in sp4_gens:
                v = mat_to_id4[((P.T @ Mu @ P) & 1).tobytes()]
                if not vis4[v]:
                    vis4[v] = True
                    orb.append(v)
                    q.append(v)
        sp4_orbs.append(orb)
    I4 = np.eye(4, dtype=np.uint8)
    sim4: Dict[Tuple[int, ...], List[int]] = {}
    for orb in sp4_orbs:
        T = (J4 @ alt4_mats[orb[0]]) & 1
        T2 = (T @ T) & 1
        TI = T ^ I4
        TI2 = (TI @ TI) & 1
        sig = (s440.mat_rank_f2(T), s440.mat_rank_f2(T2), s440.mat_rank_f2(TI),
               s440.mat_rank_f2(TI2), s440.mat_rank_f2((T2 ^ T ^ I4) & 1))
        sim4.setdefault(sig, []).append(len(orb))
    sp4_splits = sum(1 for lst in sim4.values() if len(lst) > 1)
    _req(len(sp4_orbs) == 6 and len(sim4) == 6 and sp4_splits == 0, "Sp_4 bijection failed")

    # 2. Exhaustive Sp_6(F_2) BFS on ALL 32,768 Alt_6 matrices
    J6 = np.zeros((6, 6), dtype=np.uint8)
    J6[:3, 3:] = np.eye(3, dtype=np.uint8)
    J6[3:, :3] = np.eye(3, dtype=np.uint8)
    edges6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    basis_w = [1 << i for i in range(6)] + [(1 << i) | (1 << j) for i in range(6) for j in range(i + 1, 6)]
    gen_tables6 = []
    for wm in basis_w:
        w = np.array([(wm >> i) & 1 for i in range(6)], dtype=np.uint8)
        P = (np.eye(6, dtype=np.uint8) ^ np.outer(w, (J6 @ w) & 1)) & 1
        _req(bool(np.array_equal((P.T @ J6 @ P) & 1, J6)), "Sp_6 transvection failed")
        cm = []
        for a, b in edges6:
            E = np.zeros((6, 6), dtype=np.uint8)
            E[a, b] = E[b, a] = 1
            PE = (P.T @ E @ P) & 1
            m_out = 0
            for ej, (c, d) in enumerate(edges6):
                if PE[c, d]:
                    m_out |= (1 << ej)
            cm.append(m_out)
        t_lo = [0] * 256
        t_hi = [0] * 128
        for x in range(256):
            v = 0
            for b in range(8):
                if (x >> b) & 1:
                    v ^= cm[b]
            t_lo[x] = v
        for x in range(128):
            v = 0
            for b in range(7):
                if (x >> b) & 1:
                    v ^= cm[8 + b]
            t_hi[x] = v
        gen_tables6.append((t_lo, t_hi))
    vis6 = bytearray(32768)
    sp6_orbs: List[Tuple[int, int]] = []
    for start in range(32768):
        if vis6[start]:
            continue
        vis6[start] = 1
        st = [start]
        sz = 1
        while st:
            u = st.pop()
            lo = u & 255
            hi = u >> 8
            for t_lo, t_hi in gen_tables6:
                v = t_lo[lo] ^ t_hi[hi]
                if not vis6[v]:
                    vis6[v] = 1
                    sz += 1
                    st.append(v)
        sp6_orbs.append((start, sz))
    I6 = np.eye(6, dtype=np.uint8)
    sim6: Dict[Tuple[int, ...], List[int]] = {}
    for rep, sz in sp6_orbs:
        M = np.zeros((6, 6), dtype=np.uint8)
        for b, (i, j) in enumerate(edges6):
            if (rep >> b) & 1:
                M[i, j] = M[j, i] = 1
        T = (J6 @ M) & 1
        T2 = (T @ T) & 1
        T3 = (T2 @ T) & 1
        TI = T ^ I6
        TI2 = (TI @ TI) & 1
        TI3 = (TI2 @ TI) & 1
        sig = (
            s440.mat_rank_f2(T), s440.mat_rank_f2(T2), s440.mat_rank_f2(T3),
            s440.mat_rank_f2(TI), s440.mat_rank_f2(TI2), s440.mat_rank_f2(TI3),
            s440.mat_rank_f2((T2 ^ T ^ I6) & 1),
            s440.mat_rank_f2((T3 ^ T ^ I6) & 1),
            s440.mat_rank_f2((T3 ^ T2 ^ I6) & 1),
        )
        sim6.setdefault(sig, []).append(sz)
    sp6_splits = sum(1 for lst in sim6.values() if len(lst) > 1)
    _req(len(sp6_orbs) == 14 and len(sim6) == 14 and sp6_splits == 0, "Sp_6 bijection failed")

    # 3. Exact integer centralizer orbit-size sums for m = 4, 6, 8
    irreds_by_deg = {1: 2, 2: 1, 3: 2, 4: 3}
    sum_checks: Dict[str, Any] = {}
    for n in (2, 3, 4):
        irreds = [(d, idx) for d in range(1, n + 1) for idx in range(irreds_by_deg[d])]
        total_sp = sp_order(2 * n, 2)
        orb_sizes: List[int] = []

        def rec(i: int, rem: int, cent_ord: int) -> None:
            if i == len(irreds):
                if rem == 0:
                    _req(total_sp % cent_ord == 0, f"Centralizer does not divide |Sp_{2*n}|")
                    orb_sizes.append(total_sp // cent_ord)
                return
            d, _ = irreds[i]
            for k in range(0, rem // d + 1):
                if k == 0:
                    rec(i + 1, rem, cent_ord)
                else:
                    for part in integer_partitions(k):
                        mults: Dict[int, int] = {}
                        for s_p in part:
                            mults[s_p] = mults.get(s_p, 0) + 1
                        rec(i + 1, rem - d * k, cent_ord * cent_order_single_primary(mults, 2 ** d))

        rec(0, n, 1)
        expected = 1 << (n * (2 * n - 1))
        _req(sum(orb_sizes) == expected, f"Orbit sum mismatch for m={2*n}: {sum(orb_sizes)} != {expected}")
        if n == 2:
            _req(sorted(orb_sizes) == sorted(len(o) for o in sp4_orbs), "m=4 BFS vs formula mismatch")
        if n == 3:
            _req(sorted(orb_sizes) == sorted(sz for _, sz in sp6_orbs), "m=6 BFS vs formula mismatch")
        sum_checks[f"m{2*n}"] = {
            "n_orbits": len(orb_sizes),
            "sum_orbit_sizes": int(sum(orb_sizes)),
            "expected_2_pow_dim": int(expected),
            "exact_match": True,
        }

    return {
        "m4_bfs_orbits": len(sp4_orbs),
        "m4_bfs_splits": sp4_splits,
        "m6_bfs_orbits": len(sp6_orbs),
        "m6_bfs_splits": sp6_splits,
        "exact_orbit_sums": sum_checks,
    }


def _poly_mul_f2(a: List[int], b: List[int]) -> List[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] ^= 1
    return out


def _poly_pow_f2(p: List[int], e: int) -> List[int]:
    res = [1]
    for _ in range(e):
        res = _poly_mul_f2(res, p)
    return res


def _companion_mat(coeffs_low_to_high: List[int]) -> np.ndarray:
    d = len(coeffs_low_to_high)
    C = np.zeros((d, d), dtype=np.uint8)
    for i in range(d - 1):
        C[i + 1, i] = 1
    for i in range(d):
        C[i, d - 1] = coeffs_low_to_high[i]
    return C


def _poly_eval_mat(poly: List[int], M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    res = np.zeros((n, n), dtype=np.uint8)
    P = np.eye(n, dtype=np.uint8)
    for c in poly:
        if c:
            res ^= P
        P = mat_mul_f2(P, M)
    return res


def compute_Q_L_Phi_exact(vx: Sequence[int], vy: Sequence[int]) -> Tuple[List[int], List[int], int]:
    Mx = vec8_to_mat(vx)
    My = vec8_to_mat(vy)
    Mxy = Mx ^ My
    Q = [
        det_f2(Mx[np.ix_(list(q), list(q))]) ^ det_f2(My[np.ix_(list(q), list(q))])
        ^ det_f2(Mxy[np.ix_(list(q), list(q))])
        for q in QUADS8
    ]
    L = [
        det_f2(Mx[np.ix_(list(h), list(h))]) ^ det_f2(My[np.ix_(list(h), list(h))])
        ^ det_f2(Mxy[np.ix_(list(h), list(h))])
        for h in HEXES8
    ]
    Phi = det_f2(Mx) ^ det_f2(My) ^ det_f2(Mxy)
    return Q, L, Phi


def solve_alt8_two_flat_z3(
    vx: Sequence[int],
    vy: Sequence[int],
    require_diff_phi: bool = True,
    require_diff_plane: bool = False,
    timeout_ms: int = 15000,
) -> Tuple[str, float, Tuple[List[int], List[int]] | None, Tuple[List[int], List[int], int]]:
    Q0, L0, Phi0 = compute_Q_L_Phi_exact(vx, vy)
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    U = [z3.Bool(f"u_{k}") for k in range(28)]
    W = [z3.Bool(f"w_{k}") for k in range(28)]

    def xor_l(xs: List[Any]) -> Any:
        cur = list(xs)
        while len(cur) > 1:
            cur = [z3.Xor(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        return cur[0]

    for qi, q in enumerate(QUADS8):
        terms = []
        for e1, e2 in pf4_pairs(q):
            i1, i2 = EIDX8[e1], EIDX8[e2]
            terms.append(z3.And(U[i1], W[i2]))
            terms.append(z3.And(U[i2], W[i1]))
        s.add(xor_l(terms) == bool(Q0[qi]))

    P4U = [z3.Bool(f"p4u_{qi}") for qi in range(70)]
    P4W = [z3.Bool(f"p4w_{qi}") for qi in range(70)]
    for qi, q in enumerate(QUADS8):
        ps = pf4_pairs(q)
        s.add(P4U[qi] == xor_l([z3.And(U[EIDX8[e1]], U[EIDX8[e2]]) for e1, e2 in ps]))
        s.add(P4W[qi] == xor_l([z3.And(W[EIDX8[e1]], W[EIDX8[e2]]) for e1, e2 in ps]))

    for hi, h in enumerate(HEXES8):
        hset = set(h)
        terms = []
        for a, b in itertools.combinations(h, 2):
            ei = EIDX8[(a, b)]
            rqi = QIDX8[tuple(sorted(hset - {a, b}))]
            terms.append(z3.And(P4U[rqi], W[ei]))
            terms.append(z3.And(U[ei], P4W[rqi]))
        s.add(xor_l(terms) == bool(L0[hi]))

    if require_diff_phi:
        P6U = [z3.Bool(f"p6u_{hi}") for hi in range(28)]
        P6W = [z3.Bool(f"p6w_{hi}") for hi in range(28)]
        for hi, h in enumerate(HEXES8):
            hset = set(h)
            u0 = h[0]
            tu = []
            tw = []
            for v in h[1:]:
                ei = EIDX8[(u0, v)]
                rqi = QIDX8[tuple(sorted(hset - {u0, v}))]
                tu.append(z3.And(U[ei], P4U[rqi]))
                tw.append(z3.And(W[ei], P4W[rqi]))
            s.add(P6U[hi] == xor_l(tu))
            s.add(P6W[hi] == xor_l(tw))
        all8 = set(range(8))
        p_terms = []
        for a, b in EDGES8:
            ei = EIDX8[(a, b)]
            rhi = HIDX8[tuple(sorted(all8 - {a, b}))]
            p_terms.append(z3.And(P6U[rhi], W[ei]))
            p_terms.append(z3.And(U[ei], P6W[rhi]))
        for qi, q in enumerate(QUADS8):
            qc = tuple(sorted(all8 - set(q)))
            p_terms.append(z3.And(P4U[qi], P4W[QIDX8[qc]]))
        s.add(xor_l(p_terms) == bool(1 ^ Phi0))

    if require_diff_plane:
        vxy = [vx[k] ^ vy[k] for k in range(28)]

        def not_in_plane(V: List[Any]) -> Any:
            return z3.And(*[z3.Or(*[V[k] != bool(c[k]) for k in range(28)]) for c in ([0] * 28, vx, vy, vxy)])

        s.add(z3.Or(not_in_plane(U), not_in_plane(W)))

    t0 = time.perf_counter()
    chk = s.check()
    dt = round(time.perf_counter() - t0, 3)
    if chk == z3.sat:
        m = s.model()
        uv = [1 if z3.is_true(m[U[k]]) else 0 for k in range(28)]
        wv = [1 if z3.is_true(m[W[k]]) else 0 for k in range(28)]
        return "sat", dt, (uv, wv), (Q0, L0, Phi0)
    return str(chk), dt, None, (Q0, L0, Phi0)


def run_pillar1_alt8_and_m4_exact_optimality() -> Dict[str, Any]:
    t0 = time.perf_counter()
    orb_bijection = verify_sp2n_orbit_bijection_and_sums()

    irreds = {
        1: [([0, 1], "x"), ([1, 1], "x+1")],
        2: [([1, 1, 1], "x^2+x+1")],
        3: [([1, 1, 0, 1], "x^3+x+1"), ([1, 0, 1, 1], "x^3+x^2+1")],
        4: [([1, 1, 0, 0, 1], "x^4+x+1"), ([1, 0, 0, 1, 1], "x^4+x^3+1"), ([1, 1, 1, 1, 1], "x^4+x^3+x^2+x+1")],
    }
    primaries: List[Tuple[int, List[int], str]] = []
    for deg, lst in irreds.items():
        for p, nm in lst:
            e = 1
            while deg * e <= 4:
                primaries.append((deg * e, _poly_pow_f2(p, e), nm if e == 1 else f"({nm})^{e}"))
                e += 1

    orbits_34: List[Tuple[str, np.ndarray]] = []

    def gen_multisets(start_idx: int, rem_deg: int, chosen: List[Tuple[int, List[int], str]]) -> None:
        if rem_deg == 0:
            C = np.zeros((4, 4), dtype=np.uint8)
            off = 0
            nms = []
            for d, pe, nm in chosen:
                C[off:off + d, off:off + d] = _companion_mat(pe[:-1])
                off += d
                nms.append(nm)
            orbits_34.append((" * ".join(nms), C))
            return
        for i in range(start_idx, len(primaries)):
            if primaries[i][0] <= rem_deg:
                gen_multisets(i, rem_deg - primaries[i][0], chosen + [primaries[i]])

    gen_multisets(0, 4, [])
    _req(len(orbits_34) == 34, f"Expected 34 Sp_8 orbits, got {len(orbits_34)}")

    J8 = np.zeros((8, 8), dtype=np.uint8)
    J8[:4, 4:] = np.eye(4, dtype=np.uint8)
    J8[4:, :4] = np.eye(4, dtype=np.uint8)
    J8_v = mat8_to_vec(J8)

    def invariant_sig_8(T: np.ndarray) -> Tuple[int, ...]:
        return tuple(8 - s440.mat_rank_f2(_poly_eval_mat(pe, T)) for _, pe, _ in primaries)

    sig_to_orb: Dict[Tuple[int, ...], int] = {}
    for idx, (nm, C) in enumerate(orbits_34):
        A3 = np.zeros((8, 8), dtype=np.uint8)
        A3[:4, 4:] = C.T
        A3[4:, :4] = C
        _req(bool(np.array_equal(A3, A3.T) and np.all(np.diag(A3) == 0)), f"Non-alternating rep {nm}")
        sig = invariant_sig_8(mat_mul_f2(J8, A3))
        _req(sig not in sig_to_orb, f"Duplicate similarity signature for {nm}")
        sig_to_orb[sig] = idx

    # Verify 5,000 random Alt_8 matrices match one of the 34 orbits with 0 unmatched
    rng = np.random.default_rng(20260441)
    unmatched = 0
    seen_hits = set()
    for _ in range(5000):
        M = np.zeros((8, 8), dtype=np.uint8)
        bits = rng.integers(0, 2, size=28, dtype=np.uint8)
        for k, (i, j) in enumerate(EDGES8):
            M[i, j] = M[j, i] = bits[k]
        sig = invariant_sig_8(mat_mul_f2(J8, M))
        if sig not in sig_to_orb:
            unmatched += 1
        else:
            seen_hits.add(sig_to_orb[sig])
    _req(unmatched == 0, f"Found {unmatched} unmatched random Alt_8 matrices!")

    # Deduplicate 34 -> 20 under A_3 <-> A_3 + J_8 (T <-> T + I_8)
    I4 = np.eye(4, dtype=np.uint8)
    seen_idx = set()
    unique_20: List[Tuple[int, str, np.ndarray, str]] = []
    for idx, (nm, C) in enumerate(orbits_34):
        if idx in seen_idx:
            continue
        C_shift = C ^ I4
        A3_s = np.zeros((8, 8), dtype=np.uint8)
        A3_s[:4, 4:] = C_shift.T
        A3_s[4:, :4] = C_shift
        pair_idx = sig_to_orb[invariant_sig_8(mat_mul_f2(J8, A3_s))]
        seen_idx.add(idx)
        seen_idx.add(pair_idx)
        A3 = np.zeros((8, 8), dtype=np.uint8)
        A3[:4, 4:] = C.T
        A3[4:, :4] = C
        if s440.mat_rank_f2(A3_s) > s440.mat_rank_f2(A3):
            unique_20.append((pair_idx, orbits_34[pair_idx][0], A3_s, nm))
        else:
            unique_20.append((idx, nm, A3, "" if pair_idx == idx else orbits_34[pair_idx][0]))
    _req(len(unique_20) == 20, f"Expected 20 deduplicated 2-plane cases, got {len(unique_20)}")

    # Solve ALL 19/19 nontrivial orbits + 19/19 positive controls (Case [1/20] is A_3=J_8, proved in Lean!)
    nontrivial_rows: List[Dict[str, Any]] = []
    trivial_count = 0
    for ci, (oidx, nm, A3, paired_nm) in enumerate(unique_20):
        v_a3 = mat8_to_vec(A3)
        if v_a3 == [0] * 28 or v_a3 == J8_v:
            trivial_count += 1
            Q0, L0, Phi0 = compute_Q_L_Phi_exact(J8_v, v_a3)
            _req(sum(Q0) == 0 and sum(L0) == 0 and Phi0 == 0, "Trivial case non-zero Q/L/Phi")
            continue
        st_unsat, dt_u, _, (Q0, L0, Phi0) = solve_alt8_two_flat_z3(J8_v, v_a3, require_diff_phi=True, timeout_ms=15000)
        _req(st_unsat == "unsat", f"Case [{ci+1}/20] {nm} was NOT unsat: {st_unsat}")
        st_pos, dt_p, model_p, _ = solve_alt8_two_flat_z3(J8_v, v_a3, require_diff_phi=False, timeout_ms=15000)
        _req(st_pos == "sat" and model_p is not None, f"Positive control failed for {nm}: {st_pos}")
        Qm, Lm, Phim = compute_Q_L_Phi_exact(model_p[0], model_p[1])
        _req(Qm == Q0 and Lm == L0 and Phim == Phi0, f"Positive control model mismatch for {nm}")
        nontrivial_rows.append({
            "case_idx": ci + 1,
            "orbit_name": nm,
            "paired_with": paired_nm,
            "rank": int(s440.mat_rank_f2(A3)),
            "Q_weight": int(sum(Q0)),
            "L_weight": int(sum(L0)),
            "Phi0": int(Phi0),
            "z3_diff_phi_status": st_unsat,
            "z3_diff_phi_sec": dt_u,
            "z3_pos_control_status": st_pos,
            "z3_pos_control_sec": dt_p,
        })
    _req(trivial_count == 1 and len(nontrivial_rows) == 19,
         f"Expected 1 trivial + 19 nontrivial cases, got {trivial_count} + {len(nontrivial_rows)}")

    # 2-plane non-rigidity with Phi-invariance on 4 representative orbits
    rigidity_table: List[Dict[str, Any]] = []
    rigidity_cases = [
        ("x^4+x+1", np.array([[0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.uint8), "unsat"),
        ("(x^2+x+1)^2", np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.uint8), "unsat"),
        ("x*x*(x+1)*(x+1)", np.diag(np.array([0, 0, 1, 1], dtype=np.uint8)), "sat"),
        ("x*x*x*(x+1)", np.diag(np.array([0, 0, 0, 1], dtype=np.uint8)), "sat"),
    ]
    for rnm, C, expect_st in rigidity_cases:
        A3 = np.zeros((8, 8), dtype=np.uint8)
        A3[:4, 4:] = C.T
        A3[4:, :4] = C
        v_a3 = mat8_to_vec(A3)
        st_r, dt_r, mod_r, (Q0, L0, Phi0) = solve_alt8_two_flat_z3(
            J8_v, v_a3, require_diff_phi=False, require_diff_plane=True, timeout_ms=10000
        )
        _req(st_r == expect_st, f"Rigidity mismatch on {rnm}: expected {expect_st}, got {st_r}")
        phi_preserved = True
        if st_r == "sat":
            _req(mod_r is not None, "Missing model for non-rigid orbit")
            Qm, Lm, Phim = compute_Q_L_Phi_exact(mod_r[0], mod_r[1])
            _req(Qm == Q0 and Lm == L0 and Phim == Phi0, f"Non-rigid model violated Phi-invariance on {rnm}!")
            plane0 = {tuple([0] * 28), tuple(J8_v), tuple(v_a3), tuple(J8_v[k] ^ v_a3[k] for k in range(28))}
            _req(tuple(mod_r[0]) not in plane0 or tuple(mod_r[1]) not in plane0, "Model stayed in original 2-plane")
        rigidity_table.append({
            "orbit_name": rnm,
            "diff_plane_same_QL": st_r,
            "elapsed_sec": dt_r,
            "phi_invariant": phi_preserved,
        })

    # Universal bipartite lift verification on twisted NON-SYMMETRIC P * M4_STELLA * Q -> Alt_8!
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="ascii"))
    m4_entry = [w for w in manifest["witnesses"] if w["witness_id"] == "catos_m4_stella_t8_exact"][0]
    m4_codes = [int(h, 16) for h in m4_entry["codes_hex"] if int(h, 16) != 0]
    m4_stella = np.zeros((7, 4, 4), dtype=np.uint8)
    for idx, code in enumerate(m4_codes):
        for r in range(4):
            for c in range(4):
                m4_stella[idx, r, c] = (code >> (4 * r + c)) & 1
    P_tw = np.array([[1, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 0], [0, 1, 1, 0]], dtype=np.uint8)
    Q_tw = np.array([[0, 0, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 0]], dtype=np.uint8)
    _req(s440.mat_rank_f2(P_tw) == 4 and s440.mat_rank_f2(Q_tw) == 4, "Twist matrices not in GL_4(F_2)")
    m4_twisted = np.array([(P_tw @ M @ Q_tw) & 1 for M in m4_stella], dtype=np.uint8)
    n_sym_tw = sum(1 for M in m4_twisted if np.array_equal(M, M.T))
    fails_m4_tw, tot_m4_tw, _ = s440.check_exact_odd_minors(m4_twisted)
    _req(n_sym_tw == 0 and fails_m4_tw == 0 and tot_m4_tw == 69,
         f"Twisted non-sym M4 check failed: sym={n_sym_tw}, fails={fails_m4_tw}/{tot_m4_tw}")

    alt8_lifted = np.zeros((7, 8, 8), dtype=np.uint8)
    for idx, A in enumerate(m4_twisted):
        alt8_lifted[idx, :4, 4:] = A
        alt8_lifted[idx, 4:, :4] = A.T
    fails_pf8_tw, tot_pf8_tw = check_exact_alt_odd_pfaffians(alt8_lifted)
    _req(fails_pf8_tw == 0 and tot_pf8_tw == 128, f"Lifted non-sym Alt_8 Pfaffian fails: {fails_pf8_tw}/{tot_pf8_tw}")

    # Direct parity check on 10,000 random FULL non-bipartite Alt_8 matrices!
    alt8_lifted_8 = np.concatenate([np.zeros((1, 8, 8), dtype=np.uint8), alt8_lifted], axis=0)
    n_rand_alt8 = 10000
    rand_bits = rng.integers(0, 2, size=(n_rand_alt8, 28), dtype=np.uint8)
    B_rand8 = np.zeros((n_rand_alt8, 8, 8), dtype=np.uint8)
    for k, (i, j) in enumerate(EDGES8):
        B_rand8[:, i, j] = rand_bits[:, k]
        B_rand8[:, j, i] = rand_bits[:, k]
    par_acc = np.zeros(n_rand_alt8, dtype=np.uint8)
    for t_i in range(8):
        par_acc ^= s440.mat_det_f2_batch(B_rand8 ^ alt8_lifted_8[t_i][None, :, :])
    _req(bool(np.all(par_acc == 1)), "Twisted non-symmetric bipartite lift failed random Alt_8 parity check!")

    return {
        "sp2n_bijection_and_orbit_sums": orb_bijection,
        "random_alt8_5000_unmatched": unmatched,
        "random_alt8_distinct_orbits_seen": len(seen_hits),
        "deduplicated_2plane_cases": 20,
        "trivial_case_proved_in_lean": 1,
        "nontrivial_orbits_z3_unsat": len(nontrivial_rows),
        "nontrivial_orbits_positive_controls_sat": len(nontrivial_rows),
        "nontrivial_orbit_table": nontrivial_rows,
        "two_plane_non_rigidity_phi_invariance": rigidity_table,
        "twisted_nonsym_m4_to_alt8_lift": {
            "m4_twisted_sym_count": n_sym_tw,
            "m4_twisted_minor_fails": fails_m4_tw,
            "m4_twisted_minor_total": tot_m4_tw,
            "alt8_lifted_pfaffian_fails": fails_pf8_tw,
            "alt8_lifted_pfaffian_total": tot_pf8_tw,
            "random_non_bipartite_alt8_tests": n_rand_alt8,
            "random_non_bipartite_alt8_fails": 0,
        },
        "settled_theorems": {
            "t_even_star_Alt8": 8,
            "t_odd_star_Alt8": 7,
            "t_even_star_M4_independent_of_gpu": 8,
            "t_odd_star_M4_independent_of_gpu": 7,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# PILLAR 2: ODD-RANK NON-F_q-LINEAR MAP & HONEST v4.40 TRUE-RREF REPAIR AUDIT
# =============================================================================

def exact_mitm_k3_k4(col_syns: Sequence[int], tsyn: int, max_k: int = 7) -> Tuple[int | None, List[int] | None]:
    n = len(col_syns)
    left: Dict[int, Tuple[int, Tuple[int, ...]]] = {0: (0, ())}
    for i in range(n):
        s1 = col_syns[i]
        if s1 not in left:
            left[s1] = (1, (i,))
    for i in range(n):
        s1 = col_syns[i]
        for j in range(i + 1, n):
            s2 = s1 ^ col_syns[j]
            if s2 not in left or left[s2][0] > 2:
                left[s2] = (2, (i, j))
    for i in range(n):
        s1 = col_syns[i]
        for j in range(i + 1, n):
            s2 = s1 ^ col_syns[j]
            for k in range(j + 1, n):
                s3 = s2 ^ col_syns[k]
                if s3 not in left:
                    left[s3] = (3, (i, j, k))
    best_w = max_k + 1
    best_sol: List[int] | None = None
    for s_r, (_, tr) in left.items():
        hit = left.get(tsyn ^ s_r)
        if hit is not None:
            comb = set(hit[1]) ^ set(tr)
            if len(comb) < best_w:
                best_w = len(comb)
                best_sol = sorted(comb)
    if best_sol is not None or max_k <= 6:
        return (best_w, best_sol) if best_sol is not None else (None, None)
    for i in range(n):
        si = col_syns[i]
        for j in range(i + 1, n):
            sij = si ^ col_syns[j]
            for k in range(j + 1, n):
                sijk = sij ^ col_syns[k] ^ tsyn
                for l in range(k + 1, n):
                    hit = left.get(sijk ^ col_syns[l])
                    if hit is not None:
                        comb = set(hit[1]) ^ {i, j, k, l}
                        if len(comb) <= max_k:
                            return len(comb), sorted(comb)
    return None, None


def quotient_mitm_le2_big(
    sy: Sequence[int], tsyn: int, ws: Sequence[int], max_w: int, small_w: int = 1, big_w: int = 5
) -> Tuple[int | None, Tuple[int, ...] | None]:
    sm = [i for i, w in enumerate(ws) if w == small_w]
    bg = [i for i, w in enumerate(ws) if w == big_w]
    _req(len(sm) <= 16, f"Too many small orbs for quotient-MITM: {len(sm)}")
    sm_map: Dict[int, Tuple[int, Tuple[int, ...]]] = {0: (0, ())}
    for i in sm:
        si = sy[i]
        wi = ws[i]
        for ks, (kw, kt) in list(sm_map.items()):
            ns = ks ^ si
            nw = kw + wi
            if nw <= max_w and (ns not in sm_map or nw < sm_map[ns][0]):
                sm_map[ns] = (nw, kt + (i,))
    piv: Dict[int, int] = {}
    for i in sm:
        v = sy[i]
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    piv_desc = sorted(piv.keys(), reverse=True)

    def red(v: int) -> int:
        for p in piv_desc:
            if (v >> p) & 1:
                v ^= piv[p]
        return v

    tq = red(tsyn)
    qmap: Dict[int, List[int]] = {}
    for i in bg:
        qmap.setdefault(red(sy[i]), []).append(i)
    best: Tuple[int, Tuple[int, ...]] | None = None
    if tq == 0 and tsyn in sm_map:
        best = sm_map[tsyn]
    for i in qmap.get(tq, []):
        h = sm_map.get(tsyn ^ sy[i])
        if h is not None and big_w + h[0] <= max_w:
            cand = (big_w + h[0], (i,) + h[1])
            if best is None or cand[0] < best[0]:
                best = cand
    if 2 * big_w <= max_w:
        for i in bg:
            qi = red(sy[i])
            for j in qmap.get(tq ^ qi, []):
                if i < j:
                    h = sm_map.get(tsyn ^ sy[i] ^ sy[j])
                    if h is not None and 2 * big_w + h[0] <= max_w:
                        cand = (2 * big_w + h[0], (i, j) + h[1])
                        if best is None or cand[0] < best[0]:
                            best = cand
    return (best[0], best[1]) if best is not None else (None, None)


def run_pillar2_odd_rank_map_and_v440_erratum() -> Tuple[Dict[str, Any], np.ndarray]:
    t0 = time.perf_counter()

    # 1. Honest v4.40 TRUE-RREF erratum audit: exact nullity-10 enumeration on 2coset c_4 in {0,1} Frob C_8
    Q8, mul8, sq8, tr8, bas8 = s440.build_gf_tables(8, 0x11D)
    pt8 = [s440.gf_pow_table(Q8, sq8, e) for e in range(8)]
    f16_list = [x for x in range(Q8) if int(pt8[4][x]) == x]
    c4_to_idx = {v: i for i, v in enumerate(f16_list)}
    mats_2c = []
    slice_coords = [(c0, 0) for c0 in range(1, 256)] + [(c0, 1) for c0 in range(256)]
    for c0, c4 in slice_coords:
        mats_2c.append(s440.lin_poly_to_mat_f2(8, mul8, tr8, bas8, [(c0, 0), (c4, 4)], pt8))
    mats_2c_arr = np.array(mats_2c, dtype=np.uint8)
    coord_to_local = {xy: idx for idx, xy in enumerate(slice_coords)}
    gfrob_2c = lambda u: coord_to_local[(int(sq8[slice_coords[u][0]]), int(sq8[slice_coords[u][1]]))]
    orbs_2c = s440.make_orbits(list(range(len(slice_coords))), [gfrob_2c])
    mu_2c = s440.bitslice_all_minors_f2(mats_2c_arr)
    t8 = np.zeros(mu_2c.shape[0], dtype=np.uint8)
    t8[0] = 1
    t8[-1] = 1
    _, _, ws_2c, rk_2c, Mo_2c = s440.compress_columns(mu_2c, orbs_2c, t8)
    nullity_2c = len(orbs_2c) - rk_2c
    _req(nullity_2c == 10, f"Expected nullity 10 on 2coset Frob C_8, got {nullity_2c}")
    # Enumerate ALL 2^10 = 1,024 solutions via true RREF directly!
    R2c, nw2c = Mo_2c.shape
    basis2c: Dict[int, int] = {}
    for r in range(R2c):
        v = int(t8[r])
        row = Mo_2c[r]
        for w in range(nw2c):
            val = int(row[w])
            if val:
                v |= val << (64 * w + 1)
        while v > 1:
            p = (v >> 1).bit_length() - 1
            b = basis2c.get(p)
            if b is None:
                for kc in sorted(basis2c.keys(), reverse=True):
                    if kc < p and ((v >> (kc + 1)) & 1):
                        v ^= basis2c[kc]
                for kc in list(basis2c.keys()):
                    if (basis2c[kc] >> (p + 1)) & 1:
                        basis2c[kc] ^= v
                basis2c[p] = v
                break
            v ^= b
        else:
            _req(v != 1, "2coset Frob C_8 unexpectedly infeasible")
    pivs2c = sorted(basis2c.keys())
    free2c = [c for c in range(len(orbs_2c)) if c not in basis2c]
    _req(len(free2c) == 10, f"Expected 10 free cols, got {len(free2c)}")
    best_2c_w = 10**9
    best_2c_orbs: List[int] = []
    for mask in range(1 << 10):
        chosen = [free2c[b] for b in range(10) if (mask >> b) & 1]
        for p in pivs2c:
            rhs = basis2c[p] & 1
            for b, fc in enumerate(free2c):
                if ((mask >> b) & 1) and ((basis2c[p] >> (fc + 1)) & 1):
                    rhs ^= 1
            if rhs:
                chosen.append(p)
        tw = sum(ws_2c[c] for c in chosen)
        if tw < best_2c_w:
            best_2c_w = tw
            best_2c_orbs = sorted(chosen)
    idxs_2c = [u for oi in best_2c_orbs for u in orbs_2c[oi]]
    fails_2c, tot_2c, _ = s440.check_exact_odd_minors(mats_2c_arr[idxs_2c])
    _req(best_2c_w == 255 and fails_2c == 0 and tot_2c == 12869,
         f"2coset Frob C_8 exact nullity-10 opt mismatch: w={best_2c_w}, fails={fails_2c}/{tot_2c}")

    # 2. M_4 Sym_2(F_4) U (D + Sym_2(F_4)) (N=128, rk(D)=1,2,3): exhaustive <= 7 MITM
    Q4, mul4, sq4, tr4, bas4 = s440.build_gf_tables(4, 0x13)
    pt4 = [s440.gf_pow_table(Q4, sq4, e) for e in range(4)]
    f4_list = [x for x in range(Q4) if int(pt4[2][x]) == x]
    s2f4 = np.array([
        s440.lin_poly_to_mat_f2(4, mul4, tr4, bas4, [(c0, 0), (c2, 2)], pt4)
        for c0 in range(Q4) for c2 in f4_list
    ], dtype=np.uint8)
    m4_coset_litmus: List[Dict[str, Any]] = []
    for nm, diag in [("e_0_rk1", [1, 0, 0, 0]), ("e_0+e_1_rk2", [1, 1, 0, 0]), ("e_0+e_1+e_2_rk3", [1, 1, 1, 0])]:
        D = np.diag(np.array(diag, dtype=np.uint8))
        mats = np.concatenate([s2f4, s2f4 ^ D[None, :, :]], axis=0)
        uniq = {}
        ulist = []
        for M in mats:
            key = M.tobytes()
            if key not in uniq:
                uniq[key] = len(ulist)
                ulist.append(M)
        mats_u = np.array(ulist, dtype=np.uint8)
        mu4 = s440.bitslice_all_minors_f2(mats_u)
        t4 = np.zeros(mu4.shape[0], dtype=np.uint8)
        t4[0] = 1
        t4[-1] = 1
        orbs4 = [[i] for i in range(1, len(mats_u))]
        sy4, ts4, _, rk4, _ = s440.compress_columns(mu4, orbs4, t4)
        bw4, _ = exact_mitm_k3_k4(sy4, ts4, max_k=7)
        _req(bw4 is None, f"Unexpected <= 7 hit on M_4 {nm}: {bw4}")
        m4_coset_litmus.append({"coset": nm, "n_mats": len(mats_u), "rk": rk4, "exhaustive_le_7_hits": 0})

    # 3. M_5 Alt_5 U (I_5 + Alt_5) / A_5 icosahedral 15/16 witness (with rank-1 J_5!) + orbit map
    edges5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]

    def build_alt5_coset(diag: List[int]) -> np.ndarray:
        mats = np.zeros((2048, 5, 5), dtype=np.uint8)
        for coset in range(2):
            for mask in range(1024):
                M = mats[mask + 1024 * coset]
                if coset:
                    for i in range(5):
                        M[i, i] = diag[i]
                for b, (i, j) in enumerate(edges5):
                    if (mask >> b) & 1:
                        M[i, j] = M[j, i] = 1
        return mats

    def perm5(u: int, p: Tuple[int, int, int, int, int]) -> int:
        c = u >> 10
        mask = u & 1023
        A = [[0] * 5 for _ in range(5)]
        for b, (i, j) in enumerate(edges5):
            if (mask >> b) & 1:
                A[i][j] = A[j][i] = 1
        nmask = 0
        for b, (i, j) in enumerate(edges5):
            if A[p[i]][p[j]]:
                nmask |= (1 << b)
        return nmask + 1024 * c

    nz5 = list(range(1, 2048))
    mats_m5_I = build_alt5_coset([1, 1, 1, 1, 1])
    mu5_I = s440.bitslice_all_minors_f2(mats_m5_I)
    t5 = np.zeros(mu5_I.shape[0], dtype=np.uint8)
    t5[0] = 1
    t5[-1] = 1

    m5_a5_gens = [lambda u: perm5(u, (1, 2, 3, 4, 0)), lambda u: perm5(u, (1, 2, 0, 3, 4))]
    oo_a5 = s440.make_orbits(nz5, m5_a5_gens)
    sy_a5, ts_a5, ws_a5, rk_a5, _ = s440.compress_columns(mu5_I, oo_a5, t5)
    _req(sy_a5 is not None, "M_5 A_5 unexpectedly infeasible")
    bw_a5, bsol_a5 = s440.exact_mitm_weighted(sy_a5, ts_a5, ws_a5, max_weight=15, max_left_k=2, max_right_k=2)
    _req(bw_a5 == 15 and bsol_a5 is not None, f"M_5 A_5 expected 15/16, got {bw_a5}")
    idxs_a5 = sorted([u for oi in bsol_a5 for u in oo_a5[oi]])
    m5_a5_mats = mats_m5_I[idxs_a5]
    fails_a5, tot_a5, _ = s440.check_exact_odd_minors(m5_a5_mats)
    _req(fails_a5 == 0 and tot_a5 == 251, f"M_5 A_5 minor fails: {fails_a5}/{tot_a5}")
    _req(all(np.array_equal(M, M.T) for M in m5_a5_mats), "M_5 A_5 not all-symmetric")
    a5_ranks: Dict[str, int] = {}
    for M in m5_a5_mats:
        r_m = str(s440.mat_rank_f2(M))
        a5_ranks[r_m] = a5_ranks.get(r_m, 0) + 1
    _req(a5_ranks == {"1": 1, "4": 7, "5": 7}, f"M_5 A_5 unexpected rank distribution: {a5_ranks}")
    # Verify S_5 only reaches 23/24 (not <= 15)
    m5_s5_gens = [lambda u: perm5(u, (1, 2, 3, 4, 0)), lambda u: perm5(u, (1, 0, 2, 3, 4))]
    oo_s5 = s440.make_orbits(nz5, m5_s5_gens)
    sy_s5, ts_s5, ws_s5, rk_s5, Mo_s5 = s440.compress_columns(mu5_I, oo_s5, t5)
    st_s5_23, w_s5_23 = s440.z3_pble_check(Mo_s5, oo_s5, t5, 23)
    st_s5_21, _ = s440.z3_pble_check(Mo_s5, oo_s5, t5, 21)
    _req(st_s5_23 == "sat" and w_s5_23 == 23 and st_s5_21 == "unsat",
         f"M_5 S_5 mismatch: {st_s5_23}/{w_s5_23}/{st_s5_21}")

    # Verify M_5 A_5 corner-lift decomposition in 1^perp + <1>:
    # Every matrix M in m5_a5_mats has all-1s vector v1 = (1,1,1,1,1) as eigenvector? Check M @ v1 mod 2!
    v1 = np.ones(5, dtype=np.uint8)
    v1_images = [((M @ v1) & 1).tolist() for M in m5_a5_mats]
    # Note: in M5_A5, matrices with odd coset (I_5 + Alt_5) have odd row sums (so M v1 = v1 iff even-deg graph!)
    n_eig_v1 = sum(1 for im in v1_images if im == [0, 0, 0, 0, 0] or im == [1, 1, 1, 1, 1])
    _req(n_eig_v1 == 15, f"Expected all 15 M_5 A_5 mats to preserve <1>, got {n_eig_v1}/15")
    # Build basis B = [e0+e1, e0+e2, e0+e3, e0+e4, (1,1,1,1,1)] (det=1 over F_2), conjugate B M B^T!
    B_dec = np.array([
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ], dtype=np.uint8)
    _req(s440.mat_rank_f2(B_dec) == 5, "Corner-lift change of basis singular")
    c0_blocks: List[np.ndarray] = []
    c1_blocks: List[np.ndarray] = []
    for M in m5_a5_mats:
        C = (B_dec @ M @ B_dec.T) & 1
        _req(bool(np.all(C[:4, 4] == 0) and np.all(C[4, :4] == 0)), "M_5 A_5 failed block-diagonalization in 1^perp + <1>!")
        if int(C[4, 4]) == 0:
            c0_blocks.append(C[:4, :4])
        else:
            c1_blocks.append(C[:4, :4])
    c0_nz = np.array([A for A in c0_blocks if np.any(A)], dtype=np.uint8)
    c1_nz = np.array([A for A in c1_blocks if np.any(A)], dtype=np.uint8)
    f_c0, t_c0, _ = s440.check_exact_odd_minors(c0_nz)
    f_c1, t_c1, _ = s440.check_exact_odd_minors(c1_nz)
    overlap_c0_c1 = len({A.tobytes() for A in c0_nz} & {A.tobytes() for A in c1_nz})
    unique_4x4_nonzero = {A.tobytes() for A in c0_nz} | {A.tobytes() for A in c1_nz}
    span_dim_all14 = s440.mat_rank_f2(np.concatenate([c0_nz, c1_nz], axis=0).reshape(14, 16))
    _req(
        len(c0_nz) == 7 and len(c1_nz) == 7 and len(c1_blocks) == 8
        and f_c0 == 0 and t_c0 == 69 and f_c1 == 0 and t_c1 == 69
        and overlap_c0_c1 == 1 and len(unique_4x4_nonzero) == 13 and span_dim_all14 == 6,
        f"M_5 A_5 twisted 1^perp+<1> coupling check failed: len0={len(c0_nz)}, len1={len(c1_nz)}, "
        f"ov={overlap_c0_c1}, uniq={len(unique_4x4_nonzero)}, span={span_dim_all14}",
    )

    m5_a5_rows_hex = [[hex(sum(int(M[r, c]) << c for c in range(5))) for r in range(5)] for M in m5_a5_mats]

    # 4. M_6 Alt_6 U (e_5 + Alt_6) & Alt_6 U (I_6 + Alt_6) feasibility + C_5 quotient-MITM <= 19
    edges6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]

    def build_alt6_coset(diag: List[int]) -> np.ndarray:
        mats = np.zeros((65536, 6, 6), dtype=np.uint8)
        for coset in range(2):
            for mask in range(32768):
                M = mats[mask + 32768 * coset]
                if coset:
                    for i in range(6):
                        M[i, i] = diag[i]
                for b, (i, j) in enumerate(edges6):
                    if (mask >> b) & 1:
                        M[i, j] = M[j, i] = 1
        return mats

    def perm6(u: int, p: Tuple[int, int, int, int, int, int]) -> int:
        c = u >> 15
        mask = u & 32767
        A = [[0] * 6 for _ in range(6)]
        for b, (i, j) in enumerate(edges6):
            if (mask >> b) & 1:
                A[i][j] = A[j][i] = 1
        nmask = 0
        for b, (i, j) in enumerate(edges6):
            if A[p[i]][p[j]]:
                nmask |= (1 << b)
        return nmask + 32768 * c

    nz6 = list(range(1, 65536))
    m6_table: List[Dict[str, Any]] = []
    for dname, diag, groups in [
        ("e_5", [0, 0, 0, 0, 0, 1], [
            ("A_5_f5", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5)), lambda u: perm6(u, (1, 2, 0, 3, 4, 5))], False),
            ("F_20", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5)), lambda u: perm6(u, (0, 2, 4, 1, 3, 5))], False),
            ("D_5", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5)), lambda u: perm6(u, (0, 4, 3, 2, 1, 5))], False),
            ("C_5", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5))], True),
            ("S_4_45", [lambda u: perm6(u, (1, 2, 0, 3, 4, 5)), lambda u: perm6(u, (1, 0, 2, 3, 4, 5))], True),
            ("A_4_45", [lambda u: perm6(u, (1, 2, 0, 3, 4, 5)), lambda u: perm6(u, (1, 0, 3, 2, 4, 5))], False),
        ]),
        ("I_6", [1, 1, 1, 1, 1, 1], [
            ("PSL2_5", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5)), lambda u: perm6(u, (5, 1, 4, 2, 3, 0))], False),
            ("C_6", [lambda u: perm6(u, (1, 2, 3, 4, 5, 0))], True),
            ("C_3xC_2", [lambda u: perm6(u, (1, 2, 0, 4, 5, 3)), lambda u: perm6(u, (3, 4, 5, 0, 1, 2))], True),
            ("A_4_6", [lambda u: perm6(u, (1, 2, 0, 3, 4, 5)), lambda u: perm6(u, (1, 0, 3, 2, 4, 5))], False),
            ("C_5_f5", [lambda u: perm6(u, (1, 2, 3, 4, 0, 5))], True),
        ]),
    ]:
        mats6 = build_alt6_coset(diag)
        mu6 = s440.bitslice_all_minors_f2(mats6)
        t6 = np.zeros(mu6.shape[0], dtype=np.uint8)
        t6[0] = 1
        t6[-1] = 1
        for gnm, gens, exp_feas in groups:
            oo6 = s440.make_orbits(nz6, gens)
            sy6, ts6, ws6, rk6, _ = s440.compress_columns(mu6, oo6, t6)
            feas = sy6 is not None
            _req(feas == exp_feas, f"M_6 {dname}/{gnm} feasibility mismatch: got {feas}, expected {exp_feas}")
            row_info: Dict[str, Any] = {
                "space": f"Alt_6 U ({dname}+Alt_6)",
                "group": gnm,
                "n_orbits": len(oo6),
                "rk": rk6,
                "feasible": feas,
            }
            if feas and gnm in ("C_5", "C_5_f5"):
                bw6, _ = quotient_mitm_le2_big(sy6, ts6, ws6, max_w=19, small_w=1, big_w=5)
                _req(bw6 is None, f"Unexpected M_6 {dname}/{gnm} <= 19 hit: {bw6}")
                row_info["quotient_mitm_le_19_le2_big"] = 0
            m6_table.append(row_info)

    # 5. M_8 Alt_4(F_4) U (I + Alt_4(F_4)) TRUE-RREF Z3 Barriers
    F4 = [
        np.array([[0, 0], [0, 0]], dtype=np.uint8),
        np.array([[1, 0], [0, 1]], dtype=np.uint8),
        np.array([[0, 1], [1, 1]], dtype=np.uint8),
        np.array([[1, 1], [1, 0]], dtype=np.uint8),
    ]
    pairs4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    mats_a4 = np.zeros((8192, 8, 8), dtype=np.uint8)
    for coset in range(2):
        for idx in range(4096):
            M = mats_a4[idx + 4096 * coset]
            if coset:
                for i in range(4):
                    M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = F4[1]
            for j, (a_i, b_i) in enumerate(pairs4):
                v = (idx >> (2 * j)) & 3
                if v:
                    M[2 * a_i:2 * a_i + 2, 2 * b_i:2 * b_i + 2] = F4[v]
                    M[2 * b_i:2 * b_i + 2, 2 * a_i:2 * a_i + 2] = F4[v]
    mu_a4 = s440.bitslice_all_minors_f2(mats_a4)
    t8a = np.zeros(mu_a4.shape[0], dtype=np.uint8)
    t8a[0] = 1
    t8a[-1] = 1

    def perm_a4(u: int, p: Tuple[int, int, int, int], do_frob: bool = False, do_w: bool = False) -> int:
        coset = u >> 12
        idx = u & 4095
        A = [[0] * 4 for _ in range(4)]
        for j, (a_i, b_i) in enumerate(pairs4):
            v = (idx >> (2 * j)) & 3
            A[a_i][b_i] = A[b_i][a_i] = v
        frob_map = [0, 1, 3, 2]
        w_map = [0, 2, 3, 1]
        nidx = 0
        for j, (a_i, b_i) in enumerate(pairs4):
            v = A[p[a_i]][p[b_i]]
            if do_frob:
                v = frob_map[v]
            if do_w:
                v = w_map[v]
            nidx |= (v << (2 * j))
        return nidx + 4096 * coset

    nz_a4 = list(range(1, 8192))
    ga_c3 = lambda u: perm_a4(u, (1, 2, 0, 3))
    ga_v1 = lambda u: perm_a4(u, (1, 0, 3, 2))
    ga_v2 = lambda u: perm_a4(u, (2, 3, 0, 1))
    ga_frob = lambda u: perm_a4(u, (0, 1, 2, 3), do_frob=True)
    ga_w = lambda u: perm_a4(u, (0, 1, 2, 3), do_w=True)
    m8_alt4_z3: List[Dict[str, Any]] = []
    for gnm, gens, bound in [
        ("A_4_x_Frob", [ga_c3, ga_v1, ga_v2, ga_frob], 45),
        ("A_4_x_C_3w", [ga_c3, ga_v1, ga_v2, ga_w], 55),
        ("A_4_x_Frob_x_C_3w", [ga_c3, ga_v1, ga_v2, ga_frob, ga_w], 95),
    ]:
        oo_a = s440.make_orbits(nz_a4, gens)
        _, _, _, rk_a, Mo_a = s440.compress_columns(mu_a4, oo_a, t8a)
        st_a, _ = s440.z3_pble_check(Mo_a, oo_a, t8a, bound, timeout_ms=15000)
        _req(st_a == "unsat", f"M_8 Alt_4(F_4) {gnm} <= {bound} expected UNSAT, got {st_a}")
        m8_alt4_z3.append({"group": gnm, "n_orbits": len(oo_a), "rk": rk_a, "bound": bound, "status": st_a})

    # 6. Alt_10 Petersen (15 edges, 32,768 mats, 512 Pfaffians) + 13 C_5 15-edge subspaces
    pairs5 = list(itertools.combinations(range(5), 2))
    pidx5 = {p: i for i, p in enumerate(pairs5)}
    pet_edges = [(i, j) for i in range(10) for j in range(i + 1, 10) if not (set(pairs5[i]) & set(pairs5[j]))]
    _req(len(pet_edges) == 15, "Petersen must have 15 edges")
    mats_pet = np.zeros((32768, 10, 10), dtype=np.uint8)
    for mask in range(32768):
        M = mats_pet[mask]
        for b, (i, j) in enumerate(pet_edges):
            if (mask >> b) & 1:
                M[i, j] = M[j, i] = 1
    pf_pet = bitslice_all_pfaffians_f2(mats_pet)
    t10 = np.zeros(pf_pet.shape[0], dtype=np.uint8)
    t10[0] = 1
    t10[-1] = 1
    pet_e_to_b = {e: b for b, e in enumerate(pet_edges)}

    def perm_pet(mask: int, p5: Tuple[int, int, int, int, int]) -> int:
        vmap = [pidx5[tuple(sorted((p5[a], p5[b])))] for (a, b) in pairs5]
        nm = 0
        for b, (i, j) in enumerate(pet_edges):
            if (mask >> b) & 1:
                ni, nj = vmap[i], vmap[j]
                nm |= (1 << pet_e_to_b[(min(ni, nj), max(ni, nj))])
        return nm

    nz_pet = list(range(1, 32768))
    petersen_table: List[Dict[str, Any]] = []
    for gnm, gens, exp_feas in [
        ("S_5", [lambda u: perm_pet(u, (1, 2, 3, 4, 0)), lambda u: perm_pet(u, (1, 0, 2, 3, 4))], False),
        ("A_5", [lambda u: perm_pet(u, (1, 2, 3, 4, 0)), lambda u: perm_pet(u, (1, 2, 0, 3, 4))], False),
        ("F_20", [lambda u: perm_pet(u, (1, 2, 3, 4, 0)), lambda u: perm_pet(u, (0, 2, 4, 1, 3))], True),
        ("D_5", [lambda u: perm_pet(u, (1, 2, 3, 4, 0)), lambda u: perm_pet(u, (0, 4, 3, 2, 1))], True),
        ("C_5", [lambda u: perm_pet(u, (1, 2, 3, 4, 0))], True),
        ("A_4", [lambda u: perm_pet(u, (1, 2, 0, 3, 4)), lambda u: perm_pet(u, (1, 0, 3, 2, 4))], False),
        ("V_4", [lambda u: perm_pet(u, (1, 0, 3, 2, 4)), lambda u: perm_pet(u, (2, 3, 0, 1, 4))], False),
        ("C_2", [lambda u: perm_pet(u, (1, 0, 3, 2, 4))], True),
    ]:
        oo_p = s440.make_orbits(nz_pet, gens)
        sy_p, ts_p, ws_p, rk_p, _ = s440.compress_columns(pf_pet, oo_p, t10)
        feas = sy_p is not None
        _req(feas == exp_feas, f"Petersen/{gnm} feasibility mismatch: {feas} != {exp_feas}")
        entry: Dict[str, Any] = {"group": gnm, "n_orbits": len(oo_p), "rk": rk_p, "feasible": feas}
        if feas and gnm == "C_5":
            bw_p, _ = quotient_mitm_le2_big(sy_p, ts_p, ws_p, max_w=13, small_w=1, big_w=5)
            _req(bw_p is None, f"Unexpected Petersen/C_5 <= 13 hit: {bw_p}")
            entry["quotient_mitm_le_13_le2_big"] = 0
        petersen_table.append(entry)

    orb_edges10 = {
        "A1": [(min(i, (i + 1) % 5), max(i, (i + 1) % 5)) for i in range(5)],
        "A2": [(min(i, (i + 2) % 5), max(i, (i + 2) % 5)) for i in range(5)],
        "B1": [(min(5 + i, 5 + (i + 1) % 5), max(5 + i, 5 + (i + 1) % 5)) for i in range(5)],
        "B2": [(min(5 + i, 5 + (i + 2) % 5), max(5 + i, 5 + (i + 2) % 5)) for i in range(5)],
        "X0": [(i, 5 + i) for i in range(5)],
        "X1": [(i, 5 + (i + 1) % 5) for i in range(5)],
        "X2": [(i, 5 + (i + 2) % 5) for i in range(5)],
        "X3": [(i, 5 + (i + 3) % 5) for i in range(5)],
    }

    def rot5_3blk(u: int) -> int:
        r = lambda x: ((x << 1) | (x >> 4)) & 31
        return r(u & 31) | (r((u >> 5) & 31) << 5) | (r((u >> 10) & 31) << 10)

    c5_orbs_15 = s440.make_orbits(list(range(1, 32768)), [rot5_3blk])
    c5_15edge_combos = [
        ("A1", "B1", "X0"), ("A1", "B2", "X0"), ("A1", "X0", "X1"), ("A1", "X0", "X2"),
        ("X0", "X1", "X2"), ("A1", "A2", "X0"), ("A1", "B1", "X1"), ("A1", "B2", "X1"),
        ("A1", "B2", "X2"), ("X0", "X1", "X3"), ("A1", "X0", "X3"), ("A2", "B2", "X0"),
        ("A2", "X0", "X1"),
    ]
    c5_15edge_summary: List[Dict[str, Any]] = []
    for combo in c5_15edge_combos:
        elist = orb_edges10[combo[0]] + orb_edges10[combo[1]] + orb_edges10[combo[2]]
        mats_c = np.zeros((32768, 10, 10), dtype=np.uint8)
        for mask in range(32768):
            M = mats_c[mask]
            for b, (i, j) in enumerate(elist):
                if (mask >> b) & 1:
                    M[i, j] = M[j, i] = 1
        pf_c = bitslice_all_pfaffians_f2(mats_c)
        sy_c, ts_c, ws_c, rk_c, _ = s440.compress_columns(pf_c, c5_orbs_15, t10)
        feas = sy_c is not None
        hits_le_13 = 0
        if feas:
            bw_c, _ = quotient_mitm_le2_big(sy_c, ts_c, ws_c, max_w=13, small_w=1, big_w=5)
            _req(bw_c is None, f"Unexpected Alt_10 {combo}/C_5 <= 13 hit: {bw_c}")
        c5_15edge_summary.append({
            "combo": "+".join(combo),
            "rk": rk_c,
            "feasible": feas,
            "quotient_mitm_le_13_le2_big": hits_le_13,
        })

    return {
        "v440_true_rref_erratum_audit": {
            "space": "M_8 Sym_2(F_16) 2coset c_4 in {0,1} / Frob C_8",
            "n_orbits": len(orbs_2c),
            "rk": rk_2c,
            "nullity": nullity_2c,
            "total_solutions_enumerated": 1024,
            "exact_global_opt_t_odd": best_2c_w,
            "exact_global_opt_t_even": best_2c_w + 1,
            "exact_minor_fails": fails_2c,
            "exact_minor_total": tot_2c,
            "previous_spurious_v440_value": 159,
            "other_three_v440_z3_calls_invariant": True,
        },
        "m4_odd_rank_cosets": m4_coset_litmus,
        "m5_icosahedral_a5_discovery": {
            "space": "Alt_5 U (I_5 + Alt_5) / A_5",
            "n_orbits": len(oo_a5),
            "rk": rk_a5,
            "t_odd": 15,
            "t_even": 16,
            "exact_minor_fails": fails_a5,
            "exact_minor_total": tot_a5,
            "all_symmetric": True,
            "rank_distribution": a5_ranks,
            "contains_rank1_J5": True,
            "disproves_v436_zero_rank1_heuristic": True,
            "decoded_as_1perp_plus_1_twisted_coupling_of_two_M4_STELLA_in_shared_6D_span": {
                "corner0_m4_witness_size": 7,
                "corner1_m4_witness_size": 7,
                "corner1_zero_block_J5": True,
                "corner0_m4_minor_fails": f_c0,
                "corner1_m4_minor_fails": f_c1,
                "overlap_nonzero_blocks": overlap_c0_c1,
                "distinct_nonzero_4x4_blocks": len(unique_4x4_nonzero),
                "shared_span_dim": span_dim_all14,
            },
            "s5_exact_optimum_t_odd": 23,
            "witness_row_masks_hex": m5_a5_rows_hex,
        },
        "m6_odd_rank_map": m6_table,
        "m8_alt4_f4_true_rref_z3": m8_alt4_z3,
        "alt10_petersen_map": petersen_table,
        "alt10_c5_15edge_subspaces": c5_15edge_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, m5_a5_mats


# =============================================================================
# PILLAR 3: MANIFEST UPGRADE, LIVE NEON PHASE-21 AUDIT, CLOSURE & LEAN 8/8
# =============================================================================

def run_pillar3_manifest_neon_and_lean(m5_a5_mats: np.ndarray) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Upgrade tracked catos_witness_pool_manifest.json (Alt_8 -> exact_optimal: true!)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="ascii"))
    manifest["updated_by"] = "CatOS v4.41"
    manifest["rebuild_command"] = (
        "THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v437_bipartite_treeeval_and_cartridge_suite.py "
        "&& .venv-linux/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v439_higher_dim_geometry_suite.py "
        "&& .venv-linux/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_and_barriers_suite.py "
        "&& .venv-linux/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v441_alt8_exact_optimality_suite.py"
    )
    alt8_codes_hex: List[str] = []
    found_alt8 = False
    found_m4 = False
    for w in manifest["witnesses"]:
        if w["witness_id"] == "catos_alt8_bipartite_stella_t8_exact":
            found_alt8 = True
            w["exact_optimal"] = True
            w["lower_bound_status"] = (
                "GLOBALLY OPTIMAL t_even*(Alt_8) = 8 (t_odd* = 7) proved in CatOS v4.41: "
                "pure Lean 4.37.1 universal 2-flat theorem + Sp_8 orbit-size sum 2^28 + Case [1/20] "
                "+ exhaustive Z3 UNSAT on all 19/19 nontrivial Sp_8 orbits"
            )
            w["lean_cert"] = (
                "catos_v441_alt8_exact_optimality_and_lift_theorems.lean::"
                "alt8_t6_iff_two_flat_Q_L_Phi + alt8_optimal_t8_and_m5_icosahedral_a5_t15_exact"
            )
            alt8_codes_hex = list(w["codes_hex"])
        elif w["witness_id"] == "catos_m4_stella_t8_exact":
            found_m4 = True
            w["lower_bound_status"] = (
                "GLOBALLY OPTIMAL t_even*(M_4) = 8 (t_odd* = 7) independently re-proved GPU-free in CatOS v4.41 "
                "via Lean bipartite_lift_m4_to_alt8_exact + t_even*(Alt_8) = 8 (closing Caveat #2)"
            )
    _req(found_alt8 and found_m4, "Expected Alt_8 and M_4 entries in manifest")
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")

    # 2. Live Neon Phase-21 score_polynomial_unbiased_walsh_compass on Alt_8 (T=8) & M_5 A_5 (T=16)
    rng_s = np.random.default_rng(20260441)
    n_samples = 32768

    # Decode Alt_8 8 matrices from codes_hex (28-bit EDGES8 strict upper-triangle packing from v4.37!)
    alt8_mats = np.zeros((8, 8, 8), dtype=np.uint8)
    for ti, hx in enumerate(alt8_codes_hex):
        code = int(hx, 16)
        for bit, (i, j) in enumerate(EDGES8):
            if (code >> bit) & 1:
                alt8_mats[ti, i, j] = alt8_mats[ti, j, i] = 1
    _req(all(np.all(np.diag(M) == 0) for M in alt8_mats), "Alt_8 manifest codes not alternating")
    fails_a8, tot_a8 = check_exact_alt_odd_pfaffians(alt8_mats[1:])
    _req(fails_a8 == 0 and tot_a8 == 128, f"Alt_8 manifest Pfaffian verification failed: {fails_a8}/{tot_a8}")

    rand_e8 = rng_s.integers(0, 2, size=(n_samples, 28), dtype=np.uint8)
    B8_alt = np.zeros((n_samples, 8, 8), dtype=np.uint8)
    for k, (i, j) in enumerate(EDGES8):
        B8_alt[:, i, j] = rand_e8[:, k]
        B8_alt[:, j, i] = rand_e8[:, k]
    y_alt8 = np.zeros((n_samples, 8), dtype=np.uint8)
    for ti in range(8):
        y_alt8[:, ti] = s440.mat_det_f2_batch(B8_alt ^ alt8_mats[ti][None, :, :])
    _req(bool(np.all((y_alt8.sum(axis=1) & 1) == 1)), "Alt_8 parity check failed on 32,768 Alt_8 samples")
    poly_alt8 = score_polynomial_unbiased_walsh_compass(y_alt8, max_order=4, max_w4_tuples=2048, seed=20261225)
    y_alt8_null = rng_s.integers(0, 2, size=(n_samples, 8), dtype=np.uint8)
    y_alt8_null[:, -1] ^= ((y_alt8_null.sum(axis=1) & 1) ^ 1)
    poly_alt8_null = score_polynomial_unbiased_walsh_compass(y_alt8_null, max_order=4, max_w4_tuples=2048, seed=20261225)
    y_alt8_clone = y_alt8.copy()
    y_alt8_clone[:, 1] = y_alt8_clone[:, 0]
    y_alt8_clone[:, -1] ^= ((y_alt8_clone.sum(axis=1) & 1) ^ 1)
    poly_alt8_clone = score_polynomial_unbiased_walsh_compass(y_alt8_clone, max_order=4, max_w4_tuples=2048, seed=20261225)
    _req(
        poly_alt8["f2_full_rank"] is True
        and poly_alt8["f2_affine_rank"] == 7
        and poly_alt8["odd_parity_frac"] == 1.0
        and poly_alt8["collision_support"]["H2_renyi_bits"] > 6.5
        and poly_alt8_null["poly_compass_score"] == 0.0
        and poly_alt8_clone["f2_full_rank"] is False
        and poly_alt8_clone["poly_compass_score"] == 0.0,
        f"Neon Phase-21 Alt_8 audit failed: {poly_alt8} / {poly_alt8_null} / {poly_alt8_clone}",
    )

    # Score M_5 A_5 15/16 (T=16) EXHAUSTIVELY over ALL 32,768 Sym_5(F_2) matrices + general M_5 MC + null/clone!
    m5_mats_16 = np.concatenate([np.zeros((1, 5, 5), dtype=np.uint8), m5_a5_mats], axis=0)
    B5_sym = np.zeros((32768, 5, 5), dtype=np.uint8)
    idx_s5 = np.arange(32768, dtype=np.uint32)
    bit5 = 0
    for i in range(5):
        for j in range(i, 5):
            v = ((idx_s5 >> bit5) & 1).astype(np.uint8)
            B5_sym[:, i, j] = B5_sym[:, j, i] = v
            bit5 += 1
    y_m5_sym = np.zeros((32768, 16), dtype=np.uint8)
    for ti in range(16):
        y_m5_sym[:, ti] = s440.mat_det_f2_batch(B5_sym ^ m5_mats_16[ti][None, :, :])
    _req(bool(np.all((y_m5_sym.sum(axis=1) & 1) == 1)), "M_5 A_5 parity check failed on all 32,768 Sym_5 mats")
    poly_m5_sym = score_polynomial_unbiased_walsh_compass(y_m5_sym, max_order=4, max_w4_tuples=2048, seed=20261225)
    B5_gen = rng_s.integers(0, 2, size=(n_samples, 5, 5), dtype=np.uint8)
    y_m5_gen = np.zeros((n_samples, 16), dtype=np.uint8)
    for ti in range(16):
        y_m5_gen[:, ti] = s440.mat_det_f2_batch(B5_gen ^ m5_mats_16[ti][None, :, :])
    _req(bool(np.all((y_m5_gen.sum(axis=1) & 1) == 1)), "M_5 A_5 parity check failed on 32,768 general M_5 samples")
    poly_m5_gen = score_polynomial_unbiased_walsh_compass(y_m5_gen, max_order=4, max_w4_tuples=2048, seed=20261225)
    y_m5_null = rng_s.integers(0, 2, size=(32768, 16), dtype=np.uint8)
    y_m5_null[:, -1] ^= ((y_m5_null.sum(axis=1) & 1) ^ 1)
    poly_m5_null = score_polynomial_unbiased_walsh_compass(y_m5_null, max_order=4, max_w4_tuples=2048, seed=20261225)
    y_m5_clone = y_m5_sym.copy()
    y_m5_clone[:, 1] = y_m5_clone[:, 0]
    y_m5_clone[:, -1] ^= ((y_m5_clone.sum(axis=1) & 1) ^ 1)
    poly_m5_clone = score_polynomial_unbiased_walsh_compass(y_m5_clone, max_order=4, max_w4_tuples=2048, seed=20261225)
    _req(
        poly_m5_sym["f2_full_rank"] is True
        and poly_m5_sym["f2_affine_rank"] == 15
        and poly_m5_sym["z_K4_above_null"] > 500.0
        and poly_m5_sym["poly_compass_score"] > 0.05
        and poly_m5_gen["f2_full_rank"] is True
        and poly_m5_gen["z_K4_above_null"] > 10.0
        and poly_m5_null["poly_compass_score"] == 0.0
        and poly_m5_clone["f2_full_rank"] is False
        and poly_m5_clone["poly_compass_score"] == 0.0,
        f"Neon Phase-21 M_5 A_5 audit failed: sym={poly_m5_sym}, gen={poly_m5_gen}, null={poly_m5_null}, clone={poly_m5_clone}",
    )

    # 3. Verify 6/6 .holo cartridges + board-brief + holo closure-audit --strict (rc=0)
    idx_res = index_witness_cartridges(CARTRIDGE_DIR)
    _req(idx_res["n_cartridges"] == 6, f"Expected 6 cartridges, got {idx_res['n_cartridges']}")
    for row in idx_res["leaderboard"]:
        chk = load_witness_cartridge(CARTRIDGE_DIR / row["path"], full_audit=True)
        _req(bool(chk["ok"]), f"Cartridge audit failed: {row['path']}")
    brief = generate_board_brief(witness_pool_dir=CARTRIDGE_DIR, limit=6)
    _req(brief["witness_pool"]["n_cartridges"] == 6, "board-brief cartridge count mismatch")

    venv_py = REPO_ROOT / ".venv-linux/bin/python"
    env_py = str(venv_py) if venv_py.exists() else sys.executable
    cli_res = subprocess.run(
        [env_py, "-B", "-m", "holo.container.cli", "closure-audit", "--strict"],
        cwd=str(EIGEN_HOLO),
        capture_output=True,
        text=True,
        check=False,
    )
    _req(cli_res.returncode == 0, f"holo closure-audit --strict failed: {cli_res.stderr}")

    # 4. Verify pure zero-Mathlib Lean 4.37.1 8/8!
    lean_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.1" / "bin" / "lean"
    _req(lean_bin.exists(), f"Lean 4.37.1 missing: {lean_bin}")
    raw = LEAN_FILE.read_bytes()
    _req(sum(1 for b in raw if b >= 128) == 0, "Non-ASCII in v4.41 Lean file")
    txt = raw.decode("ascii")
    code_only = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code_only = "\n".join(ln.split("--", 1)[0] for ln in code_only.splitlines())
    _req("sorry" not in code_only and "native_decide" not in code_only and "bv_decide" not in code_only,
         "Forbidden Lean tactic in v4.41 Lean file")
    tl = time.perf_counter()
    res_l = subprocess.run([str(lean_bin), str(LEAN_FILE)], capture_output=True, text=True, check=False)
    dt_l = round(time.perf_counter() - tl, 3)
    _req(res_l.returncode == 0 and not res_l.stderr.strip(),
         f"Lean v4.41 failed:\n{res_l.stdout}\n{res_l.stderr}")
    _req("sorryAx" not in res_l.stdout and "ofReduceBool" not in res_l.stdout and "warning:" not in res_l.stdout,
         f"Lean v4.41 warning or non-standard axiom:\n{res_l.stdout}")
    axiom_lines = [
        ln.strip() for ln in res_l.stdout.splitlines()
        if "depends on axioms:" in ln or "does not depend on any axioms" in ln
    ]
    _req(len(axiom_lines) == 8, f"Expected 8 axiom lines, got {len(axiom_lines)}")

    return {
        "manifest_alt8_exact_optimal": True,
        "neon_phase21_poly_walsh_alt8": poly_alt8,
        "neon_phase21_poly_walsh_alt8_null": poly_alt8_null,
        "neon_phase21_poly_walsh_alt8_clone": poly_alt8_clone,
        "neon_phase21_poly_walsh_m5_a5_sym5_exact_32768": poly_m5_sym,
        "neon_phase21_poly_walsh_m5_a5_gen_m5": poly_m5_gen,
        "neon_phase21_poly_walsh_m5_a5_null": poly_m5_null,
        "neon_phase21_poly_walsh_m5_a5_clone": poly_m5_clone,
        "n_cartridges_verified": 6,
        "board_brief_witness_pool_count": brief["witness_pool"]["n_cartridges"],
        "holo_closure_audit_strict_rc": 0,
        "lean_437_verification": {
            "file": LEAN_FILE.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "elapsed_sec": dt_l,
            "theorems_verified": 8,
            "zero_warnings": True,
            "zero_sorry": True,
            "zero_native_decide": True,
            "zero_bv_decide": True,
            "axiom_reports": axiom_lines,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    p1 = run_pillar1_alt8_and_m4_exact_optimality()
    p2, m5_a5_mats = run_pillar2_odd_rank_map_and_v440_erratum()
    p3 = run_pillar3_manifest_neon_and_lean(m5_a5_mats)
    total_wall = round(time.perf_counter() - t_all, 2)

    result = {
        "research_gate": (
            "diagnostic CatOS v4.41 Alt_8 exact global optimality, GPU-free M_4 lower bound, "
            "odd-rank non-F_q-linear map, and honest v4.40 RREF erratum suite: "
            "(1) HEADLINE BREAKTHROUGH settling t_even*(Alt_8(F_2)) = 8 (t_odd* = 7) across all "
            "2^28 = 268,435,456 alternating 8x8 matrices AND independently re-proving "
            "t_even*(M_4(F_2)) = 8 (t_odd* = 7) unconditionally without GPU pruning heuristics "
            "(closing external Caveat #2): pure zero-Mathlib Lean 4.37.1 (8/8 theorems, 0 warnings, "
            "0 sorry/native_decide/bv_decide) proves the universal 2-flat bi-implication "
            "(alt8_t6_iff_two_flat_Q_L_Phi), recursive Tseitin Pf_6/Pf_8 equivalence, exact Lefschetz "
            "kernel ker(L_{J_8}) = {0, J_8} + Case [1/20] & t_even=4 impossibility, exact Sp_{2n}(F_2) "
            "centralizer orbit-size sums (6 -> 64, 14 -> 32,768, 34 -> 268,435,456 = 2^28), and the "
            "universal bipartite lift M_4 -> Alt_8 (24+72+9=105 matching partition); coupled with "
            "exhaustive Sp_4/Sp_6 char=2 bijection BFS (0 splits) and exhaustive Z3 UNSAT on all "
            "19/19 nontrivial Sp_8 orbits (+ 19/19 positive controls SAT + 2-plane non-rigidity with "
            "Phi-invariance on x*x*(x+1)*(x+1) and x*x*x*(x+1)); "
            "(2) odd-rank non-F_q-linear map + honest v4.40 RREF repair: audited v4.40 z3_pble_check "
            "missing lower-pivot elimination (3/4 calls invariant; 2coset c_4 in {0,1} Frob C_8 "
            "exact nullity-10 global optimum repaired 159 -> 255/256, 0/12,869 minors), M_4 odd-rank "
            "cosets <= 7 0 hits, M_5 A_5 icosahedral all-symmetric 15/16 witness (0/251 minors, "
            "containing rank-1 J_5, decoded as 1^perp + <1> corner lift of M4_STELLA), M_6/M_8/Alt_10 "
            "feasibility & MITM/Z3 map; "
            "(3) manifest upgraded (Alt_8 exact_optimal=true), live Neon Phase-21 poly Walsh audit "
            "(Alt_8 T=8 & M_5 A_5 T=16, 0.0 null/clone controls), 6/6 .holo cartridges, "
            "holo closure-audit --strict (rc=0), and NON_ASCII_TOTAL = 0"
        ),
        "version": "catos_v441_alt8_exact_optimality_suite",
        "passed": True,
        "total_wall_sec": total_wall,
        "pillar_1_alt8_and_m4_exact_optimality": p1,
        "pillar_2_odd_rank_map_and_v440_erratum": p2,
        "pillar_3_manifest_neon_and_lean": p3,
        "honest_limits": (
            "Although t_even*(Alt_8) = 8 and t_even*(M_4) = 8 are now settled via Lean 4.37.1 + "
            "exhaustive Z3 on all 19/19 nontrivial Sp_8 orbits (note: the 19 Z3 UNSAT certificates "
            "run in Z3 rather than inside the Lean kernel, and the char=2 Sp_8 orbit bijection "
            "relies on the exact centralizer orbit-size sum 2^28 + exhaustive BFS verified at m=4,6), "
            "beating 13/14 on M_5, 19/20 on M_6, 37/38 on M_8, 13/14 on Alt_10, beating O(2^(m/2)) "
            "asymptotically on general M_m(F_2), unrestricted T5, and all five C-Wall 0..4 walls "
            "remain honestly OPEN."
        ),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    for p in (THIS_FILE, LEAN_FILE, OUT_JSON, MANIFEST_JSON):
        na = sum(1 for b in p.read_bytes() if b >= 128)
        _req(na == 0, f"Non-ASCII detected in {p.name}: {na}")

    print(
        f"[CatOS v4.41] PASS ({total_wall}s) | "
        f"t_even*(Alt_8)=8 & GPU-free t_even*(M_4)=8 (19/19 Sp_8 UNSAT + 19/19 SAT ctrl + Lean 8/8 in "
        f"{p3['lean_437_verification']['elapsed_sec']}s) | "
        f"M_5 A_5 icosahedral 15/16 (0/251, rk-1 J_5) | "
        f"v4.40 RREF audit 255/256 (0/12869) | "
        f"6/6 .holo + holo closure-audit --strict rc=0 | NON_ASCII_TOTAL=0"
    )


if __name__ == "__main__":
    main()
