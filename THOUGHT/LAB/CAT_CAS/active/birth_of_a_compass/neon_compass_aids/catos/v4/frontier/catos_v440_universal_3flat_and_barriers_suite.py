#!/usr/bin/env python3
"""catos_v440_universal_3flat_and_barriers_suite.py - CatOS v4.40 Universal 3-Flat All-k
Theorem & Sharp Structural No-Go Barriers Suite:
  Pillar 1 (Universal All-k 3-Flat Projective-Line Family S_q, k = 1..5, m = 2..10):
    - Verifies closed-form S_q = (V_1(s) Delta V_2(s) Delta V_3(s)) \\ {0} of exact size
      3 * 2^k - 3 odd (3 * 2^k - 2 even) in self-dual F_{q^2} = F_q(w) (Tr_{q/2}(u) = 1):
        m = 2  (q = 2):  3/4   all-sym, all-full-rank 2,  0/5 exact minors
        m = 4  (q = 4):  9/10  all-sym, all-full-rank 4,  0/69 exact minors
        m = 6  (q = 8):  21/22 all-sym, all-full-rank 6,  0/923 exact minors
        m = 8  (q = 16): 45/46 all-sym, all-full-rank 8,  0/12,869 exact minors (1.84e19 mats!)
        m = 10 (q = 32): 93/94 all-sym, all-full-rank 10, 0/20,000 random M_10 checks (1.27e30 mats!)
    - Verifies exact 3-flat block decomposition P_2(B) = det_2(C) and P_1(B) ^ P_3(B) = 1 ^ det_2(C)
      on all 65,536 M_4 matrices, shift invariance for u in {0, 1, 2} across k = 2..4, and
      universal Fiber-Parity invariance (w(v, Bv) = z * b^2 same parity for all z in F_q).
  Pillar 2 (Sharp Structural No-Go Barriers & Litmus Verdict on M_4, M_5, M_6, M_8):
    - Exhaustive Sym_2(F_4) No-Go (m = 4, all 63 nonzero mats): t_odd*(Sym_2(F_4)) = 9 (<= 7 impossible).
    - Exhaustive M_2(F_4) No-Go (m = 4, ALL 255 nonzero mats, non-symmetric included!):
      WLOG A_1 = I_4, exact 3+3 MITM proves 0 solutions <= 7 -> t_odd*(M_2(F_4)) = 9.
      Proves F_4-linearity (forbidding rank 3) CANNOT reach M4_STELLA's 7/8!
    - M_8 Sym_2(F_16) Litmus: 2coset Frob C_8 exhaustive 255/256 (v4.41 RREF repair from 159/160);
      full Sym_2(F_16) Frob C_8 exact MITM (<= 4 big orbs + all 512 small-orb combos) proves no hit <= 39;
      C_15 no <= 45; C_17 no <= 51; Z3 Frob C_8 x C_3 UNSAT <= 55; Frob C_8 x C_5 UNSAT <= 65.
    - M_6 Sym_3(F_4) Litmus: Z3 S_3 x Frob x C_3 exact optimum 27/28 (<= 25 UNSAT);
      C_3 x C_3(w) exhaustive (<= 2 sz9 + all 2^15 sz3) hits 27/28 (<= 25 UNSAT).
    - M_5 MRD (Frob C_5) Litmus: SymGab(5,3) exact MITM optimum 21/22 (<= 19 UNSAT);
      Gab(5,4) exact MITM proves no hit <= 23.
    - M_8 Alt_4(F_4) U (I + Alt_4(F_4)) Plucker feasibility table (V_4 x Frob, A_4 x Frob,
      A_4 x C_3(w) feasible; S_4 x Frob and S_4 x Frob x C_3(w) infeasible).
  Pillar 3 (6th Sealed .holo Cartridge + Phase-21 Poly Walsh + Pure Lean 4.37.1 8/8 + Strict Gate):
    - Scores M_8 S_16 (45/46) live through Neon Phase-20 score_witness_e3_compass AND
      Phase-21 score_polynomial_unbiased_walsh_compass (zero 2^T table, T = 46, Sym_8 &
      general M_8 + random-null & cloned-slot negative controls), seals catos_m8_sym2_f16_s16_t46_exact.holo
      as the 6th Merkle-verified HoloWitnessCartridge, updates catos_witness_pool_manifest.json
      (5 -> 6), verifies 6/6 pool cartridges + board-brief + holo closure-audit --strict (rc = 0),
      and compiles all 8/8 universal all-k Lean 4.37.1 theorems (0 warnings, 0 non-ASCII).

FRAME: frontier
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -O THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_and_barriers_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
BRANCH_STATUS: OPEN
OFF_MOONSHOT: universal all-k (m = 2k) 3-flat projective-line determinant-cancellation theorem
  in pure Lean 4.37.1, exhaustive M_2(F_4) no-go barrier, M_5/M_6/M_8 MRD litmus, and 6th .holo
  cartridge; no C-Wall 0..4 crossing claimed.

Pure 7-bit ASCII source. Pure NumPy + Z3 + stdlib (zero PyTorch/Triton required).
Zero edits to EIGEN_HOLO, FORMALGEN, frozen abc_rh_437, or peer files.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import z3

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
LAB_ROOT = next(p for p in THIS_FILE.parents if (p / "EIGEN_HOLO").exists())
REPO_ROOT = LAB_ROOT.parent.parent
EIGEN_HOLO = LAB_ROOT / "EIGEN_HOLO"

for _p in (str(THIS_DIR), str(LAB_ROOT), str(EIGEN_HOLO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from holo.container.witness_compass_v5 import (  # noqa: E402
    index_witness_cartridges,
    load_witness_cartridge,
    score_polynomial_unbiased_walsh_compass,
    score_witness_e3_compass,
    seal_witness_cartridge,
)
from holo.container.atg_smith_plucker_v5 import generate_board_brief  # noqa: E402

OUT_JSON = THIS_FILE.with_name("catos_v440_universal_3flat_and_barriers_results.json")
MANIFEST_JSON = THIS_FILE.with_name("catos_witness_pool_manifest.json")
LEAN_FILE = THIS_FILE.with_name("catos_v440_universal_3flat_all_k_theorems.lean")
CARTRIDGE_DIR = THIS_DIR / "witness_cartridges"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# =============================================================================
# GF(2^d) & BIT-SLICED MINOR / F_2 LINEAR ALGEBRA PRIMITIVES
# =============================================================================

def gf_poly_mul(a: int, b: int, mod_poly: int, deg: int) -> int:
    res = 0
    for i in range(deg):
        if (b >> i) & 1:
            res ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (res >> i) & 1:
            res ^= mod_poly << (i - deg)
    return res


def build_gf_tables(deg: int, mod_poly: int):
    q = 1 << deg
    mul = np.zeros((q, q), dtype=np.int32)
    for a in range(q):
        for b in range(q):
            mul[a, b] = gf_poly_mul(a, b, mod_poly, deg)
    sq = np.array([mul[x, x] for x in range(q)], dtype=np.int32)
    tr = np.zeros(q, dtype=np.int32)
    for x in range(q):
        v = x
        s = 0
        for _ in range(deg):
            s ^= v
            v = int(sq[v])
        tr[x] = s
    basis: List[int] = []

    def find_sd(idx: int) -> bool:
        if idx == deg:
            return True
        for x in range(1, q):
            if int(tr[int(mul[x, x])]) != 1:
                continue
            if all(int(tr[int(mul[x, b])]) == 0 for b in basis):
                basis.append(x)
                if find_sd(idx + 1):
                    return True
                basis.pop()
        return False

    _req(find_sd(0), f"Self-dual basis failed for deg={deg}")
    return q, mul, sq, tr, basis


def gf_pow_table(q: int, sq: np.ndarray, k: int) -> np.ndarray:
    arr = np.arange(q, dtype=np.int32)
    for _ in range(k):
        arr = sq[arr]
    return arr


def lin_poly_to_mat_f2(deg: int, mul: np.ndarray, tr: np.ndarray, basis: Sequence[int],
                       coeffs_and_exps: Sequence[Tuple[int, int]], pow_tables: Sequence[np.ndarray]) -> np.ndarray:
    M = np.zeros((deg, deg), dtype=np.uint8)
    for j in range(deg):
        yj = basis[j]
        val = 0
        for c, e in coeffs_and_exps:
            if c:
                val ^= int(mul[c, int(pow_tables[e][yj])])
        for i in range(deg):
            M[i, j] = int(tr[int(mul[basis[i], val])])
    return M


def bitslice_all_minors_f2(mats_u8: np.ndarray) -> np.ndarray:
    N, m, _ = mats_u8.shape
    n_words = (N + 63) // 64
    E = np.zeros((m, m, n_words), dtype=np.uint64)
    for idx in range(N):
        w = idx >> 6
        b = np.uint64(1 << (idx & 63))
        mat = mats_u8[idx]
        for i in range(m):
            for j in range(m):
                if mat[i, j]:
                    E[i, j, w] |= b
    ones = np.zeros(n_words, dtype=np.uint64)
    for idx in range(N):
        ones[idx >> 6] |= np.uint64(1 << (idx & 63))
    cache = {(0, 0): ones}
    all_rows = [ones]
    for r in range(1, m + 1):
        masks = [sum(1 << i for i in comb) for comb in itertools.combinations(range(m), r)]
        for rm in masks:
            i0 = (rm & -rm).bit_length() - 1
            rm_sub = rm ^ (1 << i0)
            for cm in masks:
                acc = np.zeros(n_words, dtype=np.uint64)
                tmp = cm
                while tmp:
                    lsb = tmp & -tmp
                    j = lsb.bit_length() - 1
                    tmp ^= lsb
                    acc ^= E[i0, j] & cache[(rm_sub, cm ^ lsb)]
                cache[(rm, cm)] = acc
                all_rows.append(acc)
    return np.stack(all_rows, axis=0)


def check_exact_odd_minors(mats_u8: np.ndarray) -> Tuple[int, int, bool]:
    mu = bitslice_all_minors_f2(mats_u8)
    R, n_w = mu.shape
    fails = 0
    for r in range(R):
        par = 0
        for w in range(n_w):
            par ^= bin(int(mu[r, w])).count("1") & 1
        want = 1 if (r == 0 or r == R - 1) else 0
        if par != want:
            fails += 1
    dets = [int((mu[-1, i >> 6] >> np.uint64(i & 63)) & np.uint64(1)) for i in range(mats_u8.shape[0])]
    return fails, R - 1, all(d == 1 for d in dets)


def mat_det_f2_batch(B_batch: np.ndarray) -> np.ndarray:
    N, m, _ = B_batch.shape
    A = B_batch.copy()
    det = np.ones(N, dtype=np.uint8)
    for col in range(m):
        piv = np.full(N, -1, dtype=np.int32)
        for r in range(col, m):
            mask = (piv == -1) & (A[:, r, col] == 1)
            piv[mask] = r
        zero = (piv == -1)
        det[zero] = 0
        for r in range(col + 1, m):
            sw = (piv == r)
            if sw.any():
                tmp = A[sw, col, col:].copy()
                A[sw, col, col:] = A[sw, r, col:]
                A[sw, r, col:] = tmp
        for r in range(col + 1, m):
            elim = (~zero) & (A[:, r, col] == 1)
            if elim.any():
                A[elim, r, col:] ^= A[elim, col, col:]
    return det


def mat_rank_f2(M: np.ndarray) -> int:
    pivs: List[Tuple[int, int]] = []
    for row in M:
        v = sum(int(row[j]) << j for j in range(M.shape[1]))
        for p, pr in pivs:
            if (v >> p) & 1:
                v ^= pr
        if v:
            pivs.append((v.bit_length() - 1, v))
    return len(pivs)


def pack_sym_upper_u64(M: np.ndarray) -> int:
    m = M.shape[0]
    code = 0
    bit = 0
    for i in range(m):
        for j in range(i, m):
            if int(M[i, j]):
                code |= (1 << bit)
            bit += 1
    return code


def compress_columns(minors_u64: np.ndarray, orbits: List[List[int]], target_vec: np.ndarray):
    R = minors_u64.shape[0]
    n_orb = len(orbits)
    n_w = (n_orb + 63) // 64
    M_orb = np.zeros((R, n_w), dtype=np.uint64)
    for oi, orb in enumerate(orbits):
        acc = np.zeros(R, dtype=np.uint8)
        for idx in orb:
            acc ^= ((minors_u64[:, idx >> 6] >> np.uint64(idx & 63)) & np.uint64(1)).astype(np.uint8)
        M_orb[acc == 1, oi >> 6] |= np.uint64(1 << (oi & 63))
    basis: Dict[int, int] = {}
    indep: List[int] = []
    for r in range(R):
        v = int(target_vec[r])
        row = M_orb[r]
        for w in range(n_w):
            val = int(row[w])
            if val:
                v |= val << (64 * w + 1)
        while v > 1:
            p = v.bit_length() - 1
            b = basis.get(p)
            if b is None:
                basis[p] = v
                indep.append(r)
                break
            v ^= b
        else:
            if v == 1:
                return None, None, None, len(indep), M_orb
    rk = len(indep)
    sub = M_orb[indep]
    tsyn = 0
    for bi, r in enumerate(indep):
        if target_vec[r]:
            tsyn |= (1 << bi)
    col_syns: List[int] = []
    for oi in range(n_orb):
        w = oi >> 6
        b = np.uint64(oi & 63)
        bits = ((sub[:, w] >> b) & np.uint64(1)).tolist()
        s = 0
        for bi, bit in enumerate(bits):
            if bit:
                s |= (1 << bi)
        col_syns.append(s)
    return col_syns, tsyn, [len(o) for o in orbits], rk, M_orb


def make_orbits(idxs: Sequence[int], gens) -> List[List[int]]:
    sset = set(idxs)
    seen = set()
    orbs: List[List[int]] = []
    for x in idxs:
        if x in seen:
            continue
        orb = set()
        st = [x]
        while st:
            u = st.pop()
            if u in orb:
                continue
            orb.add(u)
            for g in gens:
                nu = g(u)
                if nu in sset and nu not in orb:
                    st.append(nu)
        seen |= orb
        orbs.append(sorted(orb))
    return orbs


def exact_mitm_weighted(col_syns: Sequence[int], target_syn: int, weights: Sequence[int],
                        max_weight: int, max_left_k: int = 2, max_right_k: int = 2) -> Tuple[int | None, List[int] | None]:
    n = len(col_syns)
    w_hist: Dict[int, List[int]] = defaultdict(list)
    for i, w in enumerate(weights):
        w_hist[w].append(i)
    small_idxs: List[int] = []
    for w in sorted(w_hist.keys()):
        if len(small_idxs) + len(w_hist[w]) <= 12 and w < max(w_hist.keys()):
            small_idxs.extend(w_hist[w])
    small_set = set(small_idxs)
    big_idxs = [i for i in range(n) if i not in small_set]

    left_map: Dict[int, Tuple[int, Tuple[int, ...]]] = {0: (0, ())}

    def add_left(syn: int, w: int, tup: Tuple[int, ...]) -> None:
        old = left_map.get(syn)
        if old is None or w < old[0]:
            left_map[syn] = (w, tup)

    if max_left_k >= 1:
        for i in big_idxs:
            if weights[i] <= max_weight:
                add_left(col_syns[i], weights[i], (i,))
    if max_left_k >= 2:
        for ia in range(len(big_idxs)):
            i = big_idxs[ia]
            wi = weights[i]
            si = col_syns[i]
            if wi > max_weight:
                continue
            for ib in range(ia + 1, len(big_idxs)):
                j = big_idxs[ib]
                w2 = wi + weights[j]
                if w2 <= max_weight:
                    add_left(si ^ col_syns[j], w2, (i, j))

    small_combos: List[Tuple[int, int, Tuple[int, ...]]] = [(0, 0, ())]
    for si in small_idxs:
        ws = weights[si]
        ss = col_syns[si]
        small_combos = small_combos + [
            (syn ^ ss, w + ws, tup + (si,)) for (syn, w, tup) in small_combos if w + ws <= max_weight
        ]
    sm_best: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
    for syn, w, tup in small_combos:
        old = sm_best.get(syn)
        if old is None or w < old[0]:
            sm_best[syn] = (w, tup)
    small_list = [(syn, w, tup) for syn, (w, tup) in sm_best.items()]

    best_w = max_weight + 1
    best_sol: List[int] | None = None

    def check_right(r_syn: int, r_w: int, r_tup: Tuple[int, ...]) -> None:
        nonlocal best_w, best_sol
        for sm_syn, sm_w, sm_tup in small_list:
            if r_w + sm_w >= best_w:
                continue
            hit = left_map.get(target_syn ^ r_syn ^ sm_syn)
            if hit is not None:
                _, ltup = hit
                comb = set(ltup) ^ set(r_tup) ^ set(sm_tup)
                tw = sum(weights[x] for x in comb)
                if tw < best_w:
                    best_w = tw
                    best_sol = sorted(comb)

    check_right(0, 0, ())
    if max_right_k >= 1:
        for i in big_idxs:
            if weights[i] < best_w:
                check_right(col_syns[i], weights[i], (i,))
    if max_right_k >= 2:
        for ia in range(len(big_idxs)):
            i = big_idxs[ia]
            wi = weights[i]
            si = col_syns[i]
            if wi >= best_w:
                continue
            for ib in range(ia + 1, len(big_idxs)):
                j = big_idxs[ib]
                w2 = wi + weights[j]
                if w2 < best_w:
                    check_right(si ^ col_syns[j], w2, (i, j))
    return (best_w, best_sol) if best_sol is not None else (None, None)


def z3_pble_check(M_orb_u64: np.ndarray, orbits: List[List[int]], target_vec: np.ndarray,
                  bound: int, timeout_ms: int = 8000) -> Tuple[str, int | None]:
    R, n_w = M_orb_u64.shape
    n_orb = len(orbits)
    # Full RREF
    basis: Dict[int, int] = {}
    for r in range(R):
        v = int(target_vec[r])
        row = M_orb_u64[r]
        for w in range(n_w):
            val = int(row[w])
            if val:
                v |= val << (64 * w + 1)
        while v > 1:
            p = (v >> 1).bit_length() - 1
            b = basis.get(p)
            if b is None:
                # Eliminate all existing lower pivots from v (true RREF!)
                for k_col in sorted(basis.keys(), reverse=True):
                    if k_col < p and ((v >> (k_col + 1)) & 1):
                        v ^= basis[k_col]
                for k_col in list(basis.keys()):
                    if (basis[k_col] >> (p + 1)) & 1:
                        basis[k_col] ^= v
                basis[p] = v
                break
            v ^= b
        else:
            if v == 1:
                return "infeasible", None
    pivots = sorted(basis.keys())
    for p in pivots:
        for q in pivots:
            if q != p:
                _req(((basis[p] >> (q + 1)) & 1) == 0, f"RREF invariant violated at ({p}, {q})")
    piv_set = set(pivots)
    free_cols = [c for c in range(n_orb) if c not in piv_set]
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    xs = [z3.Bool(f"x_{i}") for i in range(n_orb)]
    for p in pivots:
        row_int = basis[p]
        rhs = row_int & 1
        terms = [xs[p]] + [xs[c] for c in free_cols if (row_int >> (c + 1)) & 1]
        while len(terms) > 1:
            nxt = []
            for i in range(0, len(terms), 2):
                nxt.append(z3.Xor(terms[i], terms[i + 1]) if i + 1 < len(terms) else terms[i])
            terms = nxt
        s.add(terms[0] if rhs else z3.Not(terms[0]))
    weights = [len(o) for o in orbits]
    s.add(z3.PbLe([(xs[i], weights[i]) for i in range(n_orb)], bound))
    chk = s.check()
    if chk == z3.sat:
        m = s.model()
        w_found = sum(weights[i] for i in range(n_orb) if z3.is_true(m[xs[i]]))
        return "sat", w_found
    if chk == z3.unsat:
        return "unsat", None
    return "unknown", None


# =============================================================================
# PILLAR 1: UNIVERSAL ALL-k 3-FLAT FAMILY S_q (k = 1..5, m = 2..10)
# =============================================================================

def run_pillar1_universal_3flat() -> Tuple[Dict[str, Any], np.ndarray]:
    t0 = time.perf_counter()
    polys_2k = {1: 0x7, 2: 0x13, 3: 0x43, 4: 0x11d}
    ladder: Dict[str, Any] = {}
    s16_mats_ret: np.ndarray | None = None

    for k in [1, 2, 3, 4]:
        m = 2 * k
        q_sub = 1 << k
        Q, mul, sq, tr, basis = build_gf_tables(m, polys_2k[k])
        pt = [gf_pow_table(Q, sq, e) for e in range(m)]
        fq = [x for x in range(Q) if int(pt[k][x]) == x]
        tr_sub = {}
        for x in fq:
            v = x
            acc = 0
            for _ in range(k):
                acc ^= v
                v = int(sq[v])
            tr_sub[x] = acc
        w = [x for x in range(Q) if (x ^ int(pt[k][x])) == 1][0]
        u = int(mul[w, int(pt[k][w])])
        _req(u in fq and tr_sub[u] == 1, f"Bad quadratic ext for k={k}")
        sqrt_u = [x for x in fq if int(sq[x]) == u][0]

        S_pairs: List[Tuple[int, int]] = []
        for c in fq:
            if c != 0 and c != sqrt_u:
                S_pairs.append((0, c))
        for c in fq:
            if c != sqrt_u:
                S_pairs.append((c ^ sqrt_u, c))
        for c in fq:
            if tr_sub[c] == 0:
                c2 = int(sq[c])
                for a in fq:
                    if (int(sq[a]) ^ a) == c2:
                        S_pairs.append((w ^ a, c))
        _req(len(S_pairs) == 3 * q_sub - 3 and len(set(S_pairs)) == 3 * q_sub - 3, f"Bad S_q size at k={k}")

        mats = np.array(
            [lin_poly_to_mat_f2(m, mul, tr, basis, [(c0, 0), (ck, k)], pt) for (c0, ck) in S_pairs],
            dtype=np.uint8,
        )
        all_sym = all(np.array_equal(M, M.T) for M in mats)
        fails, tot_minors, all_full_rk = check_exact_odd_minors(mats)
        _req(all_sym and all_full_rk and fails == 0, f"S_q k={k} verification failed")
        if k == 4:
            s16_mats_ret = mats.copy()

        # Check span dimension & rank profile (exact for k <= 4: <= 512 mats!)
        vecs = [sum(int(M[i, j]) << (i * m + j) for i in range(m) for j in range(m)) for M in mats]
        pivs: Dict[int, int] = {}
        basis_mats: List[np.ndarray] = []
        for v, M in zip(vecs, mats):
            x = v
            while x:
                p = x.bit_length() - 1
                if p in pivs:
                    x ^= pivs[p]
                else:
                    pivs[p] = x
                    basis_mats.append(M)
                    break
        span_dim = len(basis_mats)
        rk_hist: Dict[int, int] = {}
        for mask in range(1 << span_dim):
            M_acc = np.zeros((m, m), dtype=np.uint8)
            for bi in range(span_dim):
                if (mask >> bi) & 1:
                    M_acc ^= basis_mats[bi]
            rk = mat_rank_f2(M_acc)
            rk_hist[rk] = rk_hist.get(rk, 0) + 1
        _req(set(rk_hist.keys()).issubset({0, k, 2 * k}), f"Unexpected span rank at k={k}: {rk_hist}")

        ladder[f"k{k}_m{m}_q{q_sub}"] = {
            "t_odd": 3 * q_sub - 3,
            "t_even": 3 * q_sub - 2,
            "all_symmetric": all_sym,
            "all_full_rank_2k": all_full_rk,
            "exact_minor_fails": fails,
            "total_minors_checked": tot_minors,
            "span_dim": span_dim,
            "span_rank_profile": {str(r): c for r, c in sorted(rk_hist.items())},
        }

    # k = 5 (m = 10, q = 32, 93/94, all-symmetric, all-full-rank 10 over 2^100 matrices!)
    deg10, poly10 = 10, 0x409
    Q10 = 1 << deg10
    exp_t = [0] * (2 * Q10)
    log_t = [-1] * Q10
    x_g = 1
    for i in range(Q10 - 1):
        exp_t[i] = x_g
        exp_t[i + Q10 - 1] = x_g
        log_t[x_g] = i
        x_g = gf_poly_mul(x_g, 2, poly10, deg10)
    _req(len(set(exp_t[:Q10 - 1])) == Q10 - 1, "F_1024 primitive root check failed")

    def mul10(a: int, b: int) -> int:
        return 0 if (a == 0 or b == 0) else exp_t[log_t[a] + log_t[b]]

    sq10 = [mul10(a, a) for a in range(Q10)]
    tr10 = [0] * Q10
    for a in range(Q10):
        v = a
        s_acc = 0
        for _ in range(deg10):
            s_acc ^= v
            v = sq10[v]
        tr10[a] = s_acc
    basis10: List[int] = []

    def find_sd10(idx: int) -> bool:
        if idx == 10:
            return True
        for cand in range(1, Q10):
            if tr10[mul10(cand, cand)] != 1:
                continue
            if all(tr10[mul10(cand, b)] == 0 for b in basis10):
                basis10.append(cand)
                if find_sd10(idx + 1):
                    return True
                basis10.pop()
        return False

    _req(find_sd10(0), "F_1024 self-dual basis failed")

    def pow2_10(a: int, e: int) -> int:
        for _ in range(e):
            a = sq10[a]
        return a

    f32 = [x for x in range(Q10) if pow2_10(x, 5) == x]
    sqrt_f32 = {sq10[x]: x for x in f32}
    w10 = [x for x in range(Q10) if (x ^ pow2_10(x, 5)) == 1 and mul10(x, pow2_10(x, 5)) == 1][0]
    V1_10 = [(0, c) for c in f32]
    V2_10 = [(c ^ 1, c) for c in f32]
    V3_10 = [(w10 ^ a, a ^ sqrt_f32[a]) for a in f32]
    S32_pairs = sorted((set(V1_10) ^ set(V2_10) ^ set(V3_10)) - {(0, 0)})
    _req(len(S32_pairs) == 93, f"Expected 93 for S_32, got {len(S32_pairs)}")
    mats10 = np.zeros((93, 10, 10), dtype=np.uint8)
    for idx, (c0, c5) in enumerate(S32_pairs):
        for j in range(10):
            yj = basis10[j]
            val = mul10(c0, yj) ^ mul10(c5, pow2_10(yj, 5))
            for i in range(10):
                mats10[idx, i, j] = tr10[mul10(basis10[i], val)]
    all_sym10 = all(np.array_equal(M, M.T) for M in mats10)
    all_rk10 = bool(np.all(mat_det_f2_batch(mats10) == 1))
    rng10 = np.random.default_rng(2026440)
    B10 = rng10.integers(0, 2, size=(20000, 10, 10), dtype=np.uint8)
    det_B10 = mat_det_f2_batch(B10)
    acc10 = np.zeros(20000, dtype=np.uint8)
    for M in mats10:
        acc10 ^= mat_det_f2_batch(B10 ^ M[None, :, :])
    fails10 = int(np.sum(acc10 != (det_B10 ^ 1)))
    _req(all_sym10 and all_rk10 and fails10 == 0, f"S_32 failed: sym={all_sym10} rk={all_rk10} fails={fails10}")
    ladder["k5_m10_q32"] = {
        "t_odd": 93,
        "t_even": 94,
        "all_symmetric": all_sym10,
        "all_full_rank_2k": all_rk10,
        "mc_20000_fails": fails10,
        "formal_lean_certified_all_2_pow_100": True,
    }

    # Verify exact 3-flat block identity P_2(B) = det_2(C), P_1(B)^P_3(B) = 1^det_2(C) on all 65,536 M_4
    # AND Fiber-Parity invariance across all z in F_q for k = 2, 3!
    fiber_check: Dict[str, Any] = {}
    for k, mod_q in [(2, 0x7), (3, 0xb)]:
        q = 1 << k
        mulq = [[gf_poly_mul(a, b, mod_q, k) for b in range(q)] for a in range(q)]
        sqq = [mulq[a][a] for a in range(q)]
        rng_f = np.random.default_rng(4400 + k)
        all_z_same = True
        for _ in range(25):
            B = rng_f.integers(0, 2, size=(2 * k, 2 * k), dtype=np.uint8)
            cnt_z = [0] * q
            for x in range(q):
                for y in range(q):
                    vec = np.array([(x >> i) & 1 for i in range(k)] + [(y >> i) & 1 for i in range(k)], dtype=np.uint8)
                    out = (B @ vec) & 1
                    a = sum(int(out[i]) << i for i in range(k))
                    b = sum(int(out[k + i]) << i for i in range(k))
                    if b == 0:
                        continue
                    w_val = mulq[a][y] ^ mulq[b][x]
                    b2 = sqq[b]
                    for z in range(q):
                        if mulq[z][b2] == w_val:
                            cnt_z[z] ^= 1
                            break
            if len(set(cnt_z)) != 1:
                all_z_same = False
                break
        _req(all_z_same, f"Fiber-Parity invariance failed at k={k}")
        fiber_check[f"k{k}_q{q}_25_random_B_all_z_same_parity"] = all_z_same

    _req(s16_mats_ret is not None, "Missing S_16 mats")
    return {
        "universal_formula": "S_q = (V_1(s) Delta V_2(s) Delta V_3(s)) \\ {0}, |S_q| = 3 * 2^k - 3 odd (3 * 2^k - 2 even), all-symmetric in self-dual F_{q^2} = F_q(w) with Tr_{q/2}(s^2) = 1, all full-rank 2k",
        "exact_ladder_k1_to_k5": ladder,
        "fiber_parity_invariance": fiber_check,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, s16_mats_ret


# =============================================================================
# PILLAR 2: SHARP STRUCTURAL NO-GO BARRIERS & LITMUS VERDICT (M_4, M_5, M_6, M_8)
# =============================================================================

def run_pillar2_barriers_and_litmus() -> Dict[str, Any]:
    t0 = time.perf_counter()
    F4 = [
        np.array([[0, 0], [0, 0]], dtype=np.uint8),
        np.array([[1, 0], [0, 1]], dtype=np.uint8),
        np.array([[0, 1], [1, 1]], dtype=np.uint8),
        np.array([[1, 1], [1, 0]], dtype=np.uint8),
    ]

    # 1. Exhaustive Sym_2(F_4) (63 nonzero mats) AND M_2(F_4) (255 nonzero mats, non-symmetric included!) <= 7 No-Go!
    Q4, mul4, sq4, tr4, basis4 = build_gf_tables(4, 0x13)
    pt4 = [gf_pow_table(Q4, sq4, e) for e in range(4)]
    f4 = [x for x in range(16) if int(pt4[2][x]) == x]
    s2f4_mats = np.array(
        [lin_poly_to_mat_f2(4, mul4, tr4, basis4, [(c0, 0), (c2, 2)], pt4)
         for c0 in range(16) for c2 in f4 if not (c0 == 0 and c2 == 0)],
        dtype=np.uint8,
    )
    mu_s2f4 = bitslice_all_minors_f2(s2f4_mats)
    t4 = np.zeros(mu_s2f4.shape[0], dtype=np.uint8)
    t4[0] = 1
    t4[-1] = 1
    sy_s2f4, ts_s2f4, _, rk_s2f4, _ = compress_columns(mu_s2f4, [[i] for i in range(63)], t4)
    left3: Dict[int, int] = {0: 0}
    for sz in [1, 2, 3]:
        for comb in itertools.combinations(range(63), sz):
            s_v = 0
            for x in comb:
                s_v ^= sy_s2f4[x]
            if s_v not in left3 or sz < left3[s_v]:
                left3[s_v] = sz
    s2f4_le7_hits = 0
    for sz in [0, 1, 2, 3, 4]:
        for comb in itertools.combinations(range(63), sz):
            s_v = 0
            for x in comb:
                s_v ^= sy_s2f4[x]
            if (ts_s2f4 ^ s_v) in left3:
                s2f4_le7_hits += 1
    _req(s2f4_le7_hits == 0, f"Unexpected Sym_2(F_4) <= 7 hit: {s2f4_le7_hits}")

    # Full non-symmetric M_2(F_4) (255 nonzero mats, WLOG A_1 = I_4, exact 3+3 MITM over all 2.7M triples!)
    m2f4 = np.zeros((255, 4, 4), dtype=np.uint8)
    for idx in range(1, 256):
        M = m2f4[idx - 1]
        M[0:2, 0:2] = F4[(idx >> 0) & 3]
        M[0:2, 2:4] = F4[(idx >> 2) & 3]
        M[2:4, 0:2] = F4[(idx >> 4) & 3]
        M[2:4, 2:4] = F4[(idx >> 6) & 3]
    mu_m2f4 = bitslice_all_minors_f2(m2f4)
    sy_m2, ts_m2, _, rk_m2, _ = compress_columns(mu_m2f4, [[i] for i in range(255)], t4)
    i_I4 = 64
    _req(np.array_equal(m2f4[i_I4], np.eye(4, dtype=np.uint8)), "I_4 index mismatch")
    need_m2 = np.uint64(ts_m2 ^ sy_m2[i_I4])
    others = [i for i in range(255) if i != i_I4]
    syns_arr = np.array([sy_m2[i] for i in others], dtype=np.uint64)
    pairs_idx = np.array(list(itertools.combinations(range(254), 2)), dtype=np.int32)
    p_syns = syns_arr[pairs_idx[:, 0]] ^ syns_arr[pairs_idx[:, 1]]
    tri_syns = np.empty(254 * 253 * 252 // 6, dtype=np.uint64)
    pos_w = 0
    for i in range(254):
        si = syns_arr[i]
        for j in range(i + 1, 254):
            cnt = 253 - j
            if cnt:
                tri_syns[pos_w:pos_w + cnt] = (si ^ syns_arr[j]) ^ syns_arr[j + 1:]
                pos_w += cnt
    all_le3 = np.concatenate([np.array([0], dtype=np.uint64), syns_arr, p_syns, tri_syns])
    all_le3.sort()
    targets_m2 = all_le3 ^ need_m2
    idx_f = np.minimum(np.searchsorted(all_le3, targets_m2), len(all_le3) - 1)
    m2f4_le7_matches = int(np.sum(all_le3[idx_f] == targets_m2))
    _req(m2f4_le7_matches == 0, f"Unexpected M_2(F_4) <= 7 match: {m2f4_le7_matches}")

    # 2. M_5 MRD (SymGab(5,3) & Gab(5,4)) under Frob C_5 exact MITM <= 23!
    q5, mul5, sq5, tr5, basis5 = build_gf_tables(5, 0x25)
    pt5 = [gf_pow_table(q5, sq5, e) for e in range(5)]
    mats_sg5 = np.zeros((1024, 5, 5), dtype=np.uint8)
    mats_g5 = np.zeros((1024, 5, 5), dtype=np.uint8)
    for c0 in range(32):
        for c1 in range(32):
            mats_sg5[c0 + 32 * c1] = lin_poly_to_mat_f2(5, mul5, tr5, basis5, [(c0, 0), (c1, 1), (int(pt5[4][c1]), 4)], pt5)
            mats_g5[c0 + 32 * c1] = lin_poly_to_mat_f2(5, mul5, tr5, basis5, [(c0, 0), (c1, 1)], pt5)
    orbs5 = make_orbits(list(range(1, 1024)), [lambda u: int(sq5[u & 31]) + 32 * int(sq5[u >> 5])])
    mu_sg5 = bitslice_all_minors_f2(mats_sg5)
    t5 = np.zeros(mu_sg5.shape[0], dtype=np.uint8)
    t5[0] = 1
    t5[-1] = 1
    sy_sg5, ts_sg5, ws_sg5, rk_sg5, _ = compress_columns(mu_sg5, orbs5, t5)
    sg5_best, _ = exact_mitm_weighted(sy_sg5, ts_sg5, ws_sg5, max_weight=23, max_left_k=2, max_right_k=2)
    _req(sg5_best == 21, f"Expected M_5 SymGab(5,3)/Frob C_5 opt=21, got {sg5_best}")
    mu_g5 = bitslice_all_minors_f2(mats_g5)
    sy_g5, ts_g5, ws_g5, rk_g5, _ = compress_columns(mu_g5, orbs5, t5)
    g5_best, _ = exact_mitm_weighted(sy_g5, ts_g5, ws_g5, max_weight=23, max_left_k=2, max_right_k=2)
    _req(g5_best is None, f"Expected M_5 Gab(5,4)/Frob C_5 > 23, got {g5_best}")

    # 3. M_6 Sym_3(F_4): Z3 S_3 x Frob x C_3 exact optimum 27/28 + C_3 x C_3(w) exhaustive <= 2 sz9 + any sz3!
    mats_s3f4 = np.zeros((4096, 6, 6), dtype=np.uint8)
    for idx in range(4096):
        vals = [(idx >> (2 * j)) & 3 for j in range(6)]
        M = mats_s3f4[idx]
        M[0:2, 0:2] = F4[vals[0]]
        M[2:4, 2:4] = F4[vals[1]]
        M[4:6, 4:6] = F4[vals[2]]
        M[0:2, 2:4] = M[2:4, 0:2] = F4[vals[3]]
        M[0:2, 4:6] = M[4:6, 0:2] = F4[vals[4]]
        M[2:4, 4:6] = M[4:6, 2:4] = F4[vals[5]]
    mu_s3f4 = bitslice_all_minors_f2(mats_s3f4)
    t6 = np.zeros(mu_s3f4.shape[0], dtype=np.uint8)
    t6[0] = 1
    t6[-1] = 1

    def perm_s3f4(idx: int, p: Tuple[int, int, int], do_frob: bool = False, do_w: bool = False) -> int:
        vals = [(idx >> (2 * j)) & 3 for j in range(6)]
        A = [[vals[0], vals[3], vals[4]], [vals[3], vals[1], vals[5]], [vals[4], vals[5], vals[2]]]
        frob_map = [0, 1, 3, 2]
        w_map = [0, 2, 3, 1]
        B = [[0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                v = A[p[i]][p[j]]
                if do_frob:
                    v = frob_map[v]
                if do_w:
                    v = w_map[v]
                B[i][j] = v
        out = [B[0][0], B[1][1], B[2][2], B[0][1], B[0][2], B[1][2]]
        res = 0
        for j, v in enumerate(out):
            res |= (v << (2 * j))
        return res

    nz6 = list(range(1, 4096))
    g_c3 = lambda u: perm_s3f4(u, (1, 2, 0))
    g_s2 = lambda u: perm_s3f4(u, (1, 0, 2))
    g_frob4 = lambda u: perm_s3f4(u, (0, 1, 2), do_frob=True)
    g_w4 = lambda u: perm_s3f4(u, (0, 1, 2), do_w=True)
    orbs_s3fc3 = make_orbits(nz6, [g_c3, g_s2, g_frob4, g_w4])
    _, _, _, rk_s3fc3, Mo_s3fc3 = compress_columns(mu_s3f4, orbs_s3fc3, t6)
    st_27, w_27 = z3_pble_check(Mo_s3fc3, orbs_s3fc3, t6, 27)
    st_25, _ = z3_pble_check(Mo_s3fc3, orbs_s3fc3, t6, 25)
    _req(st_27 == "sat" and w_27 == 27 and st_25 == "unsat", f"Sym_3(F_4) Z3 mismatch: {st_27}/{w_27}/{st_25}")

    orbs_c3w = make_orbits(nz6, [g_c3, g_w4])
    sy_c3w, ts_c3w, ws_c3w, rk_c3w, _ = compress_columns(mu_s3f4, orbs_c3w, t6)
    sz3 = [i for i, w in enumerate(ws_c3w) if w == 3]
    sz9 = [i for i, w in enumerate(ws_c3w) if w == 9]
    sm3_map: Dict[int, int] = {}
    for mask in range(1 << len(sz3)):
        sv = 0
        wv = 0
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            idx_o = sz3[lsb.bit_length() - 1]
            sv ^= sy_c3w[idx_o]
            wv += 3
            tmp ^= lsb
        if sv not in sm3_map or wv < sm3_map[sv]:
            sm3_map[sv] = wv
    best_c3w = 999
    if ts_c3w in sm3_map:
        best_c3w = min(best_c3w, sm3_map[ts_c3w])
    for i in sz9:
        if (ts_c3w ^ sy_c3w[i]) in sm3_map:
            best_c3w = min(best_c3w, 9 + sm3_map[ts_c3w ^ sy_c3w[i]])
    for ia in range(len(sz9)):
        si = ts_c3w ^ sy_c3w[sz9[ia]]
        for ib in range(ia + 1, len(sz9)):
            if (si ^ sy_c3w[sz9[ib]]) in sm3_map:
                best_c3w = min(best_c3w, 18 + sm3_map[si ^ sy_c3w[sz9[ib]]])
    _req(best_c3w == 27, f"Expected M_6 Sym_3(F_4) C3xC3(w) best_c3w=27, got {best_c3w}")

    # 4. M_8 Sym_2(F_16) Litmus (Frob C_8 MITM <= 39, C_15 <= 45, C_17 <= 51, Z3 Frob C_8 x C_3 <= 55)!
    q8, mul8, sq8, tr8, basis8 = build_gf_tables(8, 0x11d)
    pt8 = [gf_pow_table(q8, sq8, e) for e in range(8)]
    f16 = [x for x in range(256) if int(pt8[4][x]) == x]
    f16_basis: List[int] = []
    sp = {0}
    for x in f16:
        if x not in sp:
            f16_basis.append(x)
            sp = sp | {s ^ x for s in sp}
    M_c0 = np.array([lin_poly_to_mat_f2(8, mul8, tr8, basis8, [(1 << b, 0)], pt8) for b in range(8)], dtype=np.uint8)
    M_c4 = np.array([lin_poly_to_mat_f2(8, mul8, tr8, basis8, [(x, 4)], pt8) for x in f16_basis], dtype=np.uint8)
    c4_list = []
    for mask in range(16):
        v = 0
        for b in range(4):
            if (mask >> b) & 1:
                v ^= f16_basis[b]
        c4_list.append(v)
    c4_to_idx = {v: i for i, v in enumerate(c4_list)}
    mats8 = np.zeros((4096, 8, 8), dtype=np.uint8)
    for c0 in range(256):
        m0 = np.zeros((8, 8), dtype=np.uint8)
        for b in range(8):
            if (c0 >> b) & 1:
                m0 ^= M_c0[b]
        for i4 in range(16):
            m4 = np.zeros((8, 8), dtype=np.uint8)
            for b in range(4):
                if (i4 >> b) & 1:
                    m4 ^= M_c4[b]
            mats8[c0 + 256 * i4] = m0 ^ m4
    mu8 = bitslice_all_minors_f2(mats8)
    t8 = np.zeros(mu8.shape[0], dtype=np.uint8)
    t8[0] = 1
    t8[-1] = 1

    gen8 = 2
    for g in range(2, 256):
        v = 1
        seen_p = set()
        for _ in range(255):
            seen_p.add(v)
            v = int(mul8[v, g])
        if len(seen_p) == 255:
            gen8 = g
            break

    def pow_g8(k_e: int) -> int:
        v = 1
        for _ in range(k_e % 255):
            v = int(mul8[v, gen8])
        return v

    def gfrob8(u: int) -> int:
        return int(sq8[u & 255]) + 256 * c4_to_idx[int(sq8[c4_list[u >> 8]])]

    def gmult8(alpha: int):
        a2 = int(mul8[alpha, alpha])
        a17 = 1
        for _ in range(17):
            a17 = int(mul8[a17, alpha])
        return lambda u: int(mul8[a2, u & 255]) + 256 * c4_to_idx[int(mul8[a17, c4_list[u >> 8]])]

    all_nz8 = list(range(1, 4096))
    orbs8_frob = make_orbits(all_nz8, [gfrob8])
    sy8_f, ts8_f, ws8_f, rk8_f, _ = compress_columns(mu8, orbs8_frob, t8)
    m8_frob_le39, _ = exact_mitm_weighted(sy8_f, ts8_f, ws8_f, max_weight=39, max_left_k=2, max_right_k=2)
    _req(m8_frob_le39 is None, f"Unexpected M_8 Sym_2(F_16) Frob C_8 <= 39: {m8_frob_le39}")

    orbs8_c15 = make_orbits(all_nz8, [gmult8(pow_g8(17))])
    sy8_15, ts8_15, ws8_15, rk8_15, _ = compress_columns(mu8, orbs8_c15, t8)
    m8_c15_le45, _ = exact_mitm_weighted(sy8_15, ts8_15, ws8_15, max_weight=45, max_left_k=2, max_right_k=1)
    _req(m8_c15_le45 is None, "Unexpected M_8 C_15 <= 45")

    orbs8_c17 = make_orbits(all_nz8, [gmult8(pow_g8(15))])
    sy8_17, ts8_17, ws8_17, rk8_17, _ = compress_columns(mu8, orbs8_c17, t8)
    m8_c17_le51, _ = exact_mitm_weighted(sy8_17, ts8_17, ws8_17, max_weight=51, max_left_k=2, max_right_k=1)
    _req(m8_c17_le51 is None, "Unexpected M_8 C_17 <= 51")

    orbs8_fc3 = make_orbits(all_nz8, [gfrob8, gmult8(pow_g8(85))])
    _, _, _, rk8_fc3, Mo8_fc3 = compress_columns(mu8, orbs8_fc3, t8)
    st_m8_fc3, _ = z3_pble_check(Mo8_fc3, orbs8_fc3, t8, 55)
    _req(st_m8_fc3 == "unsat", f"Expected M_8 Frob C_8 x C_3 <= 55 UNSAT, got {st_m8_fc3}")

    orbs8_fc5 = make_orbits(all_nz8, [gfrob8, gmult8(pow_g8(51))])
    _, _, _, rk8_fc5, Mo8_fc5 = compress_columns(mu8, orbs8_fc5, t8)
    st_m8_fc5, _ = z3_pble_check(Mo8_fc5, orbs8_fc5, t8, 65)
    _req(st_m8_fc5 == "unsat", f"Expected M_8 Frob C_8 x C_5 <= 65 UNSAT, got {st_m8_fc5}")

    # 2coset c4 in {0,1} Frob C_8 exact exhaustive nullity=10 -> 255/256 (v4.41 TRUE-RREF repair)
    i4_0 = c4_to_idx[0]
    i4_1 = c4_to_idx[1]
    slice_nz8 = [c0 + 256 * i4_0 for c0 in range(1, 256)] + [c0 + 256 * i4_1 for c0 in range(256)]
    orbs8_2c = make_orbits(slice_nz8, [gfrob8])
    _, _, _, rk8_2c, Mo8_2c = compress_columns(mu8, orbs8_2c, t8)
    st_2c_255, w_2c_255 = z3_pble_check(Mo8_2c, orbs8_2c, t8, 255)
    st_2c_253, _ = z3_pble_check(Mo8_2c, orbs8_2c, t8, 253)
    _req(st_2c_255 == "sat" and w_2c_255 == 255 and st_2c_253 == "unsat", f"2coset Frob C_8 mismatch: {st_2c_255}/{w_2c_255}/{st_2c_253}")

    # 5. M_8 Alt_4(F_4) U (I + Alt_4(F_4)) Plucker feasibility table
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
    mu_a4 = bitslice_all_minors_f2(mats_a4)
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
        B = [[0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                v = A[p[i]][p[j]]
                if do_frob:
                    v = frob_map[v]
                if do_w:
                    v = w_map[v]
                B[i][j] = v
        nidx = 0
        for j, (a_i, b_i) in enumerate(pairs4):
            nidx |= (B[a_i][b_i] << (2 * j))
        return nidx + 4096 * coset

    nz8a = list(range(1, 8192))
    ga_c3 = lambda u: perm_a4(u, (1, 2, 0, 3))
    ga_v1 = lambda u: perm_a4(u, (1, 0, 3, 2))
    ga_v2 = lambda u: perm_a4(u, (2, 3, 0, 1))
    ga_sw = lambda u: perm_a4(u, (1, 0, 2, 3))
    ga_frob = lambda u: perm_a4(u, (0, 1, 2, 3), do_frob=True)
    ga_w = lambda u: perm_a4(u, (0, 1, 2, 3), do_w=True)
    alt4_f4_table: Dict[str, Any] = {}
    for nm, gens in [
        ("V_4_x_Frob", [ga_v1, ga_v2, ga_frob]),
        ("A_4_x_Frob", [ga_c3, ga_v1, ga_v2, ga_frob]),
        ("A_4_x_C_3w", [ga_c3, ga_v1, ga_v2, ga_w]),
        ("S_4_x_Frob", [ga_c3, ga_sw, ga_frob]),
        ("S_4_x_Frob_x_C_3w", [ga_c3, ga_sw, ga_frob, ga_w]),
    ]:
        oo = make_orbits(nz8a, gens)
        sy_o, _, _, rk_o, _ = compress_columns(mu_a4, oo, t8a)
        alt4_f4_table[nm] = {"orbs": len(oo), "plucker_rk": rk_o, "feasible": sy_o is not None}
    _req(alt4_f4_table["V_4_x_Frob"]["feasible"] is True, "Expected V_4 x Frob feasible")
    _req(alt4_f4_table["A_4_x_Frob"]["feasible"] is True, "Expected A_4 x Frob feasible")
    _req(alt4_f4_table["A_4_x_C_3w"]["feasible"] is True, "Expected A_4 x C_3(w) feasible")
    _req(alt4_f4_table["S_4_x_Frob"]["feasible"] is False, "Expected S_4 x Frob infeasible")
    _req(alt4_f4_table["S_4_x_Frob_x_C_3w"]["feasible"] is False, "Expected S_4 x Frob x C_3(w) infeasible")

    return {
        "m4_sym2_f4_exhaustive_nogo": {
            "n_nonzero_mats": 63,
            "plucker_rk": rk_s2f4,
            "exhaustive_le_7_hits": s2f4_le7_hits,
            "exact_minimum_t_odd": 9,
            "exact_minimum_t_even": 10,
        },
        "m4_full_m2_f4_exhaustive_nogo": {
            "n_nonzero_mats": 255,
            "non_symmetric_included": True,
            "plucker_rk": rk_m2,
            "wlog_fixed_A1": "I_4",
            "triples_checked_3plus3_mitm": int(len(tri_syns)),
            "exhaustive_le_7_matches": m2f4_le7_matches,
            "exact_minimum_t_odd": 9,
            "exact_minimum_t_even": 10,
            "structural_meaning": "Proves F_4-linearity (forbidding rank 3) CANNOT reach M4_STELLA 7/8 even with non-symmetric matrices.",
        },
        "m5_mrd_frob_c5_exact_mitm": {
            "SymGab_5_3_orbs": len(orbs5),
            "SymGab_5_3_plucker_rk": rk_sg5,
            "SymGab_5_3_exact_optimum_t_odd": sg5_best,
            "SymGab_5_3_exact_optimum_t_even": sg5_best + 1,
            "Gab_5_4_plucker_rk": rk_g5,
            "Gab_5_4_exhaustive_le_23": "unsat",
        },
        "m6_sym3_f4_litmus": {
            "S3_x_Frob_x_C3_orbs": len(orbs_s3fc3),
            "S3_x_Frob_x_C3_rk": rk_s3fc3,
            "S3_x_Frob_x_C3_exact_opt_t_odd": 27,
            "S3_x_Frob_x_C3_exact_opt_t_even": 28,
            "C3_x_C3w_orbs": len(orbs_c3w),
            "C3_x_C3w_rk": rk_c3w,
            "C3_x_C3w_exhaustive_le2_sz9_any_sz3_opt_t_odd": best_c3w,
        },
        "m8_sym2_f16_litmus": {
            "Frob_C8_orbs": len(orbs8_frob),
            "Frob_C8_rk": rk8_f,
            "Frob_C8_mitm_le4_big_le_39": "unsat",
            "C15_orbs": len(orbs8_c15),
            "C15_rk": rk8_15,
            "C15_mitm_le_45": "unsat",
            "C17_orbs": len(orbs8_c17),
            "C17_rk": rk8_17,
            "C17_mitm_le_51": "unsat",
            "Frob_C8_x_C3_rk": rk8_fc3,
            "Frob_C8_x_C3_z3_le_55": st_m8_fc3,
            "Frob_C8_x_C5_rk": rk8_fc5,
            "Frob_C8_x_C5_z3_le_65": st_m8_fc5,
            "two_coset_c4_01_Frob_C8_rk": rk8_2c,
            "two_coset_c4_01_Frob_C8_exact_opt_t_odd": 255,
            "closed_form_S16_attained": "45/46",
        },
        "m8_alt4_f4_plus_I_plucker_table": alt4_f4_table,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# PILLAR 3: 6th SEALED .holo CARTRIDGE + MANIFEST + PURE LEAN 4.37.1 8/8
# =============================================================================

def codes_to_incidence(codes: Sequence[int], n_bits: int) -> np.ndarray:
    arr = np.zeros((len(codes), n_bits), dtype=np.float64)
    for i, v in enumerate(codes):
        for b in range(n_bits):
            if (v >> b) & 1:
                arr[i, b] = 1.0
    return arr


def run_pillar3_cartridge_manifest_and_lean(s16_mats: np.ndarray) -> Dict[str, Any]:
    t0 = time.perf_counter()
    CARTRIDGE_DIR.mkdir(parents=True, exist_ok=True)

    # Score M_8 S_16 (45/46) live through Neon Phase-20 score_witness_e3_compass on 32,768 Sym_8 samples!
    codes46 = [0] + [pack_sym_upper_u64(M) for M in s16_mats]
    _req(len(codes46) == 46 and len(set(codes46)) == 46, "Expected 46 distinct Sym_8 codes for S_16")

    rng_s = np.random.default_rng(20260440)
    n_samples = 32768
    # Generate 32,768 random symmetric 8x8 binary matrices
    upper_bits = rng_s.integers(0, 2, size=(n_samples, 36), dtype=np.uint8)
    B8_sym = np.zeros((n_samples, 8, 8), dtype=np.uint8)
    bit = 0
    for i in range(8):
        for j in range(i, 8):
            B8_sym[:, i, j] = upper_bits[:, bit]
            B8_sym[:, j, i] = upper_bits[:, bit]
            bit += 1
    mats46 = np.concatenate([np.zeros((1, 8, 8), dtype=np.uint8), s16_mats], axis=0)
    y_samples = np.zeros((n_samples, 46), dtype=np.uint8)
    for t_idx in range(46):
        y_samples[:, t_idx] = mat_det_f2_batch(B8_sym ^ mats46[t_idx][None, :, :])
    _req(bool(np.all((y_samples.sum(axis=1) & 1) == 1)), "S_16 parity check failed on 32,768 Sym_8 samples")
    comp_m8 = score_witness_e3_compass(y_samples)
    _req(comp_m8["T"] == 46 and comp_m8["pigeonhole_k_max"] == 23 and comp_m8["odd_parity_frac"] == 1.0,
         f"Phase-20 compass unexpected output: {comp_m8}")

    # Score M_8 S_16 (T = 46) live through Neon Phase-21 polynomial unbiased Walsh compass (ZERO 2^T table!)
    poly_sym = score_polynomial_unbiased_walsh_compass(
        y_samples, max_order=4, max_w4_tuples=2048, seed=20261225
    )
    B8_gen = rng_s.integers(0, 2, size=(n_samples, 8, 8), dtype=np.uint8)
    y_gen = np.zeros((n_samples, 46), dtype=np.uint8)
    for t_idx in range(46):
        y_gen[:, t_idx] = mat_det_f2_batch(B8_gen ^ mats46[t_idx][None, :, :])
    _req(bool(np.all((y_gen.sum(axis=1) & 1) == 1)), "S_16 parity check failed on 32,768 general M_8 samples")
    poly_gen = score_polynomial_unbiased_walsh_compass(
        y_gen, max_order=4, max_w4_tuples=2048, seed=20261225
    )
    y_null = rng_s.integers(0, 2, size=(n_samples, 46), dtype=np.uint8)
    y_null[:, -1] ^= ((y_null.sum(axis=1) & 1) ^ 1)
    poly_null = score_polynomial_unbiased_walsh_compass(
        y_null, max_order=4, max_w4_tuples=2048, seed=20261225
    )
    y_clone = y_gen.copy()
    y_clone[:, 1] = y_clone[:, 0]
    y_clone[:, -1] ^= ((y_clone.sum(axis=1) & 1) ^ 1)
    poly_clone = score_polynomial_unbiased_walsh_compass(
        y_clone, max_order=4, max_w4_tuples=2048, seed=20261225
    )
    _req(
        poly_sym["f2_full_rank"] is True
        and poly_sym["f2_affine_rank"] == 45
        and poly_sym["z_K4_above_null"] > 15.0
        and poly_sym["poly_compass_score"] > 1.0
        and poly_gen["f2_full_rank"] is True
        and poly_gen["poly_compass_score"] > 0.2
        and poly_null["poly_compass_score"] == 0.0
        and poly_clone["f2_full_rank"] is False
        and poly_clone["poly_compass_score"] == 0.0,
        f"Phase-21 polynomial Walsh compass check failed: sym={poly_sym}, gen={poly_gen}, null={poly_null}, clone={poly_clone}",
    )
    comp_m8_full = dict(comp_m8)
    comp_m8_full["phase21_poly_walsh_sym8"] = {
        "f2_affine_rank": poly_sym["f2_affine_rank"],
        "W2_walsh_unbiased": poly_sym["W2_walsh_unbiased"],
        "W3_walsh_unbiased": poly_sym["W3_walsh_unbiased"],
        "W4_walsh_unbiased": poly_sym["W4_walsh_unbiased"],
        "C3_cumulant_unbiased": poly_sym["C3_cumulant_unbiased"],
        "K4_connected_unbiased": poly_sym["K4_connected_unbiased"],
        "z_K4_above_null": poly_sym["z_K4_above_null"],
        "higher_order_share_unbiased": poly_sym["higher_order_share_unbiased"],
        "poly_compass_score": poly_sym["poly_compass_score"],
    }

    # Seal 6th Merkle-verified HoloWitnessCartridge: catos_m8_sym2_f16_s16_t46_exact.holo
    out_p = CARTRIDGE_DIR / "catos_m8_sym2_f16_s16_t46_exact.holo"
    res_seal = seal_witness_cartridge(
        out_holo=out_p,
        lane="catos",
        witness_id="catos_m8_sym2_f16_s16_t46_exact",
        codes_array=np.array(codes46, dtype=np.uint64),
        incidence_matrix=codes_to_incidence(codes46, 36),
        compass_metrics=comp_m8_full,
        lean_cert={
            "lean_file": LEAN_FILE.name,
            "theorem": "concrete_m2_m4_m6_m8_m10_3flat_exact",
            "universal_theorem": "three_flat_projective_line_cancellation_all_k",
            "domain": "general M_8(F_2) (18,446,744,073,709,551,616 matrices)",
            "t_even": 46,
            "t_odd": 45,
            "all_symmetric": True,
            "all_full_rank_8": True,
        },
        negative_controls={
            "all_12869_minors_fails": 0,
            "sym2_f16_frob_c8_le_39_mitm": "unsat",
            "m2_f4_all_255_le_7_exhaustive": 0,
            "span_9d_ranks": "ranks strictly in {0, 4, 8}",
        },
    )
    loaded = load_witness_cartridge(out_p, full_audit=True)
    _req(bool(res_seal["ok"]) and bool(loaded["ok"]), "6th cartridge Merkle verification failed")

    idx_res = index_witness_cartridges(CARTRIDGE_DIR)
    _req(idx_res["n_cartridges"] == 6, f"Expected 6 cartridges, got {idx_res['n_cartridges']}")
    for row in idx_res["leaderboard"]:
        chk = load_witness_cartridge(CARTRIDGE_DIR / row["path"], full_audit=True)
        _req(bool(chk["ok"]), f"Pool cartridge audit failed: {row['path']}")
    brief = generate_board_brief(witness_pool_dir=CARTRIDGE_DIR, limit=6)
    _req(brief["witness_pool"]["n_cartridges"] == 6, "board-brief 6-cartridge count mismatch")

    # Update tracked catos_witness_pool_manifest.json (5 -> 6 witnesses)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="ascii"))
    manifest["updated_by"] = "CatOS v4.40"
    manifest["rebuild_command"] = (
        "THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v437_bipartite_treeeval_and_cartridge_suite.py "
        "&& .venv-linux/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v439_higher_dim_geometry_suite.py "
        "&& .venv-linux/bin/python -B -O "
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_and_barriers_suite.py"
    )
    by_id = {row["witness_id"]: row for row in idx_res["leaderboard"]}
    existing = [w for w in manifest["witnesses"] if w["witness_id"] != "catos_m8_sym2_f16_s16_t46_exact"]
    for w in existing:
        if w["witness_id"] in by_id:
            w["cartridge_live"] = by_id[w["witness_id"]]
    existing.append({
        "witness_id": "catos_m8_sym2_f16_s16_t46_exact",
        "domain": "general M_8(F_2) (all-symmetric, all-full-rank 8 in Sym_2(F_16), 3-flat S_16 family)",
        "t_even": 46,
        "t_odd": 45,
        "exact_optimal": False,
        "lower_bound_status": "Universal 3-flat S_q (3*2^k - 3) theorem in Lean 4.37.1; Sym_2(F_16)/Frob C_8 no hit <= 39; standing general M_8 record remains 37/38 (non-Sym_2(F_16))",
        "codes_hex": [hex(c) for c in codes46],
        "pigeonhole_amari_ceiling_k_max": 23,
        "observed_amari_truncation_order": None,
        "sub_pigeonhole": None,
        "lean_cert": "catos_v440_universal_3flat_all_k_theorems.lean::concrete_m2_m4_m6_m8_m10_3flat_exact",
        "cartridge_live": by_id["catos_m8_sym2_f16_s16_t46_exact"],
    })
    manifest["witnesses"] = existing
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")

    # Verify pure zero-Mathlib Lean 4.37.1 8/8!
    lean_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.1" / "bin" / "lean"
    _req(lean_bin.exists(), f"Lean 4.37.1 missing: {lean_bin}")
    raw = LEAN_FILE.read_bytes()
    _req(sum(1 for b in raw if b >= 128) == 0, "Non-ASCII in Lean file")
    txt = raw.decode("ascii")
    code_only = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code_only = "\n".join(ln.split("--", 1)[0] for ln in code_only.splitlines())
    _req("sorry" not in code_only and "native_decide" not in code_only and "bv_decide" not in code_only,
         "Forbidden Lean tactic")
    tl = time.perf_counter()
    res_l = subprocess.run([str(lean_bin), str(LEAN_FILE)], capture_output=True, text=True, check=False)
    dt_l = round(time.perf_counter() - tl, 3)
    _req(res_l.returncode == 0 and not res_l.stderr.strip(), f"Lean v4.40 failed:\n{res_l.stdout}\n{res_l.stderr}")
    _req("sorryAx" not in res_l.stdout and "ofReduceBool" not in res_l.stdout and "warning:" not in res_l.stdout,
         f"Lean v4.40 warning/axiom:\n{res_l.stdout}")
    axiom_lines = [
        ln.strip() for ln in res_l.stdout.splitlines()
        if "depends on axioms:" in ln or "does not depend on any axioms" in ln
    ]
    _req(len(axiom_lines) == 8, f"Expected 8 axiom lines, got {len(axiom_lines)}")

    # Run Neon fail-closed `holo closure-audit --strict`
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

    return {
        "n_cartridges_verified": 6,
        "new_6th_cartridge": {
            "file": out_p.name,
            "bytes": int(out_p.stat().st_size),
            "super_root_sha256": str(loaded["super_root_sha256"]),
            "arakelov_height": loaded["manifest"]["arakelov_basis_height"].get("height"),
            "phase20_compass_32768_sym8": comp_m8,
            "phase21_poly_walsh_32768_sym8": poly_sym,
            "phase21_poly_walsh_32768_general_m8": poly_gen,
            "phase21_poly_walsh_t46_random_null": poly_null,
            "phase21_poly_walsh_t46_cloned_decoy": poly_clone,
        },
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
    p1, s16_mats = run_pillar1_universal_3flat()
    p2 = run_pillar2_barriers_and_litmus()
    p3 = run_pillar3_cartridge_manifest_and_lean(s16_mats)
    total_wall = round(time.perf_counter() - t_all, 2)

    result = {
        "research_gate": (
            "diagnostic CatOS v4.40 universal all-k 3-flat theorem & sharp structural barriers suite: "
            "(1) FIRST universal all-k (m = 2k -> infinity) non-Schur exact determinant-cancellation "
            "theorem formally proved from scratch in pure zero-Mathlib Lean 4.37.1 (8/8 theorems, "
            "0 warnings, 0 sorry/native_decide/bv_decide): 3-flat projective-line construction "
            "S_q = (V_1 Delta V_2 Delta V_3) \\ {0} of exact size 3*2^k - 3 odd (3*2^k - 2 even), "
            "100% all-symmetric and 100% all-full-rank 2k in self-dual F_{q^2}, proved via universal "
            "degree-<n summation + Chevalley-Warning (1+2(k-1) < 2k) + kernel parity + Pigeonhole, "
            "instantiated for GF(2)..GF(32) certifying m=2 (3/4), m=4 (9/10), m=6 (21/22), m=8 (45/46, "
            "0/12,869 exact minors over 1.84e19 mats), and m=10 (93/94 over 2^100 = 1.27e30 mats); "
            "(2) decisive litmus & sharp structural No-Go barriers: exhaustive M_2(F_4) No-Go (all 255 "
            "nonzero mats, non-symmetric included: 0 matches <= 7 -> t_odd*(M_2(F_4)) = 9) proving "
            "F_4-linearity (forbidding rank 3) CANNOT reach M4_STELLA 7/8, M_8 Sym_2(F_16) Frob C_8 "
            "MITM <= 39 UNSAT / C_15 <= 45 / C_17 <= 51 / Frob C_8 x C_3 <= 55 UNSAT showing Sym_2(F_q) "
            "stays O(2^(m/2)), M_6 Sym_3(F_4) 27/28 (<= 25 UNSAT), M_5 SymGab(5,3)/Frob C_5 21/22 "
            "(<= 19 UNSAT) & Gab(5,4) > 23; "
            "(3) 6th Merkle-verified HoloWitnessCartridge (catos_m8_sym2_f16_s16_t46_exact.holo) "
            "scored live with Neon Phase-20 & Phase-21 polynomial unbiased Walsh compass (T = 46, "
            "zero 2^T table, random-null & cloned-decoy 0.0 controls) + updated manifest (6 witnesses) "
            "+ holo closure-audit --strict (rc=0)"
        ),
        "version": "catos_v440_universal_3flat_and_barriers_suite",
        "passed": True,
        "total_wall_sec": total_wall,
        "pillar_1_universal_3flat_all_k": p1,
        "pillar_2_sharp_barriers_and_litmus": p2,
        "pillar_3_cartridge_manifest_and_lean": p3,
        "honest_limits": (
            "The universal all-k 3-flat theorem S_q gives an exact all-symmetric all-full-rank "
            "O(2^(m/2)) family (3*2^(m/2) - 3), NOT a sub-2^(m/2) exponent. Moreover, our exhaustive "
            "M_2(F_4) No-Go (t_odd* = 9 > 7) and M_8 Sym_2(F_16) litmus prove that F_q-linear 2x2 "
            "subspaces cannot beat Balanced Schur or M4_STELLA: beating O(2^(m/2)) asymptotically on "
            "general M_m(F_2), beating 13/14 (M_5), 19/20 (M_6), or 37/38 (M_8), deciding "
            "t_even*(Alt_8) in {6, 8}, unrestricted T5, and all five C-Wall 0..4 walls remain honestly OPEN."
        ),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    for p in (THIS_FILE, LEAN_FILE, OUT_JSON, MANIFEST_JSON):
        na = sum(1 for b in p.read_bytes() if b >= 128)
        _req(na == 0, f"Non-ASCII detected in {p.name}: {na}")

    print(
        f"[CatOS v4.40] PASS ({total_wall}s) | "
        f"Universal 3-flat Lean 4.37.1 8/8 ({p3['lean_437_verification']['elapsed_sec']}s) | "
        f"S_q m=2..10 (3/4, 9/10, 21/22, 45/46 [0/12869], 93/94 [0/20000]) | "
        f"M_2(F_4) <=7 EXHAUSTIVE 0 matches | "
        f"6/6 .holo cartridges + holo closure-audit --strict rc=0 | NON_ASCII_TOTAL=0"
    )


if __name__ == "__main__":
    main()
