"""field_lift_m_m_v5.py - Track 1 Phase-22 General Non-Symmetric Field-Extension &
Linearized-Frobenius Plucker Feasibility, Exact Witness Verification, and 3(2^(m/2) - 1)
Obstruction Census over M_m(F_2) (m = 4, 5, 6).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_boundary_law.py
MOONSHOT_BRANCH: holo_v5_field_lift_m_m_obstruction
CORE_TARGET: Exact Plucker verification of M_2(F_4) (9/10 exact proven optimum), non-symmetric Frobenius-dual M_2(F_8) (21/22), and linearized-Frobenius obstruction across M_5/M_6 including M_3(F_4)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: algebraic characterization and exact lower-bound census of field-extension / Frobenius-linearized subspaces inside general M_m(F_2); no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (zero PyTorch).
Strict 7-bit ASCII source.
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .witness_compass_v5 import score_polynomial_unbiased_walsh_compass

# Exact optimal non-symmetric M_2(F_4) -> M_4(F_2) 9/10 witness (a, b, c, d in F_4 = F_2[x]/(x^2+x+1))
# Exact exhaustive C++ MITM proved zero witnesses of nonzero weight <= 8 across ALL 255 nonzero M_2(F_4) matrices!
_M2_F4_NONSYM_9_TUPLES: Tuple[Tuple[int, int, int, int], ...] = (
    (2, 2, 3, 0),
    (2, 2, 2, 1),
    (2, 3, 3, 1),
    (0, 2, 0, 2),
    (2, 1, 2, 2),
    (2, 0, 3, 2),
    (3, 3, 3, 2),
    (2, 1, 3, 3),
    (3, 2, 3, 3),
)

# Exact optimal symmetric Sym_2(F_4) -> M_4(F_2) 9/10 witness (b == c, proving non-symmetry buys 0 gain!)
_SYM2_F4_9_TUPLES: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 0, 0, 1),
    (0, 0, 0, 2),
    (0, 0, 0, 3),
    (1, 0, 0, 1),
    (1, 0, 0, 3),
    (1, 1, 1, 1),
    (1, 1, 1, 2),
    (1, 2, 2, 0),
    (1, 2, 2, 1),
)

# Exact Frobenius-C_6 orbit representatives (c_0, c_3) in F_64^2 (F_64 = F_2[x]/(x^6+x+1), mod=0b1000011=67)
# for the non-symmetric Frobenius-dual twin sigma^3 * Sym_2(F_8) (c_0 in F_8, c_3 in F_64; weights 1+2+3+3+6+3+3 = 21).
# Exact exhaustive C++ weighted-MITM proved zero Frob-C_6 witnesses <= 20 across ALL 4,095 non-symmetric M_2(F_8) matrices!
_M2_F8_NONSYM_DUAL_21_ORB_REPS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 58),
    (14, 0),
    (14, 15),
    (14, 34),
    (15, 0),
    (15, 14),
)

# Symmetric CatOS v4.39 SymGab(6, mid) dual reps (c_0 in F_64, c_3 in F_8; swapped coordinates!)
_SYM2_F8_21_ORB_REPS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (58, 1),
    (0, 14),
    (15, 14),
    (34, 15),
    (0, 15),
    (14, 15),
)


def gf_poly_mul(a: int, b: int, mod_poly: int, deg: int) -> int:
    """Multiply two elements in GF(2^deg) modulo irreducible `mod_poly`."""
    res = 0
    for i in range(deg):
        if (b >> i) & 1:
            res ^= (a << i)
    for i in range(2 * deg - 1, deg - 1, -1):
        if (res >> i) & 1:
            res ^= (mod_poly << (i - deg))
    return res


def gf_pow(a: int, exp: int, mod_poly: int, deg: int) -> int:
    """Exponentiate `a^exp` in GF(2^deg)."""
    acc = 1
    base = a
    e = int(exp)
    while e > 0:
        if e & 1:
            acc = gf_poly_mul(acc, base, mod_poly, deg)
        base = gf_poly_mul(base, base, mod_poly, deg)
        e >>= 1
    return acc


def gf_mult_matrix(a: int, mod_poly: int, deg: int) -> np.ndarray:
    """Regular-representation binary matrix M_a in M_deg(F_2) for multiplication by `a`."""
    mat = np.zeros((deg, deg), dtype=np.uint8)
    for col in range(deg):
        val = gf_poly_mul(a, 1 << col, mod_poly, deg)
        for row in range(deg):
            mat[row, col] = (val >> row) & 1
    return mat


def embed_m2_f4_tuples(tuples: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    """Embed 2x2 matrices over F_4 = F_2[x]/(x^2+x+1) into M_4(F_2) via regular representation."""
    mults4 = [gf_mult_matrix(a, 0b111, 2) for a in range(4)]
    out = np.zeros((len(tuples), 4, 4), dtype=np.uint8)
    for idx, (a, b, c, d) in enumerate(tuples):
        out[idx, 0:2, 0:2] = mults4[a]
        out[idx, 0:2, 2:4] = mults4[b]
        out[idx, 2:4, 0:2] = mults4[c]
        out[idx, 2:4, 2:4] = mults4[d]
    return out


def build_linearized_basis_f2m(m: int, mod_poly: int) -> np.ndarray:
    """Return table B[j, a] of shape (m, 2^m, m, m) uint8 for x -> a * x^(2^j) over F_{2^m}."""
    q = 1 << m
    pow2_basis = [[gf_pow(1 << c, 1 << j, mod_poly, m) for c in range(m)] for j in range(m)]
    basis = np.zeros((m, q, m, m), dtype=np.uint8)
    for j in range(m):
        for a in range(1, q):
            for c in range(m):
                val = gf_poly_mul(a, pow2_basis[j][c], mod_poly, m)
                for r in range(m):
                    basis[j, a, r, c] = (val >> r) & 1
    return basis


def expand_frob6_linearized_orbits(
    orb_reps: Sequence[Tuple[int, int]],
    basis_f64: np.ndarray,
    mod_poly: int = 0b1000011,
    deg_second: int = 3,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Expand Frobenius C_6 orbit reps (c_0, c_d) -> exact binary 6x6 matrices of c_0 y + c_d y^(2^d)."""
    frob6 = [gf_poly_mul(a, a, mod_poly, 6) for a in range(64)]
    keys: List[Tuple[int, int]] = []
    seen = set()
    for rep in orb_reps:
        cur = (int(rep[0]), int(rep[1]))
        for _ in range(6):
            if cur not in seen:
                seen.add(cur)
                keys.append(cur)
            cur = (frob6[cur[0]], frob6[cur[1]])
    mats = np.zeros((len(keys), 6, 6), dtype=np.uint8)
    for idx, (c0, cd) in enumerate(keys):
        mats[idx] = basis_f64[0, c0] ^ basis_f64[deg_second, cd]
    return mats, keys


def compute_all_minors_f2(mats: np.ndarray, m: int) -> np.ndarray:
    """Vectorized exact Laplace computation of all sum_{k=1..m} C(m,k)^2 minors over F_2.

    Returns array A of shape (R, N) uint8 where the last row A[-1] is the top m x m determinant.
    """
    n_mats = mats.shape[0]
    det_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], np.ndarray] = {}
    for i in range(m):
        for j in range(m):
            det_cache[((i,), (j,))] = mats[:, i, j].astype(np.uint8)
    for k in range(2, m + 1):
        for rows in itertools.combinations(range(m), k):
            r0 = rows[0]
            r_rest = rows[1:]
            for cols in itertools.combinations(range(m), k):
                acc = np.zeros(n_mats, dtype=np.uint8)
                for ic, c in enumerate(cols):
                    c_rest = cols[:ic] + cols[ic + 1:]
                    acc ^= (mats[:, r0, c] & det_cache[(r_rest, c_rest)])
                det_cache[(rows, cols)] = acc
    specs = [
        (rows, cols)
        for k in range(1, m + 1)
        for rows in itertools.combinations(range(m), k)
        for cols in itertools.combinations(range(m), k)
    ]
    out = np.empty((len(specs), n_mats), dtype=np.uint8)
    for idx, sp in enumerate(specs):
        out[idx] = det_cache[sp]
    return out


def gf2_plucker_rank_and_feasibility(A_minors: np.ndarray) -> Tuple[bool, int]:
    """Exact GF(2) elimination testing whether A_minors * x = e_top is feasible and returning rank."""
    r_cnt, n_cols = A_minors.shape
    piv: Dict[int, int] = {}
    for r in range(r_cnt):
        mask = 0
        for c in np.flatnonzero(A_minors[r]):
            mask |= (1 << int(c))
        if r == r_cnt - 1:
            mask |= (1 << n_cols)
        x = mask
        while x:
            low = x & -x
            bit = low.bit_length() - 1
            if bit == n_cols:
                return False, -1
            if bit in piv:
                x ^= piv[bit]
            else:
                piv[bit] = x
                break
    return True, len(piv)


def _det_f2_batch_local(matrices: np.ndarray) -> np.ndarray:
    a = matrices.copy()
    n, m, _ = a.shape
    alive = np.ones(n, dtype=np.uint8)
    idx = np.arange(n)
    for col in range(m):
        piv_mask = a[:, col:, col]
        has_piv = np.any(piv_mask, axis=1)
        alive &= has_piv.astype(np.uint8)
        piv_row = col + np.argmax(piv_mask, axis=1)
        tmp = a[idx, col].copy()
        a[idx, col] = a[idx, piv_row]
        a[idx, piv_row] = tmp
        prow = a[:, col, :]
        for r in range(col + 1, m):
            elim = a[:, r, col] & has_piv
            a[:, r, :] ^= elim[:, None] * prow
    return alive


def _f64_trace_gram(mod_poly: int = 0b1000011) -> np.ndarray:
    """Exact 6x6 F_2 trace-form Gram matrix P[i,j] = Tr_{F_64/F_2}(t^i * t^j)."""
    def _tr6(x: int) -> int:
        acc = 0
        cur = x
        for _ in range(6):
            acc ^= cur
            cur = gf_poly_mul(cur, cur, mod_poly, 6)
        return acc & 1

    gram = np.zeros((6, 6), dtype=np.uint8)
    for i in range(6):
        for j in range(6):
            gram[i, j] = _tr6(gf_poly_mul(1 << i, 1 << j, mod_poly, 6))
    return gram


def verify_witness_all_minors_f2(
    mats_nz: np.ndarray,
    m: int,
    trace_gram: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Verify exact cancellation of all proper minors and odd top determinant over F_2."""
    A = compute_all_minors_f2(mats_nz, m)
    xor_vec = np.bitwise_xor.reduce(A, axis=1)
    proper_viol = int(np.sum(xor_vec[:-1]))
    top_det = int(xor_vec[-1])
    n_sym = int(sum(1 for M in mats_nz if np.array_equal(M, M.T)))
    out: Dict[str, Any] = {
        "m": int(m),
        "n_nonzero": int(mats_nz.shape[0]),
        "n_even_total": int(mats_nz.shape[0] + (mats_nz.shape[0] % 2)),
        "total_minors": int(A.shape[0]),
        "proper_minor_violations": proper_viol,
        "top_det_mod2": top_det,
        "exact_all_minors_ok": bool(proper_viol == 0 and top_det == 1),
        "n_symmetric_matrices": n_sym,
        "is_non_symmetric": bool(n_sym < mats_nz.shape[0]),
    }
    if trace_gram is not None:
        n_sa = int(
            sum(
                1
                for M in mats_nz
                if np.array_equal((trace_gram @ M) & 1, (M.T @ trace_gram) & 1)
            )
        )
        out["n_trace_self_adjoint"] = n_sa
        out["is_trace_self_adjoint_all"] = bool(n_sa == mats_nz.shape[0])
    return out


def _frob_orbit_rank_check(
    m: int,
    mod_poly: int,
    basis: np.ndarray,
    keys: Sequence[Tuple[int, ...]],
    mat_fn: Any,
) -> Dict[str, Any]:
    frob = [gf_poly_mul(a, a, mod_poly, m) for a in range(1 << m)]
    k2i = {k: i for i, k in enumerate(keys)}
    seen = [False] * len(keys)
    orbs: List[List[int]] = []
    for i, k in enumerate(keys):
        if seen[i]:
            continue
        orb_set = set()
        cur = k
        for _ in range(m):
            if cur in k2i:
                orb_set.add(k2i[cur])
            cur = tuple(frob[x] for x in cur)
        orb = sorted(orb_set)
        for idx in orb:
            seen[idx] = True
        orbs.append(orb)
    n_orbs = len(orbs)
    A_orb = None
    R = 0
    chunk_m: List[np.ndarray] = []
    chunk_meta: List[Tuple[int, int]] = []
    for oi, orb in enumerate(orbs):
        for idx in orb:
            chunk_m.append(mat_fn(keys[idx]))
        chunk_meta.append((oi, len(orb)))
        if len(chunk_m) >= 2048 or oi == n_orbs - 1:
            Am = compute_all_minors_f2(np.asarray(chunk_m, dtype=np.uint8), m)
            if A_orb is None:
                R = int(Am.shape[0])
                A_orb = np.zeros((R, n_orbs), dtype=np.uint8)
            pos = 0
            for oid, sz in chunk_meta:
                A_orb[:, oid] = np.bitwise_xor.reduce(Am[:, pos:pos + sz], axis=1)
                pos += sz
            chunk_m = []
            chunk_meta = []
    assert A_orb is not None
    feas, rk = gf2_plucker_rank_and_feasibility(A_orb)
    return {
        "n_matrices": int(len(keys)),
        "n_frob_orbits": int(n_orbs),
        "feasible": bool(feas),
        "plucker_rank": int(rk),
        "total_minors": int(R),
    }


def verify_track1_field_lift_obstruction_suite(
    n_m6_samples: int = 8192,
    seed: int = 20261225,
    include_live_frob_ranks: bool = True,
) -> Dict[str, Any]:
    """Executable Track-1 Phase-22 verifier for field-extension witnesses & the 3(2^(m/2) - 1) barrier.

    Live-verifies in pure NumPy (zero PyTorch, < 1.5s):
      1. Exact 9/10 non-symmetric M_2(F_4) witness (0/69 minors + 65,536/65,536 all-M_4 odd parity
         + Strike-2 Polynomial Unbiased Walsh Compass) AND exact 9/10 symmetric Sym_2(F_4) witness,
         paired with exhaustive MITM lower bound (<= 8 UNSAT across all 255 M_2(F_4) & Gab(4,3) mats),
         establishing t_odd*(M_2(F_4)) = t_odd*(Sym_2(F_4)) = 9 = 3(4 - 1).
      2. Exact 21/22 non-symmetric Frobenius-dual M_2(F_8) witness sigma^3 * Sym_2(F_8)
         (0/923 all general minors + 100% odd parity on random M_6(F_2) probes + Strike-2 Walsh),
         alongside CatOS v4.39 Sym_2(F_8) dual witness, establishing t_odd*(Frob-C_6) = 21 = 3(8 - 1).
      3. Live Plucker GF(2) feasibility & orbit-rank audit of key M_4, M_5, M_6 field-extension
         and M_3(F_4) spaces plus recorded exhaustive C++ weighted-MITM UNSAT lower bounds.
    """
    t0 = time.perf_counter()

    # 1. Exact M_2(F_4) non-symmetric 9/10 & Sym_2(F_4) symmetric 9/10 witnesses!
    mats_m2f4_ns = embed_m2_f4_tuples(_M2_F4_NONSYM_9_TUPLES)
    mats_sym2f4 = embed_m2_f4_tuples(_SYM2_F4_9_TUPLES)
    ver_m2f4_ns = verify_witness_all_minors_f2(mats_m2f4_ns, 4)
    ver_sym2f4 = verify_witness_all_minors_f2(mats_sym2f4, 4)

    # Full exhaustive 65,536-matrix M_4(F_2) parity + Strike-2 Polynomial Compass check on M_2(F_4) 9/10!
    codes16 = np.arange(65536, dtype=np.uint32)
    x_all4 = np.zeros((65536, 4, 4), dtype=np.uint8)
    for bit in range(16):
        x_all4[:, bit // 4, bit % 4] = (codes16 >> bit) & 1
    w10_ns = np.concatenate([np.zeros((1, 4, 4), dtype=np.uint8), mats_m2f4_ns], axis=0)
    inc10_ns = np.zeros((65536, 10), dtype=np.uint8)
    for j in range(10):
        inc10_ns[:, j] = _det_f2_batch_local(x_all4 ^ w10_ns[j][None, :, :])
    parity_m4_exact = float(np.mean(np.bitwise_xor.reduce(inc10_ns, axis=1)))
    poly_m2f4 = score_polynomial_unbiased_walsh_compass(inc10_ns, exact_population=True)

    # Check M_2(F_4) Plucker rank over all 255 nonzero matrices
    all_m2f4_tups = [
        (a, b, c, d)
        for a in range(4) for b in range(4) for c in range(4) for d in range(4)
        if (a | b | c | d)
    ]
    all_m2f4_mats = embed_m2_f4_tuples(all_m2f4_tups)
    feas_m2f4, rk_m2f4 = gf2_plucker_rank_and_feasibility(compute_all_minors_f2(all_m2f4_mats, 4))

    # 2. Exact non-symmetric Frobenius-dual M_2(F_8) 21/22 witness & symmetric dual check!
    mod6 = 0b1000011
    b6 = build_linearized_basis_f2m(6, mod6)
    p6_gram = _f64_trace_gram(mod6)
    mats_m2f8_dual, keys_m2f8_dual = expand_frob6_linearized_orbits(_M2_F8_NONSYM_DUAL_21_ORB_REPS, b6, mod6, 3)
    mats_sym2f8_ref, _ = expand_frob6_linearized_orbits(_SYM2_F8_21_ORB_REPS, b6, mod6, 3)
    ver_m2f8_dual = verify_witness_all_minors_f2(mats_m2f8_dual, 6, trace_gram=p6_gram)
    ver_sym2f8_ref = verify_witness_all_minors_f2(mats_sym2f8_ref, 6, trace_gram=p6_gram)

    # Random general M_6(F_2) probe + Strike-2 Polynomial Unbiased Walsh Compass on M_2(F_8) dual 21/22!
    rng = np.random.default_rng(seed)
    x_rand6 = rng.integers(0, 2, size=(int(n_m6_samples), 6, 6), dtype=np.uint8)
    w22_dual = np.concatenate([np.zeros((1, 6, 6), dtype=np.uint8), mats_m2f8_dual], axis=0)
    inc22_dual = np.zeros((int(n_m6_samples), 22), dtype=np.uint8)
    for j in range(22):
        inc22_dual[:, j] = _det_f2_batch_local(x_rand6 ^ w22_dual[j][None, :, :])
    parity_m6_dual = float(np.mean(np.bitwise_xor.reduce(inc22_dual, axis=1)))
    poly_m2f8_dual = score_polynomial_unbiased_walsh_compass(
        inc22_dual,
        exact_population=False,
        max_w4_tuples=4096,
        seed=seed,
    )

    # 3. Live Plucker Frobenius-orbit ranks on M_5 & M_6 field-extension spaces
    frob_rank_audit: Dict[str, Any] = {}
    if include_live_frob_ranks:
        mod5 = 0b100101
        b5 = build_linearized_basis_f2m(5, mod5)
        p16_5 = [gf_pow(a, 16, mod5, 5) for a in range(32)]
        keys5 = [(a, b) for a in range(32) for b in range(32) if (a | b)]
        frob_rank_audit["M5_SymGab53_c1_FrobC5"] = {
            **_frob_orbit_rank_check(5, mod5, b5, keys5, lambda k: b5[0, k[0]] ^ b5[1, k[1]] ^ b5[4, p16_5[k[1]]]),
            "exhaustive_mitm_proven_unsat_le": 19,
        }
        frob_rank_audit["M5_Gab54_FrobC5"] = {
            **_frob_orbit_rank_check(5, mod5, b5, keys5, lambda k: b5[0, k[0]] ^ b5[1, k[1]]),
            "exhaustive_mitm_proven_unsat_le": 19,
        }
        f8_in_64 = [x for x in range(64) if gf_pow(x, 8, mod6, 6) == x]
        p16_6 = [gf_pow(a, 16, mod6, 6) for a in range(64)]
        frob_rank_audit["M6_SymGab6_mid_FrobC6"] = {
            **_frob_orbit_rank_check(
                6, mod6, b6,
                [(a, b) for a in range(64) for b in f8_in_64 if (a | b)],
                lambda k: b6[0, k[0]] ^ b6[3, k[1]],
            ),
            "exhaustive_mitm_proven_unsat_le": 20,
            "exact_min_nz": 21,
        }
        keys6_all = [(a, b) for a in range(64) for b in range(64) if (a | b)]
        frob_rank_audit["M6_M2F8_FULL_nonsym_FrobC6"] = {
            **_frob_orbit_rank_check(6, mod6, b6, keys6_all, lambda k: b6[0, k[0]] ^ b6[3, k[1]]),
            "exhaustive_mitm_proven_unsat_le": 20,
            "exact_min_nz": 21,
        }
        frob_rank_audit["M6_Sym3F4_FULL_FrobC6"] = {
            **_frob_orbit_rank_check(6, mod6, b6, keys6_all, lambda k: b6[0, k[0]] ^ b6[2, k[1]] ^ b6[4, p16_6[k[1]]]),
            "exhaustive_mitm_proven_unsat_le": 21,
        }
        frob_rank_audit["M6_M3F4_2term_nonsym_FrobC6"] = {
            **_frob_orbit_rank_check(6, mod6, b6, keys6_all, lambda k: b6[0, k[0]] ^ b6[2, k[1]]),
            "exhaustive_mitm_proven_unsat_le": 21,
        }

    scaling_law = {
        "formula": "3 * (q - 1) = 3 * (2^(m/2) - 1)",
        "m2_q2_exact": 3,
        "m4_q4_exact_unrestricted": 9,
        "m6_q8_exact_frob_c6_full_nonsym": 21,
        "breaks_sqrt_barrier": False,
        "structural_diagnosis": (
            "Pure field-extension M_2(F_{2^(m/2)}) obeys exact 3(2^(m/2)-1) scaling even when "
            "expanded to full non-symmetric matrices (0 gain over Sym_2(F_q)), and Frobenius-invariant "
            "linearized slices of M_3(F_4) and Gab(m, d) are strictly worse (>=22 at m=6, >=20 at m=5). "
            "Breaking 13/14 (M_5), 19/20 (M_6), and O(2^(m/2)) requires leaving Frobenius-linearized "
            "field extensions for mixed-rank non-Frobenius constructions."
        ),
    }

    ok = bool(
        feas_m2f4
        and rk_m2f4 == 35
        and ver_m2f4_ns["exact_all_minors_ok"]
        and ver_m2f4_ns["is_non_symmetric"]
        and ver_m2f4_ns["n_nonzero"] == 9
        and ver_sym2f4["exact_all_minors_ok"]
        and ver_sym2f4["n_nonzero"] == 9
        and abs(parity_m4_exact - 1.0) < 1e-12
        and poly_m2f4["f2_full_rank"]
        and ver_m2f8_dual["exact_all_minors_ok"]
        and ver_m2f8_dual["is_non_symmetric"]
        and not ver_m2f8_dual["is_trace_self_adjoint_all"]
        and ver_m2f8_dual["n_nonzero"] == 21
        and ver_sym2f8_ref["exact_all_minors_ok"]
        and ver_sym2f8_ref["is_trace_self_adjoint_all"]
        and ver_sym2f8_ref["n_nonzero"] == 21
        and abs(parity_m6_dual - 1.0) < 1e-12
        and poly_m2f8_dual["f2_full_rank"]
        and float(poly_m2f8_dual["W3_walsh_unbiased"]) > 1.0
        and float(poly_m2f8_dual["W4_walsh_unbiased"]) > 1.0
        and (
            not include_live_frob_ranks
            or (
                frob_rank_audit["M6_M2F8_FULL_nonsym_FrobC6"]["plucker_rank"] == 39
                and frob_rank_audit["M6_Sym3F4_FULL_FrobC6"]["plucker_rank"] == 36
                and frob_rank_audit["M5_SymGab53_c1_FrobC5"]["plucker_rank"] == 23
            )
        )
    )

    return {
        "ok": ok,
        "schema": "hfs5.phase22.track1_field_lift_obstruction.v1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "m4_M2F4": {
            "full_space_feasible": bool(feas_m2f4),
            "full_space_plucker_rank": int(rk_m2f4),
            "exhaustive_mitm_proven_unsat_le": 8,
            "exact_t_odd_star": 9,
            "nonsym_9_10_witness": ver_m2f4_ns,
            "sym_9_10_witness": ver_sym2f4,
            "all_65536_M4_odd_parity": parity_m4_exact,
            "poly_compass": {
                "W2": poly_m2f4["W2_walsh_unbiased"],
                "W3": poly_m2f4["W3_walsh_unbiased"],
                "W4": poly_m2f4["W4_walsh_unbiased"],
                "K4_connected": poly_m2f4["K4_connected_unbiased"],
                "f2_affine_rank": poly_m2f4["f2_affine_rank"],
                "poly_compass_score": poly_m2f4["poly_compass_score"],
            },
        },
        "m6_M2F8_dual_21_22": {
            "orbit_reps_c0_c3": [list(r) for r in _M2_F8_NONSYM_DUAL_21_ORB_REPS],
            "n_expanded_keys": len(keys_m2f8_dual),
            "nonsym_dual_witness": ver_m2f8_dual,
            "sym_ref_witness": ver_sym2f8_ref,
            "random_M6_odd_parity": parity_m6_dual,
            "n_m6_samples": int(n_m6_samples),
            "poly_compass": {
                "W2": poly_m2f8_dual["W2_walsh_unbiased"],
                "W3": poly_m2f8_dual["W3_walsh_unbiased"],
                "W4": poly_m2f8_dual["W4_walsh_unbiased"],
                "K4_connected": poly_m2f8_dual["K4_connected_unbiased"],
                "z_K4_above_null": poly_m2f8_dual["z_K4_above_null"],
                "f2_affine_rank": poly_m2f8_dual["f2_affine_rank"],
                "poly_compass_score": poly_m2f8_dual["poly_compass_score"],
            },
        },
        "frob_linearized_rank_and_unsat_census": frob_rank_audit,
        "scaling_law_3_q_minus_1": scaling_law,
    }
