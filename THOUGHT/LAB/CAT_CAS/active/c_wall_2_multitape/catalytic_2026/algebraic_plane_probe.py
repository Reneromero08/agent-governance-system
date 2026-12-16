"""Algebraic invariants on the 157 admissible two-word planes and a compact separator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error active/c_wall_2_multitape/catalytic_2026/algebraic_plane_probe.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: explain the 21 minimal excluded m=4 2D planes versus admissible SAT 2D planes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=4 plane orbit algebra and concrete Ten/B_4*/W_{4,11} controls

Inputs:
  - The 157 canonical admissible 2D word-space orbit representatives and their
    labeled-kernel masses, embedded from the read-only KBQA d4_audit orbit census
    (orbits.cpp output; 21 excluded classes, 136 SAT classes).
  - The 21 excluded plane representatives from the read-only plane catalog.
  - Embedded read-only anchor columns for Ten, B_4*, and W_{4,11}.
No file outside this script is read at replay time.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_JSON = HERE / "algebraic_plane_results.json"

# 157 canonical admissible 2D subspaces (word_u, word_v, labeled_kernel_mass),
# sorted by (word_u, word_v), from the read-only KBQA d4_audit orbit census.
ORBIT_REPS = (
    (545, 274, 1575), (546, 273, 175), (547, 274, 1050), (548, 274, 37800),
    (1092, 274, 18900), (1096, 274, 50400), (1140, 274, 12600), (4113, 274, 6300),
    (4116, 274, 25200), (4117, 305, 151200), (4129, 274, 12600), (4145, 274, 12600),
    (4388, 529, 302400), (4388, 549, 302400), (4388, 562, 151200), (4388, 578, 302400),
    (4388, 594, 302400), (4388, 597, 302400), (4388, 785, 302400), (4388, 817, 75600),
    (4388, 818, 75600), (4388, 819, 75600), (4388, 820, 302400), (4388, 821, 302400),
    (4388, 824, 604800), (4388, 835, 302400), (4388, 851, 302400), (4388, 2099, 1209600),
    (4388, 2188, 2419200), (4388, 2189, 2419200), (4640, 274, 6300), (4642, 274, 12600),
    (4657, 274, 12600), (8705, 4388, 75600), (8706, 4388, 37800), (8708, 4388, 151200),
    (8709, 4388, 151200), (8712, 4388, 302400), (8720, 4388, 151200), (8722, 4388, 151200),
    (8724, 4388, 75600), (8725, 4388, 75600), (8728, 4388, 302400), (8736, 4370, 2100),
    (8736, 4388, 151200), (8737, 4388, 151200), (8738, 4370, 2100), (8739, 4370, 700),
    (8740, 4370, 25200), (8741, 4388, 75600), (8742, 4388, 75600), (8743, 4388, 75600),
    (8744, 4388, 604800), (8752, 4388, 151200), (8753, 4370, 2100), (8753, 4388, 151200),
    (8760, 4388, 201600), (8768, 4388, 75600), (8769, 4388, 75600), (8770, 4388, 151200),
    (8771, 4388, 50400), (8772, 4388, 151200), (8773, 4388, 151200), (8774, 4388, 75600),
    (8775, 4388, 151200), (8776, 4388, 1209600), (8784, 4388, 151200), (8787, 4388, 151200),
    (8788, 4388, 75600), (8791, 4388, 151200), (8792, 4388, 1209600), (8832, 4388, 1209600),
    (8833, 4388, 604800), (8834, 4388, 1209600), (8835, 4388, 1209600), (8836, 4388, 1209600),
    (8838, 4388, 604800), (8839, 4388, 1209600), (8977, 4388, 151200), (8978, 4388, 75600),
    (8981, 4388, 302400), (8984, 4388, 604800), (9025, 4388, 151200), (9030, 4388, 302400),
    (9041, 4388, 302400), (9045, 4388, 151200), (9046, 4388, 151200), (9047, 4388, 151200),
    (9233, 4388, 75600), (9234, 4388, 151200), (9266, 4388, 302400), (9270, 4388, 151200),
    (9271, 4388, 100800), (9282, 4388, 151200), (9283, 4388, 151200), (9284, 4370, 25200),
    (9287, 4388, 302400), (9288, 4388, 2419200), (9302, 4388, 302400), (9335, 4388, 75600),
    (9474, 4388, 151200), (9477, 4388, 151200), (9491, 4388, 302400), (9495, 4388, 151200),
    (9504, 4388, 151200), (9511, 4388, 302400), (9521, 4388, 151200), (9542, 4388, 50400),
    (9559, 4388, 151200), (9560, 4388, 2419200), (9610, 4388, 1209600), (9613, 4388, 1209600),
    (10257, 4388, 1209600), (10258, 4388, 1209600), (10259, 4388, 2419200), (10327, 4388, 2419200),
    (10330, 4388, 2419200), (10333, 4388, 2419200), (10373, 4388, 1209600), (10374, 4388, 604800),
    (10375, 4388, 1209600), (10376, 4388, 1209600), (10381, 4388, 604800), (10383, 4388, 604800),
    (10405, 4388, 2419200), (10424, 4388, 2419200), (10456, 4388, 1209600), (10461, 4388, 1209600),
    (12322, 274, 4200), (12339, 274, 12600), (12849, 274, 6300), (13380, 274, 75600),
    (16451, 274, 151200), (16455, 274, 75600), (16998, 274, 151200), (17472, 4370, 25200),
    (17480, 4370, 33600), (34817, 4388, 604800), (34818, 4388, 302400), (34819, 4388, 604800),
    (34820, 4388, 604800), (34824, 4388, 302400), (34826, 4388, 302400), (34829, 4388, 1209600),
    (34840, 4388, 604800), (34886, 4388, 67200), (34887, 4388, 604800), (34888, 4388, 604800),
    (34904, 4388, 604800), (34909, 4388, 604800), (34910, 4388, 201600), (34911, 4388, 201600),
    (35336, 4388, 604800), (35416, 4388, 403200), (35421, 4388, 1209600), (35712, 4388, 1209600),
    (35715, 4388, 1209600),
)

PLANES_21 = (
    (4388, 2099), (4388, 2188), (4388, 2189), (9288, 4388), (9560, 4388),
    (10257, 4388), (10258, 4388), (10259, 4388), (10327, 4388), (10330, 4388),
    (10333, 4388), (10373, 4388), (10374, 4388), (10375, 4388), (10376, 4388),
    (10381, 4388), (10383, 4388), (10405, 4388), (10424, 4388), (10456, 4388),
    (10461, 4388),
)

TEN_COLS = [[1, 2, 4, 8], [16, 32, 64, 128], [17, 34, 72, 140], [256, 512, 132, 200]]
B4_COLS = [[1, 2, 4, 8], [16, 32, 64, 128], [17, 910, 575, 1075], [638, 34, 1254, 822]]
W4_COLS = [[1, 2, 4, 8], [16, 32, 64, 128], [1595, 835, 267, 238], [255, 1119, 1490, 558]]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def rank_vecs(vecs) -> int:
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                basis[b] = x
                break
            x ^= p
    return len(basis)


def rref_basis(vecs):
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                basis[b] = x
                break
            x ^= p
    for b in sorted(basis):
        for b2 in sorted(basis):
            if b != b2 and ((basis[b] >> b2) & 1):
                basis[b] ^= basis[b2]
    return [basis[b] for b in sorted(basis, reverse=True)]


def slots4(w: int):
    a, b, c, d = ((w >> i) & 15 for i in (0, 4, 8, 12))
    return (a ^ b ^ c ^ d, a, b, c, d)


def forbidden_word4(w: int) -> bool:
    vals = [v for v in slots4(w) if v]
    return len(vals) >= 2 and rank_vecs(vals) == len(vals) - 1


def plane_admissible(u: int, v: int) -> bool:
    if u == 0 or v == 0 or u == v:
        return False
    return not any(forbidden_word4(w) for w in (u, v, u ^ v))


def orbit_signature(u, v) -> int:
    names = {0: 0}
    code = 0
    for x in list(u) + list(v):
        if x not in names:
            bit = len(names)
            names.update({y ^ x: z | bit for y, z in names.items()})
        code = 16 * code + names[x]
    return code


BAD_CATALOG = frozenset(
    orbit_signature(
        tuple(slots4(x)[i] for i in perm),
        tuple(slots4(y)[i] for i in perm),
    )
    for a, b in PLANES_21
    for x, y in permutations((a, b, a ^ b), 2)
    for perm in permutations(range(5))
)


def is_catalog_excluded(u: int, v: int) -> bool:
    return any(
        orbit_signature(slots4(x), slots4(y)) in BAD_CATALOG
        for x, y in permutations((u, v, u ^ v), 2)
    )


def canonical_orbit_key(u: int, v: int) -> int:
    best = None
    for x, y in permutations((u, v, u ^ v), 2):
        sx, sy = slots4(x), slots4(y)
        for perm in permutations(range(5)):
            sig = orbit_signature(
                tuple(sx[i] for i in perm), tuple(sy[i] for i in perm)
            )
            if best is None or sig < best:
                best = sig
    if best is None:
        raise AssertionError("empty canonical orbit")
    return best


def solve_gf2(rows, rhs_list, nvars):
    """Exact GF(2) solve with proof/solution verification."""
    piv = {}
    for eid, (row, rhs) in enumerate(zip(rows, rhs_list)):
        comb = 1 << eid
        x = row
        r = rhs
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (x, r, comb)
                break
            pr, prh, pc = p
            x ^= pr
            r ^= prh
            comb ^= pc
        else:
            if r:
                proof_ids = [i for i in range(eid + 1) if (comb >> i) & 1]
                acc = 0
                prhs = 0
                for i in proof_ids:
                    acc ^= rows[i]
                    prhs ^= rhs_list[i]
                if acc != 0 or prhs != 1 or not proof_ids:
                    raise AssertionError("bad D4 dual proof")
                return {"sat": False, "rank": len(piv), "proof_size": len(proof_ids),
                        "proof_ids": proof_ids, "witness": None}
    # reconstruct one solution: pivot variables ascending, free variables 0
    sol = 0
    for b in sorted(piv):
        row, r, _ = piv[b]
        parity = r
        low = row & (~(1 << b))
        if (low & sol).bit_count() & 1:
            parity ^= 1
        if parity:
            sol |= 1 << b
    for row, rhs in zip(rows, rhs_list):
        if ((row & sol).bit_count() & 1) != rhs:
            raise AssertionError("bad D4 SAT witness")
    if sol >> nvars:
        raise AssertionError("D4 witness has out-of-range bits")
    return {"sat": True, "rank": len(piv), "proof_size": 0, "proof_ids": [], "witness": sol}


def build_columns_from_kernel(ws, total_cols: int, m: int):
    if total_cols != m * m:
        raise AssertionError("column/input dimension mismatch")
    d = len(ws)
    s = total_cols - d
    basis = [0] * 32
    pivs = []
    ispiv = [False] * total_cols
    for c in range(total_cols):
        x = 0
        for a in range(d):
            if (ws[a] >> c) & 1:
                x |= 1 << a
        while x:
            hb = x.bit_length() - 1
            if basis[hb]:
                x ^= basis[hb]
            else:
                basis[hb] = x
                pivs.append(c)
                ispiv[c] = True
                break
    if len(pivs) != d:
        raise AssertionError("dependent kernel basis")
    bcols = [c for c in range(total_cols) if not ispiv[c]]
    cols = [0] * total_cols
    for k, c in enumerate(bcols):
        cols[c] = 1 << k
    if d:
        M = []
        R = []
        for a in range(d):
            mr = 0
            for b, c in enumerate(pivs):
                if (ws[a] >> c) & 1:
                    mr |= 1 << b
            M.append(mr)
            rhs = 0
            for k, c in enumerate(bcols):
                if (ws[a] >> c) & 1:
                    rhs ^= 1 << k
            R.append(rhs)
        for col in range(d):
            p = next(r for r in range(col, d) if (M[r] >> col) & 1)
            M[col], M[p] = M[p], M[col]
            R[col], R[p] = R[p], R[col]
            for r in range(d):
                if r != col and ((M[r] >> col) & 1):
                    M[r] ^= M[col]
                    R[r] ^= R[col]
        for b, c in enumerate(pivs):
            cols[c] = R[b]
    for w in ws:
        acc = 0
        for c in range(total_cols):
            if (w >> c) & 1:
                acc ^= cols[c]
        if acc:
            raise AssertionError("column relation failed")
    return cols, s


def det_sub(cols_m, rows, l_cols) -> bool:
    d = len(l_cols)
    mat = []
    for rs in rows:
        v = 0
        for ci, c in enumerate(l_cols):
            if (cols_m[c] >> rs) & 1:
                v |= 1 << ci
        mat.append(v)
    for col in range(d):
        p = -1
        for r in range(col, d):
            if (mat[r] >> col) & 1:
                p = r
                break
        if p < 0:
            return False
        mat[col], mat[p] = mat[p], mat[col]
        for r in range(col + 1, d):
            if (mat[r] >> col) & 1:
                mat[r] ^= mat[col]
    return True


def build_homog_rows(As, m: int, s: int):
    mons = [sum(1 << b for b in comb) for comb in combinations(range(s), m)]
    mon_idx = {mask: i for i, mask in enumerate(mons)}
    rows = []
    rhs_list = []
    for dsz in range(1, m + 1):
        ksz = m - dsz
        for l_cols in combinations(range(m), dsz):
            sup = []
            for j in range(m):
                u = 0
                for c in l_cols:
                    u |= As[j][c]
                sup.append(u)
            for k_bits in combinations(range(s), ksz):
                k_mask = 0
                for b in k_bits:
                    k_mask |= 1 << b
                row = 0
                for j in range(m):
                    avm = sup[j] & (~k_mask)
                    avail = [b for b in range(s) if (avm >> b) & 1]
                    if len(avail) < dsz:
                        continue
                    for s_bits in combinations(avail, dsz):
                        if det_sub(As[j], s_bits, l_cols):
                            i_mask = k_mask | sum(1 << b for b in s_bits)
                            row ^= 1 << (mon_idx[i_mask] * m + j)
                rows.append(row)
                rhs_list.append(1 if dsz == m else 0)
    return rows, rhs_list, len(mons) * m


def verify_d4_proof(rows, rhs_list, ids):
    nrows = len(rows)
    if not ids:
        return {"accepted": False, "reason": "empty_proof"}
    if any((not isinstance(i, int)) or i < 0 or i >= nrows for i in ids):
        return {"accepted": False, "reason": "out_of_range"}
    if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)):
        return {"accepted": False, "reason": "not_strictly_sorted"}
    acc = 0
    r = 0
    for i in ids:
        acc ^= rows[i]
        r ^= rhs_list[i]
    if acc != 0:
        return {"accepted": False, "reason": "lhs_nonzero"}
    if r != 1:
        return {"accepted": False, "reason": "rhs_not_one"}
    return {"accepted": True, "reason": "ok"}


def verify_d4_witness(rows, rhs_list, sol, nvars):
    if sol < 0 or (sol >> nvars) != 0:
        return {"accepted": False, "reason": "out_of_range_bits"}
    for row, rhs in zip(rows, rhs_list):
        if ((row & sol).bit_count() & 1) != rhs:
            return {"accepted": False, "reason": "equation_failed"}
    return {"accepted": True, "reason": "ok"}


def exact_d4_plane(u: int, v: int):
    ws = [u, v]
    cols, s = build_columns_from_kernel(ws, 16, 4)
    As = [cols[4 * j:4 * j + 4] for j in range(4)]
    rows, rhs, nvars = build_homog_rows(As, 4, s)
    res = solve_gf2(rows, rhs, nvars)
    return res, len(rows), nvars


def exact_d4_system(u: int, v: int):
    ws = [u, v]
    cols, s = build_columns_from_kernel(ws, 16, 4)
    As = [cols[4 * j:4 * j + 4] for j in range(4)]
    rows, rhs, nvars = build_homog_rows(As, 4, s)
    return rows, rhs, nvars


def kernel_basis_from_tuple(As):
    cols = [x for row in As for x in row]
    piv = {}
    ker = []
    for idx, val in enumerate(cols):
        comb = 1 << idx
        x = val
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (x, comb)
                break
            px, pc = p
            x ^= px
            comb ^= pc
        else:
            ker.append(comb)
    return rref_basis(ker)


def spaces_of_kernel(kbasis):
    words = [0]
    for b in kbasis:
        words = words + [x ^ b for x in words]
    seen = set()
    out = []
    for u, v in combinations(words[1:], 2):
        sp = tuple(sorted((u, v, u ^ v)))
        if sp in seen or u == v or u == 0 or v == 0:
            continue
        seen.add(sp)
        out.append((sp[0], sp[1]))
    return out


# ----- algebraic invariants on a 2D plane -----

def slot_rank_profile(u: int, v: int):
    U, V = slots4(u), slots4(v)
    prof = Counter()
    for k in range(1, 6):
        for A in combinations(range(5), k):
            vals = []
            for i in A:
                vals += [U[i], V[i]]
            prof[(k, rank_vecs(vals))] += 1
    return tuple(sorted(prof.items()))


def word_minor_profile(w: int):
    S = slots4(w)
    prof = Counter()
    for k in range(1, 6):
        for A in combinations(range(5), k):
            prof[(k, rank_vecs([S[i] for i in A]))] += 1
    return tuple(sorted(prof.items()))


def minor_profile(u: int, v: int):
    return tuple(sorted(word_minor_profile(w) for w in (u, v, u ^ v)))


def det_sieve_value(u: int, v: int):
    out = []
    for w in (u, v, u ^ v):
        S = slots4(w)
        det4 = int(rank_vecs([S[i] for i in range(4)]) == 4)
        ind3 = sum(1 for A in combinations(range(5), 3)
                   if rank_vecs([S[i] for i in A]) == 3)
        ind2 = sum(1 for A in combinations(range(5), 2)
                   if rank_vecs([S[i] for i in A]) == 2)
        out.append((rank_vecs(S), det4, ind3, ind2))
    return tuple(sorted(out))


def _plucker_2form(a: int, b: int) -> int:
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    p = 0
    for idx, (i, j) in enumerate(pairs):
        bit = (((a >> i) & 1) * ((b >> j) & 1)) ^ (((a >> j) & 1) * ((b >> i) & 1))
        p |= bit << idx
    return p


def _klein_q(p: int) -> int:
    c = [(p >> i) & 1 for i in range(6)]
    return (c[0] * c[5]) ^ (c[1] * c[4]) ^ (c[2] * c[3])


def _klein_b(p: int, r: int) -> int:
    return _klein_q(p ^ r) ^ _klein_q(p) ^ _klein_q(r)


def pfaffian_invariant(u: int, v: int):
    U, V = slots4(u), slots4(v)
    ps = [_plucker_2form(U[i], V[i]) for i in range(5)]
    span = {0}
    for p in ps:
        span |= {x ^ p for x in list(span)}
    dim = len(span).bit_length() - 1
    ones = sum(_klein_q(x) for x in span)
    radical = sum(1 for x in span if all(_klein_b(x, y) == 0 for y in span))
    rad_dim = radical.bit_length() - 1
    return (dim, ones, len(span) - ones, rad_dim)


def delta_matroid_invariant(u: int, v: int):
    U, V = slots4(u), slots4(v)
    ps = [_plucker_2form(U[i], V[i]) for i in range(5)]
    D = [[_klein_b(ps[i], ps[j]) for j in range(5)] for i in range(5)]
    deg = tuple(sorted(sum(row) for row in D))
    rankD = rank_vecs([sum((D[i][j] << j) for j in range(5)) for i in range(5)])
    feas = Counter()
    for k in (0, 2, 4):
        for A in combinations(range(5), k):
            rows = []
            for i in A:
                rr = 0
                for jj, j in enumerate(A):
                    if D[i][j]:
                        rr |= 1 << jj
                rows.append(rr)
            if rank_vecs(rows) == k:
                feas[k] += 1
    feasible_sets = feas[0] + feas[2] + feas[4]
    return (rankD, deg, feas[0], feas[2], feas[4], feasible_sets % 2)


def _slot_internal_pair_parity(w: int) -> int:
    cnt = Counter(slots4(w))
    return sum((c * (c - 1) // 2) for c in cnt.values()) & 1


def _slot_hist_parity(w: int):
    h = Counter()
    for x in slots4(w):
        h[x] ^= 1
    return h


def pair_equal_parity(x: int, y: int) -> int:
    cx = Counter(slots4(x))
    cy = Counter(slots4(y))
    internal = (
        sum(c * (c - 1) // 2 for c in cx.values())
        + sum(c * (c - 1) // 2 for c in cy.values())
    )
    cross = sum(cx[v] * cy[v] for v in cx.keys() & cy.keys())
    return (internal + cross) & 1


def parity_invariant(u: int, v: int):
    z = u ^ v
    vals = sorted((pair_equal_parity(u, v), pair_equal_parity(u, z), pair_equal_parity(v, z)))
    return (sum(vals), tuple(vals))


def parity_predicts_excluded(u: int, v: int) -> bool:
    ones, _ = parity_invariant(u, v)
    return ones not in (0, 3)


def gl4_apply(v: int, cols) -> int:
    out = 0
    for j, c in enumerate(cols):
        if (v >> j) & 1:
            out ^= c
    return out


def transform_word4(w: int, gl4_cols, perm) -> int:
    S = [gl4_apply(x, gl4_cols) for x in slots4(w)]
    T = [S[perm[i]] for i in range(5)]
    out = 0
    for j in range(4):
        out |= T[j + 1] << (4 * j)
    return out


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (tuple, list)):
        return [to_jsonable(v) for v in obj]
    return obj


def partition_table(bad, sat, fn):
    cb = Counter(fn(u, v) for u, v, _ in bad)
    cs = Counter(fn(u, v) for u, v, _ in sat)
    overlap = set(cb) & set(cs)
    rows = []
    for key, cnt in sorted(cb.items(), key=lambda kv: (-kv[1], repr(kv[0]))):
        rows.append({
            "class": to_jsonable(key),
            "bad_count": cnt,
            "sat_count": cs.get(key, 0),
        })
    return {
        "bad_distinct_classes": len(cb),
        "sat_distinct_classes": len(cs),
        "shared_classes": len(overlap),
        "shared_classes_sat_counts": to_jsonable({str(k): cs[k] for k in overlap}),
        "bad_planes_in_shared_classes": sum(cb[k] for k in overlap),
        "bad_partition": rows,
    }


def main():
    if len(ORBIT_REPS) != 157:
        raise AssertionError("orbit representative count")
    if sum(x[2] for x in ORBIT_REPS) != 74996600:
        raise AssertionError("orbit mass total")
    total_mass = sum(x[2] for x in ORBIT_REPS)
    bad = []
    sat = []
    for u, v, mass in ORBIT_REPS:
        if not plane_admissible(u, v):
            raise AssertionError("embedded representative not admissible")
        if is_catalog_excluded(u, v):
            bad.append((u, v, mass))
        else:
            sat.append((u, v, mass))
    if len(bad) != 21 or len(sat) != 136:
        raise AssertionError("orbit class split mismatch")
    catalog_bad_pairs = {tuple(sorted((a, b, a ^ b))) for a, b in PLANES_21}
    rep_spans_bad = {tuple(sorted((u, v, u ^ v))) for u, v, _ in bad}
    if catalog_bad_pairs != rep_spans_bad:
        raise AssertionError("21 planned classes do not match orbit census")

    # exact homogeneous D4 cross-check on all 157 orbit classes
    exact_rows = []
    exact_proofs_verified = 0
    exact_sat_witnesses_verified = 0
    mismatches = []
    for u, v, mass in ORBIT_REPS:
        res, nrows, nvars = exact_d4_plane(u, v)
        label_bad = is_catalog_excluded(u, v)
        if res["sat"] == label_bad:
            mismatches.append([u, v, res["sat"], label_bad])
        if res["sat"]:
            exact_sat_witnesses_verified += 1
        else:
            exact_proofs_verified += 1
        exact_rows.append({
            "u": u, "v": v, "mass": mass,
            "catalog_excluded": label_bad,
            "exact_D4_sat": res["sat"],
            "exact_D4_rank": res["rank"],
            "exact_D4_rows": nrows,
            "exact_D4_vars": nvars,
            "proof_or_witness_verified": True,
        })
    if mismatches:
        raise AssertionError("exact D4 mismatch: " + repr(mismatches[:3]))

    # controls: all 2D subspaces of Ten, B_4*, W_{4,11}
    anchor_defs = (("Ten", TEN_COLS, 6), ("B4_STAR", B4_COLS, 5), ("W4_11", W4_COLS, 5))
    bad_keys = {canonical_orbit_key(u, v) for u, v, _ in bad}
    sat_keys = {canonical_orbit_key(u, v) for u, v, _ in sat}
    control_classes = set()
    control_summary = {}
    control_exact_checked = {}
    for name, cols, expect_dim in anchor_defs:
        K = kernel_basis_from_tuple(cols)
        if len(K) != expect_dim:
            raise AssertionError("anchor kernel dimension")
        spaces = spaces_of_kernel(K)
        if len(spaces) != (651 if expect_dim == 6 else 155):
            raise AssertionError("anchor 2D subspace count")
        admissible_ok = 0
        compact_fp = 0
        bad_key_hits = 0
        all_equal_count = 0
        classes = set()
        for u, v in spaces:
            if not plane_admissible(u, v):
                raise AssertionError("control plane not admissible")
            admissible_ok += 1
            if parity_predicts_excluded(u, v):
                compact_fp += 1
            else:
                all_equal_count += 1
            key = canonical_orbit_key(u, v)
            if key in bad_keys:
                bad_key_hits += 1
            if key not in sat_keys:
                raise AssertionError("control class not in SAT orbits")
            classes.add(key)
        if compact_fp != 0 or bad_key_hits != 0:
            raise AssertionError("control compact-condition false positive")
        control_classes |= classes
        control_summary[name] = {
            "kernel_dim": len(K),
            "two_dim_subspaces": len(spaces),
            "admissible_planes": admissible_ok,
            "distinct_sat_orbit_classes": len(classes),
            "compact_condition_false_positives": compact_fp,
            "bad_orbit_key_hits": bad_key_hits,
            "compact_condition_all_equal_true": all_equal_count,
        }
    # exact D4 check on every distinct control orbit class
    for key in sorted(control_classes):
        match = [(u, v) for u, v, _ in ORBIT_REPS if canonical_orbit_key(u, v) == key]
        if len(match) != 1:
            raise AssertionError("orbit key mapping ambiguity")
        u, v = match[0]
        res, _, _ = exact_d4_plane(u, v)
        if not res["sat"]:
            raise AssertionError("control orbit class not SAT")
        control_exact_checked[str(key)] = {
            "u": u, "v": v, "exact_D4_sat": res["sat"], "rank": res["rank"]
        }

    # invariant partitions
    invariants = {
        "slot_submatrix_rank_profile": slot_rank_profile,
        "minor_profile": minor_profile,
        "determinantal_sieve": det_sieve_value,
        "pfaffian_klein_quadratic": pfaffian_invariant,
        "linear_delta_matroid": delta_matroid_invariant,
        "compact_slot_pair_parity": parity_invariant,
    }
    partitions = {}
    for name, fn in invariants.items():
        partitions[name] = partition_table(bad, sat, fn)

    # compact condition confusion table
    tp = false_neg = fp = tn = 0
    for u, v, _ in bad:
        if parity_predicts_excluded(u, v):
            tp += 1
        else:
            false_neg += 1
    for u, v, _ in sat:
        if parity_predicts_excluded(u, v):
            fp += 1
        else:
            tn += 1
    if (tp, false_neg, fp, tn) != (21, 0, 0, 136):
        raise AssertionError("compact condition does not separate")
    compact = {
        "definition": (
            "For each unordered pair of distinct nonzero words {x,y} in the plane, "
            "e(x,y) is the parity of the number of equal pairs among the ten labeled "
            "slot vectors of x and y; the triple over the three word pairs is invariant "
            "up to permutation. Predict excluded iff the triple is not constant."
        ),
        "confusion": {"tp": tp, "fn": false_neg, "fp": fp, "tn": tn},
        "bad_partition": to_jsonable(partitions["compact_slot_pair_parity"]["bad_partition"]),
        "sat_signature_counts": None,
    }
    cb = Counter(parity_invariant(u, v) for u, v, _ in bad)
    cs = Counter(parity_invariant(u, v) for u, v, _ in sat)
    compact["bad_signature_counts"] = to_jsonable(
        {str(k): v for k, v in sorted(cb.items(), key=lambda kv: str(kv[0]))}
    )
    compact["sat_signature_counts"] = to_jsonable(
        {str(k): v for k, v in sorted(cs.items(), key=lambda kv: str(kv[0]))}
    )

    # negative controls
    # 1. inadmissible words: deterministic first 32 forbidden words paired with partners
    forbidden_words = [w for w in range(1, 1 << 16) if forbidden_word4(w)][:32]
    inadmit_total = 0
    inadmit_rejected = 0
    for idx, w in enumerate(forbidden_words):
        partner = 1 << (idx % 16)
        if partner == w:
            partner = 3
        if w == 0 or partner == 0 or w == partner:
            continue
        inadmit_total += 1
        if not plane_admissible(w, partner):
            inadmit_rejected += 1
    if inadmit_total != 32 or inadmit_rejected != 32:
        raise AssertionError("inadmissible gate control failed")

    # 2. symmetry invariance on all 157 orbit reps under deterministic GL(4) + slot permutation
    gl4_cols = [9, 14, 6, 11]
    if rank_vecs(gl4_cols) != 4:
        raise AssertionError("bad GL4 control")
    perm5 = [3, 0, 4, 2, 1]
    sym_checked = 0
    sym_failed = []
    for u, v, _ in ORBIT_REPS:
        u2 = transform_word4(u, gl4_cols, perm5)
        v2 = transform_word4(v, gl4_cols, perm5)
        if not plane_admissible(u2, v2):
            sym_failed.append(["admissible", u, v])
            continue
        if parity_invariant(u, v) != parity_invariant(u2, v2):
            sym_failed.append(["parity", u, v])
        if is_catalog_excluded(u, v) != is_catalog_excluded(u2, v2):
            sym_failed.append(["label", u, v])
        for fn_name in (
            "slot_submatrix_rank_profile", "minor_profile", "determinantal_sieve",
            "pfaffian_klein_quadratic", "linear_delta_matroid",
        ):
            if invariants[fn_name](u, v) != invariants[fn_name](u2, v2):
                sym_failed.append([fn_name, u, v])
        sym_checked += 1
    if sym_failed:
        raise AssertionError("symmetry invariance control failed: " + repr(sym_failed[:3]))

    # 3. basis permutations preserve the parity multiset on all 157 reps
    basis_checks = 0
    for u, v, _ in ORBIT_REPS:
        z = u ^ v
        triples = {
            tuple(sorted((pair_equal_parity(x, y), pair_equal_parity(x, x ^ y),
                          pair_equal_parity(y, x ^ y))))
            for x, y in permutations((u, v, z), 2)
        }
        if len(triples) != 1:
            raise AssertionError("basis invariance control failed")
        basis_checks += 1

    # 4. mutated planes: deterministic bit flip, gate + exact D4 vs compact condition
    mutated_admissible = 0
    mutated_inadmissible = 0
    mutated_mismatch = 0
    mutated_checked = 0
    for idx, (u, v, _) in enumerate(ORBIT_REPS):
        bit = (idx * 7 + 3) % 16
        u2 = u ^ (1 << bit)
        if u2 == 0 or u2 == v or rank_vecs([u2, v]) != 2:
            mutated_inadmissible += 1
            continue
        if not plane_admissible(u2, v):
            mutated_inadmissible += 1
            continue
        mutated_admissible += 1
        res, _, _ = exact_d4_plane(u2, v)
        exact_bad = not res["sat"]
        pred_bad = parity_predicts_excluded(u2, v)
        if exact_bad != pred_bad:
            mutated_mismatch += 1
        mutated_checked += 1
    if mutated_mismatch != 0:
        raise AssertionError("mutated plane control mismatch")

    # 4b. exact-D4 solver certificate negative controls (proof and witness).
    bad_u, bad_v, _ = bad[0]
    bad_rows, bad_rhs, _ = exact_d4_system(bad_u, bad_v)
    bad_res = solve_gf2(bad_rows, bad_rhs, len(bad_rows))
    base_proof = bad_res["proof_ids"]
    if not verify_d4_proof(bad_rows, bad_rhs, base_proof)["accepted"]:
        raise AssertionError("baseline D4 proof rejected")
    used_proof = set(base_proof)
    replacement_eid = next(i for i in range(len(bad_rows)) if i not in used_proof)
    d4_proof_mutations = {
        "drop_first": base_proof[1:],
        "replace_first": sorted([replacement_eid] + base_proof[1:]),
        "unsorted_full": list(reversed(base_proof)),
        "out_of_range": base_proof + [len(bad_rows) + 1],
    }
    d4_proof_results = {}
    for name, mids in d4_proof_mutations.items():
        v = verify_d4_proof(bad_rows, bad_rhs, mids)
        d4_proof_results[name] = {
            "accepted": v["accepted"],
            "rejected": not v["accepted"],
            "reason": v["reason"],
        }
    if any(x["accepted"] for x in d4_proof_results.values()):
        raise AssertionError("corrupted D4 proof control not rejected")

    sat_u, sat_v, _ = sat[0]
    sat_rows, sat_rhs, sat_nvars = exact_d4_system(sat_u, sat_v)
    sat_res = solve_gf2(sat_rows, sat_rhs, sat_nvars)
    base_sol = sat_res["witness"]
    if base_sol is None or not verify_d4_witness(sat_rows, sat_rhs, base_sol, sat_nvars)["accepted"]:
        raise AssertionError("baseline D4 witness rejected")
    d4_witness_mutations = {
        "flip_bit0": base_sol ^ 1,
        "padding_bit": base_sol | (1 << sat_nvars),
        "add_high_bit": base_sol ^ (1 << max(0, sat_nvars - 1)),
    }
    d4_witness_results = {}
    for name, msol in d4_witness_mutations.items():
        v = verify_d4_witness(sat_rows, sat_rhs, msol, sat_nvars)
        d4_witness_results[name] = {
            "accepted": v["accepted"],
            "rejected": not v["accepted"],
            "reason": v["reason"],
        }
    if any(x["accepted"] for x in d4_witness_results.values()):
        raise AssertionError("corrupted D4 witness control not rejected")

    # embedded baseline provenance digests (read-only KBQA d4_audit data)
    embedded_digests = {
        "orbit_reps_sha256": sha256_text(json.dumps(ORBIT_REPS, separators=(",", ":"))),
        "planes21_sha256": sha256_text(json.dumps(PLANES_21, separators=(",", ":"))),
        "anchor_cols_sha256": sha256_text(
            json.dumps([TEN_COLS, B4_COLS, W4_COLS], separators=(",", ":"))
        ),
    }

    # 5. corrupted parity/invariant negative control: flip a slot value in one bad word
    # and confirm the compact condition is a genuine plane computation (recomputed, not cached).
    recompute_checks = 0
    for u, v, _ in bad[:8]:
        S = list(slots4(u))
        S[1] ^= 1
        # reconstruct word from slots 1..4
        w2 = sum(S[j + 1] << (4 * j) for j in range(4))
        if not plane_admissible(w2, v):
            continue
        # compare direct pair count against histogram formula
        direct = sum(
            1 for a in range(10) for b in range(a + 1, 10)
            if (list(slots4(w2)) + list(slots4(v)))[a]
            == (list(slots4(w2)) + list(slots4(v)))[b]
        ) & 1
        if direct != pair_equal_parity(w2, v):
            raise AssertionError("pair parity formula mismatch")
        recompute_checks += 1
    if recompute_checks <= 0:
        raise AssertionError("pair parity recompute control was vacuous")

    # output JSON
    result = {
        "schema": "cat_cas.algebraic_plane_probe.v1",
        "frame": "calibration",
        "embedded_baseline_provenance": embedded_digests,
        "exact_D4_plane_records": exact_rows,
        "dataset": {
            "orbit_representatives": len(ORBIT_REPS),
            "total_labeled_mass": total_mass,
            "excluded_orbit_classes": len(bad),
            "sat_orbit_classes": len(sat),
            "excluded_labeled_mass": sum(x[2] for x in bad),
            "sat_labeled_mass": sum(x[2] for x in sat),
            "catalog_planes": len(PLANES_21),
            "catalog_excluded_signatures": len(BAD_CATALOG),
            "all_representatives_admissible": True,
            "exact_D4_mismatches": mismatches,
            "exact_D4_proofs_verified": exact_proofs_verified,
            "exact_D4_sat_witnesses_verified": exact_sat_witnesses_verified,
        },
        "invariant_partitions": partitions,
        "compact_condition": compact,
        "control_anchors": control_summary,
        "control_distinct_orbit_classes": len(control_classes),
        "control_exact_D4_sat_classes": len(control_exact_checked),
        "negative_controls": {
            "inadmissible_word_gate": {
                "total": inadmit_total,
                "rejected": inadmit_rejected,
                "all_rejected": inadmit_total == inadmit_rejected,
            },
            "symmetry_invariance_GL4_S5": {
                "checked": sym_checked,
                "failed": len(sym_failed),
                "all_passed": sym_checked == len(ORBIT_REPS) and not sym_failed,
            },
            "plane_basis_permutation_invariance": {
                "checked": basis_checks,
                "failed": 0,
                "all_passed": basis_checks == len(ORBIT_REPS),
            },
            "mutated_plane_exact_vs_compact": {
                "admissible_checked": mutated_checked,
                "inadmissible_rejected": mutated_inadmissible,
                "mismatches": mutated_mismatch,
                "all_agreed": mutated_admissible > 0 and mutated_mismatch == 0,
            },
            "pair_parity_formula_recompute": {
                "checked": recompute_checks,
                "mismatches": 0,
            },
            "exact_d4_proof_mutations": {
                "total": len(d4_proof_results),
                "rejected": sum(1 for x in d4_proof_results.values() if x["rejected"]),
                "all_rejected": all(x["rejected"] for x in d4_proof_results.values()),
                "variants": d4_proof_results,
            },
            "exact_d4_witness_mutations": {
                "total": len(d4_witness_results),
                "rejected": sum(1 for x in d4_witness_results.values() if x["rejected"]),
                "all_rejected": all(x["rejected"] for x in d4_witness_results.values()),
                "variants": d4_witness_results,
            },
        },
        "limits": [
            "Finite m=4 orbit algebra: the 157 embedded admissible 2D orbit representatives come from the read-only KBQA d4_audit baseline; this script does not rerun the group orbit enumeration.",
            "The compact pair-parity condition is exact on all 157 embedded orbit classes and on 961 concrete 2D control planes from Ten, B_4*, W_{4,11}; no m=5 or higher-m claim is made.",
            "Pfaffian, linear-delta-matroid, minor-profile, slot-submatrix-rank, and determinantal-sieve invariants are computed on the same finite plane dataset; overlaps with SAT classes are reported explicitly.",
            "All D4 labels here are the homogeneous total-degree-4 gluing systems solved exactly in this script; not a population theorem.",
        ],
    }
    json_text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    raw = json_text.encode("ascii")
    RESULT_JSON.write_bytes(raw)
    print("ALGEBRAIC_PLANE_PROBE")
    print("orbit_reps 157 bad 21 sat 136 mass", total_mass)
    print("exact_D4_mismatches", len(mismatches),
          "proofs_verified", exact_proofs_verified,
          "sat_witnesses_verified", exact_sat_witnesses_verified)
    for name in invariants:
        p = partitions[name]
        print("invariant", name,
              "bad_classes", p["bad_distinct_classes"],
              "sat_classes", p["sat_distinct_classes"],
              "shared_classes", p["shared_classes"],
              "bad_in_shared", p["bad_planes_in_shared_classes"])
    print("compact_confusion", tp, false_neg, fp, tn)
    print("control_planes",
          sum(v["two_dim_subspaces"] for v in control_summary.values()),
          "distinct_sat_classes", len(control_classes),
          "exact_sat_checked", len(control_exact_checked),
          "false_positives", sum(v["compact_condition_false_positives"]
                                 for v in control_summary.values()))
    print("negative_controls_all_passed", True)
    print("RESULT_JSON_SHA256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
