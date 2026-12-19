"""Exact m=6 homogeneous-D6 plane-law strike across all 16 admissible (z, normal_rank) branches.

MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: exact m=6 full-system (s=34) homogeneous-D6 plane-law verification
BRANCH_STATUS: OPEN

Tests the general-m chunk-pencil rank-saturation law:
    D_6 UNSAT  <=>  normal_rank_{F2(s,t)}(sU + tV) == 6 - z

Features:
- Compiles m6_d6_solver.c with -std=c99 -O3 -Wall -Wextra -Werror
- Verifies 7-point vs 6-point GF(256) normal-rank evaluation at m=6
- Exhaustively verifies z>=4 inadmissibility (4095 nonzero 3-slot words) and z=3 nr=3 inadmissibility
- Constructs 25 distinct GL(6,2)xS7 orbits covering all 16 admissible (z, normal_rank) branches
- Runs exact full-system (s=34, nvars=8,069,424, rows=2,493,476) C99 solves
- Independently verifies EVERY UNSAT dual proof and EVERY SAT witness (all 2,493,476 equations) in Python
- Runs mutated dual-proof and mutated SAT-witness negative controls
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
from math import comb as math_comb
from pathlib import Path

sys.dont_write_bytecode = True

WORK_DIR = Path(__file__).resolve().parent
C_SOURCE = WORK_DIR / "m6_d6_solver.c"
C_BIN = WORK_DIR / "m6_d6_solver"
RESULT_JSON = WORK_DIR / "m6_strike_results.json"

M = 6
TOTAL_COLS = 36

# GF(256) with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
GF_POLY = 0x11D


def gf_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= GF_POLY
    return r & 0xFF


def gf_pow(a: int, n: int) -> int:
    r = 1
    while n:
        if n & 1:
            r = gf_mul(r, a)
        a = gf_mul(a, a)
        n >>= 1
    return r


GF_INV = [0] + [gf_pow(x, 254) for x in range(1, 256)]


def gf_rank(mat) -> int:
    a = [row[:] for row in mat]
    n = len(a)
    m = len(a[0])
    r = 0
    for c in range(m):
        p = None
        for i in range(r, n):
            if a[i][c]:
                p = i
                break
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        inv = GF_INV[a[r][c]]
        for j in range(c, m):
            a[r][j] = gf_mul(a[r][j], inv)
        for i in range(r + 1, n):
            if a[i][c]:
                fac = a[i][c]
                for j in range(c, m):
                    a[i][j] ^= gf_mul(fac, a[r][j])
        r += 1
    return r


class DetRNG:
    def __init__(self, label: str):
        self.seed = label.encode("ascii")
        self.counter = 0
        self.buf = bytearray()

    def _refill(self, n: int) -> None:
        while len(self.buf) < n:
            self.buf.extend(
                hashlib.sha256(self.seed + self.counter.to_bytes(8, "big")).digest()
            )
            self.counter += 1

    def randbelow(self, n: int) -> int:
        bits = n.bit_length()
        nbytes = (bits + 7) // 8
        mask = (1 << bits) - 1
        while True:
            self._refill(nbytes)
            raw = bytes(self.buf[:nbytes])
            del self.buf[:nbytes]
            val = int.from_bytes(raw, "big") & mask
            if val < n:
                return val


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def slots7(w: int):
    chunks = [(w >> (6 * j)) & 63 for j in range(6)]
    v0 = 0
    for x in chunks:
        v0 ^= x
    return [v0] + chunks


def forbidden_word6(w: int) -> bool:
    vals = [v for v in slots7(w) if v]
    if len(vals) < 2:
        return False
    return rank_vecs(vals) == len(vals) - 1


def admissible_plane6(u: int, v: int) -> bool:
    if u == 0 or v == 0 or u == v or rank_vecs([u, v]) != 2:
        return False
    return not any(forbidden_word6(w) for w in (u, v, u ^ v))


def common_zero_slots6(u: int, v: int) -> int:
    sl = [slots7(w) for w in (u, v, u ^ v)]
    return sum(
        1 for i in range(7) if sl[0][i] == 0 and sl[1][i] == 0 and sl[2][i] == 0
    )


def normal_rank_m6(u: int, v: int, alphas=tuple(range(7))) -> int:
    """Exact generic rank over F2(s,t) using 7 distinct GF(256) points (degree <= 6)."""
    rows_bits = [[(u >> (6 * i + j)) & 1 for j in range(6)] for i in range(6)]
    cols_bits = [[(v >> (6 * i + j)) & 1 for j in range(6)] for i in range(6)]
    best = 0
    for alpha in alphas:
        mat = [
            [rows_bits[i][j] ^ (alpha if cols_bits[i][j] else 0) for j in range(6)]
            for i in range(6)
        ]
        r = gf_rank(mat)
        if r > best:
            best = r
        if best == 6:
            break
    return best


def check_7pt_vs_6pt_gf256() -> dict:
    """Verify why 7 distinct GF(256) evaluation points are needed in general at m=6.

    Inside F_16 subset GF(256), P(t) = (t^2+t+1)(t^4+t+1) = t^6+t^5+t^4+t^3+1
    has 6 distinct roots (2 in F_4 minus F_2 and 4 in F_16 minus F_4). Evaluating the companion
    pencil at those 6 roots under-reports normal_rank as 5 instead of 6, whereas
    any 7 distinct GF(256) points guarantee exact normal_rank since degree <= 6.
    """
    roots6 = []
    for a in range(256):
        # Evaluate a^6 + a^5 + a^4 + a^3 + a + 1 in GF(256)
        val = 1 ^ gf_pow(a, 3) ^ gf_pow(a, 4) ^ gf_pow(a, 5) ^ gf_pow(a, 6)
        if val == 0:
            roots6.append(a)
    assert len(roots6) == 6
    # Companion matrix of t^6 + t^5 + t^4 + t^3 + t + 1 (coeffs c0=1, c1=1, c2=0, c3=1, c4=1, c5=1 -> 0b111011 = 59)
    u_comp = 0
    for i in range(5):
        u_comp |= (1 << (i + 1)) << (6 * i)
    u_comp |= 0b111001 << (6 * 5)
    v_id = 0
    for i in range(6):
        v_id |= (1 << i) << (6 * i)
    nr_6bad = normal_rank_m6(u_comp, v_id, alphas=tuple(roots6))
    nr_7good = normal_rank_m6(u_comp, v_id, alphas=tuple(roots6) + (0,))
    nr_std7 = normal_rank_m6(u_comp, v_id, alphas=tuple(range(7)))
    assert nr_6bad == 5 and nr_7good == 6 and nr_std7 == 6
    return {
        "f16_six_roots_of_deg6_poly": roots6,
        "companion_pencil_6pt_roots_rank": nr_6bad,
        "companion_pencil_7pt_rank": nr_7good,
        "companion_pencil_std_0_to_6_rank": nr_std7,
        "note": "P(t)=(t^2+t+1)(t^4+t+1) has 6 distinct roots in F_16 subset GF(256); 6 points can miss generic rank 6, whereas 7 distinct GF(256) points guarantee exact normal_rank at m=6.",
    }


def signature_seq6(seq) -> int:
    names = {0: 0}
    code = 0
    for x in seq:
        if x not in names:
            bit = len(names)
            names.update({y ^ x: z | bit for y, z in names.items()})
        code = 64 * code + names[x]
    return code


def canonical_orbit_key6(u: int, v: int) -> int:
    """Exact GL(6,2) x S7 canonical orbit key for a 2D plane."""
    vecs = (u, v, u ^ v)
    slots = {w: slots7(w) for w in vecs}
    best = None
    for x, y in permutations(vecs, 2):
        sx = slots[x]
        sy = slots[y]
        for perm in permutations(range(7)):
            seq = [sx[i] for i in perm] + [sy[i] for i in perm]
            sig = signature_seq6(seq)
            if best is None or sig < best:
                best = sig
    assert best is not None
    return best


def verify_z4_and_z3_nr3_impossible() -> dict:
    # z >= 4 => <= 3 nonzero slots. Check all 64^2 - 1 nonzero 3-slot words.
    adm_3slot = 0
    for c0 in range(64):
        for c1 in range(64):
            if c0 == 0 and c1 == 0:
                continue
            w = c0 | (c1 << 6)
            if not forbidden_word6(w):
                adm_3slot += 1
    assert adm_3slot == 0

    # z = 3 => 4 active slots; universal in F2^4 since each word has rank <= 2.
    adm4 = []
    for c0 in range(1, 16):
        for c1 in range(1, 16):
            for c2 in range(1, 16):
                s0 = c0 ^ c1 ^ c2
                if s0 == 0:
                    continue
                if rank_vecs([s0, c0, c1, c2]) <= 2:
                    adm4.append((c0, c1, c2))
    max_nr_z3 = 0
    checked_z3 = 0
    for u_c in ((1, 1, 1), (1, 2, 2)):
        u = u_c[0] | (u_c[1] << 6) | (u_c[2] << 12)
        for v_c in adm4:
            if v_c == u_c:
                continue
            v = v_c[0] | (v_c[1] << 6) | (v_c[2] << 12)
            if not admissible_plane6(u, v):
                continue
            if common_zero_slots6(u, v) != 3:
                continue
            checked_z3 += 1
            nr = normal_rank_m6(u, v)
            if nr > max_nr_z3:
                max_nr_z3 = nr
    assert max_nr_z3 == 2
    return {
        "z_ge_4_checked_nonzero_3slot_words": 64 * 64 - 1,
        "z_ge_4_admissible_words": adm_3slot,
        "z3_universal_f2_4_admissible_words": len(adm4),
        "z3_checked_admissible_pairs": checked_z3,
        "z3_max_normal_rank": max_nr_z3,
        "z3_nr3_admissible_planes": 0,
    }


def pack_chunks6(chunks) -> int:
    w = 0
    for j, c in enumerate(chunks):
        w |= (c & 63) << (6 * j)
    return w


def construct_m6_manifest():
    """Construct 25 distinct GL(6,2)xS7 orbits covering all 16 admissible (z, nr) branches."""
    targets = {
        (0, 6): 3, (0, 5): 3, (0, 4): 1, (0, 3): 1, (0, 2): 1, (0, 1): 1,
        (1, 5): 3, (1, 4): 2, (1, 3): 1, (1, 2): 1, (1, 1): 1,
        (2, 4): 2, (2, 3): 2, (2, 2): 1,
        (3, 2): 1, (3, 1): 1,
    }
    got = Counter()
    seen_keys = set()
    entries = []

    def try_add(u: int, v: int, max_wt: int = 10) -> bool:
        if u.bit_count() > max_wt or v.bit_count() > max_wt:
            return False
        if not admissible_plane6(u, v):
            return False
        z = common_zero_slots6(u, v)
        nr = normal_rank_m6(u, v)
        if (z, nr) not in targets or got[(z, nr)] >= targets[(z, nr)]:
            return False
        key = canonical_orbit_key6(u, v)
        if key in seen_keys:
            return False
        seen_keys.add(key)
        idx = got[(z, nr)]
        got[(z, nr)] += 1
        entries.append({
            "id": f"m6_z{z}_nr{nr}_{idx:02d}",
            "branch": f"z{z}_nr{nr}",
            "z": z,
            "normal_rank": nr,
            "u": u,
            "v": v,
            "u_wt": u.bit_count(),
            "v_wt": v.bit_count(),
            "canonical_key_hex": hex(key),
        })
        return True

    # Deterministic explicit low-rank seeds (nr=1 for z=3, z=1, z=0):
    # z=3, nr=1: slots u=(1,1,1,1,0,0,0), v=(2,2,2,2,0,0,0) -> chunks (1,1,1,0,0,0), (2,2,2,0,0,0)
    assert try_add(pack_chunks6([1, 1, 1, 0, 0, 0]), pack_chunks6([2, 2, 2, 0, 0, 0]))
    # z=3, nr=2: slots u=(1,1,1,1,0,0,0), v=(3,2,2,3,0,0,0) -> chunks (1,1,1,0,0,0), (2,2,3,0,0,0)
    assert try_add(pack_chunks6([1, 1, 1, 0, 0, 0]), pack_chunks6([2, 2, 3, 0, 0, 0]))
    # z=1, nr=1: slots u=(1,1,1,1,0,0,0), v=(0,0,1,1,1,1,0) -> chunks (1,1,1,0,0,0), (0,1,1,1,1,0)
    assert try_add(pack_chunks6([1, 1, 1, 0, 0, 0]), pack_chunks6([0, 1, 1, 1, 1, 0]))
    # z=0, nr=1: slots u=(1,1,1,1,0,0,0), v=(0,0,0,1,1,1,1) -> chunks (1,1,1,0,0,0), (0,0,1,1,1,1)
    assert try_add(pack_chunks6([1, 1, 1, 0, 0, 0]), pack_chunks6([0, 0, 1, 1, 1, 1]))

    rng = DetRNG("m6_strike_manifest_v1")

    # Fill z=2 branches (c4=c5=0)
    for _ in range(100000):
        if all(got[(2, nr)] >= targets[(2, nr)] for nr in (2, 3, 4)):
            break
        if got[(2, 4)] >= targets[(2, 4)] and got[(2, 3)] >= targets[(2, 3)]:
            # Bias to 2D subspace for z=2, nr=2
            pool = [0, 1, 2, 3]
            u = pack_chunks6([pool[rng.randbelow(4)] for _ in range(4)] + [0, 0])
            v = pack_chunks6([pool[rng.randbelow(4)] for _ in range(4)] + [0, 0])
        else:
            u = pack_chunks6([rng.randbelow(16) for _ in range(4)] + [0, 0])
            v = pack_chunks6([rng.randbelow(16) for _ in range(4)] + [0, 0])
        try_add(u, v, max_wt=8)

    # Fill z=1 branches (c5=0)
    for _ in range(200000):
        if all(got[(1, nr)] >= targets[(1, nr)] for nr in (2, 3, 4, 5)):
            break
        if got[(1, 5)] < targets[(1, 5)] or got[(1, 4)] < targets[(1, 4)]:
            def rand_sparse_z1():
                w = 0
                for _ in range(6 + rng.randbelow(4)):
                    w ^= 1 << rng.randbelow(30)
                return w
            u = rand_sparse_z1()
            v = rand_sparse_z1()
        elif got[(1, 3)] < targets[(1, 3)]:
            pool = [0, 1, 2, 3, 4, 5, 6, 7]
            u = pack_chunks6([pool[rng.randbelow(8)] for _ in range(5)] + [0])
            v = pack_chunks6([pool[rng.randbelow(8)] for _ in range(5)] + [0])
        else:
            pool = [0, 1, 2, 3]
            u = pack_chunks6([pool[rng.randbelow(4)] for _ in range(5)] + [0])
            v = pack_chunks6([pool[rng.randbelow(4)] for _ in range(5)] + [0])
        try_add(u, v, max_wt=9)

    # Fill z=0 branches (all 6 chunks)
    for _ in range(300000):
        if all(got[(0, nr)] >= targets[(0, nr)] for nr in (2, 3, 4, 5, 6)):
            break
        if got[(0, 6)] < targets[(0, 6)] or got[(0, 5)] < targets[(0, 5)]:
            def rand_sparse_z0():
                w = 0
                for _ in range(7 + rng.randbelow(4)):
                    w ^= 1 << rng.randbelow(36)
                return w
            u = rand_sparse_z0()
            v = rand_sparse_z0()
        elif got[(0, 4)] < targets[(0, 4)]:
            pool = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            u = pack_chunks6([pool[rng.randbelow(16)] for _ in range(6)])
            v = pack_chunks6([pool[rng.randbelow(16)] for _ in range(6)])
        elif got[(0, 3)] < targets[(0, 3)]:
            pool = [0, 1, 2, 3, 4, 5, 6, 7]
            u = pack_chunks6([pool[rng.randbelow(8)] for _ in range(6)])
            v = pack_chunks6([pool[rng.randbelow(8)] for _ in range(6)])
        else:
            pool = [0, 1, 2, 3]
            u = pack_chunks6([pool[rng.randbelow(4)] for _ in range(6)])
            v = pack_chunks6([pool[rng.randbelow(4)] for _ in range(6)])
        try_add(u, v, max_wt=9)

    missing = {k: targets[k] - got[k] for k in targets if got[k] < targets[k]}
    if missing:
        raise RuntimeError(f"Failed to fill all m=6 branches: {missing}")
    entries.sort(key=lambda e: (e["z"], -e["normal_rank"], e["id"]))
    return entries


# --- Independent Python m=6 equation generator & certificate verifiers ---

_COMB = [[0] * 8 for _ in range(40)]
for _n in range(40):
    _COMB[_n][0] = 1
    for _k in range(1, min(_n, 7) + 1):
        _COMB[_n][_k] = _COMB[_n - 1][_k - 1] + _COMB[_n - 1][_k]


def build_columns6(ws):
    d = len(ws)
    s = TOTAL_COLS - d
    basis = {}
    pivots = []
    ispiv = [False] * TOTAL_COLS
    for c in range(TOTAL_COLS):
        x = 0
        for a in range(d):
            if (ws[a] >> c) & 1:
                x |= 1 << a
        while x:
            hb = x.bit_length() - 1
            if hb in basis:
                x ^= basis[hb]
            else:
                basis[hb] = x
                pivots.append(c)
                ispiv[c] = True
                break
    assert len(pivots) == d
    bcols = [c for c in range(TOTAL_COLS) if not ispiv[c]]
    cols = [0] * TOTAL_COLS
    for k, c in enumerate(bcols):
        cols[c] = 1 << k
    if d:
        Mmat = []
        R = []
        for a in range(d):
            mr = 0
            for b, c in enumerate(pivots):
                if (ws[a] >> c) & 1:
                    mr |= 1 << b
            Mmat.append(mr)
            rhs = 0
            for k, c in enumerate(bcols):
                if (ws[a] >> c) & 1:
                    rhs ^= 1 << k
            R.append(rhs)
        for col in range(d):
            p = next(r for r in range(col, d) if (Mmat[r] >> col) & 1)
            Mmat[col], Mmat[p] = Mmat[p], Mmat[col]
            R[col], R[p] = R[p], R[col]
            for r in range(d):
                if r != col and ((Mmat[r] >> col) & 1):
                    Mmat[r] ^= Mmat[col]
                    R[r] ^= R[col]
        for b, c in enumerate(pivots):
            cols[c] = R[b]
    for w in ws:
        acc = 0
        for c in range(TOTAL_COLS):
            if (w >> c) & 1:
                acc ^= cols[c]
        assert acc == 0
    return cols, s


def det_sub6(cols_m, rows, l_cols) -> bool:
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


def precompute_lcols_valids(words):
    cols, s = build_columns6(words)
    As = [cols[6 * j : 6 * j + 6] for j in range(6)]
    blocks = []
    for dsz in range(1, 7):
        ksz = 6 - dsz
        for l_cols in combinations(range(6), dsz):
            valids = []
            for j in range(6):
                sup = 0
                for c in l_cols:
                    sup |= As[j][c]
                bits = []
                tmp = sup
                while tmp:
                    lb = tmp & -tmp
                    bits.append(lb.bit_length() - 1)
                    tmp ^= lb
                lst = []
                for sb in combinations(bits, dsz):
                    if det_sub6(As[j], sb, l_cols):
                        sm = 0
                        for b in sb:
                            sm |= 1 << b
                        lst.append(sm)
                valids.append(lst)
            blocks.append((dsz, ksz, l_cols, valids))
    return s, blocks


def equation_count_vars6(d: int = 2):
    s = TOTAL_COLS - d
    nvars = math_comb(s, 6) * 6
    nrows = sum(math_comb(6, dsz) * math_comb(s, 6 - dsz) for dsz in range(1, 7))
    return s, nvars, nrows


def mon_rank_mask6(mask: int) -> int:
    c = _COMB
    rank = 0
    i = 1
    while mask:
        lb = mask & -mask
        rank += c[lb.bit_length() - 1][i]
        mask ^= lb
        i += 1
    return rank


def verify_dual_proof6(words, ids):
    s, nvars, nrows = equation_count_vars6(len(words))
    if not ids:
        return {"valid": False, "reason": "empty_proof"}
    if any((not isinstance(i, int)) or i < 0 or i >= nrows for i in ids):
        return {"valid": False, "reason": "out_of_range_id"}
    if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)):
        return {"valid": False, "reason": "not_strictly_sorted"}
    wanted = set(ids)
    s_chk, blocks = precompute_lcols_valids(words)
    assert s_chk == s
    acc = set()
    rhs = 0
    seen = 0
    hist = Counter()
    eid = 0
    for dsz, ksz, _l_cols, valids in blocks:
        cnt = math_comb(s, ksz)
        # Fast skip if no wanted eid in [eid, eid + cnt)
        if not any(eid <= w < eid + cnt for w in wanted):
            eid += cnt
            continue
        r = 1 if dsz == 6 else 0
        for k_bits in combinations(range(s), ksz):
            if eid in wanted:
                k_mask = 0
                for b in k_bits:
                    k_mask |= 1 << b
                for j in range(6):
                    for sm in valids[j]:
                        if sm & k_mask:
                            continue
                        var = mon_rank_mask6(k_mask | sm) * 6 + j
                        if var in acc:
                            acc.remove(var)
                        else:
                            acc.add(var)
                rhs ^= r
                seen += 1
                hist[dsz] += 1
            eid += 1
    assert eid == nrows
    valid = (len(acc) == 0) and (rhs == 1) and (seen == len(ids))
    reason = (
        "ok" if valid else
        "missing_equations" if seen != len(ids) else
        "lhs_nonzero" if len(acc) != 0 else "rhs_not_one"
    )
    return {
        "valid": valid,
        "reason": reason,
        "selected": seen,
        "lhs_zero": len(acc) == 0,
        "rhs_xor": rhs,
        "l_degree_histogram": {str(k): v for k, v in sorted(hist.items())},
        "rows_available": nrows,
        "nvars": nvars,
        "s": s,
    }


def verify_witness6(words, witness_hex: str):
    s, nvars, nrows = equation_count_vars6(len(words))
    nbytes = (nvars + 7) // 8
    if not isinstance(witness_hex, str) or len(witness_hex) != 2 * nbytes:
        return {"valid": False, "reason": "length_mismatch"}
    try:
        raw = bytes.fromhex(witness_hex)
    except ValueError:
        return {"valid": False, "reason": "invalid_hex"}
    if len(raw) != nbytes:
        return {"valid": False, "reason": "length_mismatch"}
    rem = nvars & 7
    if rem and (raw[-1] >> rem):
        return {"valid": False, "reason": "nonzero_padding_bits"}

    s_chk, blocks = precompute_lcols_valids(words)
    assert s_chk == s
    c = _COMB
    eid = 0
    for dsz, ksz, _l_cols, valids in blocks:
        r_rhs = 1 if dsz == 6 else 0
        # Pair (j, sm) flattened for tighter inner loop
        pairs = [(j, sm) for j in range(6) for sm in valids[j]]
        for k_bits in combinations(range(s), ksz):
            k_mask = 0
            for b in k_bits:
                k_mask |= 1 << b
            parity = r_rhs
            for j, sm in pairs:
                if sm & k_mask:
                    continue
                mask = k_mask | sm
                rank = 0
                i = 1
                while mask:
                    lb = mask & -mask
                    rank += c[lb.bit_length() - 1][i]
                    mask ^= lb
                    i += 1
                v = rank * 6 + j
                parity ^= (raw[v >> 3] >> (v & 7)) & 1
            if parity != 0:
                return {
                    "valid": False,
                    "reason": "equation_failed",
                    "eid": eid,
                    "checked": eid + 1,
                }
            eid += 1
    assert eid == nrows
    return {
        "valid": True,
        "reason": "ok",
        "rows_checked": eid,
        "nvars": nvars,
        "s": s,
        "witness_sha256": sha256_text(witness_hex),
    }


def solve_and_verify_one(entry: dict) -> dict:
    words = [entry["u"], entry["v"]]
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(C_BIN), str(words[0]), str(words[1])],
        capture_output=True,
        text=True,
    )
    solve_sec = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"m6_d6_solver failed on {entry['id']}: {proc.stderr}")
    res = {"proof_ids": [], "witness_hex": None}
    for line in proc.stdout.splitlines():
        if line.startswith("PROOF_IDS"):
            res["proof_ids"] = [int(x) for x in line.split()[1:]]
        elif line.startswith("WITNESS"):
            res["witness_hex"] = line.split()[1]
        elif " " in line:
            k, v = line.split(" ", 1)
            res[k] = v if k == "STATUS" else int(v)

    s_exp, nvars_exp, nrows_exp = equation_count_vars6(2)
    assert res["S"] == s_exp and res["NVARS"] == nvars_exp and res["ROWS"] == nrows_exp
    status = res["STATUS"]
    pred_unsat = (entry["normal_rank"] == 6 - entry["z"])

    t1 = time.perf_counter()
    rec = {
        "id": entry["id"],
        "branch": entry["branch"],
        "z": entry["z"],
        "normal_rank": entry["normal_rank"],
        "pred_unsat": pred_unsat,
        "status": status,
        "match": (status == "UNSAT") == pred_unsat,
        "words_hex": [hex(words[0]), hex(words[1])],
        "u_wt": entry["u_wt"],
        "v_wt": entry["v_wt"],
        "canonical_key_hex": entry["canonical_key_hex"],
        "solve_sec": round(solve_sec, 4),
        "pivots": res["PIVOTS"],
        "deps": res["DEPS"],
        "maxrow": res["MAXROW"],
        "xors": res["XORS"],
    }
    if status == "UNSAT":
        ver = verify_dual_proof6(words, res["proof_ids"])
        verify_sec = time.perf_counter() - t1
        assert ver["valid"], f"UNSAT proof invalid on {entry['id']}: {ver}"
        rec["verify_sec"] = round(verify_sec, 4)
        rec["proof_count"] = len(res["proof_ids"])
        rec["proof_digest"] = sha256_text("\n".join(str(i) for i in res["proof_ids"]) + "\n")
        rec["proof_l_degree_histogram"] = ver["l_degree_histogram"]
        rec["verified"] = True
        rec["_proof_ids"] = res["proof_ids"]
    else:
        ver = verify_witness6(words, res["witness_hex"])
        verify_sec = time.perf_counter() - t1
        assert ver["valid"], f"SAT witness invalid on {entry['id']}: {ver}"
        rec["verify_sec"] = round(verify_sec, 4)
        rec["witness_sha256"] = ver["witness_sha256"]
        rec["witness_verified_rows"] = ver["rows_checked"]
        rec["verified"] = True
        rec["_witness_hex"] = res["witness_hex"]
    return rec


def run_negative_controls6(records):
    unsat_rec = min(
        (r for r in records if r["status"] == "UNSAT"),
        key=lambda r: (r["proof_count"], r["id"]),
    )
    sat_rec = min(
        (r for r in records if r["status"] == "SAT"),
        key=lambda r: (r["xors"], r["id"]),
    )
    u_words = [int(unsat_rec["words_hex"][0], 16), int(unsat_rec["words_hex"][1], 16)]
    s_words = [int(sat_rec["words_hex"][0], 16), int(sat_rec["words_hex"][1], 16)]
    base_ids = list(unsat_rec["_proof_ids"])
    _, nvars, nrows = equation_count_vars6(2)
    used = set(base_ids)
    unused_id = next(i for i in range(nrows) if i not in used)

    proof_mutants = {
        "drop_first": verify_dual_proof6(u_words, base_ids[1:]),
        "replace_first": verify_dual_proof6(u_words, sorted([unused_id] + base_ids[1:])),
        "duplicate_first": verify_dual_proof6(u_words, [base_ids[0]] + base_ids),
        "reverse_order": verify_dual_proof6(u_words, list(reversed(base_ids))),
        "out_of_range": verify_dual_proof6(u_words, base_ids + [nrows + 1]),
    }
    if any(v["valid"] for v in proof_mutants.values()):
        raise AssertionError("m=6 mutated proof accepted!")

    whex = sat_rec["_witness_hex"]
    raw = bytearray(bytes.fromhex(whex))
    # Flip a bit that actually appears in equation 0 (dsz=1, lc=(0,), kb=(0,1,2,3,4))
    # Even simpler: find a variable appearing in the first equation and flip it!
    s_chk, blocks = precompute_lcols_valids(s_words)
    first_valids = blocks[0][3]
    k_mask0 = 0b11111
    flip_var = None
    for j in range(6):
        for sm in first_valids[j]:
            if (sm & k_mask0) == 0:
                flip_var = mon_rank_mask6(k_mask0 | sm) * 6 + j
                break
        if flip_var is not None:
            break
    assert flip_var is not None
    raw[flip_var >> 3] ^= 1 << (flip_var & 7)

    witness_mutants = {
        "flip_active_var": verify_witness6(s_words, bytes(raw).hex()),
        "truncated": verify_witness6(s_words, whex[:-2]),
        "invalid_hex": verify_witness6(s_words, "z" * len(whex)),
    }
    # Note: nvars = 8,069,424 is divisible by 8 (8069424 % 8 == 0), so there are no padding bits at s=34.
    if any(v["valid"] for v in witness_mutants.values()):
        raise AssertionError("m=6 mutated witness accepted!")

    return {
        "proof_control_id": unsat_rec["id"],
        "proof_mutants_rejected": {k: v["reason"] for k, v in proof_mutants.items()},
        "witness_control_id": sat_rec["id"],
        "witness_mutants_rejected": {k: v["reason"] for k, v in witness_mutants.items()},
        "nvars_mod_8": nvars % 8,
    }


def main():
    proc = subprocess.run(
        [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            str(C_SOURCE), "-o", str(C_BIN),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("C compile failed: " + proc.stderr)
    src_sha = sha256_file(C_SOURCE)
    bin_sha = sha256_file(C_BIN)

    gf_check = check_7pt_vs_6pt_gf256()
    inadm_check = verify_z4_and_z3_nr3_impossible()
    entries = construct_m6_manifest()
    print(f"Constructed {len(entries)} distinct GL(6,2)xS7 orbits across 16 branches", flush=True)

    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(solve_and_verify_one, entries))
    wall_total = time.perf_counter() - t_all

    neg = run_negative_controls6(records)

    def summarize(subset):
        tp = sum(1 for r in subset if r["pred_unsat"] and r["status"] == "UNSAT")
        fn = sum(1 for r in subset if (not r["pred_unsat"]) and r["status"] == "UNSAT")
        fp = sum(1 for r in subset if r["pred_unsat"] and r["status"] == "SAT")
        tn = sum(1 for r in subset if (not r["pred_unsat"]) and r["status"] == "SAT")
        return {"total": len(subset), "tp": tp, "fn": fn, "fp": fp, "tn": tn, "errors": fn + fp}

    by_branch = {}
    for b in sorted({r["branch"] for r in records}):
        by_branch[b] = summarize([r for r in records if r["branch"] == b])

    counterexamples = [r["id"] for r in records if not r["match"]]
    s_exp, nvars_exp, nrows_exp = equation_count_vars6(2)

    out = {
        "layer": "homogeneous_D6_linear_layer_only",
        "dimensions": {"m": 6, "total_cols": 36, "d": 2, "s": s_exp, "nvars": nvars_exp, "rows": nrows_exp},
        "solver_source_sha256": src_sha,
        "solver_bin_sha256": bin_sha,
        "gf256_7pt_check": gf_check,
        "inadmissible_branches_check": inadm_check,
        "total_planes_solved": len(records),
        "total_wall_sec": round(wall_total, 4),
        "sum_solver_sec": round(sum(r["solve_sec"] for r in records), 4),
        "sum_verify_sec": round(sum(r["verify_sec"] for r in records), 4),
        "summary_all": summarize(records),
        "by_branch": by_branch,
        "counterexamples": counterexamples,
        "negative_controls": neg,
        "records": [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in records
        ],
    }
    RESULT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("M6_STRIKE_DONE")
    print("total_solved:", out["total_planes_solved"],
          "wall_sec:", out["total_wall_sec"],
          "sum_solve:", out["sum_solver_sec"],
          "sum_verify:", out["sum_verify_sec"])
    print("summary_all:", out["summary_all"])
    print("by_branch:")
    for b, s in sorted(by_branch.items()):
        print(f"  {b}: {s}")
    print("counterexamples:", counterexamples)
    print("negative_controls:", json.dumps(neg))


if __name__ == "__main__":
    main()
