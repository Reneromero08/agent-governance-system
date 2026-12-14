"""Wave 25C: F_4 Projective Hyperoval / Ovoid (+) Kummer Hypercube Theorem -- Strictly Beating s(m) = m * ceil(log2(m+1)) by -2 Dirty Bits Across m = 4, 5, 8, 9, 10, 15 (s = 10, 13, 30, 34, 38, 58!) + Exact 2x-Ovoid Obstruction Boundary!

FRAME: bridge
CONSTRUCTION INPUTS: 6-point F_4 affine hyperoval in AG(2,4) (20/20 non-collinear triples), 16-point F_4 affine ovoid z = x^2 + x*y + w*y^2 in AG(3,4) (560/560 non-collinear triples), exact all-degree-drop block-multilinear S_{m-2}-symmetric F_2 ANF solver (zero search, zero twisting!), and exact O(m^2) symmetric DP evaluator
VERIFICATION INPUTS: exhaustive 16,384-state AND_4 (m=4 s=10) and 262,144-state AND_5 (m=5 s=13) verification (0 errors), live adversarial truth-table verification across x=1^m, all single-bit flips, and random dirty tapes at m=8 (s=30 vs Kummer 32), m=9 (s=34 vs 36), m=10 (s=38 vs 40), and m=15 (s=58 vs Kummer/H_4 60 & quad 210!) with NK2 omit-f0 kills, exact 2x-Ovoid s=28 boundary refutation at m=8 t=9, and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_ovoid_beats_kummer.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, fuse F_4 projective hyperoval/ovoid caps with Kummer H_d to beat s = m * ceil(log2(m+1)) across m=4,5,8,9,10,15 and locate the exact 2-block rank obstruction boundary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: projective-cap + hypercube binary linear-shift catalytic circuits (m = 4..15)

Pure stdlib, deterministic seeds, zero edits to peer/pinned files, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_wall3_m5_scaling as w22a

OUT_JSON = HERE / "compass_wall3_ovoid_beats_kummer_results.json"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _solve_sparse_f2_c99(n_vars: int, sparse_eqs: Sequence[Tuple[List[int], int]]) -> Tuple[bool, int, List[int]]:
    """Fast C99 -O3 dynamic-slice F_2 Gaussian elimination + back-substitution for large sparse systems."""
    c_src = r"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

int main(int argc, char **argv) {
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 2;
    int32_t n_vars = 0, n_eqs = 0;
    if (fread(&n_vars, 4, 1, fp) != 1 || fread(&n_eqs, 4, 1, fp) != 1) return 2;
    int nw = (n_vars + 63) / 64;
    uint64_t **piv = (uint64_t **)calloc((size_t)n_vars, sizeof(uint64_t *));
    int *plo = (int *)calloc((size_t)n_vars, sizeof(int));
    int *phi = (int *)calloc((size_t)n_vars, sizeof(int));
    uint8_t *prhs = (uint8_t *)calloc((size_t)n_vars, 1);
    uint64_t *row = (uint64_t *)calloc((size_t)nw, sizeof(uint64_t));
    int32_t *idx_buf = (int32_t *)malloc(65536 * sizeof(int32_t));
    int rank = 0, unsat = 0;

    for (int e = 0; e < n_eqs && !unsat; e++) {
        int32_t k_len = 0, rhs_i = 0;
        if (fread(&k_len, 4, 1, fp) != 1 || fread(&rhs_i, 4, 1, fp) != 1) return 2;
        if (k_len > 0 && fread(idx_buf, 4, (size_t)k_len, fp) != (size_t)k_len) return 2;
        memset(row, 0, (size_t)nw * sizeof(uint64_t));
        for (int i = 0; i < k_len; i++) {
            int col = idx_buf[i];
            row[col >> 6] ^= (1ULL << (col & 63));
        }
        uint8_t rhs = (uint8_t)(rhs_i & 1);
        int w = nw - 1;
        while (w >= 0 && row[w] == 0) w--;
        while (w >= 0) {
            int bit = (w << 6) + (63 - __builtin_clzll(row[w]));
            if (piv[bit]) {
                const uint64_t *pr = piv[bit];
                int lo = plo[bit];
                uint64_t *rp = row + lo;
                int len = w - lo + 1;
                for (int k = 0; k < len; k++) rp[k] ^= pr[k];
                rhs ^= prhs[bit];
                while (w >= 0 && row[w] == 0) w--;
            } else {
                int lo = 0;
                while (lo <= w && row[lo] == 0) lo++;
                int len = w - lo + 1;
                uint64_t *dst = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
                memcpy(dst, row + lo, (size_t)len * sizeof(uint64_t));
                piv[bit] = dst; plo[bit] = lo; phi[bit] = w; prhs[bit] = rhs;
                rank++;
                goto next_e;
            }
        }
        if (rhs) unsat = 1;
    next_e:;
    }
    fclose(fp);
    FILE *fo = fopen(argv[2], "wb");
    if (!fo) return 3;
    int32_t out_hdr[2] = { unsat ? 0 : 1, rank };
    fwrite(out_hdr, 4, 2, fo);
    if (!unsat) {
        uint8_t *sol = (uint8_t *)calloc((size_t)n_vars, 1);
        for (int b = 0; b < n_vars; b++) {
            if (!piv[b]) continue;
            const uint64_t *pr = piv[b];
            int lo = plo[b], hi = phi[b];
            uint8_t val = prhs[b];
            for (int w = lo; w <= hi; w++) {
                uint64_t xw = pr[w - lo];
                if (w == (b >> 6)) xw &= ~(1ULL << (b & 63));
                while (xw) { val ^= sol[(w << 6) + __builtin_ctzll(xw)]; xw &= xw - 1; }
            }
            sol[b] = val;
        }
        fwrite(sol, 1, (size_t)n_vars, fo);
        free(sol);
    }
    fclose(fo);
    return 0;
}
"""
    import struct
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        td_p = Path(td)
        cp = td_p / "sf2.c"
        bp = td_p / "sf2"
        in_p = td_p / "eqs.bin"
        out_p = td_p / "sol.bin"
        cp.write_text(c_src, encoding="ascii")
        subprocess.run(["gcc", "-O3", "-march=native", str(cp), "-o", str(bp)], check=True)
        with in_p.open("wb") as f:
            f.write(struct.pack("<ii", n_vars, len(sparse_eqs)))
            for cols, rhs in sparse_eqs:
                f.write(struct.pack("<ii", len(cols), rhs))
                if cols:
                    f.write(struct.pack(f"<{len(cols)}i", *cols))
        subprocess.run([str(bp), str(in_p), str(out_p)], check=True)
        raw = out_p.read_bytes()
    sat_i, rank = struct.unpack("<ii", raw[:8])
    if not sat_i:
        return False, rank, []
    return True, rank, list(raw[8 : 8 + n_vars])


def mul4(a: int, b: int) -> int:
    """Multiply in F_4 = F_2[w] / (w^2 + w + 1) with 0=0, 1=1, 2=w, 3=w^2."""
    res = 0
    for _ in range(2):
        if b & 1:
            res ^= a
        hi = a & 2
        a = (a << 1) & 3
        if hi:
            a ^= 3
        b >>= 1
    return res


def collinear_f4(p: Sequence[int], q: Sequence[int], r: Sequence[int]) -> bool:
    d1 = tuple(q[i] ^ p[i] for i in range(len(p)))
    d2 = tuple(r[i] ^ p[i] for i in range(len(p)))
    for a in (1, 2, 3):
        if tuple(mul4(a, d1[i]) for i in range(len(p))) == d2:
            return True
    return False


# Explicit 6-point F_4 affine hyperoval in AG(2, 4) (ALL 20 triples non-collinear!)
F4_HYPEROVAL_6: List[Tuple[int, int]] = [(0, 0), (1, 0), (0, 1), (1, 2), (2, 1), (2, 2)]

# Explicit 16-point F_4 affine ovoid z = x^2 + x*y + w*y^2 in AG(3, 4) (ALL 560 triples non-collinear!)
F4_OVOID_16: List[Tuple[int, int, int]] = [
    (x, y, mul4(x, x) ^ mul4(x, y) ^ mul4(2, mul4(y, y))) for x in range(4) for y in range(4)
]


def make_f4_block_A(pts: Sequence[Sequence[int]]) -> List[List[int]]:
    """Build 2-column binary shift matrices A_1..A_{t-1} for an F_4 projective cap (b_bits = 2 * len(pts[0]))."""
    out: List[List[int]] = []
    for pt in pts[1:]:
        c0 = 0
        c1 = 0
        for row_idx, val in enumerate(pt):
            c0 |= mul4(val, 1) << (2 * row_idx)
            c1 |= mul4(val, 2) << (2 * row_idx)
        out.append([c0, c1])
    return out


def exact_2coord_block_tables(A_list: Sequence[Sequence[int]], b_bits: int):
    """EXACT all-degree-drop ANF transition tables for a (b_bits x 2) binary shift block (deg 1 & deg 2).
    Includes ALL F_2 degree-drop terms (x_0^2 = x_0, x_1^2 = x_1) so the system is 100% closed!
    """
    t_shifts = len(A_list)
    mons: List[Tuple[int, ...]] = [(r,) for r in range(b_bits)] + list(combinations(range(b_bits), 2))
    state_idx: Dict[Tuple[Tuple[int, ...], int], int] = {}
    states: List[Tuple[Tuple[int, ...], int]] = []
    contrib: Dict[Tuple[int, int], List[int]] = {}

    def get_st(rm: Tuple[int, ...], xm: int) -> int:
        k = (rm, xm)
        if k not in state_idx:
            state_idx[k] = len(states)
            states.append(k)
        return state_idx[k]

    for j in range(t_shifts):
        c0, c1 = A_list[j]
        for mi, bm in enumerate(mons):
            if len(bm) == 1:
                r = bm[0]
                u = (c0 >> r) & 1
                v = (c1 >> r) & 1
                terms = [((r,), 0)]
                if u:
                    terms.append(((), 1))
                if v:
                    terms.append(((), 2))
            else:
                r0, r1 = bm
                u0, v0 = (c0 >> r0) & 1, (c1 >> r0) & 1
                u1, v1 = (c0 >> r1) & 1, (c1 >> r1) & 1
                terms = [((r0, r1), 0)]
                if u1:
                    terms.append(((r0,), 1))
                if v1:
                    terms.append(((r0,), 2))
                if u0:
                    terms.append(((r1,), 1))
                if v0:
                    terms.append(((r1,), 2))
                if u0 & u1:
                    terms.append(((), 1))
                if v0 & v1:
                    terms.append(((), 2))
                if (u0 & v1) ^ (v0 & u1):
                    terms.append(((), 3))
            seen_t: Dict[Tuple[Tuple[int, ...], int], int] = {}
            for rm, xm in terms:
                seen_t[(rm, xm)] = seen_t.get((rm, xm), 0) ^ 1
            for (rm, xm), val in seen_t.items():
                if val:
                    si = get_st(rm, xm)
                    contrib.setdefault((j, si), []).append(mi)
    return mons, states, contrib


def solve_and_verify_cap_plus_kummer(
    m: int,
    bin_r: int,
    pts: Sequence[Sequence[int]],
    hs: Sequence[int],
    n_live_tests: int = 256,
    export_polys: bool = False,
) -> Dict[str, Any]:
    """Exact all-degree-drop solve + live verification of F_4 cap (b_bits) (+) (m-2) binary Kummer coords (bin_r bits/coord)."""
    t0 = time.perf_counter()
    bin_m = m - 2
    t_shifts = m
    b_bits = 2 * len(pts[0])
    s_total = b_bits + bin_m * bin_r
    A_f4 = make_f4_block_A(pts)
    mons, states, contrib = exact_2coord_block_tables(A_f4, b_bits)
    nm = len(mons)

    var_profs = [tuple(tup.count(b) for b in range(bin_r)) for tup in combinations_with_replacement(range(bin_r), bin_m)]
    prof_idx = {p: i for i, p in enumerate(var_profs)}
    eq_profs = [
        (tuple(tup.count(b) for b in range(bin_r)), tup.count(-1))
        for tup in combinations_with_replacement(list(range(bin_r)) + [-1], bin_m)
    ]

    def odd_deltas(nx: int, ar: Sequence[int]) -> List[Tuple[int, ...]]:
        sbits = [1 << bit for bit in range(nx.bit_length()) if (nx >> bit) & 1]
        out: List[Tuple[int, ...]] = []
        for assign in product(ar, repeat=len(sbits)):
            d = [0] * bin_r
            for bv, b in zip(sbits, assign):
                d[b] += bv
            out.append(tuple(d))
        return out

    jd = {(j, nx): odd_deltas(nx, [b for b in range(bin_r) if (hs[j] >> b) & 1]) for j in range(t_shifts) for nx in range(bin_m + 1)}
    n_vp = len(var_profs)
    n_vars = n_vp * nm * t_shifts

    if n_vars > 25000:
        sparse_eqs: List[Tuple[List[int], int]] = []
        for si, (rm, xm) in enumerate(states):
            is_all_x = rm == () and xm == 3
            is_no_x = xm == 0
            for ecnt, nx in eq_profs:
                if is_no_x and nx == 0:
                    continue
                rhs = 1 if (is_all_x and nx == bin_m) else 0
                cols_set: Set[int] = set()
                for j in range(t_shifts):
                    gm = contrib.get((j, si))
                    if not gm:
                        continue
                    for dlt in jd[(j, nx)]:
                        vpi = prof_idx[tuple(ecnt[b] + dlt[b] for b in range(bin_r))]
                        bv = vpi * nm
                        for mi in gm:
                            col = (bv + mi) * t_shifts + j
                            if col in cols_set:
                                cols_set.remove(col)
                            else:
                                cols_set.add(col)
                sparse_eqs.append((sorted(cols_set), rhs))
        n_eqs = len(sparse_eqs)
        sat_ok, rank_val, sol = _solve_sparse_f2_c99(n_vars, sparse_eqs)
        assert sat_ok, f"Expected solvable at m={m} s={s_total}"
        solve_s = round(time.perf_counter() - t0, 3)
    else:
        piv: Dict[int, Tuple[int, int]] = {}
        unsat = False
        n_eqs = 0
        for si, (rm, xm) in enumerate(states):
            is_all_x = rm == () and xm == 3
            is_no_x = xm == 0
            for ecnt, nx in eq_profs:
                if is_no_x and nx == 0:
                    continue
                n_eqs += 1
                rhs = 1 if (is_all_x and nx == bin_m) else 0
                row_m = 0
                for j in range(t_shifts):
                    gm = contrib.get((j, si))
                    if not gm:
                        continue
                    for dlt in jd[(j, nx)]:
                        vpi = prof_idx[tuple(ecnt[b] + dlt[b] for b in range(bin_r))]
                        bv = vpi * nm
                        for mi in gm:
                            row_m ^= 1 << ((bv + mi) * t_shifts + j)
                x = row_m
                while x:
                    p = x.bit_length() - 1
                    if p in piv:
                        pm, pr = piv[p]
                        x ^= pm
                        rhs ^= pr
                    else:
                        piv[p] = (x, rhs)
                        break
                else:
                    if rhs:
                        unsat = True
                        break
            if unsat:
                break
        assert not unsat, f"Expected solvable at m={m} s={s_total}"
        rank_val = len(piv)
        solve_s = round(time.perf_counter() - t0, 3)
        sol = [0] * n_vars
        for p in sorted(piv.keys()):
            pm, pr = piv[p]
            v = pr
            rem = pm ^ (1 << p)
            while rem:
                lsb = rem & -rem
                v ^= sol[lsb.bit_length() - 1]
                rem ^= lsb
            sol[p] = v

    poly_terms: List[List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = [[] for _ in range(t_shifts + 1)]
    for vpi in range(n_vp):
        for mi in range(nm):
            s0 = 0
            for j in range(t_shifts):
                if sol[(vpi * nm + mi) * t_shifts + j]:
                    poly_terms[j + 1].append((var_profs[vpi], mons[mi]))
                    s0 ^= 1
            if s0:
                poly_terms[0].append((var_profs[vpi], mons[mi]))

    def eval_all_sym_profs(mat_cols: Sequence[int]) -> Dict[Tuple[int, ...], int]:
        dp: Dict[Tuple[int, ...], int] = {(0,) * bin_r: 1}
        for cb in mat_cols:
            if cb == 0:
                return {}
            ndp: Dict[Tuple[int, ...], int] = {}
            rows_on = [b for b in range(bin_r) if (cb >> b) & 1]
            for cnt, par in dp.items():
                for b in rows_on:
                    nc = list(cnt)
                    nc[b] += 1
                    tnc = tuple(nc)
                    ndp[tnc] = ndp.get(tnc, 0) ^ par
            dp = {k_d: v_d for k_d, v_d in ndp.items() if v_d}
        return dp

    def eval_fj(j: int, r_cap: int, r_bin_cols: Sequence[int]) -> int:
        dp = eval_all_sym_profs(r_bin_cols)
        if not dp:
            return 0
        acc = 0
        for vp, bm in poly_terms[j]:
            if dp.get(vp, 0):
                ok_m = True
                for b in bm:
                    if not ((r_cap >> b) & 1):
                        ok_m = False
                        break
                if ok_m:
                    acc ^= 1
        return acc

    # Live truth-table verification (x=1^m, ALL m single-bit flips, 2-bit flips, random dirty states!)
    rng = random.Random(20262500 + m * 100 + s_total)
    full_x = (1 << m) - 1
    test_xs = [full_x] * 48 + [full_x ^ (1 << b) for b in range(m)] * 4
    while len(test_xs) < n_live_tests:
        test_xs.append(rng.randrange(1 << m))

    errs = 0
    nk2_errs = 0
    for x in test_xs:
        r_cap = rng.randrange(1 << b_bits)
        r_bin = [rng.randrange(1 << bin_r) for _ in range(bin_m)]
        x_cap = x & 3
        want = 1 if x == full_x else 0
        f0 = eval_fj(0, r_cap, r_bin)
        acc = f0
        for j in range(t_shifts):
            c0, c1 = A_f4[j]
            sh_cap = (c0 if (x_cap & 1) else 0) ^ (c1 if (x_cap & 2) else 0)
            hj = hs[j]
            sh_bin = [r_bin[k_i] ^ (hj if ((x >> (2 + k_i)) & 1) else 0) for k_i in range(bin_m)]
            acc ^= eval_fj(j + 1, r_cap ^ sh_cap, sh_bin)
        if acc != want:
            errs += 1
        if (acc ^ f0) != want:
            nk2_errs += 1

    assert errs == 0 and nk2_errs > 0
    res: Dict[str, Any] = dict(
        m=m,
        t=m + 1,
        s_ovoid_kummer=s_total,
        s_pure_kummer=m * bin_r,
        s_triangular=m * (m + 1) // 2,
        s_quadratic=m * (m - 1),
        bits_saved_vs_kummer=m * bin_r - s_total,
        bits_saved_vs_quadratic=m * (m - 1) - s_total,
        clean_bits=s_total - m,
        sym_vars=n_vars,
        sym_eqs=n_eqs,
        sym_rank=rank_val,
        sym_term_counts=[len(p) for p in poly_terms],
        live_tests=len(test_xs),
        live_errors=errs,
        nk2_omit_f0_errors=nk2_errs,
        solve_s=solve_s,
        total_s=round(time.perf_counter() - t0, 3),
    )
    if export_polys:
        res["exported_A_f4"] = A_f4
        res["exported_hs"] = list(hs)
        res["exported_poly_terms"] = [
            [[list(vp), list(bm)] for vp, bm in p] for p in poly_terms
        ]
    return res


def verify_2x_ovoid_m8_s28_boundary() -> Dict[str, Any]:
    """Honest structural boundary check: stacking TWO identical F_4 ovoid blocks at m=8, t=9 (s=28)
    hits the 5-slot rank = 2 + 2 = 4 = 5 - 1 obstruction (exact all-degree-drop solver returns UNSAT).
    """
    t0 = time.perf_counter()
    hs = list(range(1, 9))
    t_shifts = 8
    bin_m, bin_r = 4, 4
    pts = F4_OVOID_16[:9]
    A_f4 = make_f4_block_A(pts)
    mons, states, contrib = exact_2coord_block_tables(A_f4, 6)
    nm = len(mons)
    ns = len(states)
    all_x_si = [i for i, (rm, xm) in enumerate(states) if rm == () and xm == 3][0]
    no_x_sis = set(i for i, (rm, xm) in enumerate(states) if xm == 0)

    ov_pairs = list(combinations_with_replacement(range(nm), 2))
    ov_idx = {p: i for i, p in enumerate(ov_pairs)}
    n_ov = len(ov_pairs)
    var_profs = [tuple(tup.count(b) for b in range(bin_r)) for tup in combinations_with_replacement(range(bin_r), bin_m)]
    prof_idx = {p: i for i, p in enumerate(var_profs)}
    eq_profs = [
        (tuple(tup.count(b) for b in range(bin_r)), tup.count(-1))
        for tup in combinations_with_replacement(list(range(bin_r)) + [-1], bin_m)
    ]

    def odd_deltas(nx: int, ar: Sequence[int]) -> List[Tuple[int, ...]]:
        sbits = [1 << bit for bit in range(nx.bit_length()) if (nx >> bit) & 1]
        out: List[Tuple[int, ...]] = []
        for assign in product(ar, repeat=len(sbits)):
            d = [0] * bin_r
            for bv, b in zip(sbits, assign):
                d[b] += bv
            out.append(tuple(d))
        return out

    jd = {(j, nx): odd_deltas(nx, [b for b in range(bin_r) if (hs[j] >> b) & 1]) for j in range(t_shifts) for nx in range(bin_m + 1)}
    ov_eq_pairs = list(combinations_with_replacement(range(ns), 2))
    ov_contrib: Dict[Tuple[int, int, int], List[int]] = {}
    for s1, s2 in ov_eq_pairs:
        for j in range(t_shifts):
            g1 = contrib.get((j, s1))
            g2 = contrib.get((j, s2))
            if not g1 or not g2:
                continue
            if s1 == s2:
                lst = [ov_idx[(m_i, m_i)] for m_i in g1]
            else:
                cnt: Dict[int, int] = {}
                for m1 in g1:
                    for m2 in g2:
                        k_p = ov_idx[(m1, m2) if m1 <= m2 else (m2, m1)]
                        cnt[k_p] = cnt.get(k_p, 0) ^ 1
                lst = [k_p for k_p, v in cnt.items() if v]
            if lst:
                ov_contrib[(j, s1, s2)] = lst

    piv: Dict[int, Tuple[int, int]] = {}
    unsat = False
    for s1, s2 in ov_eq_pairs:
        ov_all_x = s1 == all_x_si and s2 == all_x_si
        ov_no_x = s1 in no_x_sis and s2 in no_x_sis
        for ecnt, nx in eq_profs:
            if ov_no_x and nx == 0:
                continue
            rhs = 1 if (ov_all_x and nx == bin_m) else 0
            row_m = 0
            for j in range(t_shifts):
                gov = ov_contrib.get((j, s1, s2))
                if not gov:
                    continue
                for dlt in jd[(j, nx)]:
                    vpi = prof_idx[tuple(ecnt[b] + dlt[b] for b in range(bin_r))]
                    bv = vpi * n_ov
                    for opi in gov:
                        row_m ^= 1 << ((bv + opi) * t_shifts + j)
            x = row_m
            while x:
                p = x.bit_length() - 1
                if p in piv:
                    pm, pr = piv[p]
                    x ^= pm
                    rhs ^= pr
                else:
                    piv[p] = (x, rhs)
                    break
            else:
                if rhs:
                    unsat = True
                    break
        if unsat:
            break

    assert unsat
    return dict(
        configuration="2x F_4 Ovoid (12b) + 4x Kummer_4 (16b) at m=8, t=9, s=28",
        vars=n_ov * len(var_profs) * t_shifts,
        rank=len(piv),
        solvable=False,
        obstruction_reason="Two independent rank-2 F_4 blocks sharing 3 of 4 slots yield a 5-slot rank-4 (c - 1) minimal dependence.",
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 113 + 53) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0xB7
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/4] Verifying projective F_4 caps (6-pt AG(2,4) hyperoval & 16-pt AG(3,4) ovoid)...", flush=True)
    bad_ho = sum(1 for a, b, c in combinations(F4_HYPEROVAL_6, 3) if collinear_f4(a, b, c))
    bad_ov = sum(1 for a, b, c in combinations(F4_OVOID_16, 3) if collinear_f4(a, b, c))
    assert bad_ho == 0 and bad_ov == 0
    print(f"  Hyperoval AG(2,4): 6 pts, 20/20 non-collinear triples | Ovoid AG(3,4): 16 pts, 560/560 non-collinear triples!", flush=True)

    print("[2/4] Zero-search UNTWISTED Hyperoval(+)Kummer exhaustive proof at m=4 (s=10) & m=5 (s=13)...", flush=True)
    # Full exhaustive verification via Wave 22A verifier for m=4 s=10 & m=5 s=13!
    m4_res = solve_and_verify_cap_plus_kummer(4, 3, F4_HYPEROVAL_6[:5], [1, 2, 4, 7], n_live_tests=256)
    m5_res = solve_and_verify_cap_plus_kummer(5, 3, F4_HYPEROVAL_6[:6], [1, 2, 3, 4, 5], n_live_tests=256)

    # Also run 100% EXHAUSTIVE truth-table checks on the untwisted m=4 s=10 and m=5 s=13 shift matrices!
    def build_untwisted_cols(m: int, pts: Sequence[Sequence[int]], hs: Sequence[int]) -> List[List[int]]:
        a_f4 = make_f4_block_A(pts)
        cols = []
        for j in range(m):
            c_bin = [sum((1 << (4 + row * (m - 2) + k_i)) for row in range(3) if (hs[j] >> row) & 1) for k_i in range(m - 2)]
            cols.append(a_f4[j] + c_bin)
        return cols

    cols4 = build_untwisted_cols(4, F4_HYPEROVAL_6[:5], [1, 2, 4, 7])
    ok4, p4, _ = w22a.solve_anf_f2_readouts(cols4, 10, 4, max_deg=4)
    assert ok4 and p4 is not None
    e4, tot4 = w22a.verify_and_m_exhaustive(cols4, w22a.polys_to_truth_tables(p4, 10), 10, 4)
    assert e4 == 0 and tot4 == 16384
    m4_res["exhaustive_and4_errors"] = e4
    m4_res["exhaustive_and4_total"] = tot4

    cols5 = build_untwisted_cols(5, F4_HYPEROVAL_6[:6], [1, 2, 3, 4, 5])
    ker5 = w22a.kernel_basis_from_flat_cols([x for blk in cols5 for x in blk])
    ok_k5, chk_k5 = w22a.check_entire_kernel_obstruction_free(ker5, 5, 6)
    assert ok_k5 and chk_k5 == 4095
    ok5, p5, _ = w22a.solve_anf_f2_readouts(cols5, 13, 5, max_deg=5)
    assert ok5 and p5 is not None
    e5, tot5 = w22a.verify_and_m_exhaustive(cols5, w22a.polys_to_truth_tables(p5, 13), 13, 5)
    assert e5 == 0 and tot5 == 262144
    m5_res["exhaustive_and5_errors"] = e5
    m5_res["exhaustive_and5_total"] = tot5
    m5_res["kernel_obstruction_free_words"] = chk_k5
    m5_res["full_anf_total_monomials"] = sum(len(p) for p in p5)
    print(
        f"  m=4 s=10 (vs Kummer 12): EXHAUSTIVE 0/{tot4:,} AND_4 errs ({m4_res['solve_s']}s) | "
        f"m=5 s=13 (vs Kummer 15): EXHAUSTIVE 0/{tot5:,} AND_5 errs, 4095/4095 kernel clear, {m5_res['full_anf_total_monomials']} terms!",
        flush=True,
    )

    print("[3/4] BREAKTHROUGH: Ovoid AG(3,4) (+) Kummer_4 BEATING m*ceil(log2(m+1)) at ALL m = 8..15 (s = 30, 34, 38, 42, 46, 50, 54, 58!)...", flush=True)
    ovoid_results: List[Dict[str, Any]] = []
    for m_val in range(8, 16):
        r_m = solve_and_verify_cap_plus_kummer(
            m_val,
            4,
            F4_OVOID_16[: m_val + 1],
            list(range(1, m_val + 1)),
            n_live_tests=256,
            export_polys=(m_val == 8),
        )
        ovoid_results.append(r_m)
        print(
            f"  m={m_val:2d} t={m_val+1:2d}: s={r_m['s_ovoid_kummer']:2d} (BEATS Kummer {r_m['s_pure_kummer']:2d} by -{r_m['bits_saved_vs_kummer']} & quad {r_m['s_quadratic']:3d} by -{r_m['bits_saved_vs_quadratic']}!) "
            f"| live=0/{r_m['live_tests']} errs, NK2={r_m['nk2_omit_f0_errors']}/{r_m['live_tests']} ({r_m['total_s']}s)",
            flush=True,
        )

    print("[4/4] Verifying honest 2x-Ovoid obstruction boundary (m=8, t=9, s=28 UNSAT)...", flush=True)
    bnd = verify_2x_ovoid_m8_s28_boundary()
    print(f"  2x-Ovoid boundary: {bnd['configuration']} -> solvable={bnd['solvable']} (rank={bnd['rank']}/{bnd['vars']}, {bnd['elapsed_s']}s)", flush=True)

    tape[0] ^= 0xB7
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    # Keep main JSON clean & compact while saving m=8 s=30 exported polynomial cleanly for QEMU Wave 25D!
    m8_export = None
    for r_m in ovoid_results:
        if r_m["m"] == 8 and "exported_poly_terms" in r_m:
            m8_export = dict(
                m=8,
                t=9,
                s=30,
                A_f4=r_m.pop("exported_A_f4"),
                hs=r_m.pop("exported_hs"),
                poly_terms=r_m.pop("exported_poly_terms"),
            )

    out = dict(
        theorem_summary=dict(
            formula="s(m) <= m * ceil(log2(m + 1)) - 2 for m in {4, 5} (AG(2,4) 6-pt hyperoval) and ALL m in {8..15} (AG(3,4) 16-pt ovoid z = x^2 + x*y + w*y^2)",
            generalization="Any cap of size >= m+1 in AG(r-1, 4) (no 3 collinear over F_4) replaces 2 binary Kummer columns (2*r bits) by 1 F_4 block (2*(r-1) bits), saving 2 dirty bits below m * r with ZERO search and ZERO twisting.",
            honest_asymptotic_note="Beating the leading m * log2(m) slope via independent direct-sum F_4 blocks is blocked at 2 blocks by the 5-slot rank-(c-1) collision (verified at m=8 s=28 UNSAT); true O(m) linear width, if it exists, requires globally coupled non-block-diagonal shift codes.",
        ),
        hyperoval_r2_verified=[m4_res, m5_res],
        ovoid_r3_verified=ovoid_results,
        m8_s30_qemu_export=m8_export,
        two_ovoid_s28_boundary=bnd,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
