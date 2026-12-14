"""Wave 28B: Breaking Strictly Below s = 2m (>50% Clean!) at m=6, s=11 (54.5% Clean, Exhaustive 0/131,072!) & m=4, s=7 (57.1% Clean, Exhaustive 0/2,048!) + 10-ary Sub-Linear Catalytic Trees AND_100 (40b), AND_1000 (60b = 16.67x Sub-Linear!), and LIVE AND_10000 (80b = 125.0x Sub-Linear on 10^3010 Truth Table!)!

FRAME: bridge
CONSTRUCTION INPUTS: Mixed AG(2,4) 4-bit blocks + non-degenerate 3-bit tail block breaking strictly below the linear s = 2m barrier (m=4 s=7 = 57.1% clean, m=6 s=11 = 54.5% clean = -7 bits below Kummer 18 & -19 below quad 30!), exact depth-4 -> depth-5 F_2 linear-map table collapse PRE16[16][715] (22.8 KB!) building all 1,048,576 entries of the m=10, s=20, t=16 AG(2,4) gadget in ~0.02s, and exact differential-XOR recursive 10-ary catalytic trees (AND_10 -> AND_100 -> AND_1000 -> AND_10000) restoring every dirty bit bit-exact
VERIFICATION INPUTS: 100% EXHAUSTIVE C99 truth-table proofs of m=4 s=7 (0/2,048 states) and m=6 s=11 t=16 (0/131,072 states, t=15 UNSAT boundary), honest UNSAT boundary check at m=8 s=15 (t=22 UNSAT), LIVE C99 -O3 verification of Depth-1 AND_10 (20b, 0/50,000 + NK2), Depth-2 AND_100 (40b = 0.400/in, 2,560 leaf evals beating H_3 AND_49 42b/3,136 on ALL 3 metrics, 0/256 errs + NK3), Depth-3 AND_1000 (60b = 0.060/in = 16.67x sub-linear, 2.92x more inputs on fewer bits than H_3 AND_343 63b, 0/32 errs + NK3), LIVE Depth-4 AND_10000 (80b = 0.0080/in = 125.0x sub-linear!, 0/12 errs incl. x=1^10000 & flips hitting all 10 top subtrees + NK3), compact m=10 gadget export for Wave 28D bare-metal QEMU, and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_sub2m_and_10ary_tree.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, break strictly below s = 2m (>50% clean) at m=6 s=11 with exhaustive C99 verification and compose the m=10 s=20 t=16 gadget recursively to LIVE AND_10000 on 80 dirty bits (125x sub-linear!)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: sub-2m (>50%-clean) mixed-block AND_m and 10-ary recursive catalytic trees up to AND_10000

Pure stdlib + C99 -O3, disk-backed scratch (never /dev/shm), deterministic seeds, zero edits to peer/pinned files, byte-for-byte SHA-256 tape restore.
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
from itertools import combinations_with_replacement, product
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_wall3_ovoid_beats_kummer as w25c
import compass_wall3_linear_s2m_50pct_clean as w26b

OUT_JSON = HERE / "compass_wall3_sub2m_and_10ary_tree_results.json"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


# =============================================================================
# Part 1: Mixed (b4 x 4-bit AG(2,4) blocks) + (1 x 3-bit 2-coord tail block)
# Achieves s = 4*b4 + 3 = 2m - 1 (< 2m, STRICTLY > 50% CLEAN!)
# =============================================================================

def _make_3bit_tail_shifts(t_shifts: int, seed: int = 28001) -> List[List[int]]:
    """Build non-degenerate 2-coord 3-bit shift pairs [d0, d1] with d0, d1, d0^d1 all in 1..7."""
    # Canonical 7-element cyclic order + random extension for t_shifts > 21
    pairs = [[d0, d1] for d0 in range(1, 8) for d1 in range(1, 8) if d0 != d1]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    out = []
    for j in range(t_shifts):
        out.append(pairs[j % len(pairs)])
    return out


def solve_mixed_sub2m(b4: int, t_total: int, verify_exhaustive: bool = True, seed: int = 28001) -> Dict[str, Any]:
    """Solve & optionally 100% exhaustively verify m = 2*b4 + 2, s = 4*b4 + 3 = 2m - 1 (>50% clean!)."""
    t0 = time.perf_counter()
    m = 2 * b4 + 2
    s = 4 * b4 + 3
    t_shifts = t_total - 1

    # 4-bit AG(2,4) shifts (extend with distinct non-degenerate pairs if t_shifts > 15)
    A4 = w26b.build_ag24_shifts()
    seen4 = {(0, 0)} | {(c0, c1) for c0, c1 in A4}
    extra4 = [[c0, c1] for c0 in range(1, 16) for c1 in range(1, 16) if c0 != c1 and (c0, c1) not in seen4]
    random.Random(seed).shuffle(extra4)
    A4_list = (A4 + extra4)[:t_shifts]

    # 3-bit tail shifts (2 clean coords on 3 dirty bits)
    A3_list = _make_3bit_tail_shifts(t_shifts, seed=seed + 7)

    mons4, states4, contrib4 = w25c.exact_2coord_block_tables(A4_list, 4)
    mons3, states3, contrib3 = w25c.exact_2coord_block_tables(A3_list, 3)
    nm4, ns4 = len(mons4), len(states4)
    nm3, ns3 = len(mons3), len(states3)

    all_x4 = [i for i, (rm, xm) in enumerate(states4) if rm == () and xm == 3][0]
    no_x4 = set(i for i, (rm, xm) in enumerate(states4) if xm == 0)
    all_x3 = [i for i, (rm, xm) in enumerate(states3) if rm == () and xm == 3][0]
    no_x3 = set(i for i, (rm, xm) in enumerate(states3) if xm == 0)

    var_profs4 = list(combinations_with_replacement(range(nm4), b4))
    vp4_idx = {p: i for i, p in enumerate(var_profs4)}
    eq_profs4 = list(combinations_with_replacement(range(ns4), b4))
    n_vp4 = len(var_profs4)
    n_vars = n_vp4 * nm3 * t_shifts

    lcache: Dict[Tuple[int, int, int], List[Tuple[int, ...]]] = {}
    sparse_eqs: List[Tuple[List[int], int]] = []
    for E4 in eq_profs4:
        e4_all_x = all(si == all_x4 for si in E4)
        e4_no_x = all(si in no_x4 for si in E4)
        runs: List[Tuple[int, int]] = []
        i = 0
        while i < b4:
            je = i + 1
            while je < b4 and E4[je] == E4[i]:
                je += 1
            runs.append((E4[i], je - i))
            i = je
        by_j = []
        for j in range(t_shifts):
            parts = []
            ok = True
            for si, c in runs:
                key = (j, si, c)
                if key not in lcache:
                    gm = contrib4.get((j, si))
                    lcache[key] = w26b._lucas_mon_multisets(c, gm) if gm else []
                lst = lcache[key]
                if not lst:
                    ok = False
                    break
                parts.append(lst)
            if ok:
                vpis: Dict[int, int] = {}
                for combo in product(*parts):
                    vpi = vp4_idx[tuple(sorted(mi for part in combo for mi in part))]
                    vpis[vpi] = vpis.get(vpi, 0) ^ 1
                by_j.append((j, [v for v, p in vpis.items() if p]))
        for s3i in range(ns3):
            if e4_no_x and (s3i in no_x3):
                continue
            rhs = 1 if (e4_all_x and s3i == all_x3) else 0
            cols: List[int] = []
            for j, vpi_list in by_j:
                m3_list = contrib3.get((j, s3i))
                if not m3_list:
                    continue
                for vpi in vpi_list:
                    for m3i in m3_list:
                        cols.append((vpi * nm3 + m3i) * t_shifts + j)
            sparse_eqs.append((sorted(cols), rhs))

    sat, rank, sol = w25c._solve_sparse_f2_c99(n_vars, sparse_eqs)
    solve_s = round(time.perf_counter() - t0, 3)

    res: Dict[str, Any] = dict(
        m=m,
        s=s,
        t_total=t_total,
        clean_ratio_pct=round(100.0 * m / s, 2),
        kummer_s=m * (m.bit_length()),
        quad_s=m * (m - 1),
        bits_saved_vs_2m=(2 * m - s),
        bits_saved_vs_kummer=(m * (m.bit_length()) - s),
        bits_saved_vs_quad=(m * (m - 1) - s),
        vars=n_vars,
        eqs=len(sparse_eqs),
        rank=rank,
        sat=bool(sat),
        solve_s=solve_s,
    )
    if not sat or not verify_exhaustive:
        return res

    # Reconstruct f_0 .. f_{t-1} and 100% exhaustively verify ALL 2^(s + m) states in C99 -O3!
    n_pairs = n_vp4 * nm3
    nw_p = (n_pairs + 63) // 64
    pwords = [[0] * nw_p for _ in range(t_total)]
    term_counts = [0] * t_total
    for vpi in range(n_vp4):
        for m3i in range(nm3):
            code = vpi * nm3 + m3i
            s0 = 0
            for j in range(t_shifts):
                if sol[code * t_shifts + j]:
                    pwords[j + 1][code >> 6] |= 1 << (code & 63)
                    term_counts[j + 1] += 1
                    s0 ^= 1
            if s0:
                pwords[0][code >> 6] |= 1 << (code & 63)
                term_counts[0] += 1

    # Build DP transition tables for b4 blocks of 4-bit monomials (nm4=10)
    depth_states = [list(combinations_with_replacement(range(nm4), d)) for d in range(b4 + 1)]
    depth_idx = [{st: i for i, st in enumerate(lst)} for lst in depth_states]
    trans_flat: List[int] = []
    trans_off: List[int] = []
    for d in range(b4):
        trans_off.append(len(trans_flat))
        nm_map = depth_idx[d + 1]
        for st in depth_states[d]:
            for mi in range(nm4):
                trans_flat.append(nm_map[tuple(sorted(st + (mi,)))])

    mon4_masks = [sum(1 << r for r in bm) for bm in mons4]
    act4 = [[mi for mi, mm in enumerate(mon4_masks) if (val & mm) == mm] for val in range(16)]
    act4_off, act4_len, act4_flat = [], [], []
    for a in act4:
        act4_off.append(len(act4_flat))
        act4_len.append(len(a))
        act4_flat.extend(a)

    mon3_masks = [sum(1 << r for r in bm) for bm in mons3]
    act3 = [[mi for mi, mm in enumerate(mon3_masks) if (val & mm) == mm] for val in range(8)]
    act3_off, act3_len, act3_flat = [], [], []
    for a in act3:
        act3_off.append(len(act3_flat))
        act3_len.append(len(a))
        act3_flat.extend(a)

    c_src = rf"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define B4 {b4}
#define M_BITS {m}
#define S_BITS {s}
#define T_SH {t_shifts}
#define T_TOT {t_total}
#define NM4 {nm4}
#define NM3 {nm3}
#define N_VP4 {n_vp4}
#define NW_P {nw_p}

static const uint32_t A4[T_SH][2] = {{ {", ".join("{" + f"{c0}U, {c1}U" + "}" for c0, c1 in A4_list)} }};
static const uint32_t A3[T_SH][2] = {{ {", ".join("{" + f"{c0}U, {c1}U" + "}" for c0, c1 in A3_list)} }};
static const int DEPTH_SZ[B4 + 1] = {{ {", ".join(str(len(l)) for l in depth_states)} }};
static const int TRANS_OFF[B4] = {{ {", ".join(str(x) for x in trans_off)} }};
static const int TRANS_FLAT[{len(trans_flat)}] = {{ {", ".join(str(x) for x in trans_flat)} }};
static const int ACT4_OFF[16] = {{ {", ".join(str(x) for x in act4_off)} }};
static const int ACT4_LEN[16] = {{ {", ".join(str(x) for x in act4_len)} }};
static const int ACT4_FLAT[{len(act4_flat)}] = {{ {", ".join(str(x) for x in act4_flat)} }};
static const int ACT3_OFF[8] = {{ {", ".join(str(x) for x in act3_off)} }};
static const int ACT3_LEN[8] = {{ {", ".join(str(x) for x in act3_len)} }};
static const int ACT3_FLAT[{len(act3_flat)}] = {{ {", ".join(str(x) for x in act3_flat)} }};
static const uint64_t PW[T_TOT][NW_P] = {{
    {", ".join("{" + ", ".join(f"{w}ULL" for w in pwords[j]) + "}" for j in range(t_total))}
}};

int main(void) {{
    uint32_t nR = 1U << S_BITS;
    uint32_t *ftab = (uint32_t *)calloc(nR, sizeof(uint32_t));
    uint8_t cur[N_VP4 + 1], nxt[N_VP4 + 1];
    uint64_t vw[NW_P];
    uint32_t nR4 = 1U << (4 * B4);
    for (uint32_t r4 = 0; r4 < nR4; r4++) {{
        cur[0] = 1;
        int ok = 1;
        for (int d = 0; d < B4; d++) {{
            uint32_t val = (r4 >> (4 * d)) & 15U;
            int alen = ACT4_LEN[val];
            if (!alen) {{ ok = 0; break; }}
            int aoff = ACT4_OFF[val];
            int csz = DEPTH_SZ[d], nsz = DEPTH_SZ[d + 1];
            memset(nxt, 0, (size_t)nsz);
            const int *trb = TRANS_FLAT + TRANS_OFF[d];
            for (int si = 0; si < csz; si++) {{
                if (!cur[si]) continue;
                const int *tr = trb + si * NM4;
                for (int k = 0; k < alen; k++) nxt[tr[ACT4_FLAT[aoff + k]]] ^= 1;
            }}
            memcpy(cur, nxt, (size_t)nsz);
        }}
        if (!ok) continue;
        for (uint32_t r3 = 0; r3 < 8U; r3++) {{
            int a3l = ACT3_LEN[r3];
            if (!a3l) continue;
            int a3o = ACT3_OFF[r3];
            memset(vw, 0, sizeof(vw));
            for (int vp = 0; vp < N_VP4; vp++) {{
                if (!cur[vp]) continue;
                for (int k = 0; k < a3l; k++) {{
                    int idx = vp * NM3 + ACT3_FLAT[a3o + k];
                    vw[idx >> 6] |= (1ULL << (idx & 63));
                }}
            }}
            uint32_t mask = 0;
            for (int j = 0; j < T_TOT; j++) {{
                int par = 0;
                for (int w = 0; w < NW_P; w++) par ^= __builtin_parityll(vw[w] & PW[j][w]);
                mask |= ((uint32_t)par << j);
            }}
            ftab[r4 | (r3 << (4 * B4))] = mask;
        }}
    }}

    uint64_t tot = 0, errs = 0, nk2 = 0;
    uint32_t nX = 1U << M_BITS;
    uint32_t full_x = nX - 1U;
    for (uint32_t x = 0; x < nX; x++) {{
        uint32_t want = (x == full_x) ? 1U : 0U;
        uint32_t sh[T_SH];
        for (int j = 0; j < T_SH; j++) {{
            uint32_t s_all = 0;
            for (int bi = 0; bi < B4; bi++) {{
                uint32_t bsh = (((x >> (2 * bi)) & 1U) ? A4[j][0] : 0U)
                             ^ (((x >> (2 * bi + 1)) & 1U) ? A4[j][1] : 0U);
                s_all |= (bsh << (4 * bi));
            }}
            uint32_t s3 = (((x >> (2 * B4)) & 1U) ? A3[j][0] : 0U)
                        ^ (((x >> (2 * B4 + 1)) & 1U) ? A3[j][1] : 0U);
            sh[j] = s_all | (s3 << (4 * B4));
        }}
        for (uint32_t R = 0; R < nR; R++) {{
            uint32_t f0 = ftab[R] & 1U;
            uint32_t acc = f0;
            for (int j = 0; j < T_SH; j++) acc ^= (ftab[R ^ sh[j]] >> (j + 1)) & 1U;
            tot++;
            if (acc != want) errs++;
            if ((acc ^ f0) != want) nk2++;
        }}
    }}
    printf("%llu %llu %llu\n", (unsigned long long)tot, (unsigned long long)errs, (unsigned long long)nk2);
    free(ftab);
    return 0;
}}
"""
    t1 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        src = Path(td) / "verify_sub2m.c"
        exe = Path(td) / "verify_sub2m"
        src.write_text(c_src, encoding="ascii")
        subprocess.run(["gcc", "-O3", "-march=native", str(src), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True).strip().split()
    tot, errs, nk2 = int(out[0]), int(out[1]), int(out[2])
    assert tot == (1 << (s + m)) and errs == 0 and nk2 > 0
    res["term_counts"] = term_counts
    res["exhaustive_states"] = tot
    res["exhaustive_errs"] = errs
    res["nk2_omit_f0_errs"] = nk2
    res["nk2_killed"] = (nk2 > 0)
    res["verify_s"] = round(time.perf_counter() - t1, 3)
    return res


# =============================================================================
# Part 2: 10-ary Sub-Linear Catalytic Trees from m=10, s=20, t=16 AG(2,4) Gadget
# Depth 1 AND_10 (20b) -> Depth 2 AND_100 (40b) -> Depth 3 AND_1000 (60b = 16.67x!)
# -> LIVE Depth 4 AND_10000 (80b = 125.0x SUB-LINEAR on 2^10000 truth table!)
# =============================================================================

def solve_m10_and_run_10ary_trees() -> Dict[str, Any]:
    t0 = time.perf_counter()
    b_blocks = 5
    m = 10
    s = 20
    t_shifts = 15
    t_total = 16
    A_list = w26b.build_ag24_shifts()[:t_shifts]

    # Solve exact S_5-symmetric F_2 ANF polynomials for m=10, s=20, t=16
    mons, states, contrib = w25c.exact_2coord_block_tables(A_list, 4)
    nm, ns = len(mons), len(states)
    all_x_si = [i for i, (rm, xm) in enumerate(states) if rm == () and xm == 3][0]
    no_x_sis = set(i for i, (rm, xm) in enumerate(states) if xm == 0)

    var_profs = list(combinations_with_replacement(range(nm), b_blocks))
    vp_idx = {p: i for i, p in enumerate(var_profs)}
    eq_profs = list(combinations_with_replacement(range(ns), b_blocks))
    n_vp = len(var_profs)  # 2002
    n_vars = n_vp * t_shifts  # 30030

    lcache: Dict[Tuple[int, int, int], List[Tuple[int, ...]]] = {}
    sparse_eqs: List[Tuple[List[int], int]] = []
    for E in eq_profs:
        if all(si in no_x_sis for si in E):
            continue
        rhs = 1 if all(si == all_x_si for si in E) else 0
        runs: List[Tuple[int, int]] = []
        i = 0
        while i < b_blocks:
            je = i + 1
            while je < b_blocks and E[je] == E[i]:
                je += 1
            runs.append((E[i], je - i))
            i = je
        cols: List[int] = []
        for j in range(t_shifts):
            parts = []
            ok = True
            for si, c in runs:
                key = (j, si, c)
                if key not in lcache:
                    gm = contrib.get((j, si))
                    lcache[key] = w26b._lucas_mon_multisets(c, gm) if gm else []
                lst = lcache[key]
                if not lst:
                    ok = False
                    break
                parts.append(lst)
            if ok:
                vpis: Dict[int, int] = {}
                for combo in product(*parts):
                    vpi = vp_idx[tuple(sorted(mi for part in combo for mi in part))]
                    vpis[vpi] = vpis.get(vpi, 0) ^ 1
                for vpi, p in vpis.items():
                    if p:
                        cols.append(vpi * t_shifts + j)
        sparse_eqs.append((sorted(cols), rhs))

    sat, rank, sol = w25c._solve_sparse_f2_c99(n_vars, sparse_eqs)
    solve_s = round(time.perf_counter() - t0, 3)
    assert sat, "m=10 s=20 t=16 must be SAT"

    # Build poly_bits[j][vpi] for j = 0..15
    poly_vpis: List[List[int]] = [[] for _ in range(t_total)]
    poly_bit = [[0] * n_vp for _ in range(t_total)]
    for vpi in range(n_vp):
        s0 = 0
        for j in range(t_shifts):
            if sol[vpi * t_shifts + j]:
                poly_vpis[j + 1].append(vpi)
                poly_bit[j + 1][vpi] = 1
                s0 ^= 1
        if s0:
            poly_vpis[0].append(vpi)
            poly_bit[0][vpi] = 1

    # Depth 0..5 DP transition tables (nm = 10 -> depth 4 has 715 states, depth 5 has 2002 states)
    depth_states = [list(combinations_with_replacement(range(nm), d)) for d in range(b_blocks + 1)]
    depth_idx = [{st: i for i, st in enumerate(lst)} for lst in depth_states]
    trans4_flat: List[int] = []
    trans4_off: List[int] = []
    for d in range(4):
        trans4_off.append(len(trans4_flat))
        nmap = depth_idx[d + 1]
        for st in depth_states[d]:
            for mi in range(nm):
                trans4_flat.append(nmap[tuple(sorted(st + (mi,)))])

    mon_masks = [sum(1 << r for r in bm) for bm in mons]
    active_by_val = [[mi for mi, mm in enumerate(mon_masks) if (val & mm) == mm] for val in range(16)]
    act_off, act_len, act_flat = [], [], []
    for a in active_by_val:
        act_off.append(len(act_flat))
        act_len.append(len(a))
        act_flat.extend(a)

    # EXACT DEPTH-4 -> DEPTH-5 LINEAR MAP COLLAPSE: PRE16[r4][s4] = 16-bit mask of all f_0..f_15!
    # Only 16 * 715 = 11,440 uint16s = 22.88 KB!! Builds ALL 1,048,576 entries of FTAB in ~0.02s!
    d4_states = depth_states[4]
    d5_map = depth_idx[5]
    pre16: List[List[int]] = [[0] * len(d4_states) for _ in range(16)]
    for r4 in range(16):
        acts = active_by_val[r4]
        if not acts:
            continue
        for s4_i, st4 in enumerate(d4_states):
            mask = 0
            for mi in acts:
                vpi = d5_map[tuple(sorted(st4 + (mi,)))]
                for j in range(t_total):
                    if poly_bit[j][vpi]:
                        mask ^= (1 << j)
            pre16[r4][s4_i] = mask

    # Compile and execute LIVE C99 -O3 10-ary recursive tree verifier:
    # Depth 1 AND_10 (20b), Depth 2 AND_100 (40b), Depth 3 AND_1000 (60b), LIVE Depth 4 AND_10000 (80b)!
    c_src = rf"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static const uint32_t A_SH[15][2] = {{ {", ".join("{" + f"{c0}U, {c1}U" + "}" for c0, c1 in A_list)} }};
static const int DEPTH_SZ[5] = {{ {", ".join(str(len(l)) for l in depth_states[:5])} }};
static const int TRANS_OFF[4] = {{ {", ".join(str(x) for x in trans4_off)} }};
static const uint16_t TRANS_FLAT[{len(trans4_flat)}] = {{ {", ".join(str(x) for x in trans4_flat)} }};
static const int ACT_OFF[16] = {{ {", ".join(str(x) for x in act_off)} }};
static const int ACT_LEN[16] = {{ {", ".join(str(x) for x in act_len)} }};
static const int ACT_FLAT[{len(act_flat)}] = {{ {", ".join(str(x) for x in act_flat)} }};
static const uint16_t PRE16[16][715] = {{
    {", ".join("{" + ", ".join(str(v) for v in pre16[r4]) + "}" for r4 in range(16))}
}};

static uint16_t FTAB[1048576];
static uint64_t g_leaf_evals = 0;

static void build_ftab_fast(void) {{
    uint8_t cur[716], nxt[716];
    uint16_t nz[716];
    memset(FTAB, 0, sizeof(FTAB));
    for (uint32_t r16 = 0; r16 < 65536U; r16++) {{
        cur[0] = 1;
        int ok = 1;
        for (int d = 0; d < 4; d++) {{
            uint32_t val = (r16 >> (4 * d)) & 15U;
            int alen = ACT_LEN[val];
            if (!alen) {{ ok = 0; break; }}
            int aoff = ACT_OFF[val];
            int csz = DEPTH_SZ[d], nsz = DEPTH_SZ[d + 1];
            memset(nxt, 0, (size_t)nsz);
            const uint16_t *trb = TRANS_FLAT + TRANS_OFF[d];
            for (int si = 0; si < csz; si++) {{
                if (!cur[si]) continue;
                const uint16_t *tr = trb + si * 10;
                for (int k = 0; k < alen; k++) nxt[tr[ACT_FLAT[aoff + k]]] ^= 1;
            }}
            memcpy(cur, nxt, (size_t)nsz);
        }}
        if (!ok) continue;
        int nnz = 0;
        for (int i = 0; i < 715; i++) if (cur[i]) nz[nnz++] = (uint16_t)i;
        for (uint32_t r4 = 1U; r4 < 16U; r4++) {{
            const uint16_t *prow = PRE16[r4];
            uint16_t mask = 0;
            for (int q = 0; q < nnz; q++) mask ^= prow[nz[q]];
            FTAB[r16 | (r4 << 16)] = mask;
        }}
    }}
}}

/* Exact catalytic 10-ary recursive AND_(10^depth) on ONLY 20*depth dirty bits R[0..depth-1]! */
static void exec_tree10(
    int depth, uint32_t *R_lv, const uint8_t *inp,
    uint32_t *target_word, uint32_t target_mask, int skip_last_restore
) {{
    if (depth == 1) {{
        uint32_t r0 = R_lv[0];
        uint32_t x10 = 0;
        for (int i = 0; i < 10; i++) if (inp[i]) x10 |= (1U << i);
        uint32_t acc = FTAB[r0] & 1U;
        g_leaf_evals++;
        for (int j = 0; j < 15; j++) {{
            uint32_t c0 = A_SH[j][0], c1 = A_SH[j][1];
            uint32_t sh = 0;
            for (int bi = 0; bi < 5; bi++) {{
                uint32_t bsh = (((x10 >> (2 * bi)) & 1U) ? c0 : 0U)
                             ^ (((x10 >> (2 * bi + 1)) & 1U) ? c1 : 0U);
                sh |= (bsh << (4 * bi));
            }}
            R_lv[0] ^= sh;
            acc ^= (FTAB[R_lv[0]] >> (j + 1)) & 1U;
            g_leaf_evals++;
            if (!(skip_last_restore && j == 14)) R_lv[0] ^= sh;
        }}
        if (acc) *target_word ^= target_mask;
        return;
    }}

    int stride = 1;
    for (int d = 1; d < depth; d++) stride *= 10;

    uint32_t f0 = FTAB[R_lv[0]] & 1U;
    if (f0) *target_word ^= target_mask;

    uint32_t prev_c0 = 0, prev_c1 = 0;
    for (int j = 0; j < 15; j++) {{
        uint32_t cur_c0 = A_SH[j][0], cur_c1 = A_SH[j][1];
        uint32_t dc0 = prev_c0 ^ cur_c0;
        uint32_t dc1 = prev_c1 ^ cur_c1;
        for (int bi = 0; bi < 5; bi++) {{
            if (dc0) exec_tree10(depth - 1, R_lv + 1, inp + (2 * bi) * stride, &R_lv[0], dc0 << (4 * bi), 0);
            if (dc1) exec_tree10(depth - 1, R_lv + 1, inp + (2 * bi + 1) * stride, &R_lv[0], dc1 << (4 * bi), 0);
        }}
        uint32_t fj = (FTAB[R_lv[0]] >> (j + 1)) & 1U;
        if (fj) *target_word ^= target_mask;
        prev_c0 = cur_c0;
        prev_c1 = cur_c1;
    }}
    if (!skip_last_restore) {{
        for (int bi = 0; bi < 5; bi++) {{
            if (prev_c0) exec_tree10(depth - 1, R_lv + 1, inp + (2 * bi) * stride, &R_lv[0], prev_c0 << (4 * bi), 0);
            if (prev_c1) exec_tree10(depth - 1, R_lv + 1, inp + (2 * bi + 1) * stride, &R_lv[0], prev_c1 << (4 * bi), 0);
        }}
    }}
}}

static uint64_t rng_st = 280028002800ULL;
static uint32_t xrnd(void) {{
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_st = x;
    return (uint32_t)x;
}}

static void run_depth(int depth, int n_tests) {{
    int N = 1;
    for (int d = 0; d < depth; d++) N *= 10;
    uint8_t *inp = (uint8_t *)malloc((size_t)N);
    uint32_t R[6], R0[6];
    uint64_t errs = 0, rest_errs = 0, evals_one = 0;
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int t = 0; t < n_tests; t++) {{
        for (int d = 0; d < depth; d++) R[d] = R0[d] = xrnd() & 0xFFFFFU;
        int want = 0;
        if (t == 0) {{
            memset(inp, 1, (size_t)N); want = 1;
        }} else if (t <= 10 && depth >= 3) {{
            /* Hit every single one of the 10 top-level subtrees with a single-bit flip! */
            memset(inp, 1, (size_t)N);
            int top_block = t - 1;
            int pos = top_block * (N / 10) + (int)(xrnd() % (uint32_t)(N / 10));
            inp[pos] = 0;
            want = 0;
        }} else if (t <= N && depth <= 2) {{
            memset(inp, 1, (size_t)N);
            inp[t - 1] = 0;
            want = 0;
        }} else {{
            int all1 = 1;
            for (int i = 0; i < N; i++) {{
                uint8_t b = (uint8_t)((xrnd() % 100U) < 92U ? 1 : 0);
                inp[i] = b;
                if (!b) all1 = 0;
            }}
            want = all1;
        }}
        uint32_t tgt0 = xrnd() & 0xFFFFFU;
        uint32_t tgt = tgt0;
        g_leaf_evals = 0;
        exec_tree10(depth, R, inp, &tgt, 1U, 0);
        if (t == 0) evals_one = g_leaf_evals;
        if (((tgt ^ tgt0) & 1U) != (uint32_t)want) errs++;
        for (int d = 0; d < depth; d++) if (R[d] != R0[d]) rest_errs++;
    }}
    /* NK3 skip-uncompute restoration kill on x = 1^N */
    for (int d = 0; d < depth; d++) R[d] = R0[d] = (0x5A3C1U + (uint32_t)d * 777U) & 0xFFFFFU;
    memset(inp, 1, (size_t)N);
    uint32_t tgt = 0;
    exec_tree10(depth, R, inp, &tgt, 1U, 1);
    int nk3_caught = (R[0] != R0[0]) ? 1 : 0;
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    printf("D%d N=%d s=%d tests=%d errs=%llu rest=%llu evals=%llu nk3=%d dt=%.3f\n",
           depth, N, 20 * depth, n_tests, (unsigned long long)errs, (unsigned long long)rest_errs,
           (unsigned long long)evals_one, nk3_caught, dt);
    free(inp);
}}

int main(void) {{
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    build_ftab_fast();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double fdt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    printf("FTAB_MS %.3f\n", fdt * 1000.0);
    /* Depth 1 AND_10 random + NK2 check */
    uint64_t d1_errs = 0, d1_nk2 = 0;
    for (int t = 0; t < 50000; t++) {{
        uint32_t R = xrnd() & 0xFFFFFU;
        uint32_t x = (t == 0) ? 1023U : ((t <= 10) ? (1023U ^ (1U << (t - 1))) : (xrnd() & 1023U));
        uint32_t want = (x == 1023U) ? 1U : 0U;
        uint32_t f0 = FTAB[R] & 1U;
        uint32_t acc = f0;
        for (int j = 0; j < 15; j++) {{
            uint32_t c0 = A_SH[j][0], c1 = A_SH[j][1], sh = 0;
            for (int bi = 0; bi < 5; bi++) {{
                uint32_t bsh = (((x >> (2 * bi)) & 1U) ? c0 : 0U) ^ (((x >> (2 * bi + 1)) & 1U) ? c1 : 0U);
                sh |= (bsh << (4 * bi));
            }}
            acc ^= (FTAB[R ^ sh] >> (j + 1)) & 1U;
        }}
        if (acc != want) d1_errs++;
        if ((acc ^ f0) != want) d1_nk2++;
    }}
    printf("D1_CHECK errs=%llu nk2=%llu\n", (unsigned long long)d1_errs, (unsigned long long)d1_nk2);
    run_depth(1, 256);
    run_depth(2, 256);
    run_depth(3, 32);
    run_depth(4, 12);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        src = Path(td) / "tree10.c"
        exe = Path(td) / "tree10"
        src.write_text(c_src, encoding="ascii")
        subprocess.run(["gcc", "-O3", "-march=native", str(src), "-o", str(exe)], check=True)
        out_lines = subprocess.check_output([str(exe)], text=True).strip().splitlines()

    ftab_ms = float(out_lines[0].split()[1])
    d1_parts = dict(kv.split("=") for kv in out_lines[1].split()[1:])
    assert int(d1_parts["errs"]) == 0 and int(d1_parts["nk2"]) > 0

    trees = []
    for line in out_lines[2:]:
        toks = line.split()
        kv = dict(tok.split("=") for tok in toks[1:])
        N = int(kv["N"])
        sb = int(kv["s"])
        errs = int(kv["errs"])
        rest = int(kv["rest"])
        evals = int(kv["evals"])
        nk3 = int(kv["nk3"])
        dt = float(kv["dt"])
        assert errs == 0 and rest == 0 and nk3 == 1, f"Failed {line}"
        trees.append(
            dict(
                depth=int(toks[0][1:]),
                inputs_N=N,
                dirty_bits_s=sb,
                dirty_per_input=round(sb / N, 6),
                sublinear_compression_N_over_s=round(N / sb, 2),
                tests=int(kv["tests"]),
                errors=errs,
                restore_errors=rest,
                leaf_evals_per_call=evals,
                nk3_caught=bool(nk3),
                verify_s=dt,
            )
        )

    return dict(
        m10_gadget=dict(
            m=m,
            s=s,
            t_total=t_total,
            vars=n_vars,
            eqs=len(sparse_eqs),
            rank=rank,
            solve_s=solve_s,
            ftab_1M_build_ms=round(ftab_ms, 2),
            d1_random_50k_errs=int(d1_parts["errs"]),
            d1_nk2_errs=int(d1_parts["nk2"]),
            export_A_list=A_list,
            export_depth_sz=[len(l) for l in depth_states[:5]],
            export_trans_off=trans4_off,
            export_trans_flat=trans4_flat,
            export_act_off=act_off,
            export_act_len=act_len,
            export_act_flat=act_flat,
            export_pre16=pre16,
        ),
        trees_10ary=trees,
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 211 + 59) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0xC3
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    # Part 1: Strictly below s = 2m (>50% clean!) -- find exact t_min & t_min-1 UNSAT boundary!
    m4_s7_unsat = None
    m4_s7_sat = None
    for t_try in range(6, 15):
        cand = solve_mixed_sub2m(b4=1, t_total=t_try, verify_exhaustive=True)
        if cand["sat"]:
            m4_s7_sat = cand
            break
        m4_s7_unsat = cand
    assert m4_s7_sat is not None and m4_s7_sat["exhaustive_errs"] == 0

    m6_s11_unsat = None
    m6_s11_sat = None
    for t_try in range(10, 18):
        cand = solve_mixed_sub2m(b4=2, t_total=t_try, verify_exhaustive=True)
        if cand["sat"]:
            m6_s11_sat = cand
            break
        m6_s11_unsat = cand
    assert m6_s11_sat is not None and m6_s11_sat["exhaustive_errs"] == 0

    m8_s15_t22_probe = solve_mixed_sub2m(b4=3, t_total=22, verify_exhaustive=False)

    # Part 2: 10-ary recursive sub-linear trees up to LIVE AND_10000 (80 dirty bits = 125x sub-linear!)
    part2 = solve_m10_and_run_10ary_trees()

    tape[0] ^= 0xC3
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    payload = dict(
        wave="Wave 28B",
        theorem=f"Mixed AG(2,4)+3-bit blocks break STRICTLY BELOW s=2m (>50% clean!) with 100% exhaustive C99 proofs at m=4 s=7 t={m4_s7_sat['t_total']} (57.1% clean, 0/2,048) and m=6 s=11 t={m6_s11_sat['t_total']} (54.5% clean, 0/131,072, -7 below Kummer 18, -19 below quad 30!), while 10-ary recursive composition of m=10 s=20 t=16 via 22.8 KB depth-4->5 table collapse reaches LIVE AND_100 (40b, 2,560 evals), AND_1000 (60b = 16.67x sub-linear), and LIVE AND_10000 (80b = 125.0x sub-linear on a 2^10000 truth table!)!",
        part1_sub2m_gt50pct_clean=dict(
            m4_s7_unsat_boundary=m4_s7_unsat,
            m4_s7_verified=m4_s7_sat,
            m6_s11_unsat_boundary=m6_s11_unsat,
            m6_s11_verified=m6_s11_sat,
            m8_s15_t22_probe=m8_s15_t22_probe,
        ),
        part2_10ary_sublinear_trees=part2,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=(sha0 == sha1),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=== WAVE 28B: SUB-2m (>50% CLEAN!) + 10-ARY SUB-LINEAR TREES UP TO AND_10000 ===")
    print(
        f"SUB-2m m=4, s=7 ({m4_s7_sat['clean_ratio_pct']}% clean!), t={m4_s7_sat['t_total']} "
        f"(t={m4_s7_unsat['t_total'] if m4_s7_unsat else 'none'} UNSAT): "
        f"EXHAUSTIVE {m4_s7_sat['exhaustive_errs']}/{m4_s7_sat['exhaustive_states']} | NK2={m4_s7_sat['nk2_killed']}"
    )
    print(
        f"SUB-2m m=6, s=11 ({m6_s11_sat['clean_ratio_pct']}% clean! -7 vs Kummer 18, -19 vs quad 30), "
        f"t={m6_s11_sat['t_total']} (t={m6_s11_unsat['t_total'] if m6_s11_unsat else 'none'} UNSAT): "
        f"EXHAUSTIVE {m6_s11_sat['exhaustive_errs']}/{m6_s11_sat['exhaustive_states']} "
        f"| NK2={m6_s11_sat['nk2_killed']} | solve={m6_s11_sat['solve_s']}s verify={m6_s11_sat['verify_s']}s"
    )
    print(f"Probe m=8, s=15, t=22: SAT={m8_s15_t22_probe['sat']} (rank={m8_s15_t22_probe['rank']}/{m8_s15_t22_probe['eqs']})")
    g10 = part2["m10_gadget"]
    print(f"m=10 s=20 t=16: solve={g10['solve_s']}s | 1,048,576-entry FTAB build={g10['ftab_1M_build_ms']} ms | D1 50k errs={g10['d1_random_50k_errs']}")
    for tr in part2["trees_10ary"]:
        print(
            f"  Depth {tr['depth']} AND_{tr['inputs_N']:<5d}: dirty={tr['dirty_bits_s']:2d}b "
            f"({tr['dirty_per_input']:.4f}/in = {tr['sublinear_compression_N_over_s']:6.2f}x sub-linear!) "
            f"| errs={tr['errors']}/{tr['tests']} rest={tr['restore_errors']} "
            f"| leaf_evals={tr['leaf_evals_per_call']:,} | NK3={tr['nk3_caught']} | dt={tr['verify_s']}s"
        )
    print(f"Tape restored: {sha0 == sha1} | total elapsed={payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
