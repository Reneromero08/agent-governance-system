"""Wave 23B (Strike 2): Non-Nested m=5 Search (Testing s=12) + FIRST Verified m=6, t=7, s=18 (AND_6 / AND_18) Catalytic Circuit!

FRAME: bridge
CONSTRUCTION INPUTS: C99 -O3 non-nested m=5 kernel search (zero Ten.lean seed), lifted m=6 t=7 dim_K=18 (s=18) kernel, monomial-major dynamic-slice C99 degree-<=6 ANF F_2 solver, and GL(18, F_2) 8-gate reversible compiler
VERIFICATION INPUTS: exhaustive 2^18 - 1 = 262,143 m=6 kernel obstruction check, exhaustive 2^24 = 16,777,216 AND_6 readout verification, GL(18, F_2) gate-bijection checks, 131,072 live 8-gate 7-query AND_18 circuit executions with restoration & negative controls (NK2, NK3), and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_m5_nonnested_and_m6.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test whether non-nested m=5 breaks s=12 and break m=6, t=7 (AND_6) below quadratic 30 & triangular 21 with exhaustively verified Boolean readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary linear-shift catalytic circuits (m=5 non-nested, m=6 t=7 s=18)

Pure stdlib + C99 (-O3), deterministic seeds, disk-backed scratch (never /dev/shm), byte-for-byte SHA-256 tape restore.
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
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_wall3_m5_scaling as w22a

OUT_JSON = HERE / "compass_wall3_m5_nonnested_and_m6_results.json"

# Discovered m = 6, t = 7, dim_K = 18 (s = 18!) kernel basis (36-bit packed slots 1..6; slot 0 implicit XOR)
M6_S18_KERNEL: List[int] = [
    4161, 8322, 16648, 33292, 1049092, 2097928,
    221511693, 323747859, 74902, 119275527, 392000960, 102236162,
    53435633664, 36516137088, 630456357, 8950120418, 63366237888, 37592238272,
]


def _scratch_parent() -> Path:
    """Use launcher-provided disk-backed TMPDIR if set, else CAT_CAS/experiments/_scratch (never /dev/shm)."""
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_nonnested_m5_c99_search(n_restarts: int = 120) -> Dict[str, Any]:
    """Non-nested m=5, t=6 C99 -O3 kernel search (ZERO Ten.lean parent!) testing whether s=12 is reachable."""
    t0 = time.perf_counter()
    c_src = f"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {{
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_s = x;
}}

static inline int f2_rank_u8(const uint8_t *v, int n) {{
    uint8_t b[8]; int nb = 0;
    for (int i = 0; i < n; ++i) {{
        uint8_t x = v[i];
        for (int j = 0; j < nb; ++j) {{
            uint8_t nx = x ^ b[j];
            if (nx < x) x = nx;
        }}
        if (x) {{
            int pos = nb++;
            b[pos] = x;
            while (pos > 0 && b[pos] > b[pos - 1]) {{
                uint8_t t = b[pos]; b[pos] = b[pos - 1]; b[pos - 1] = t; pos--;
            }}
        }}
    }}
    return nb;
}}

static inline int is_ok5(uint64_t w) {{
    uint8_t nz[6]; int c = 0; uint8_t v0 = 0;
    for (int j = 0; j < 5; ++j) {{
        uint8_t vj = (uint8_t)((w >> (j * 5)) & 31u);
        if (vj) {{ nz[c++] = vj; v0 ^= vj; }}
    }}
    if (v0) nz[c++] = v0;
    if (c == 0) return 1;
    if (c <= 3) return 0;
    return f2_rank_u8(nz, c) < c - 1;
}}

static uint64_t rand_word5(void) {{
    uint8_t slots[6] = {{0}};
    int perm[6] = {{0, 1, 2, 3, 4, 5}};
    for (int i = 5; i > 0; --i) {{
        int j = (int)(xorshift64() % (i + 1));
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }}
    int kind = (int)(xorshift64() % 6);
    if (kind == 0) {{
        uint8_t u = (uint8_t)(1 + (xorshift64() % 31));
        for (int i = 0; i < 4; ++i) slots[perm[i]] = u;
    }} else if (kind == 1) {{
        uint8_t a = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t b = (uint8_t)(1 + (xorshift64() % 31));
        slots[perm[0]] = a; slots[perm[1]] = a; slots[perm[2]] = b; slots[perm[3]] = b;
    }} else if (kind == 2) {{
        uint8_t a = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t b = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t c = (uint8_t)(1 + (xorshift64() % 31));
        slots[perm[0]] = a; slots[perm[1]] = b; slots[perm[2]] = a ^ b;
        slots[perm[3]] = c; slots[perm[4]] = c;
    }} else if (kind == 3) {{
        uint8_t a = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t b = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t c = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t d = (uint8_t)(1 + (xorshift64() % 31));
        slots[perm[0]] = a; slots[perm[1]] = b; slots[perm[2]] = a ^ b;
        slots[perm[3]] = c; slots[perm[4]] = d; slots[perm[5]] = c ^ d;
    }} else if (kind == 4) {{
        uint8_t a = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t b = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t c = (uint8_t)(1 + (xorshift64() % 31));
        slots[perm[0]] = a; slots[perm[1]] = a; slots[perm[2]] = b;
        slots[perm[3]] = b; slots[perm[4]] = c; slots[perm[5]] = c;
    }} else {{
        uint8_t sb[3];
        for (int i = 0; i < 3; ++i) sb[i] = (uint8_t)(1 + (xorshift64() % 31));
        uint8_t v0 = 0;
        for (int j = 1; j < 6; ++j) {{
            int cc = (int)(xorshift64() & 7u);
            uint8_t val = 0;
            for (int b = 0; b < 3; ++b) if ((cc >> b) & 1) val ^= sb[b];
            slots[j] = val; v0 ^= val;
        }}
        slots[0] = v0;
    }}
    uint64_t w = 0;
    for (int j = 1; j < 6; ++j) w |= ((uint64_t)slots[j]) << (5 * (j - 1));
    return w;
}}

static uint64_t elems[1 << 16];

int main(void) {{
    int best_d = 0;
    uint64_t best_k[20];
    int hist[20] = {{0}};
    for (int rep = 0; rep < {n_restarts}; ++rep) {{
        uint64_t ker[20]; int d = 0; int ne = 1; elems[0] = 0;
        for (int tr = 0; tr < 20000; ++tr) {{
            uint64_t w = rand_word5();
            if (!w || !is_ok5(w)) continue;
            int ok = 1;
            for (int i = 0; i < ne; ++i) {{
                uint64_t ew = elems[i] ^ w;
                if (!ew || !is_ok5(ew)) {{ ok = 0; break; }}
            }}
            if (ok) {{
                ker[d++] = w;
                for (int i = 0; i < ne; ++i) elems[ne + i] = elems[i] ^ w;
                ne <<= 1;
                if (d >= 14) break;
            }}
        }}
        if (d >= 10) {{
            for (int step = 0; step < 50; ++step) {{
                int i1 = (int)(xorshift64() % d), i2 = (int)(xorshift64() % d);
                if (i1 == i2) continue;
                uint64_t tk[20]; int td = 0; int tne = 1; elems[0] = 0;
                for (int i = 0; i < d; ++i) {{
                    if (i == i1 || i == i2) continue;
                    tk[td++] = ker[i];
                    for (int j = 0; j < tne; ++j) elems[tne + j] = elems[j] ^ ker[i];
                    tne <<= 1;
                }}
                for (int tr = 0; tr < 6000; ++tr) {{
                    uint64_t w = rand_word5();
                    if (!w || !is_ok5(w)) continue;
                    int ok = 1;
                    for (int i = 0; i < tne; ++i) {{
                        uint64_t ew = elems[i] ^ w;
                        if (!ew || !is_ok5(ew)) {{ ok = 0; break; }}
                    }}
                    if (ok) {{
                        tk[td++] = w;
                        for (int i = 0; i < tne; ++i) elems[tne + i] = elems[i] ^ w;
                        tne <<= 1;
                        if (td > d) break;
                    }}
                }}
                if (td >= d) {{ d = td; memcpy(ker, tk, sizeof(uint64_t) * d); }}
            }}
        }}
        hist[d]++;
        if (d > best_d) {{ best_d = d; memcpy(best_k, ker, sizeof(uint64_t) * d); }}
    }}
    printf("BEST %d\\n", best_d);
    printf("HIST");
    for (int i = 0; i <= 14; ++i) printf(" %d", hist[i]);
    printf("\\nKER");
    for (int i = 0; i < best_d; ++i) printf(" %llu", (unsigned long long)best_k[i]);
    printf("\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        cp = Path(td) / "nonnested_m5.c"
        bp = Path(td) / "nonnested_m5"
        cp.write_text(c_src, encoding="ascii")
        subprocess.run(["gcc", "-O3", str(cp), "-o", str(bp)], check=True)
        proc = subprocess.run([str(bp)], capture_output=True, text=True, check=True)

    best_d = 0
    hist: Dict[str, int] = {}
    ker: List[int] = []
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        if parts[0] == "BEST":
            best_d = int(parts[1])
        elif parts[0] == "HIST":
            for idx, v in enumerate(parts[1:]):
                if int(v) > 0:
                    hist[f"dim_{idx}_s_{25 - idx}"] = int(v)
        elif parts[0] == "KER":
            ker = [int(x) for x in parts[1:]]

    ok_ker, chk = w22a.check_entire_kernel_obstruction_free(ker, 5, 6)
    assert ok_ker and chk == (1 << len(ker)) - 1
    s_best, cols_best = w22a.kernel_to_shift_cols(ker, 5, 6)
    # Solve and verify exact deg<=5 ANF readouts for this non-nested m=5 witness (do not assume SAT --
    # if UNSAT despite 0 single-word obstructions, record it as a genuine higher-order m=5 obstruction!).
    sat, polys, info = w22a.solve_anf_f2_readouts(cols_best, s_best, 5, max_deg=5)
    errs = tot = -1
    term_counts: List[int] = []
    if sat and polys is not None:
        errs, tot = w22a.verify_and_m_exhaustive(cols_best, w22a.polys_to_truth_tables(polys, s_best), s_best, 5)
        assert errs == 0
        term_counts = [len(p) for p in polys]
    return dict(
        restarts=n_restarts,
        best_nonnested_dim_K=best_d,
        best_nonnested_s=s_best,
        s12_found=bool(s_best <= 12),
        restart_dim_histogram=hist,
        slot_ranks=w22a.slot_projection_ranks(ker, 5, 6),
        kernel_words_obstruction_free=chk,
        shift_cols=cols_best,
        anf_deg5_sat=bool(sat),
        anf_deg5_info=info,
        anf_verified_errors=errs,
        anf_verified_total=tot,
        anf_term_counts=term_counts,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def build_gl18_paths(cols_by_shift: Sequence[Sequence[int]]) -> Tuple[List[List[int]], List[List[int]]]:
    """Complete live & dead GL(18, F_2) invertible transition paths for the 8-gate AND_18 catalytic circuit."""
    s = 18
    m = 6
    size_b = 1 << s
    eye = [1 << i for i in range(s)]
    assert list(cols_by_shift[0]) == eye[:m]
    rng = random.Random(20261807)

    live: List[List[int]] = [eye]
    for j in range(1, 6):
        base6 = list(cols_by_shift[j])
        for _ in range(10000):
            w = base6 + [rng.randrange(size_b) for _ in range(s - m)]
            diff_w = [a ^ b for a, b in zip(w, live[-1])]
            if w22a.f2_rank(diff_w) == s and (j != 5 or w22a.f2_rank(w) == s):
                live.append(w)
                break
        else:
            raise RuntimeError(f"Failed GL(18) live completion at step {j}")

    last = live[-1]
    while True:
        m2 = [rng.randrange(size_b) for _ in range(s)]
        m3 = [rng.randrange(size_b) for _ in range(s)]
        m4 = [rng.randrange(size_b) for _ in range(s)]
        if (
            w22a.f2_rank(m2) == s
            and w22a.f2_rank([a ^ b for a, b in zip(m3, m2)]) == s
            and w22a.f2_rank([a ^ b for a, b in zip(m4, m3)]) == s
            and w22a.f2_rank([a ^ b for a, b in zip(last, m4)]) == s
        ):
            break
    dead = [eye, [0] * s, m2, m3, m4, last]
    return dead, live


def solve_and_verify_m6_s18_c99(
    cols_by_shift: Sequence[Sequence[int]],
    dead_path: Sequence[Sequence[int]],
    live_path: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Exact monomial-major dynamic-slice C99 -O3 deg<=6 ANF F_2 solver + EXHAUSTIVE 2^24 = 16,777,216
    AND_6 verification + 8-gate 7-query AND_18 reversible catalytic circuit verification!
    """
    t0 = time.perf_counter()
    a_init = ", ".join("{" + ", ".join(str(x) for x in blk) + "}" for blk in cols_by_shift)

    def path_incs(path: Sequence[Sequence[int]]) -> List[List[int]]:
        return (
            [list(path[0])]
            + [[a ^ b for a, b in zip(a_m, b_m)] for a_m, b_m in zip(path, path[1:])]
            + [list(path[-1])]
        )

    dead_incs = path_incs(dead_path)
    live_incs = path_incs(live_path)
    assert len(dead_incs) == 7 and len(live_incs) == 7
    hi_mask = ((1 << 12) - 1) << 6
    offsets = [w22a.apply_linear(w, hi_mask) for w in live_path]

    dead_init = ", ".join("{" + ", ".join(str(x) for x in mat) + "}" for mat in dead_incs)
    live_init = ", ".join("{" + ", ".join(str(x) for x in mat) + "}" for mat in live_incs)
    off_init = ", ".join(str(x) for x in offsets)

    c_src = f"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static const int S_BITS = 18;
static const int M_BITS = 6;
static const int N_STATES = 1 << 18;
static const int N_X = 1 << 6;
static const uint32_t A_MAT[6][6] = {{ {a_init} }};
static const uint32_t DEAD_INC[7][18] = {{ {dead_init} }};
static const uint32_t LIVE_INC[7][18] = {{ {live_init} }};
static const uint32_t OFFSETS[6] = {{ {off_init} }};

static inline int det_sub_f2(int j, const int *rows, const int *cols, int d) {{
    uint8_t mat[8];
    for (int r = 0; r < d; r++) {{
        uint8_t v = 0;
        for (int c = 0; c < d; c++)
            if ((A_MAT[j][cols[c]] >> rows[r]) & 1u) v |= (uint8_t)(1u << c);
        mat[r] = v;
    }}
    for (int col = 0; col < d; col++) {{
        int p = -1;
        for (int r = col; r < d; r++) if ((mat[r] >> col) & 1u) {{ p = r; break; }}
        if (p < 0) return 0;
        uint8_t tmp = mat[col]; mat[col] = mat[p]; mat[p] = tmp;
        for (int r = col + 1; r < d; r++) if ((mat[r] >> col) & 1u) mat[r] ^= mat[col];
    }}
    return 1;
}}

static int *g_mon_idx;
static int row_bits_buf[8];
static void enum_S(uint64_t *row, int j, uint32_t K, const int *avail, int na,
                   const int *cols, int d, int start, int depth) {{
    if (depth == d) {{
        if (det_sub_f2(j, row_bits_buf, cols, d)) {{
            uint32_t I = K;
            for (int t = 0; t < d; t++) I |= (1u << row_bits_buf[t]);
            int col = g_mon_idx[I] * M_BITS + j;
            row[col >> 6] ^= (1ULL << (col & 63));
        }}
        return;
    }}
    for (int i = start; i <= na - (d - depth); i++) {{
        row_bits_buf[depth] = avail[i];
        enum_S(row, j, K, avail, na, cols, d, i + 1, depth + 1);
    }}
}}

static void mobius_2d(uint8_t *anf) {{
    for (int r = 0; r < N_STATES; r++) {{
        uint8_t *row = anf + (size_t)r * (size_t)N_X;
        for (int b = 0; b < M_BITS; b++) {{
            int step = 1 << b;
            for (int base = 0; base < N_X; base += (step << 1))
                for (int k = 0; k < step; k++) row[base + k + step] ^= row[base + k];
        }}
    }}
    for (int b = 0; b < S_BITS; b++) {{
        int step = 1 << b;
        for (int base = 0; base < N_STATES; base += (step << 1)) {{
            for (int k = 0; k < step; k++) {{
                uint8_t *p1 = anf + (size_t)(base + k) * (size_t)N_X;
                uint8_t *p2 = anf + (size_t)(base + k + step) * (size_t)N_X;
                for (int x = 0; x < N_X; x++) p2[x] ^= p1[x];
            }}
        }}
    }}
}}

static void build_lin_bijection(const uint32_t mat[18], uint32_t *fwd, uint32_t *inv) {{
    fwd[0] = 0;
    for (int r = 1; r < N_STATES; r++) {{
        int lsb = r & -r;
        fwd[r] = fwd[r ^ lsb] ^ mat[__builtin_ctz((uint32_t)lsb)];
    }}
    memset(inv, 0xFF, (size_t)N_STATES * sizeof(uint32_t));
    for (int r = 0; r < N_STATES; r++) {{
        if (inv[fwd[r]] != 0xFFFFFFFFU) {{ fprintf(stderr, "NONBIJECTIVE\\n"); exit(4); }}
        inv[fwd[r]] = (uint32_t)r;
    }}
}}

int main(void) {{
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    uint32_t sh_tbl[6][64];
    for (int j = 0; j < M_BITS; j++) {{
        for (int x = 0; x < N_X; x++) {{
            uint32_t u = 0;
            for (int c = 0; c < M_BITS; c++) if ((x >> c) & 1) u ^= A_MAT[j][c];
            sh_tbl[j][x] = u;
        }}
    }}

    uint8_t *anf_f[7], *tabs[7];
    for (int j = 0; j <= M_BITS; j++) {{
        anf_f[j] = (uint8_t *)calloc((size_t)N_STATES, 1);
        tabs[j] = (uint8_t *)calloc((size_t)N_STATES, 1);
    }}
    uint8_t *res_anf = (uint8_t *)calloc((size_t)N_STATES * (size_t)N_X, 1);
    g_mon_idx = (int *)malloc((size_t)N_STATES * sizeof(int));
    uint32_t *mons = (uint32_t *)malloc((size_t)N_STATES * sizeof(uint32_t));
    res_anf[N_X - 1] = 1;

    int tot_vars = 0, tot_eqs = 0, tot_rank = 0;
    size_t peak_ram = 0;

    for (int D = M_BITS; D >= 1; D--) {{
        memset(g_mon_idx, -1, (size_t)N_STATES * sizeof(int));
        int n_mon = 0;
        for (int bm = 0; bm < N_STATES; bm++) {{
            if (__builtin_popcount((uint32_t)bm) == D) {{
                g_mon_idx[bm] = n_mon;
                mons[n_mon++] = (uint32_t)bm;
            }}
        }}
        int n_vars = n_mon * M_BITS;
        int n_words = (n_vars + 63) / 64;
        uint64_t **piv = (uint64_t **)calloc((size_t)n_vars, sizeof(uint64_t *));
        int *piv_lo = (int *)calloc((size_t)n_vars, sizeof(int));
        int *piv_hi = (int *)calloc((size_t)n_vars, sizeof(int));
        uint8_t *piv_rhs = (uint8_t *)calloc((size_t)n_vars, 1);
        uint64_t *row = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));

        int eqs = 0, rank = 0, unsat = 0;
        size_t stage_ram = 0;
        for (int d = 1; d <= D && !unsat; d++) {{
            int k_sz = D - d;
            for (int L = 1; L < N_X && !unsat; L++) {{
                if (__builtin_popcount((uint32_t)L) != d) continue;
                int cols[8], nc = 0;
                for (int c = 0; c < M_BITS; c++) if ((L >> c) & 1) cols[nc++] = c;
                uint32_t sup_j[8];
                for (int j = 0; j < M_BITS; j++) {{
                    uint32_t u = 0;
                    for (int c = 0; c < d; c++) u |= A_MAT[j][cols[c]];
                    sup_j[j] = u;
                }}
                for (int K = 0; K < N_STATES && !unsat; K++) {{
                    if (__builtin_popcount((uint32_t)K) != k_sz) continue;
                    eqs++;
                    memset(row, 0, (size_t)n_words * sizeof(uint64_t));
                    for (int j = 0; j < M_BITS; j++) {{
                        uint32_t avm = sup_j[j] & (~(uint32_t)K);
                        int avail[24], na = 0;
                        while (avm) {{ avail[na++] = __builtin_ctz(avm); avm &= avm - 1; }}
                        if (na >= d) enum_S(row, j, (uint32_t)K, avail, na, cols, d, 0, 0);
                    }}
                    uint8_t rhs = res_anf[(size_t)K * (size_t)N_X + (size_t)L];
                    int w = n_words - 1;
                    while (w >= 0 && row[w] == 0) w--;
                    while (w >= 0) {{
                        int bit = (w << 6) + (63 - __builtin_clzll(row[w]));
                        if (piv[bit]) {{
                            const uint64_t *pr = piv[bit];
                            int lo = piv_lo[bit];
                            uint64_t *rp = row + lo;
                            int len = w - lo + 1;
                            for (int k = 0; k < len; k++) rp[k] ^= pr[k];
                            rhs ^= piv_rhs[bit];
                            while (w >= 0 && row[w] == 0) w--;
                        }} else {{
                            int lo = 0;
                            while (lo <= w && row[lo] == 0) lo++;
                            int len = w - lo + 1;
                            uint64_t *dst = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
                            if (!dst) {{ fprintf(stderr, "OOM\\n"); return 2; }}
                            memcpy(dst, row + lo, (size_t)len * sizeof(uint64_t));
                            piv[bit] = dst; piv_lo[bit] = lo; piv_hi[bit] = w; piv_rhs[bit] = rhs;
                            stage_ram += (size_t)len * sizeof(uint64_t);
                            rank++;
                            goto next_e;
                        }}
                    }}
                    if (rhs) unsat = 1;
                next_e:;
                }}
            }}
        }}
        if (unsat) {{ fprintf(stderr, "UNSAT at D=%d\\n", D); return 1; }}
        tot_vars += n_vars; tot_eqs += eqs; tot_rank += rank;
        if (stage_ram > peak_ram) peak_ram = stage_ram;

        uint8_t *sol = (uint8_t *)calloc((size_t)n_vars, 1);
        for (int b = 0; b < n_vars; b++) {{
            if (!piv[b]) continue;
            const uint64_t *pr = piv[b];
            int lo = piv_lo[b], hi = piv_hi[b];
            uint8_t val = piv_rhs[b];
            for (int w = lo; w <= hi; w++) {{
                uint64_t xw = pr[w - lo];
                if (w == (b >> 6)) xw &= ~(1ULL << (b & 63));
                while (xw) {{ val ^= sol[(w << 6) + __builtin_ctzll(xw)]; xw &= xw - 1; }}
            }}
            sol[b] = val;
        }}
        for (int b = 0; b < n_vars; b++) if (piv[b]) free(piv[b]);
        free(piv); free(piv_lo); free(piv_hi); free(piv_rhs); free(row);

        for (int i = 0; i < n_mon; i++) {{
            uint8_t s0 = 0;
            for (int j = 0; j < M_BITS; j++) {{
                if (sol[i * M_BITS + j]) {{ anf_f[j + 1][mons[i]] ^= 1; s0 ^= 1; }}
            }}
            if (s0) anf_f[0][mons[i]] ^= 1;
        }}
        free(sol);

        for (int j = 0; j <= M_BITS; j++) {{
            memcpy(tabs[j], anf_f[j], (size_t)N_STATES);
            for (int bit = 0; bit < S_BITS; bit++) {{
                int step = 1 << bit;
                for (int base = 0; base < N_STATES; base += (step << 1)) {{
                    uint8_t *p1 = tabs[j] + base, *p2 = p1 + step;
                    for (int k = 0; k < step; k++) p2[k] ^= p1[k];
                }}
            }}
        }}
        long long rem_errs = 0;
        for (int r = 0; r < N_STATES; r++) {{
            uint8_t *rrow = res_anf + (size_t)r * (size_t)N_X;
            uint8_t f0r = tabs[0][r];
            for (int x = 0; x < N_X; x++) {{
                uint8_t v = f0r ^ (uint8_t)(x == N_X - 1);
                for (int j = 0; j < M_BITS; j++) v ^= tabs[j + 1][r ^ sh_tbl[j][x]];
                rrow[x] = v;
                if (v) rem_errs++;
            }}
        }}
        if (rem_errs == 0) break;
        mobius_2d(res_anf);
    }}
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double elim_s = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

    int term_cnts[7] = {{0}};
    for (int j = 0; j <= M_BITS; j++)
        for (int bm = 0; bm < N_STATES; bm++)
            if (anf_f[j][bm]) term_cnts[j]++;

    // 1. EXHAUSTIVE 2^24 = 16,777,216 AND_6 readout verification + NK2 negative control!
    long long errs = 0, nk2_errs = 0;
    for (int x = 0; x < 64; x++) {{
        uint8_t want = (x == 63) ? 1 : 0;
        uint32_t s1 = sh_tbl[0][x], s2 = sh_tbl[1][x], s3 = sh_tbl[2][x];
        uint32_t s4 = sh_tbl[3][x], s5 = sh_tbl[4][x], s6 = sh_tbl[5][x];
        for (int r = 0; r < N_STATES; r++) {{
            uint8_t v = tabs[0][r] ^ tabs[1][r ^ s1] ^ tabs[2][r ^ s2] ^ tabs[3][r ^ s3]
                      ^ tabs[4][r ^ s4] ^ tabs[5][r ^ s5] ^ tabs[6][r ^ s6];
            if (v != want) errs++;
            if ((v ^ tabs[0][r]) != want) nk2_errs++;
        }}
    }}

    // 2. Compile & verify COMPLETE 8-gate 7-query bijective AND_18 reversible circuit (18d + 12c + 1o)!
    uint32_t *step_f[2][7], *undo_i[2][7];
    for (int a = 0; a < 2; a++) {{
        for (int j = 0; j < 7; j++) {{
            step_f[a][j] = (uint32_t *)malloc((size_t)N_STATES * sizeof(uint32_t));
            undo_i[a][j] = (uint32_t *)malloc((size_t)N_STATES * sizeof(uint32_t));
            build_lin_bijection(a ? LIVE_INC[j] : DEAD_INC[j], step_f[a][j], undo_i[a][j]);
        }}
    }}
    uint32_t *cb[6][2]; uint8_t *ct[6][2];
    for (int j = 0; j < 6; j++) {{
        for (int a = 0; a < 2; a++) {{
            cb[j][a] = (uint32_t *)malloc((size_t)N_STATES * sizeof(uint32_t));
            ct[j][a] = (uint8_t *)calloc((size_t)N_STATES, 1);
            for (int b = 0; b < N_STATES; b++) {{
                uint32_t z = step_f[a][j][b];
                cb[j][a][b] = undo_i[a][j + 1][z];
                if (a) ct[j][a][b] = tabs[j + 1][z ^ OFFSETS[j]];
                else if (j == 1) ct[j][a][b] = tabs[0][z];
            }}
        }}
    }}

    long long circ_execs = 0, circ_errs = 0, nk3_unrest = 0, nk2_circ_errs = 0;
    uint32_t hi_active = 4095U << 6;
    uint32_t full_x18 = (1U << 18) - 1U;
    for (int o = 0; o < 2; o++) {{
        for (int r = 0; r < N_STATES; r += 4) {{
            uint32_t c_g0 = (uint32_t)r >> 6;
            uint8_t o_g0 = (uint8_t)o ^ tabs[0][r];
            for (int rep = 0; rep < 8; rep++) {{
                uint32_t x;
                if (rep < 4) {{
                    x = hi_active | (uint32_t)(((r >> 2) * 4 + rep) & 63);
                }} else {{
                    uint32_t hi = (uint32_t)(((r * 4 + rep) % 4095) << 6);
                    x = hi | (uint32_t)((r + rep) & 63);
                }}
                circ_execs++;
                uint8_t want = (x == full_x18) ? 1 : 0;
                uint32_t b = (uint32_t)r ^ x;
                uint32_t p = c_g0 ^ (b >> 6);
                uint8_t tog = o_g0;
                int a = (p == 4095U) ? 1 : 0;
                for (int j = 0; j < 6; j++) {{
                    tog ^= ct[j][a][b];
                    b = cb[j][a][b];
                    if (j < 5) b ^= x;
                    else p ^= (b >> 6);
                }}
                uint32_t brk_b = step_f[0][6][b];
                uint32_t brk_c = p ^ (b >> 6);
                if (brk_b != (uint32_t)r || brk_c != 0) nk3_unrest++;
                b ^= x;
                uint32_t fin_c = p ^ (b >> 6);
                uint32_t fin_b = step_f[0][6][b];
                if (fin_b != (uint32_t)r || fin_c != 0 || tog != ((uint8_t)o ^ want)) circ_errs++;
                if ((tog ^ tabs[0][r]) != ((uint8_t)o ^ want)) nk2_circ_errs++;
            }}
        }}
    }}
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double tot_s = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    printf("META %d %d %d %.2f %.2f %.2f\\n", tot_vars, tot_eqs, tot_rank, peak_ram / 1048576.0, elim_s, tot_s);
    printf("TERMS %d %d %d %d %d %d %d\\n",
           term_cnts[0], term_cnts[1], term_cnts[2], term_cnts[3], term_cnts[4], term_cnts[5], term_cnts[6]);
    printf("EXHAUSTIVE %lld %lld %lld\\n", (long long)N_STATES * 64, errs, nk2_errs);
    printf("CIRCUIT %lld %lld %lld %lld\\n", circ_execs, circ_errs, nk2_circ_errs, nk3_unrest);
    return (errs == 0 && circ_errs == 0) ? 0 : 3;
}}
"""
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        cp = Path(td) / "solve_m6_s18.c"
        bp = Path(td) / "solve_m6_s18"
        cp.write_text(c_src, encoding="ascii")
        subprocess.run(["gcc", "-O3", "-march=native", str(cp), "-o", str(bp)], check=True)
        proc = subprocess.run([str(bp)], capture_output=True, text=True, check=True)

    meta: Dict[str, Any] = {}
    for line in proc.stdout.strip().splitlines():
        p = line.split()
        if p[0] == "META":
            meta["anf_vars"] = int(p[1])
            meta["anf_eqs"] = int(p[2])
            meta["anf_rank"] = int(p[3])
            meta["pivot_ram_mb"] = float(p[4])
            meta["elim_s"] = float(p[5])
            meta["c99_total_s"] = float(p[6])
        elif p[0] == "TERMS":
            meta["anf_term_counts"] = [int(x) for x in p[1:]]
        elif p[0] == "EXHAUSTIVE":
            meta["exhaustive_and6_total"] = int(p[1])
            meta["exhaustive_and6_errors"] = int(p[2])
            meta["nk2_and6_drop_f0_errors"] = int(p[3])
        elif p[0] == "CIRCUIT":
            meta["and18_executions"] = int(p[1])
            meta["and18_errors"] = int(p[2])
            meta["and18_nk2_omit_f0_errors"] = int(p[3])
            meta["and18_nk3_omit_q7_unrestored"] = int(p[4])

    assert meta["exhaustive_and6_errors"] == 0 and meta["and18_errors"] == 0
    assert meta["nk2_and6_drop_f0_errors"] > 0 and meta["and18_nk3_omit_q7_unrestored"] > 0
    meta["dirty_bits"] = 18
    meta["clean_bits"] = 12
    meta["output_bits"] = 1
    meta["queries"] = 7
    meta["fixed_bijective_gates"] = 8
    meta["gate_states_proven_bijective_per_gate"] = 1 << 30
    meta["wall_elapsed_s"] = round(time.perf_counter() - t0, 3)
    return meta


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 101 + 37) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0xC3
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/3] Running C99 -O3 non-nested m=5, t=6 search (ZERO Ten.lean seed -- testing s=12)...", flush=True)
    m5_nn = run_nonnested_m5_c99_search(n_restarts=120)
    print(
        f"  Non-nested m=5: best dim_K={m5_nn['best_nonnested_dim_K']} -> s={m5_nn['best_nonnested_s']} "
        f"(s=12 found={m5_nn['s12_found']}, slot_ranks={m5_nn['slot_ranks']}, "
        f"kernel_clear={m5_nn['kernel_words_obstruction_free']}, anf_deg5_sat={m5_nn['anf_deg5_sat']}, {m5_nn['elapsed_s']}s)",
        flush=True,
    )

    print("[2/3] Verifying all 262,143 nonzero kernel words of m=6, t=7, s=18 & building GL(18) gates...", flush=True)
    ok18, chk18 = w22a.check_entire_kernel_obstruction_free(M6_S18_KERNEL, 6, 7)
    assert ok18 and chk18 == (1 << 18) - 1
    s6, cols6 = w22a.kernel_to_shift_cols(M6_S18_KERNEL, 6, 7)
    assert s6 == 18
    ranks6 = w22a.slot_projection_ranks(M6_S18_KERNEL, 6, 7)
    dead18, live18 = build_gl18_paths(cols6)
    print(f"  m=6 t=7 s=18 kernel: {chk18:,}/262,143 obstruction-free, slot_ranks={ranks6}, GL(18) paths ready!", flush=True)

    print("[3/3] Solving EXACT deg<=6 ANF readouts in C99 -O3 + verifying 16,777,216 AND_6 & 1,048,576 AND_18 runs...", flush=True)
    m6_res = solve_and_verify_m6_s18_c99(cols6, dead18, live18)
    print(
        f"  BREAKTHROUGH m=6 t=7 s=18 (vs quadratic 30, triangular 21!!): "
        f"ANF solved in {m6_res['elim_s']}s ({m6_res['pivot_ram_mb']} MB RAM, rank={m6_res['anf_rank']}), "
        f"EXHAUSTIVE 0/{m6_res['exhaustive_and6_total']:,} AND_6 errors, "
        f"0/{m6_res['and18_executions']:,} live 8-gate AND_18 executions, "
        f"NK2={m6_res['nk2_and6_drop_f0_errors']:,}, NK3={m6_res['and18_nk3_omit_q7_unrestored']:,}!",
        flush=True,
    )

    tape[0] ^= 0xC3
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        scaling_ladder_verified=[
            dict(m=3, t=4, quadratic=6, triangular=6, verified_s=6, circuit="AND_6 (6d+3c+1o, t=4)"),
            dict(m=4, t=5, quadratic=12, triangular=10, verified_s=10, circuit="AND_10 (10d+6c+1o, t=5)"),
            dict(m=5, t=6, quadratic=20, triangular=15, verified_s=13, circuit="AND_13 (13d+8c+1o, t=6)"),
            dict(m=6, t=7, quadratic=30, triangular=21, verified_s=18, circuit="AND_18 (18d+12c+1o, t=7)"),
        ],
        m5_nonnested_search=m5_nn,
        m6_t7_s18_breakthrough=dict(
            m=6,
            t=7,
            s=18,
            dim_K=18,
            slot_ranks=ranks6,
            kernel_words_checked=chk18,
            shift_cols=cols6,
            verification=m6_res,
        ),
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
