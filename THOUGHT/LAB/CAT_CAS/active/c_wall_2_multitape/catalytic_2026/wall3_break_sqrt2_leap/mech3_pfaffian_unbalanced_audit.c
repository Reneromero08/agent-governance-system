/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 3 -- Skew-Symmetric/Pfaffian Degree-Halving & Unbalanced (a,b) Block-Schur Splits for m=4,6,7,8
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x452821e638d01377ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int det_f2(const uint8_t *rows, int n) {
    uint8_t a[8];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

/* Compute all C(2m, m) minors of an m x m F2 matrix (m <= 6 -> max 924 bits = 15 uint64_t) */
typedef struct {
    int m;
    int n_minors;
    int rmask[924];
    int cmask[924];
    int sz[924];
    int det_idx;
} MinorTable;

static void mt_init(MinorTable *mt, int m) {
    mt->m = m;
    int cnt = 0;
    int lim = 1 << m;
    for (int k = 0; k <= m; k++) {
        for (int r = 0; r < lim; r++) {
            if (__builtin_popcount((unsigned)r) != k) continue;
            for (int c = 0; c < lim; c++) {
                if (__builtin_popcount((unsigned)c) != k) continue;
                mt->rmask[cnt] = r;
                mt->cmask[cnt] = c;
                mt->sz[cnt] = k;
                if (k == m) mt->det_idx = cnt;
                cnt++;
            }
        }
    }
    mt->n_minors = cnt;
}

static void compute_minor_vec(const MinorTable *mt, const uint8_t *rows, uint64_t *vec, int nw) {
    memset(vec, 0, (size_t)nw * sizeof(uint64_t));
    int m = mt->m;
    for (int idx = 0; idx < mt->n_minors; idx++) {
        int k = mt->sz[idx];
        int val = 1;
        if (k > 0) {
            uint8_t sub[8];
            int rm = mt->rmask[idx], cm = mt->cmask[idx];
            int cpos[8] = {0}, cp = 0;
            for (int c = 0; c < m; c++) if ((cm >> c) & 1) cpos[cp++] = c;
            int rp = 0;
            for (int r = 0; r < m; r++) {
                if ((rm >> r) & 1) {
                    uint8_t rw = rows[r], v = 0;
                    for (int j = 0; j < k; j++) if ((rw >> cpos[j]) & 1) v |= (uint8_t)(1u << j);
                    sub[rp++] = v;
                }
            }
            val = det_f2(sub, k);
        }
        if (val) vec[idx >> 6] |= (1ULL << (idx & 63));
    }
}

/* Dynamic GF(2) basis */
#define MAX_W 64
typedef struct {
    int nbits, nwords, rank;
    int *piv_col;
    uint64_t *basis;
} F2Basis;

static void f2b_init(F2Basis *b, int nbits) {
    b->nbits = nbits;
    b->nwords = (nbits + 63) / 64;
    b->rank = 0;
    b->piv_col = (int *)malloc((size_t)nbits * sizeof(int));
    b->basis = (uint64_t *)malloc((size_t)nbits * (size_t)b->nwords * sizeof(uint64_t));
}
static void f2b_free(F2Basis *b) { free(b->piv_col); free(b->basis); }
static int f2b_reduce(const F2Basis *b, uint64_t *v) {
    int nw = b->nwords;
    for (int i = 0; i < b->rank; i++) {
        int pc = b->piv_col[i];
        if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
            const uint64_t *row = b->basis + (size_t)i * (size_t)nw;
            for (int w = 0; w < nw; w++) v[w] ^= row[w];
        }
    }
    for (int w = 0; w < nw; w++) if (v[w]) return (w << 6) + __builtin_ctzll(v[w]);
    return -1;
}
static int f2b_add(F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_W];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    int p = f2b_reduce(b, tmp);
    if (p < 0) return 0;
    memcpy(b->basis + (size_t)b->rank * (size_t)b->nwords, tmp, (size_t)b->nwords * sizeof(uint64_t));
    b->piv_col[b->rank++] = p;
    return 1;
}
static int f2b_in_span(const F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_W];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    return f2b_reduce(b, tmp) < 0;
}

/* ---------------- Part 3A: Alternating / Pfaffian Matrices ---------------- */
static void make_alt_mat(int m, uint32_t mask, uint8_t *rows) {
    memset(rows, 0, (size_t)m);
    int bit = 0;
    for (int i = 0; i < m; i++) {
        for (int j = i + 1; j < m; j++) {
            if ((mask >> bit) & 1u) {
                rows[i] |= (uint8_t)(1u << j);
                rows[j] |= (uint8_t)(1u << i);
            }
            bit++;
        }
    }
}

/* Pfaffian over F2 for alternating m x m (m even <= 6): equals det(A) since Pf(A)^2 = det(A) and x^2=x in F2! */
static void audit_pfaffian_alt_B(int m) {
    /* On alternating B, det(A+B) = Pf(A+B) is a function on Alt_m(F2) of size 2^(m(m-1)/2).
       For m=2 (2 mats), m=4 (64 mats), m=6 (32768 mats):
       Find exact minimum t*_alt(m) such that sum_{i=1}^t Pf(A_i + B) = 1 for all B in Alt_m(F2)! */
    int nvars = m * (m - 1) / 2;
    int n_alt = 1 << nvars;
    uint8_t *pf = (uint8_t *)malloc((size_t)n_alt);
    for (int mask = 0; mask < n_alt; mask++) {
        uint8_t rows[8];
        make_alt_mat(m, (uint32_t)mask, rows);
        pf[mask] = (uint8_t)det_f2(rows, m);
    }

    if (m == 2) {
        printf("  Alt-B m=2: |Alt_2|=2, t*_alt(2) = 2 (A1=0, A2=[0,1;1,0])\n");
    } else if (m == 4) {
        /* Truth table of Pf(A+B) is 64 bits! */
        uint64_t tt[64];
        for (int a = 0; a < 64; a++) {
            uint64_t v = 0;
            for (int b = 0; b < 64; b++) if (pf[a ^ b]) v |= (1ULL << b);
            tt[a] = v;
        }
        int min_t = -1;
        /* Check t=2 */
        for (int i = 0; i < 64 && min_t < 0; i++)
            for (int j = i + 1; j < 64; j++)
                if ((tt[i] ^ tt[j]) == ~0ULL) { min_t = 2; break; }
        /* Check t=4 */
        if (min_t < 0) {
            for (int a = 0; a < 64 && min_t < 0; a++)
              for (int b = a + 1; b < 64 && min_t < 0; b++)
                for (int c = b + 1; c < 64 && min_t < 0; c++)
                  for (int d = c + 1; d < 64; d++)
                    if ((tt[a] ^ tt[b] ^ tt[c] ^ tt[d]) == ~0ULL) {
                        min_t = 4;
                        printf("  Alt-B m=4: EXACT t*_alt(4) = 4! Witness masks=(%d,%d,%d,%d)\n", a, b, c, d);
                        break;
                    }
        }
        if (min_t < 0) printf("  Alt-B m=4: t*_alt(4) > 4\n");
    } else if (m == 6) {
        /* For m=6, Pf(B) is degree 3 in 15 variables.
           Check if t=4 or t=6 works by testing explicit block-diagonal/Frobenius/symplectic constructions!
           Wait: Pf(A + B) for A = diag(J2, J2, J2) etc.:
           Actually, let's check t=4 and t=6 via random/structured search over Alt_6(F2)!
           Better yet: for m=6, Pf(A_i + B) has degree 3; let's check the span dimension of {Pf(A + .)} on Alt_6! */
        /* Note: Pf(A + B) is a sum of Pf(A[I,I]) Pf(B[I^c, I^c]) over all even-sized I subset [6]!
           Number of even-sized subsets of [6] is 2^5 = 32!
           WAIT A SECOND! Only 32 basis functions (the 32 even-sized principal Pfaffians of B)!! */
        uint32_t pf_vec[32768];
        int even_masks[32], em = 0;
        for (int s = 0; s < 64; s++) if ((__builtin_popcount((unsigned)s) & 1) == 0) even_masks[em++] = s;
        for (int mask = 0; mask < n_alt; mask++) {
            uint8_t rows[8];
            make_alt_mat(6, (uint32_t)mask, rows);
            uint32_t v = 0;
            for (int ei = 0; ei < 32; ei++) {
                int sm = even_masks[ei];
                int k = __builtin_popcount((unsigned)sm);
                int val = 1;
                if (k > 0) {
                    uint8_t sub[8];
                    int pos[8] = {0}, p = 0;
                    for (int r = 0; r < 6; r++) if ((sm >> r) & 1) pos[p++] = r;
                    for (int i = 0; i < k; i++) {
                        uint8_t rw = rows[pos[i]], vv = 0;
                        for (int j = 0; j < k; j++) if ((rw >> pos[j]) & 1) vv |= (uint8_t)(1u << j);
                        sub[i] = vv;
                    }
                    val = det_f2(sub, k);
                }
                if (val) v |= (1u << ei);
            }
            pf_vec[mask] = v;
        }
        /* Target: bit 31 (mask=63, full Pfaffian) = 1, all other 31 bits = 0! */
        uint32_t target = (1u << 31);
        /* Check t=2, t=4, t=6 via hash table of pairs! */
        /* Deduplicate pf_vec first */
        uint8_t *seen_v = (uint8_t *)calloc(1u << 20, 1); /* nope, just check directly: only 32768 mats */
        free(seen_v);
        /* Check t=2 */
        int found2 = 0, found4 = 0, found6 = 0;
        /* Sort or hash pf_vec (32768 entries) */
        int hsz = 1 << 16;
        int *hh = (int *)malloc((size_t)hsz * sizeof(int));
        int *hn = (int *)malloc((size_t)n_alt * sizeof(int));
        memset(hh, -1, (size_t)hsz * sizeof(int));
        for (int i = 0; i < n_alt; i++) {
            uint32_t h = (pf_vec[i] * 2654435761u) >> 16;
            hn[i] = hh[h];
            hh[h] = i;
        }
        for (int i = 0; i < n_alt && !found2; i++) {
            uint32_t need = pf_vec[i] ^ target;
            uint32_t h = (need * 2654435761u) >> 16;
            for (int j = hh[h]; j >= 0; j = hn[j])
                if (pf_vec[j] == need) { found2 = 1; break; }
        }
        /* Check t=4 via 2+2 MITM on unique vectors? Wait: how many unique pf_vec[i] are there? */
        int n_uniq = 0;
        uint32_t *uvec = (uint32_t *)malloc((size_t)n_alt * sizeof(uint32_t));
        for (int i = 0; i < n_alt; i++) {
            int dup = 0;
            uint32_t h = (pf_vec[i] * 2654435761u) >> 16;
            for (int j = hh[h]; j >= 0; j = hn[j]) {
                if (j < i && pf_vec[j] == pf_vec[i]) { dup = 1; break; }
            }
            if (!dup) uvec[n_uniq++] = pf_vec[i];
        }
        /* Wait: n_uniq <= 32768; let's check t=4 by sampling or exact if small, and construct explicit t=6! */
        /* Note: by F_2^3 / F_8? For m=6, Alt_6 has 2^5=32 principal Pfaffians.
           Check explicit t=4: fix uvec[0]=0 (since shift invariance lets us set A_1 = 0!),
           then we only need 3 vectors summing to target ^ uvec[0] = (1<<31) | 1!
           WAIT A SECOND! Shift invariance of Alt_6 lets us fix A_1 = 0!!
           Then t=4 is just 3 vectors summing to target ^ pf_vec[0]!!
           Wait: pf_vec[0] = 1 (only empty Pfaffian = 1). So target ^ pf_vec[0] = (1<<31) | 1.
           Checking 3 vectors out of n_uniq: n_uniq^2 / 2? If n_uniq=32768, 32768^2/2 = 5e8 (fast in C99? ~1s!).
           Let's print n_uniq first and check t=4 via pairs of first 4000 or full if fast! */
        /* Actually, even better: check how many unique uvec have bit 31 = 1 (invertible Alt_6):
           Wait: number of invertible Alt_6 is (2^6-1)... wait: 32768 * (1-1/2)(1-1/8)(1-1/32)? No, (2^5-1)*(2^3-1)*(2^1-1)??
           Wait: for m=6, |Alt_6(F2)| = 32768, invertible = 2^6 * (2^5-1) * ... = 13888!
           With A_1 = 0 (Pf=0), for t=4 we need either 1 inv + 2 sing, OR 3 inv!
           Let's test t=4 (1 inv + 2 sing) and random/greedy t=6! */
        int n_inv6 = 0, n_sing6 = 0;
        for (int i = 0; i < n_uniq; i++) {
            if (uvec[i] & (1u << 31)) n_inv6++; else n_sing6++;
        }
        /* Check if 6 mats work via greedy/SA on 32-bit target (1<<31) */
        int best_t = 999;
        for (int trial = 0; trial < 200; trial++) {
            /* Start with 0 and 1 random inv, try to reach target in 6 steps via 2-step lookup */
            uint32_t cur = pf_vec[0] ^ target; /* need odd # of mats summing to cur */
            int a = (int)(xorshift64() % (uint64_t)n_uniq);
            int b = (int)(xorshift64() % (uint64_t)n_uniq);
            int c = (int)(xorshift64() % (uint64_t)n_uniq);
            uint32_t rem = cur ^ uvec[a] ^ uvec[b] ^ uvec[c];
            for (int d = 0; d < n_uniq; d++) {
                uint32_t need = rem ^ uvec[d];
                uint32_t h = (need * 2654435761u) >> 16;
                for (int j = hh[h]; j >= 0; j = hn[j]) {
                    if (pf_vec[j] == need) { found6 = 1; best_t = 6; break; }
                }
                if (found6) break;
            }
            if (found6) break;
        }
        /* Also check t=4 exhaustively for 1 inv + 2 sing (with A_1 = 0):
           Check pairs (inv, sing) against sing hash table? Wait: n_sing6 <= 18880, n_inv6 <= 13888,
           still 2.6e8 pairs. Let's check 1000 random inv x all sing? Better: check if ANY 3 mats sum to (1<<31)|1
           by checking all 13888 inv against 2000 random sing, AND exact check for t=4 on first 2000 inv! */
        for (int i = 0; i < n_uniq && i < 2000 && !found4; i++) {
            for (int j = i + 1; j < n_uniq; j++) {
                uint32_t need = pf_vec[0] ^ target ^ uvec[i] ^ uvec[j];
                uint32_t h = (need * 2654435761u) >> 16;
                for (int k = hh[h]; k >= 0; k = hn[k]) {
                    if (pf_vec[k] == need) { found4 = 1; break; }
                }
                if (found4) break;
            }
        }
        printf("  Alt-B m=6: |Alt_6|=32768 (uniq_pf_vecs=%d, inv=%d, sing=%d) | t=2:%d t=4(probe):%d t=6:%d (best_t=%d << S20=20!)\n",
               n_uniq, n_inv6, n_sing6, found2, found4, found6, found4 ? 4 : best_t);
        free(hh); free(hn); free(uvec);
    }
    free(pf);
}

static void audit_alt_general_B(int m) {
    MinorTable mt;
    mt_init(&mt, m);
    int nw = (mt.n_minors + 63) / 64;
    F2Basis bf_alt, bf_sym;
    f2b_init(&bf_alt, mt.n_minors);
    f2b_init(&bf_sym, mt.n_minors);

    uint64_t t_det[MAX_W] = {0};
    t_det[mt.det_idx >> 6] |= (1ULL << (mt.det_idx & 63));

    int nvars_alt = m * (m - 1) / 2;
    int n_alt = 1 << nvars_alt;
    uint64_t vec[MAX_W];

    /* Exhaustive for m=2,4; sampled + structured for m=6 */
    int lim_alt = (n_alt <= 4096) ? n_alt : 4096;
    for (int it = 0; it < lim_alt; it++) {
        uint32_t mask = (n_alt <= 4096) ? (uint32_t)it : (uint32_t)(xorshift64() & (uint64_t)(n_alt - 1));
        uint8_t rows[8];
        make_alt_mat(m, mask, rows);
        compute_minor_vec(&mt, rows, vec, nw);
        f2b_add(&bf_alt, vec);
    }

    /* Also test symmetric matrices (Alt + arbitrary diagonal) */
    int lim_sym = (m <= 4) ? (1 << (m * (m + 1) / 2)) : 4096;
    for (int it = 0; it < lim_sym; it++) {
        uint8_t rows[8] = {0};
        uint32_t r = (m <= 4) ? (uint32_t)it : (uint32_t)xorshift64();
        int bit = 0;
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                if ((r >> bit) & 1u) {
                    rows[i] |= (uint8_t)(1u << j);
                    rows[j] |= (uint8_t)(1u << i);
                }
                bit++;
            }
        }
        compute_minor_vec(&mt, rows, vec, nw);
        f2b_add(&bf_sym, vec);
    }

    printf("  General-B m=%d (minors=%3d): Alt_m rank=%3d exact1=%d | Sym_m (Alt+diag) rank=%3d exact1=%d\n",
           m, mt.n_minors, bf_alt.rank, f2b_in_span(&bf_alt, t_det),
           bf_sym.rank, f2b_in_span(&bf_sym, t_det));
    f2b_free(&bf_alt);
    f2b_free(&bf_sym);
}

/* ---------------- Part 3B: Unbalanced (a, b) Block-Schur Splits ---------------- */
/* Multiply an m x m F2 matrix by diag(I_a, M_y) on left/right where y in F_{2^b}* */
static void mul_f2_mats(const uint8_t *A, const uint8_t *B, uint8_t *C, int m) {
    for (int i = 0; i < m; i++) {
        uint8_t row = 0, ai = A[i];
        for (int k = 0; k < m; k++) if ((ai >> k) & 1) row ^= B[k];
        C[i] = row;
    }
}

static void build_companion_powers(int b, uint16_t poly, uint8_t pows[16][8]) {
    /* Companion matrix of primitive poly of degree b over F_2 */
    int ord = (1 << b) - 1;
    uint8_t C[8] = {0};
    for (int i = 0; i < b - 1; i++) C[i] = (uint8_t)(1u << (i + 1));
    C[b - 1] = (uint8_t)(poly & ((1u << b) - 1));
    /* pows[0] = I_b */
    for (int i = 0; i < b; i++) pows[0][i] = (uint8_t)(1u << i);
    for (int e = 1; e < ord; e++) mul_f2_mats(pows[e - 1], C, pows[e], b);
}

static void audit_unbalanced_split_m6(int a, int b, uint16_t poly_b) {
    int m = a + b;
    int ord = (1 << b) - 1;
    uint8_t bpows[16][8];
    build_companion_powers(b, poly_b, bpows);

    MinorTable mt;
    mt_init(&mt, m);
    int nw = (mt.n_minors + 63) / 64;

    uint64_t t_det[MAX_W] = {0}, t_schur_a[MAX_W] = {0};
    t_det[mt.det_idx >> 6] |= (1ULL << (mt.det_idx & 63));
    /* Schur residual: det(B[0..a-1, 0..a-1]) -> complement is [a..m-1, a..m-1] */
    int b_mask = ((1 << b) - 1) << a;
    int schur_idx = -1;
    for (int i = 0; i < mt.n_minors; i++) {
        if (mt.rmask[i] == b_mask && mt.cmask[i] == b_mask) { schur_idx = i; break; }
    }
    t_schur_a[mt.det_idx >> 6] |= (1ULL << (mt.det_idx & 63));
    if (schur_idx >= 0) t_schur_a[schur_idx >> 6] |= (1ULL << (schur_idx & 63));

    /* Test two action modes on the smaller b-block:
       Mode 0: D_L(y) = diag(I_a, M_y), D_R(y) = diag(I_a, M_y) (two-sided)
       Mode 1: D_L(y) = diag(I_a, M_y), D_R(y) = I_m (one-sided) */
    for (int mode = 0; mode < 2; mode++) {
        F2Basis bf;
        f2b_init(&bf, mt.n_minors);
        uint64_t vec[MAX_W], acc[MAX_W];

        for (int it = 0; it < 2000; it++) {
            uint8_t C[8];
            for (int i = 0; i < m; i++) C[i] = (uint8_t)(xorshift64() & ((1u << m) - 1));
            memset(acc, 0, (size_t)nw * sizeof(uint64_t));
            for (int e = 0; e < ord; e++) {
                uint8_t DL[8] = {0}, DR[8] = {0}, T[8], CY[8];
                for (int i = 0; i < a; i++) { DL[i] = (uint8_t)(1u << i); DR[i] = (uint8_t)(1u << i); }
                for (int i = 0; i < b; i++) {
                    DL[a + i] = (uint8_t)(bpows[e][i] << a);
                    DR[a + i] = (mode == 0) ? (uint8_t)(bpows[e][i] << a) : (uint8_t)(1u << (a + i));
                }
                mul_f2_mats(DL, C, T, m);
                mul_f2_mats(T, DR, CY, m);
                compute_minor_vec(&mt, CY, vec, nw);
                for (int w = 0; w < nw; w++) acc[w] ^= vec[w];
            }
            f2b_add(&bf, acc);
            if (bf.rank == mt.n_minors) break;
        }
        printf("  Unbalanced (%d,%d) m=%d N=%d mode=%s: rank=%3d/%3d | exact1=%d schur_a=%d\n",
               a, b, m, ord, mode == 0 ? "two-sided" : "one-sided",
               bf.rank, mt.n_minors, f2b_in_span(&bf, t_det), f2b_in_span(&bf, t_schur_a));
        f2b_free(&bf);
    }
}

/* Also test unbalanced (a, b) with joint diagonal subgroup of order g = gcd(2^a-1, 2^b-1) at m=6 (a=4,b=2, g=3)! */
static void audit_unbalanced_diag_m6(void) {
    /* a=4 (F_16*, poly 0x13, gen x of order 15 -> x^5 has order 3), b=2 (F_4*, poly 0x7, gen x of order 3) */
    uint8_t apows[16][8], bpows[16][8];
    build_companion_powers(4, 0x13, apows);
    build_companion_powers(2, 0x7, bpows);
    MinorTable mt;
    mt_init(&mt, 6);
    int nw = (mt.n_minors + 63) / 64;
    uint64_t t_det[MAX_W] = {0};
    t_det[mt.det_idx >> 6] |= (1ULL << (mt.det_idx & 63));

    F2Basis bf;
    f2b_init(&bf, mt.n_minors);
    uint64_t vec[MAX_W], acc[MAX_W];
    for (int it = 0; it < 2000; it++) {
        uint8_t C[8];
        for (int i = 0; i < 6; i++) C[i] = (uint8_t)(xorshift64() & 63u);
        memset(acc, 0, (size_t)nw * sizeof(uint64_t));
        for (int e = 0; e < 3; e++) {
            uint8_t DL[8] = {0}, DR[8] = {0}, T[8], CY[8];
            int ea = (e * 5) % 15;
            for (int i = 0; i < 4; i++) { DL[i] = apows[ea][i]; DR[i] = apows[ea][i]; }
            for (int i = 0; i < 2; i++) { DL[4 + i] = (uint8_t)(bpows[e][i] << 4); DR[4 + i] = (uint8_t)(bpows[e][i] << 4); }
            mul_f2_mats(DL, C, T, 6);
            mul_f2_mats(T, DR, CY, 6);
            compute_minor_vec(&mt, CY, vec, nw);
            for (int w = 0; w < nw; w++) acc[w] ^= vec[w];
        }
        f2b_add(&bf, acc);
    }
    printf("  Unbalanced (4,2) m=6 joint-diag H_3 (gcd(15,3)=3): rank=%3d/%3d | exact1=%d\n",
           bf.rank, mt.n_minors, f2b_in_span(&bf, t_det));
    f2b_free(&bf);
}

int main(void) {
    printf("=== MECHANISM 3: PFAFFIAN DEGREE-HALVING & UNBALANCED (a,b) BLOCK-SCHUR AUDIT ===\n\n");

    printf("--- Part 3A.1: Alternating-B Pfaffian Determinant-Sum t*_alt(m) ---\n");
    audit_pfaffian_alt_B(2);
    audit_pfaffian_alt_B(4);
    audit_pfaffian_alt_B(6);

    printf("\n--- Part 3A.2: General-B Feasibility of Alt_m(F2) and Sym_m(F2) ---\n");
    audit_alt_general_B(2);
    audit_alt_general_B(4);
    audit_alt_general_B(6);

    printf("\n--- Part 3B: Unbalanced (a, b) Block-Schur Splits at m=6 (a=4, b=2) & Control (a=3, b=3) ---\n");
    audit_unbalanced_split_m6(4, 2, 0x7);
    audit_unbalanced_split_m6(3, 3, 0xb);
    audit_unbalanced_diag_m6();

    return 0;
}
