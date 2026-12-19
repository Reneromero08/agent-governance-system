/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 2 -- Full M_3(F_{2^k}) (Non-F_2 Coefficient) r=3 Collective Carry Cancellation at k=2 (m=6), k=3 (m=9), k=4 (m=12)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int k;
    int size;
    uint16_t poly;
    uint16_t mul[16][16];
    uint16_t pow2[4][16];
} GF;

static void gf_init(GF *g, int k, uint16_t poly) {
    g->k = k;
    g->size = 1 << k;
    g->poly = poly;
    for (int a = 0; a < g->size; a++) {
        for (int b = 0; b < g->size; b++) {
            uint16_t res = 0, aa = (uint16_t)a, bb = (uint16_t)b;
            for (int i = 0; i < k; i++) {
                if (bb & 1) res ^= aa;
                bb >>= 1;
                uint16_t carry = aa & (uint16_t)(1u << (k - 1));
                aa <<= 1;
                if (carry) aa ^= poly;
            }
            g->mul[a][b] = res;
        }
    }
    for (int a = 0; a < g->size; a++) {
        g->pow2[0][a] = (uint16_t)a;
        for (int s = 1; s < k; s++) {
            uint16_t prev = g->pow2[s - 1][a];
            g->pow2[s][a] = g->mul[prev][prev];
        }
    }
}

static uint64_t rng_state = 0x13198a2e03707344ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

/* Dynamic GF(2) basis supporting up to 16384 bits (256 words) */
#define MAX_W 256

typedef struct {
    int nbits;
    int nwords;
    int rank;
    int *piv_col;
    uint64_t *basis;
} F2Basis;

static void f2b_init(F2Basis *b, int nbits) {
    b->nbits = nbits;
    b->nwords = (nbits + 63) / 64;
    if (b->nwords > MAX_W) {
        fprintf(stderr, "nbits=%d > %d\n", nbits, MAX_W * 64);
        exit(1);
    }
    b->rank = 0;
    b->piv_col = (int *)malloc((size_t)nbits * sizeof(int));
    b->basis = (uint64_t *)malloc((size_t)nbits * (size_t)b->nwords * sizeof(uint64_t));
    if (!b->piv_col || !b->basis) { fprintf(stderr, "OOM\n"); exit(1); }
}

static void f2b_free(F2Basis *b) {
    free(b->piv_col);
    free(b->basis);
}

static int f2b_reduce(const F2Basis *b, uint64_t *v) {
    int nw = b->nwords;
    for (int i = 0; i < b->rank; i++) {
        int pc = b->piv_col[i];
        if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
            const uint64_t *row = b->basis + (size_t)i * (size_t)nw;
            for (int w = 0; w < nw; w++) v[w] ^= row[w];
        }
    }
    for (int w = 0; w < nw; w++) {
        if (v[w]) return (w << 6) + __builtin_ctzll(v[w]);
    }
    return -1;
}

static int f2b_add(F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_W];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    int p = f2b_reduce(b, tmp);
    if (p < 0) return 0;
    memcpy(b->basis + (size_t)b->rank * (size_t)b->nwords, tmp, (size_t)b->nwords * sizeof(uint64_t));
    b->piv_col[b->rank] = p;
    b->rank++;
    return 1;
}

static int f2b_in_span(const F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_W];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    return f2b_reduce(b, tmp) < 0;
}

static int R3_I[20], R3_J[20];
static void init_r3_masks(void) {
    int idx = 0;
    R3_I[idx] = 0; R3_J[idx] = 0; idx++;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            R3_I[idx] = (1 << i); R3_J[idx] = (1 << j); idx++;
        }
    int pairs[3] = {3, 5, 6};
    for (int ii = 0; ii < 3; ii++)
        for (int jj = 0; jj < 3; jj++) {
            R3_I[idx] = pairs[ii]; R3_J[idx] = pairs[jj]; idx++;
        }
    R3_I[idx] = 7; R3_J[idx] = 7; idx++;
}

static void r3_slot_vals(const GF *g, const uint16_t c[3][3], uint16_t out[20]) {
    uint16_t d0 = g->mul[c[1][1]][c[2][2]] ^ g->mul[c[1][2]][c[2][1]];
    uint16_t d1 = g->mul[c[1][0]][c[2][2]] ^ g->mul[c[1][2]][c[2][0]];
    uint16_t d2 = g->mul[c[1][0]][c[2][1]] ^ g->mul[c[1][1]][c[2][0]];
    out[0] = g->mul[c[0][0]][d0] ^ g->mul[c[0][1]][d1] ^ g->mul[c[0][2]][d2];
    int idx = 1;
    for (int i = 0; i < 3; i++) {
        int r0 = (i == 0) ? 1 : 0;
        int r1 = (i == 2) ? 1 : 2;
        for (int j = 0; j < 3; j++) {
            int c0 = (j == 0) ? 1 : 0;
            int c1 = (j == 2) ? 1 : 2;
            out[idx++] = g->mul[c[r0][c0]][c[r1][c1]] ^ g->mul[c[r0][c1]][c[r1][c0]];
        }
    }
    int comp[3] = {2, 1, 0};
    for (int ii = 0; ii < 3; ii++)
        for (int jj = 0; jj < 3; jj++)
            out[idx++] = c[comp[ii]][comp[jj]];
    out[19] = 1;
}

static void audit_r3_f2k(const GF *g, int a0, int a1, int a2, int b0, int b1, int b2, int n_samples, int test_frob_orbits) {
    int k = g->k;
    int N = (1 << k) - 1;
    int a[3] = {a0, a1, a2}, b[3] = {b0, b1, b2};
    int w_slot[20];
    for (int t = 0; t < 20; t++) {
        int w = 0;
        for (int i = 0; i < 3; i++) if ((R3_I[t] >> i) & 1) w += a[i];
        for (int j = 0; j < 3; j++) if ((R3_J[t] >> j) & 1) w += b[j];
        w_slot[t] = w % N;
    }

    int total = 1;
    for (int s = 0; s < k; s++) total *= 20;

    int *reps = (int *)malloc((size_t)(total / N + 1000) * sizeof(int));
    int n_surv = 0, n_rep = 0;
    int det_rep = -1, schur_rep = -1;
    int schur_tuple = 0;
    for (int s = 0; s < k; s++) schur_tuple = schur_tuple * 20 + 9; /* I={2}, J={2} -> B33 */

    for (int idx = 0; idx < total; idx++) {
        int st[4], t = idx;
        for (int s = 0; s < k; s++) { st[s] = t % 20; t /= 20; }
        int E = 0;
        for (int s = 0; s < k; s++) E = (E + w_slot[st[s]] * (1 << s)) % N;
        if (E != 0) continue;
        n_surv++;

        /* Canonical Frobenius rep */
        int cur = idx, mn = idx;
        for (int r = 1; r < k; r++) {
            int cst[4], nst[4], ct = cur;
            for (int s = 0; s < k; s++) { cst[s] = ct % 20; ct /= 20; }
            for (int s = 0; s < k; s++) nst[(s + 1) % k] = cst[s];
            int nxt = 0;
            for (int s = k - 1; s >= 0; s--) nxt = nxt * 20 + nst[s];
            cur = nxt;
            if (cur < mn) mn = cur;
        }
        if (mn == idx) {
            if (idx == 0) det_rep = n_rep;
            if (idx == schur_tuple) schur_rep = n_rep;
            reps[n_rep++] = idx;
        }
    }

    int nbits = n_rep * k;
    int nw = (nbits + 63) / 64;
    F2Basis bf;
    f2b_init(&bf, nbits);

    uint64_t t_det[MAX_W] = {0}, t_schur[MAX_W] = {0};
    if (det_rep >= 0) {
        int bit = det_rep * k;
        t_det[bit >> 6] |= (1ULL << (bit & 63));
        t_schur[bit >> 6] |= (1ULL << (bit & 63));
    }
    if (schur_rep >= 0) {
        int bit = schur_rep * k;
        t_schur[bit >> 6] |= (1ULL << (bit & 63));
    }

    /* Decode reps into flat array for fast inner loop */
    uint8_t *rep_st = (uint8_t *)malloc((size_t)n_rep * 4);
    for (int r = 0; r < n_rep; r++) {
        int t = reps[r];
        for (int s = 0; s < k; s++) { rep_st[r * 4 + s] = (uint8_t)(t % 20); t /= 20; }
    }

    uint64_t vec[MAX_W];
    int mask_el = g->size - 1;
    int stagnant = 0;
    for (int it = 0; it < n_samples; it++) {
        uint16_t c[3][3];
        if (it < 512) {
            /* Seed with all M_3(F_2) first */
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    c[i][j] = (uint16_t)((it >> (3 * i + j)) & 1);
        } else {
            uint64_t r1 = xorshift64();
            uint64_t r2 = xorshift64();
            c[0][0] = (uint16_t)((r1 >> 0) & mask_el);
            c[0][1] = (uint16_t)((r1 >> 8) & mask_el);
            c[0][2] = (uint16_t)((r1 >> 16) & mask_el);
            c[1][0] = (uint16_t)((r1 >> 24) & mask_el);
            c[1][1] = (uint16_t)((r1 >> 32) & mask_el);
            c[1][2] = (uint16_t)((r1 >> 40) & mask_el);
            c[2][0] = (uint16_t)((r2 >> 0) & mask_el);
            c[2][1] = (uint16_t)((r2 >> 8) & mask_el);
            c[2][2] = (uint16_t)((r2 >> 16) & mask_el);
        }
        uint16_t sv[20];
        r3_slot_vals(g, c, sv);
        uint16_t sv_s[4][20];
        for (int s = 0; s < k; s++)
            for (int t = 0; t < 20; t++) sv_s[s][t] = g->pow2[s][sv[t]];

        memset(vec, 0, (size_t)nw * sizeof(uint64_t));
        for (int r = 0; r < n_rep; r++) {
            const uint8_t *st = rep_st + r * 4;
            uint16_t prod = sv_s[0][st[0]];
            for (int s = 1; s < k && prod; s++) prod = g->mul[prod][sv_s[s][st[s]]];
            if (prod) {
                if (test_frob_orbits) {
                    /* Sum over all k Frobenius conjugates of C: Trace_{F_{2^k}/F_2}(prod) in bit 0?
                       Wait: C^(u) shifts prod -> prod^(2^u), so sum_{u=0}^{k-1} prod^(2^u) = Tr(prod) in F_2! */
                    uint16_t tr = 0;
                    for (int u = 0; u < k; u++) tr ^= g->pow2[u][prod];
                    if (tr & 1) {
                        int off = r * k;
                        vec[off >> 6] |= (1ULL << (off & 63));
                    }
                } else {
                    int off = r * k;
                    for (int bit = 0; bit < k; bit++) {
                        if ((prod >> bit) & 1) vec[(off + bit) >> 6] |= (1ULL << ((off + bit) & 63));
                    }
                }
            }
        }
        if (f2b_add(&bf, vec)) {
            stagnant = 0;
        } else {
            stagnant++;
            if (it > 2000 && stagnant > 2500) break;
        }
        if (bf.rank == n_surv) break;
    }

    int ex1 = f2b_in_span(&bf, t_det);
    int sch = (schur_rep >= 0) ? f2b_in_span(&bf, t_schur) : 0;
    printf("  k=%d (m=%2d, N=%2d) %-5s a=(%d,%d,%d) b=(%d,%d,%d): surv=%5d reps=%4d | rank=%5d/%5d | exact1=%d schur=%d\n",
           k, 3 * k, N, test_frob_orbits ? "FROB" : "FULL",
           a0, a1, a2, b0, b1, b2, n_surv, n_rep, bf.rank, n_surv, ex1, sch);
    fflush(stdout);

    f2b_free(&bf);
    free(reps);
    free(rep_st);
}

int main(void) {
    init_r3_masks();
    GF gf4, gf8, gf16;
    gf_init(&gf4,  2, 0x7);
    gf_init(&gf8,  3, 0xb);
    gf_init(&gf16, 4, 0x13);

    printf("=== MECHANISM 2: FULL M_3(F_{2^k}) r=3 COLLECTIVE CARRY CANCELLATION ===\n\n");

    printf("--- k=2 (m=6, N=3) over M_3(F_4) ---\n");
    audit_r3_f2k(&gf4, 1, 1, 0, 1, 1, 0, 5000, 0);
    audit_r3_f2k(&gf4, 1, 2, 0, 1, 2, 0, 5000, 0);
    audit_r3_f2k(&gf4, 1, 1, 1, 1, 1, 1, 5000, 0);
    audit_r3_f2k(&gf4, 1, 2, 0, 1, 0, 0, 5000, 0);

    printf("\n--- k=3 (m=9, N=7) over M_3(F_8) (Full & Frobenius Orbits) ---\n");
    audit_r3_f2k(&gf8, 1, 1, 0, 1, 1, 0, 8000, 0);
    audit_r3_f2k(&gf8, 1, 2, 0, 1, 2, 0, 8000, 0);
    audit_r3_f2k(&gf8, 1, 2, 0, 1, 0, 0, 8000, 0);
    audit_r3_f2k(&gf8, 1, 2, 3, 1, 2, 3, 8000, 0);
    audit_r3_f2k(&gf8, 1, 1, 0, 1, 1, 0, 8000, 1);
    audit_r3_f2k(&gf8, 1, 2, 0, 1, 2, 0, 8000, 1);

    printf("\n--- k=4 (m=12, N=15) over M_3(F_16) (Breaking the k=4 M_3(F_2) Binary-Carry Obstruction!) ---\n");
    audit_r3_f2k(&gf16, 1, 1, 0, 1, 1, 0, 20000, 0);
    audit_r3_f2k(&gf16, 1, 2, 0, 1, 2, 0, 20000, 0);
    audit_r3_f2k(&gf16, 1, 2, 0, 1, 0, 0, 20000, 0);
    audit_r3_f2k(&gf16, 1, 3, 0, 1, 3, 0, 20000, 0);
    audit_r3_f2k(&gf16, 1, 2, 4, 1, 2, 4, 20000, 0);

    return 0;
}
