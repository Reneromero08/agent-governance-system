/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 1 -- Exact sparse-witness probe for r=2 k=4 (m=8) Norm-1 Torus N=5 over M_2(F_16) (testing |C|=2,4,6 to beat S38)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int k, size;
    uint16_t poly;
    uint16_t mul[16][16];
    uint16_t pow2[4][16];
} GF16;

static void gf16_init(GF16 *g) {
    g->k = 4; g->size = 16; g->poly = 0x13;
    for (int a = 0; a < 16; a++) {
        for (int b = 0; b < 16; b++) {
            uint16_t res = 0, aa = (uint16_t)a, bb = (uint16_t)b;
            for (int i = 0; i < 4; i++) {
                if (bb & 1) res ^= aa;
                bb >>= 1;
                uint16_t carry = aa & 8u;
                aa <<= 1;
                if (carry) aa ^= 0x13;
            }
            g->mul[a][b] = res;
        }
    }
    for (int a = 0; a < 16; a++) {
        g->pow2[0][a] = (uint16_t)a;
        g->pow2[1][a] = g->mul[a][a];
        g->pow2[2][a] = g->mul[g->pow2[1][a]][g->pow2[1][a]];
        g->pow2[3][a] = g->mul[g->pow2[2][a]][g->pow2[2][a]];
    }
}

static const int R2_I[6] = {0, 1, 1, 2, 2, 3};
static const int R2_J[6] = {0, 1, 2, 1, 2, 3};

/* Compute 64-bit hash + full 320-bit vector for every orbit rep of M_2(F_16) under H_5 (a=(1,0), b=(1,0)) */
typedef struct {
    uint64_t w[5]; /* 320 bits */
} Vec320;

static uint64_t hash_v320(const Vec320 *v) {
    uint64_t h = v->w[0] ^ (v->w[1] * 0x9e3779b97f4a7c15ULL) ^ (v->w[2] * 0xbf58476d1ce4e5b9ULL)
               ^ (v->w[3] * 0x94d049bb133111ebULL) ^ (v->w[4] * 0xd6e8feb86659fd93ULL);
    return h;
}

int main(void) {
    GF16 gf;
    gf16_init(&gf);

    /* Find generator of H_5 in F_16*: primitive root is 2 (x), order 15, so y = 2^3 = 8 has order 5 */
    uint16_t h5[5];
    h5[0] = 1;
    uint16_t gen5 = gf.mul[gf.mul[2][2]][2]; /* 8 */
    for (int i = 1; i < 5; i++) h5[i] = gf.mul[h5[i - 1]][gen5];
    printf("H_5 elements: %u %u %u %u %u (gen5^5=%u)\n", h5[0], h5[1], h5[2], h5[3], h5[4], gf.mul[h5[4]][gen5]);

    /* Collect surviving Frobenius reps for N=5, a=(1,0), b=(1,0) */
    int reps[128], n_rep = 0;
    int det_rep = -1, schur_rep = -1;
    int schur_tuple = 4 + 4*6 + 4*36 + 4*216;
    for (int idx = 0; idx < 1296; idx++) {
        int st[4], t = idx;
        for (int s = 0; s < 4; s++) { st[s] = t % 6; t /= 6; }
        int E = 0;
        for (int s = 0; s < 4; s++) {
            int w = ((R2_I[st[s]] & 1) ? 1 : 0) + ((R2_J[st[s]] & 1) ? 1 : 0);
            E = (E + w * (1 << s)) % 5;
        }
        if (E != 0) continue;
        /* canonical Frobenius rep */
        int mn = idx;
        int cur = idx;
        for (int r = 0; r < 3; r++) {
            int cst[4], nst[4], ct = cur;
            for (int s = 0; s < 4; s++) { cst[s] = ct % 6; ct /= 6; }
            for (int s = 0; s < 4; s++) nst[(s + 1) & 3] = cst[s];
            cur = nst[0] + 6*(nst[1] + 6*(nst[2] + 6*nst[3]));
            if (cur < mn) mn = cur;
        }
        if (mn == idx) {
            if (idx == 0) det_rep = n_rep;
            if (idx == schur_tuple) schur_rep = n_rep;
            reps[n_rep++] = idx;
        }
    }
    printf("n_rep = %d (nbits = %d), det_rep = %d, schur_rep = %d\n", n_rep, n_rep * 4, det_rep, schur_rep);

    /* Deduplicate M_2(F_16) under H_5 action (a=(1,0), b=(1,0)):
       (c00, c01, c10, c11) -> (y^2 c00, y c01, y c10, c11) */
    uint8_t *seen = (uint8_t *)calloc(65536, 1);
    uint16_t *orb_mats = (uint16_t *)malloc(16000 * sizeof(uint16_t));
    Vec320 *orb_vecs = (Vec320 *)malloc(16000 * sizeof(Vec320));
    int n_orb = 0;

    for (int m = 0; m < 65536; m++) {
        if (seen[m]) continue;
        uint16_t c00 = (uint16_t)(m & 15);
        uint16_t c01 = (uint16_t)((m >> 4) & 15);
        uint16_t c10 = (uint16_t)((m >> 8) & 15);
        uint16_t c11 = (uint16_t)((m >> 12) & 15);
        int orb_sz = 0;
        for (int yi = 0; yi < 5; yi++) {
            uint16_t y = h5[yi];
            uint16_t y2 = gf.mul[y][y];
            int m2 = (int)gf.mul[y2][c00] | ((int)gf.mul[y][c01] << 4)
                   | ((int)gf.mul[y][c10] << 8) | ((int)c11 << 12);
            if (!seen[m2]) { seen[m2] = 1; orb_sz++; }
        }
        /* Only include full-size orbits of size 5 (fixed points have c00=c01=c10=0, det=0) */
        if (orb_sz != 5) continue;

        uint16_t sv[6];
        sv[0] = gf.mul[c00][c11] ^ gf.mul[c01][c10];
        sv[1] = c11; sv[2] = c10; sv[3] = c01; sv[4] = c00; sv[5] = 1;
        uint16_t sv_s[4][6];
        for (int s = 0; s < 4; s++)
            for (int t = 0; t < 6; t++) sv_s[s][t] = gf.pow2[s][sv[t]];

        Vec320 v;
        memset(&v, 0, sizeof(v));
        for (int r = 0; r < n_rep; r++) {
            int idx = reps[r];
            uint16_t prod = sv_s[0][idx % 6];
            prod = gf.mul[prod][sv_s[1][(idx / 6) % 6]];
            prod = gf.mul[prod][sv_s[2][(idx / 36) % 6]];
            prod = gf.mul[prod][sv_s[3][(idx / 216) % 6]];
            if (prod) {
                int off = r * 4;
                for (int bit = 0; bit < 4; bit++) {
                    if ((prod >> bit) & 1) v.w[(off + bit) >> 6] |= (1ULL << ((off + bit) & 63));
                }
            }
        }
        orb_mats[n_orb] = (uint16_t)m;
        orb_vecs[n_orb] = v;
        n_orb++;
    }
    printf("Total H_5 orbits of size 5 in M_2(F_16): %d\n", n_orb);

    Vec320 t_det, t_schur;
    memset(&t_det, 0, sizeof(t_det));
    memset(&t_schur, 0, sizeof(t_schur));
    t_det.w[(det_rep * 4) >> 6] |= (1ULL << ((det_rep * 4) & 63));
    t_schur = t_det;
    t_schur.w[(schur_rep * 4) >> 6] |= (1ULL << ((schur_rep * 4) & 63));

    /* Check |C| = 2 exhaustively */
    int found2_det = 0, found2_schur = 0;
    /* Build hash table of single orbit vectors */
    int hsz = 1 << 16;
    int *ht_head = (int *)malloc((size_t)hsz * sizeof(int));
    int *ht_next = (int *)malloc((size_t)n_orb * sizeof(int));
    memset(ht_head, -1, (size_t)hsz * sizeof(int));
    for (int i = 0; i < n_orb; i++) {
        uint64_t h = hash_v320(&orb_vecs[i]) & (uint64_t)(hsz - 1);
        ht_next[i] = ht_head[h];
        ht_head[h] = i;
    }
    for (int i = 0; i < n_orb; i++) {
        Vec320 need;
        for (int w = 0; w < 5; w++) need.w[w] = orb_vecs[i].w[w] ^ t_det.w[w];
        uint64_t h = hash_v320(&need) & (uint64_t)(hsz - 1);
        for (int j = ht_head[h]; j >= 0; j = ht_next[j]) {
            if (j > i && memcmp(&orb_vecs[j], &need, sizeof(Vec320)) == 0) found2_det++;
        }
        for (int w = 0; w < 5; w++) need.w[w] = orb_vecs[i].w[w] ^ t_schur.w[w];
        h = hash_v320(&need) & (uint64_t)(hsz - 1);
        for (int j = ht_head[h]; j >= 0; j = ht_next[j]) {
            if (j > i && memcmp(&orb_vecs[j], &need, sizeof(Vec320)) == 0) found2_schur++;
        }
    }
    printf("Exhaustive |C|=2 (t=10 / t=18): exact1=%d, schur=%d\n", found2_det, found2_schur);

    /* Check |C| = 4 via exact 64-bit-signature MITM? 13104 choose 2 = 85,850,856 pairs.
       Instead, test |C| = 4 using a smart algebraic filter:
       Remember from our Norm-Torus Quotient Obstruction: any exact-1 or schur solution with |C|=4
       must have either 1 or 3 invertible orbits!
       Even better: how many orbits have det != 0 vs det == 0? */
    int n_inv = 0, n_sing = 0;
    for (int i = 0; i < n_orb; i++) {
        int m = orb_mats[i];
        uint16_t c00 = (uint16_t)(m & 15), c01 = (uint16_t)((m >> 4) & 15);
        uint16_t c10 = (uint16_t)((m >> 8) & 15), c11 = (uint16_t)((m >> 12) & 15);
        if ((gf.mul[c00][c11] ^ gf.mul[c01][c10]) != 0) n_inv++;
        else n_sing++;
    }
    printf("Orbits: invertible=%d, singular=%d\n", n_inv, n_sing);

    /* Let's check |C| = 4 with 1 invertible + 3 singular (only n_sing = 819? Let's see!
       Wait: singular 2x2 matrices over F_16: 16^4 - (16^2-1)(16^2-16) = 65536 - 255*240 = 4336 -> ~864 orbits!)
       OH!! n_sing is ONLY ~864 orbits!!
       So 2 singular orbits = 864*863/2 = 372,816 pairs!
       And 1 inv + 1 sing = 12240 * 864 = 10,575,360 pairs!
       WE CAN CHECK (1 inv + 3 sing) EXHAUSTIVELY IN < 1 SECOND!! */
    int *inv_idx = (int *)malloc((size_t)n_inv * sizeof(int));
    int *sing_idx = (int *)malloc((size_t)n_sing * sizeof(int));
    int pi = 0, ps = 0;
    for (int i = 0; i < n_orb; i++) {
        int m = orb_mats[i];
        uint16_t c00 = (uint16_t)(m & 15), c01 = (uint16_t)((m >> 4) & 15);
        uint16_t c10 = (uint16_t)((m >> 8) & 15), c11 = (uint16_t)((m >> 12) & 15);
        if ((gf.mul[c00][c11] ^ gf.mul[c01][c10]) != 0) inv_idx[pi++] = i;
        else sing_idx[ps++] = i;
    }

    /* Hash table of all pairs of singular orbits */
    int shsz = 1 << 20; /* 1M buckets */
    int n_spairs = n_sing * (n_sing - 1) / 2;
    int *sht_head = (int *)malloc((size_t)shsz * sizeof(int));
    int *sht_next = (int *)malloc((size_t)n_spairs * sizeof(int));
    uint64_t *sp_hash = (uint64_t *)malloc((size_t)n_spairs * sizeof(uint64_t));
    uint16_t *sp_a = (uint16_t *)malloc((size_t)n_spairs * sizeof(uint16_t));
    uint16_t *sp_b = (uint16_t *)malloc((size_t)n_spairs * sizeof(uint16_t));
    memset(sht_head, -1, (size_t)shsz * sizeof(int));
    int sp = 0;
    for (int a = 0; a < n_sing; a++) {
        const Vec320 *va = &orb_vecs[sing_idx[a]];
        for (int b = a + 1; b < n_sing; b++) {
            const Vec320 *vb = &orb_vecs[sing_idx[b]];
            Vec320 sum;
            for (int w = 0; w < 5; w++) sum.w[w] = va->w[w] ^ vb->w[w];
            uint64_t h = hash_v320(&sum);
            uint64_t bkt = h & (uint64_t)(shsz - 1);
            sp_hash[sp] = h;
            sp_a[sp] = (uint16_t)a;
            sp_b[sp] = (uint16_t)b;
            sht_next[sp] = sht_head[bkt];
            sht_head[bkt] = sp;
            sp++;
        }
    }
    int found4_1i3s_det = 0, found4_1i3s_sch = 0;
    for (int ii = 0; ii < n_inv; ii++) {
        const Vec320 *vi = &orb_vecs[inv_idx[ii]];
        for (int s = 0; s < n_sing; s++) {
            const Vec320 *vs = &orb_vecs[sing_idx[s]];
            Vec320 need_d, need_sc;
            for (int w = 0; w < 5; w++) {
                uint64_t x = vi->w[w] ^ vs->w[w];
                need_d.w[w] = x ^ t_det.w[w];
                need_sc.w[w] = x ^ t_schur.w[w];
            }
            uint64_t hd = hash_v320(&need_d);
            for (int e = sht_head[hd & (uint64_t)(shsz - 1)]; e >= 0; e = sht_next[e]) {
                if (sp_hash[e] == hd && sp_a[e] > s) {
                    const Vec320 *va = &orb_vecs[sing_idx[sp_a[e]]];
                    const Vec320 *vb = &orb_vecs[sing_idx[sp_b[e]]];
                    int ok = 1;
                    for (int w = 0; w < 5; w++) if ((va->w[w] ^ vb->w[w]) != need_d.w[w]) { ok = 0; break; }
                    if (ok) found4_1i3s_det++;
                }
            }
            uint64_t hsc = hash_v320(&need_sc);
            for (int e = sht_head[hsc & (uint64_t)(shsz - 1)]; e >= 0; e = sht_next[e]) {
                if (sp_hash[e] == hsc && sp_a[e] > s) {
                    const Vec320 *va = &orb_vecs[sing_idx[sp_a[e]]];
                    const Vec320 *vb = &orb_vecs[sing_idx[sp_b[e]]];
                    int ok = 1;
                    for (int w = 0; w < 5; w++) if ((va->w[w] ^ vb->w[w]) != need_sc.w[w]) { ok = 0; break; }
                    if (ok) found4_1i3s_sch++;
                }
            }
        }
    }
    printf("Exhaustive |C|=4 (1 inv + 3 sing, t=20 / t=28): exact1=%d, schur=%d\n", found4_1i3s_det, found4_1i3s_sch);

    /* Also check |C|=4 (3 inv + 1 sing) by normalizing first inv matrix via GL(2,F_2) / F_16* scalar!
       Wait: we can scale ALL matrices in C simultaneously by y in F_16* (which permutes the 3 cosets of H_5)!
       And we can also check: for a single inv matrix + 3 cosets of H_5:
       Take C_1 = [0,1; 1,1], C_2 = [1,1; 1,1] scaled by {1, omega, omega^2} -> that's |C|=6 (3 inv + 3 sing), giving t=30 + 8 = 38 (which IS S38!).
       Let's verify that |C|=6 (3 inv + 3 sing) gives schur=1! */
    {
        /* omega in F_16*: gen = 2, omega = 2^5 = 6? Let's compute 2^5 */
        uint16_t w1 = 1;
        for (int i = 0; i < 5; i++) w1 = gf.mul[w1][2];
        uint16_t w2 = gf.mul[w1][w1];
        uint16_t ws[3] = {1, w1, w2};
        Vec320 acc;
        memset(&acc, 0, sizeof(acc));
        for (int wi = 0; wi < 3; wi++) {
            uint16_t y = ws[wi];
            uint16_t y2 = gf.mul[y][y];
            /* C_1(y) = [0, y; y, 1], C_2(y) = [y^2, y; y, 1] */
            uint16_t mats[2][4] = {{0, y, y, 1}, {y2, y, y, 1}};
            for (int mi = 0; mi < 2; mi++) {
                uint16_t c00 = mats[mi][0], c01 = mats[mi][1], c10 = mats[mi][2], c11 = mats[mi][3];
                uint16_t sv[6];
                sv[0] = gf.mul[c00][c11] ^ gf.mul[c01][c10];
                sv[1] = c11; sv[2] = c10; sv[3] = c01; sv[4] = c00; sv[5] = 1;
                uint16_t sv_s[4][6];
                for (int s = 0; s < 4; s++)
                    for (int t = 0; t < 6; t++) sv_s[s][t] = gf.pow2[s][sv[t]];
                for (int r = 0; r < n_rep; r++) {
                    int idx = reps[r];
                    uint16_t prod = sv_s[0][idx % 6];
                    prod = gf.mul[prod][sv_s[1][(idx / 6) % 6]];
                    prod = gf.mul[prod][sv_s[2][(idx / 36) % 6]];
                    prod = gf.mul[prod][sv_s[3][(idx / 216) % 6]];
                    if (prod) {
                        int off = r * 4;
                        for (int bit = 0; bit < 4; bit++) {
                            if ((prod >> bit) & 1) acc.w[(off + bit) >> 6] ^= (1ULL << ((off + bit) & 63));
                        }
                    }
                }
            }
        }
        int matches_schur = (memcmp(&acc, &t_schur, sizeof(Vec320)) == 0);
        printf("Sanity check: 3 cosets of H_5 (= full F_16*, |C|=6, t=30+8=38) matches_schur=%d\n", matches_schur);
    }

    /* Now check |C|=4 (3 inv + 1 sing) using 3-coset structure:
       Fix 1 singular orbit s0, and check if there exist 3 inv orbits summing to t_schur ^ v(s0) or t_det ^ v(s0)!
       Even better: use a random-restart / greedy / SA + exact check on the 272-bit space to see minimum distance for |C|=4 (3 inv + 1 sing)! */
    {
        /* Also test exact 3 inv + 1 sing where 3 inv are in the SAME F_4* coset family!
           For every inv orbit i, take i, omega*i, omega^2*i (3 inv orbits = 1 full F_16* orbit!)
           and check if adding ANY 1 singular orbit gives t_det or t_schur! */
        uint16_t w1 = 1;
        for (int i = 0; i < 5; i++) w1 = gf.mul[w1][2];
        uint16_t w2 = gf.mul[w1][w1];
        uint16_t ws[3] = {1, w1, w2};
        int found_3coset_plus_1sing_det = 0, found_3coset_plus_1sing_sch = 0;
        for (int ii = 0; ii < n_inv; ii++) {
            int m = orb_mats[inv_idx[ii]];
            uint16_t b00 = (uint16_t)(m & 15), b01 = (uint16_t)((m >> 4) & 15);
            uint16_t b10 = (uint16_t)((m >> 8) & 15), b11 = (uint16_t)((m >> 12) & 15);
            Vec320 acc;
            memset(&acc, 0, sizeof(acc));
            for (int wi = 0; wi < 3; wi++) {
                uint16_t y = ws[wi], y2 = gf.mul[y][y];
                uint16_t c00 = gf.mul[y2][b00], c01 = gf.mul[y][b01], c10 = gf.mul[y][b10], c11 = b11;
                uint16_t sv[6];
                sv[0] = gf.mul[c00][c11] ^ gf.mul[c01][c10];
                sv[1] = c11; sv[2] = c10; sv[3] = c01; sv[4] = c00; sv[5] = 1;
                uint16_t sv_s[4][6];
                for (int s = 0; s < 4; s++)
                    for (int t = 0; t < 6; t++) sv_s[s][t] = gf.pow2[s][sv[t]];
                for (int r = 0; r < n_rep; r++) {
                    int idx = reps[r];
                    uint16_t prod = sv_s[0][idx % 6];
                    prod = gf.mul[prod][sv_s[1][(idx / 6) % 6]];
                    prod = gf.mul[prod][sv_s[2][(idx / 36) % 6]];
                    prod = gf.mul[prod][sv_s[3][(idx / 216) % 6]];
                    if (prod) {
                        int off = r * 4;
                        for (int bit = 0; bit < 4; bit++) {
                            if ((prod >> bit) & 1) acc.w[(off + bit) >> 6] ^= (1ULL << ((off + bit) & 63));
                        }
                    }
                }
            }
            /* Check if acc ^ t_det or acc ^ t_schur is in ht_head */
            Vec320 nd, ns;
            for (int w = 0; w < 5; w++) { nd.w[w] = acc.w[w] ^ t_det.w[w]; ns.w[w] = acc.w[w] ^ t_schur.w[w]; }
            uint64_t hd = hash_v320(&nd) & (uint64_t)(hsz - 1);
            for (int j = ht_head[hd]; j >= 0; j = ht_next[j])
                if (memcmp(&orb_vecs[j], &nd, sizeof(Vec320)) == 0) found_3coset_plus_1sing_det++;
            uint64_t hs = hash_v320(&ns) & (uint64_t)(hsz - 1);
            for (int j = ht_head[hs]; j >= 0; j = ht_next[j])
                if (memcmp(&orb_vecs[j], &ns, sizeof(Vec320)) == 0) found_3coset_plus_1sing_sch++;
        }
        printf("Exhaustive 3-coset-inv + 1-sing (|C|=4, t=20/28): exact1=%d, schur=%d\n",
               found_3coset_plus_1sing_det, found_3coset_plus_1sing_sch);
    }

    free(seen); free(orb_mats); free(orb_vecs);
    free(ht_head); free(ht_next); free(inv_idx); free(sing_idx);
    free(sht_head); free(sht_next); free(sp_hash); free(sp_a); free(sp_b);
    return 0;
}
