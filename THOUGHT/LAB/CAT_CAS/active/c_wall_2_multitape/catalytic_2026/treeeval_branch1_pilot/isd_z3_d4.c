#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define MAXN 81
#define MAXR 15
#define MAXK 66

static int Q = 7, OMEGA = 2;
static int INV[64];

static int modpow(int a, int e, int m) {
    int r = 1; a %= m;
    while (e > 0) { if (e & 1) r = (r * a) % m; a = (a * a) % m; e >>= 1; }
    return r;
}

static uint64_t rng_state = 0xdeadbeef12345678ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static void build_z3_d4(int G[MAXK][MAXN], int H[MAXR][MAXN]) {
    int row = 0;
    for (int mask = 1; mask < 16; mask++) {
        int v[4] = { (mask>>3)&1, (mask>>2)&1, (mask>>1)&1, mask&1 };
        for (int col = 0; col < 81; col++) {
            int t = col;
            int a[4];
            for (int i = 3; i >= 0; i--) { a[i] = t % 3; t /= 3; }
            int dot = (a[0]*v[0] + a[1]*v[1] + a[2]*v[2] + a[3]*v[3]) % 3;
            H[row][col] = modpow(OMEGA, dot, Q);
        }
        row++;
    }
    int M[MAXR][MAXN];
    memcpy(M, H, sizeof(M));
    int piv_col[MAXR], is_piv[MAXN];
    memset(is_piv, 0, sizeof(is_piv));
    int r = 0;
    for (int c = 0; c < MAXN && r < MAXR; c++) {
        int p = -1;
        for (int i = r; i < MAXR; i++) if (M[i][c] != 0) { p = i; break; }
        if (p == -1) continue;
        if (p != r) for (int j = 0; j < MAXN; j++) { int t = M[r][j]; M[r][j] = M[p][j]; M[p][j] = t; }
        int inv = INV[M[r][c]];
        for (int j = 0; j < MAXN; j++) M[r][j] = (M[r][j] * inv) % Q;
        for (int i = 0; i < MAXR; i++) if (i != r && M[i][c] != 0) {
            int f = M[i][c];
            for (int j = 0; j < MAXN; j++) {
                M[i][j] = (M[i][j] - f * M[r][j]) % Q;
                if (M[i][j] < 0) M[i][j] += Q;
            }
        }
        piv_col[r] = c; is_piv[c] = 1; r++;
    }
    int free_cols[MAXK], fc = 0;
    for (int c = 0; c < MAXN; c++) if (!is_piv[c]) free_cols[fc++] = c;
    memset(G, 0, sizeof(int) * MAXK * MAXN);
    for (int i = 0; i < MAXK; i++) {
        int c = free_cols[i];
        G[i][c] = 1;
        for (int rr = 0; rr < MAXR; rr++) G[i][piv_col[rr]] = (Q - M[rr][c]) % Q;
    }
}

static void make_sys(int G_orig[MAXK][MAXN], int perm[MAXN], int G_sys[MAXK][MAXN]) {
    int M[MAXK][MAXN];
    for (int i = 0; i < MAXK; i++)
        for (int j = 0; j < MAXN; j++) M[i][j] = G_orig[i][perm[j]];
    for (int r = 0; r < MAXK; r++) {
        int pc = -1, pr = -1;
        for (int c = r; c < MAXN; c++) {
            for (int i = r; i < MAXK; i++) if (M[i][c] != 0) { pc = c; pr = i; break; }
            if (pc != -1) break;
        }
        if (pc != r) {
            int tp = perm[r]; perm[r] = perm[pc]; perm[pc] = tp;
            for (int i = 0; i < MAXK; i++) { int t = M[i][r]; M[i][r] = M[i][pc]; M[i][pc] = t; }
        }
        if (pr != r) {
            for (int j = 0; j < MAXN; j++) { int t = M[r][j]; M[r][j] = M[pr][j]; M[pr][j] = t; }
        }
        int inv = INV[M[r][r]];
        for (int j = r; j < MAXN; j++) M[r][j] = (M[r][j] * inv) % Q;
        for (int i = 0; i < MAXK; i++) if (i != r && M[i][r] != 0) {
            int f = M[i][r];
            for (int j = r; j < MAXN; j++) {
                M[i][j] = (M[i][j] - f * M[r][j]) % Q;
                if (M[i][j] < 0) M[i][j] += Q;
            }
        }
    }
    memcpy(G_sys, M, sizeof(M));
}

int main(void) {
    for (int i = 1; i < Q; i++) INV[i] = modpow(i, Q - 2, Q);
    int G[MAXK][MAXN], H[MAXR][MAXN], G_sys[MAXK][MAXN];
    build_z3_d4(G, H);
    int perm[MAXN], best_c[MAXN], best_w = 82;
    int row_sum[MAXK];

    for (int t = 0; t < 200; t++) {
        for (int i = 0; i < MAXN; i++) perm[i] = i;
        for (int i = MAXN - 1; i > 0; i--) {
            int j = xorshift64() % (i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        make_sys(G, perm, G_sys);
        for (int i = 0; i < MAXK; i++) {
            int s = 0; for (int j = 0; j < MAXN; j++) s += G_sys[i][j];
            row_sum[i] = s % Q;
        }
        // w1
        for (int i = 0; i < MAXK; i++) {
            if (row_sum[i] == 0) continue;
            int w = 1;
            for (int j = MAXK; j < MAXN; j++) if (G_sys[i][j] != 0) w++;
            if (w < best_w) {
                best_w = w;
                for (int j = 0; j < MAXN; j++) best_c[perm[j]] = G_sys[i][j];
                printf("trial %d (w1): best_w = %d\n", t, best_w);
            }
        }
        // w2
        for (int i1 = 0; i1 < MAXK; i1++) {
            for (int i2 = i1 + 1; i2 < MAXK; i2++) {
                for (int a2 = 1; a2 < Q; a2++) {
                    if ((row_sum[i1] + a2 * row_sum[i2]) % Q == 0) continue;
                    int w = 2;
                    for (int j = MAXK; j < MAXN; j++) {
                        if ((G_sys[i1][j] + a2 * G_sys[i2][j]) % Q != 0) {
                            w++; if (w >= best_w) break;
                        }
                    }
                    if (w < best_w) {
                        best_w = w;
                        for (int j = 0; j < MAXN; j++) best_c[perm[j]] = (G_sys[i1][j] + a2 * G_sys[i2][j]) % Q;
                        printf("trial %d (w2): best_w = %d\n", t, best_w);
                    }
                }
            }
        }
    }
    printf("Z_3^4 over F_7: best weight = %d (==> Z_6^4 weight <= 16 * %d = %d)\n", best_w, best_w, 16 * best_w);
    for (int col = 0; col < MAXN; col++) {
        if (best_c[col] != 0) {
            int t = col, a[4];
            for (int i = 3; i >= 0; i--) { a[i] = t % 3; t /= 3; }
            printf("  (%d,%d,%d,%d): %d\n", a[0], a[1], a[2], a[3], best_c[col]);
        }
    }
    return 0;
}
