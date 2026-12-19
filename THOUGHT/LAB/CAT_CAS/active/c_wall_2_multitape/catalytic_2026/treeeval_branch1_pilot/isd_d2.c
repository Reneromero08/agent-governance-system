#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define N 36
#define K 21
#define R 15

static int Q;
static int GAMMA;
static int INV[64];

static int modpow(int a, int e, int m) {
    int r = 1;
    a %= m;
    while (e > 0) {
        if (e & 1) r = (r * a) % m;
        a = (a * a) % m;
        e >>= 1;
    }
    return r;
}

static void init_field(int q, int gamma) {
    Q = q;
    GAMMA = gamma;
    for (int i = 1; i < q; i++) INV[i] = modpow(i, q - 2, q);
}

static void build_code(int G[K][N], int H[R][N]) {
    int S0[4] = {0, 1, 3, 4};
    int row = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int zL = S0[i], zR = S0[j];
            if (zL == 0 && zR == 0) continue;
            for (int a = 0; a < 6; a++) {
                for (int b = 0; b < 6; b++) {
                    int col = a * 6 + b;
                    H[row][col] = modpow(GAMMA, (a * zL + b * zR) % 6, Q);
                }
            }
            row++;
        }
    }
    int M[R][N];
    memcpy(M, H, sizeof(M));
    int piv_col[R];
    int is_piv[N];
    memset(is_piv, 0, sizeof(is_piv));
    int r = 0;
    for (int c = 0; c < N && r < R; c++) {
        int p = -1;
        for (int i = r; i < R; i++) {
            if (M[i][c] != 0) { p = i; break; }
        }
        if (p == -1) continue;
        if (p != r) {
            for (int j = 0; j < N; j++) { int t = M[r][j]; M[r][j] = M[p][j]; M[p][j] = t; }
        }
        int inv = INV[M[r][c]];
        for (int j = 0; j < N; j++) M[r][j] = (M[r][j] * inv) % Q;
        for (int i = 0; i < R; i++) {
            if (i != r && M[i][c] != 0) {
                int f = M[i][c];
                for (int j = 0; j < N; j++) {
                    M[i][j] = (M[i][j] - f * M[r][j]) % Q;
                    if (M[i][j] < 0) M[i][j] += Q;
                }
            }
        }
        piv_col[r] = c;
        is_piv[c] = 1;
        r++;
    }
    if (r != R) { fprintf(stderr, "Rank mismatch\n"); exit(1); }
    int free_cols[K], fc = 0;
    for (int c = 0; c < N; c++) if (!is_piv[c]) free_cols[fc++] = c;
    memset(G, 0, sizeof(int) * K * N);
    for (int i = 0; i < K; i++) {
        int c = free_cols[i];
        G[i][c] = 1;
        for (int rr = 0; rr < R; rr++) {
            G[i][piv_col[rr]] = (Q - M[rr][c]) % Q;
        }
    }
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

// Greedy systematic form: permutes `perm` so first K columns are an information set
static void make_systematic_greedy(int G_orig[K][N], int perm[N], int G_sys[K][N]) {
    int M[K][N];
    for (int i = 0; i < K; i++)
        for (int j = 0; j < N; j++)
            M[i][j] = G_orig[i][perm[j]];

    for (int r = 0; r < K; r++) {
        int piv_c = -1, piv_r = -1;
        for (int c = r; c < N; c++) {
            for (int i = r; i < K; i++) {
                if (M[i][c] != 0) { piv_c = c; piv_r = i; break; }
            }
            if (piv_c != -1) break;
        }
        if (piv_c != r) {
            int tp = perm[r]; perm[r] = perm[piv_c]; perm[piv_c] = tp;
            for (int i = 0; i < K; i++) {
                int t = M[i][r]; M[i][r] = M[i][piv_c]; M[i][piv_c] = t;
            }
        }
        if (piv_r != r) {
            for (int j = 0; j < N; j++) {
                int t = M[r][j]; M[r][j] = M[piv_r][j]; M[piv_r][j] = t;
            }
        }
        int inv = INV[M[r][r]];
        for (int j = r; j < N; j++) M[r][j] = (M[r][j] * inv) % Q;
        for (int i = 0; i < K; i++) {
            if (i != r && M[i][r] != 0) {
                int f = M[i][r];
                for (int j = r; j < N; j++) {
                    M[i][j] = (M[i][j] - f * M[r][j]) % Q;
                    if (M[i][j] < 0) M[i][j] += Q;
                }
            }
        }
    }
    memcpy(G_sys, M, sizeof(M));
}

static void run_isd(int q, int gamma, int trials, int do_w3_trials) {
    init_field(q, gamma);
    int G[K][N], H[R][N];
    build_code(G, H);

    int best_w = 37;
    int best_c[N];
    memset(best_c, 0, sizeof(best_c));
    int perm[N];
    int G_sys[K][N];
    int row_sum[K];

    for (int t = 0; t < trials; t++) {
        for (int i = 0; i < N; i++) perm[i] = i;
        for (int i = N - 1; i > 0; i--) {
            int j = xorshift64() % (i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        make_systematic_greedy(G, perm, G_sys);

        for (int i = 0; i < K; i++) {
            int s = 0;
            for (int j = 0; j < N; j++) s += G_sys[i][j];
            row_sum[i] = s % Q;
        }

        // weight 1
        for (int i = 0; i < K; i++) {
            if (row_sum[i] == 0) continue;
            int w = 1;
            for (int j = K; j < N; j++) if (G_sys[i][j] != 0) w++;
            if (w < best_w) {
                best_w = w;
                for (int j = 0; j < N; j++) best_c[perm[j]] = G_sys[i][j];
            }
        }

        // weight 2
        for (int i1 = 0; i1 < K; i1++) {
            for (int i2 = i1 + 1; i2 < K; i2++) {
                for (int a2 = 1; a2 < Q; a2++) {
                    if ((row_sum[i1] + a2 * row_sum[i2]) % Q == 0) continue;
                    int w = 2;
                    for (int j = K; j < N; j++) {
                        if ((G_sys[i1][j] + a2 * G_sys[i2][j]) % Q != 0) {
                            w++;
                            if (w >= best_w) break;
                        }
                    }
                    if (w < best_w) {
                        best_w = w;
                        for (int j = 0; j < N; j++)
                            best_c[perm[j]] = (G_sys[i1][j] + a2 * G_sys[i2][j]) % Q;
                    }
                }
            }
        }

        // weight 3
        if (t < do_w3_trials) {
            for (int i1 = 0; i1 < K; i1++) {
                for (int i2 = i1 + 1; i2 < K; i2++) {
                    for (int a2 = 1; a2 < Q; a2++) {
                        int tmp[R];
                        for (int j = 0; j < R; j++) tmp[j] = (G_sys[i1][K + j] + a2 * G_sys[i2][K + j]) % Q;
                        int s12 = (row_sum[i1] + a2 * row_sum[i2]) % Q;
                        for (int i3 = i2 + 1; i3 < K; i3++) {
                            for (int a3 = 1; a3 < Q; a3++) {
                                if ((s12 + a3 * row_sum[i3]) % Q == 0) continue;
                                int w = 3;
                                for (int j = 0; j < R; j++) {
                                    if ((tmp[j] + a3 * G_sys[i3][K + j]) % Q != 0) {
                                        w++;
                                        if (w >= best_w) break;
                                    }
                                }
                                if (w < best_w) {
                                    best_w = w;
                                    for (int j = 0; j < N; j++)
                                        best_c[perm[j]] = (G_sys[i1][j] + a2 * G_sys[i2][j] + a3 * G_sys[i3][j]) % Q;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    printf("=== q=%d, gamma=%d (trials=%d, w3=%d): best weight = %d ===\n", q, gamma, trials, do_w3_trials, best_w);
    int sum = 0;
    for (int col = 0; col < N; col++) {
        if (best_c[col] != 0) {
            printf("  (%d,%d): %d\n", col / 6, col % 6, best_c[col]);
            sum = (sum + best_c[col]) % Q;
        }
    }
    printf("P(0,0) = %d\n", sum);
    for (int r = 0; r < R; r++) {
        int v = 0;
        for (int col = 0; col < N; col++) v = (v + H[r][col] * best_c[col]) % Q;
        if (v != 0) { printf("ERROR: constraint %d failed!\n", r); exit(1); }
    }
    printf("Verified all 15 zero constraints!\n\n");
}

int main(void) {
    run_isd(7, 3, 200, 80);
    run_isd(13, 4, 100, 15);
    run_isd(19, 8, 50, 5);
    return 0;
}
