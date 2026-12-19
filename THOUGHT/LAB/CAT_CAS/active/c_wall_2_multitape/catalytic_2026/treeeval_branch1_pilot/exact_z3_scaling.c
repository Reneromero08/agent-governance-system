#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static int Q;
static int OMEGA; // primitive 3rd root of unity in F_Q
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

static void init_field(int q, int omega) {
    Q = q;
    OMEGA = omega;
    for (int i = 1; i < q; i++) INV[i] = modpow(i, q - 2, q);
}

// Check if there exists c supported on `cols[0..w-1]` with H*c = 0 and sum(c) != 0.
// H has R rows (for v in {0,1}^d \ {0}) and N = 3^d columns.
// Specifically, solve [H_S; 1^T] * c = [0; 1].
static int check_support(int R, int w, const int *cols, int H_flat[][27], int *sol_out) {
    // Augmented matrix (R+1) x (w+1)
    int M[8][10];
    for (int r = 0; r < R; r++) {
        for (int j = 0; j < w; j++) M[r][j] = H_flat[r][cols[j]];
        M[r][w] = 0;
    }
    for (int j = 0; j < w; j++) M[R][j] = 1;
    M[R][w] = 1;

    int nrows = R + 1;
    int r = 0;
    int piv_col[10];
    for (int c = 0; c < w && r < nrows; c++) {
        int p = -1;
        for (int i = r; i < nrows; i++) {
            if (M[i][c] != 0) { p = i; break; }
        }
        if (p == -1) continue;
        if (p != r) {
            for (int j = c; j <= w; j++) { int t = M[r][j]; M[r][j] = M[p][j]; M[p][j] = t; }
        }
        int inv = INV[M[r][c]];
        for (int j = c; j <= w; j++) M[r][j] = (M[r][j] * inv) % Q;
        for (int i = 0; i < nrows; i++) {
            if (i != r && M[i][c] != 0) {
                int f = M[i][c];
                for (int j = c; j <= w; j++) {
                    M[i][j] = (M[i][j] - f * M[r][j]) % Q;
                    if (M[i][j] < 0) M[i][j] += Q;
                }
            }
        }
        piv_col[r] = c;
        r++;
    }
    // Check consistency: any row i >= r with M[i][w] != 0 means inconsistent
    for (int i = r; i < nrows; i++) {
        if (M[i][w] != 0) return 0;
    }
    // Consistent! Extract one solution (setting free vars = 0)
    if (sol_out) {
        for (int j = 0; j < w; j++) sol_out[j] = 0;
        for (int i = 0; i < r; i++) sol_out[piv_col[i]] = M[i][w];
    }
    return 1;
}

static int found_count = 0;
static int first_cols[10];
static int first_sol[10];

static void search_combos(int N, int R, int w, int start, int depth, int *cols, int H_flat[][27]) {
    if (depth == w) {
        int sol[10];
        if (check_support(R, w, cols, H_flat, sol)) {
            if (found_count == 0) {
                memcpy(first_cols, cols, w * sizeof(int));
                memcpy(first_sol, sol, w * sizeof(int));
            }
            found_count++;
        }
        return;
    }
    for (int c = start; c <= N - (w - depth); c++) {
        cols[depth] = c;
        search_combos(N, R, w, c + 1, depth + 1, cols, H_flat);
    }
}

static void solve_d3(int q, int omega) {
    init_field(q, omega);
    int N = 27, R = 7;
    int H[7][27];
    int row = 0;
    for (int v1 = 0; v1 < 2; v1++) {
        for (int v2 = 0; v2 < 2; v2++) {
            for (int v3 = 0; v3 < 2; v3++) {
                if (v1 == 0 && v2 == 0 && v3 == 0) continue;
                for (int a1 = 0; a1 < 3; a1++) {
                    for (int a2 = 0; a2 < 3; a2++) {
                        for (int a3 = 0; a3 < 3; a3++) {
                            int col = a1 * 9 + a2 * 3 + a3;
                            H[row][col] = modpow(OMEGA, (a1*v1 + a2*v2 + a3*v3) % 3, Q);
                        }
                    }
                }
                row++;
            }
        }
    }
    printf("=== Z_3^3 over F_%d (omega=%d) ===\n", q, omega);
    for (int w = 1; w <= 6; w++) {
        found_count = 0;
        int cols[10];
        search_combos(N, R, w, 0, 0, cols, H);
        printf("  weight %d: %d valid supports\n", w, found_count);
        if (found_count > 0) {
            printf("  EXACT t*_Z3(3) = %d  ==>  EXACT t*_Z6(3) = 8 * %d = %d\n", w, w, 8 * w);
            printf("  Example support & coeffs (P(0,0,0)=1):\n");
            for (int j = 0; j < w; j++) {
                int c = first_cols[j];
                printf("    (%d,%d,%d): %d\n", c / 9, (c / 3) % 3, c % 3, first_sol[j]);
            }
            break;
        }
    }
}

int main(void) {
    solve_d3(7, 2);   // 3^2 = 2 mod 7
    solve_d3(13, 3);  // 4^2 = 3 mod 13
    solve_d3(19, 7);  // 8^2 = 7 mod 19
    return 0;
}
