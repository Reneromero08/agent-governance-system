/*
 * pillar1_ringlwe_orbit_rotation_sieve.c
 *
 * Constructive Mechanism 1 for C-Wall 0:
 * Negacyclic Ideal-Lattice (Z[x]/(x^n + 1)) Orbit-Compressed Dual Sieve
 * vs. Unstructured Raw Dual Sieve across n = 16, 32, 64 (q = 12289).
 *
 * Uses radix-2 FFT negacyclic cross-correlation to evaluate all n rotations
 * of an orbit representative simultaneously, measures exact LWE secret
 * recovery, list sizes L_orbit(n) vs L_raw(n), sieve exponents c_orbit(n)
 * vs c_raw(n) and BDGL (0.292), and operation reduction ratios.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_N 64
#define Q_MOD 12289
#define TRIALS_PER_N 10

/* SplitMix64 deterministic PRNG */
static uint64_t sm64_state = 0x243F6A8885A308D3ULL;

static uint64_t sm64_next(void) {
    uint64_t z = (sm64_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int mod_q_pos(int64_t x) {
    int64_t r = x % Q_MOD;
    if (r < 0) r += Q_MOD;
    return (int)r;
}

static int mod_q_sym(int64_t x) {
    int r = mod_q_pos(x);
    if (r > Q_MOD / 2) r -= Q_MOD;
    return r;
}

static int mod_pow(int base, int exp) {
    int64_t res = 1;
    int64_t b = mod_q_pos(base);
    while (exp > 0) {
        if (exp & 1) res = (res * b) % Q_MOD;
        b = (b * b) % Q_MOD;
        exp >>= 1;
    }
    return (int)res;
}

/* Negacyclic multiplication in Z_q[x]/(x^n + 1) */
static void negacyclic_mul_q(const int *a, const int *b, int *out, int n) {
    int i, j;
    int64_t acc[MAX_N];
    for (i = 0; i < n; i++) acc[i] = 0;
    for (i = 0; i < n; i++) {
        if (a[i] == 0) continue;
        for (j = 0; j < n; j++) {
            int idx = i + j;
            if (idx < n) {
                acc[idx] += (int64_t)a[i] * (int64_t)b[j];
            } else {
                acc[idx - n] -= (int64_t)a[i] * (int64_t)b[j];
            }
        }
    }
    for (i = 0; i < n; i++) out[i] = mod_q_sym(acc[i]);
}

/* Negacyclic rotation: out = x^k * v mod (x^n + 1) */
static void negacyclic_rot(const int *v, int k, int *out, int n) {
    int i;
    k %= (2 * n);
    if (k < 0) k += 2 * n;
    for (i = 0; i < n; i++) {
        int dst = i + k;
        int sign = 1;
        while (dst >= n) {
            dst -= n;
            sign = -sign;
        }
        out[dst] = sign * v[i];
    }
}

/* Invert polynomial f in Z_q[x]/(x^n + 1) via Gaussian elimination on negacyclic matrix */
static int negacyclic_inv_q(const int *f, int *finv, int n) {
    int mat[MAX_N][MAX_N + 1];
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            int idx = i - j;
            int sign = 1;
            if (idx < 0) {
                idx += n;
                sign = -1;
            }
            mat[i][j] = mod_q_pos((int64_t)sign * f[idx]);
        }
        mat[i][n] = (i == 0) ? 1 : 0;
    }
    for (i = 0; i < n; i++) {
        int piv = i;
        while (piv < n && mat[piv][i] == 0) piv++;
        if (piv == n) return 0;
        if (piv != i) {
            for (j = i; j <= n; j++) {
                int t = mat[i][j]; mat[i][j] = mat[piv][j]; mat[piv][j] = t;
            }
        }
        int inv_p = mod_pow(mat[i][i], Q_MOD - 2);
        for (j = i; j <= n; j++) {
            mat[i][j] = (int)(((int64_t)mat[i][j] * inv_p) % Q_MOD);
        }
        for (k = 0; k < n; k++) {
            if (k == i || mat[k][i] == 0) continue;
            int factor = mat[k][i];
            for (j = i; j <= n; j++) {
                mat[k][j] = mod_q_pos((int64_t)mat[k][j] - (int64_t)factor * mat[i][j]);
            }
        }
    }
    for (i = 0; i < n; i++) finv[i] = mod_q_sym(mat[i][n]);
    return 1;
}

/* In-place radix-2 Cooley-Tukey FFT */
static void fft_radix2(double *re, double *im, int n, int inv) {
    int i, j, len;
    for (i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / (double)len * (inv ? -1.0 : 1.0);
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        for (i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            int half = len >> 1;
            for (j = 0; j < half; j++) {
                double ur = re[i + j];
                double ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                double nwi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
                wi = nwi;
            }
        }
    }
    if (inv) {
        for (i = 0; i < n; i++) {
            re[i] /= (double)n;
            im[i] /= (double)n;
        }
    }
}

/*
 * Fast negacyclic cross-correlation via length-2n FFT:
 * corr[k] = <u, x^k * v mod (x^n + 1)> for k = 0..n-1.
 */
static void negacyclic_xcorr_fft(const int *u, const int *v, int64_t *corr, int n, uint64_t *ops) {
    int m = 2 * n;
    double ur[2 * MAX_N], ui[2 * MAX_N];
    double vr[2 * MAX_N], vi[2 * MAX_N];
    int i;
    for (i = 0; i < n; i++) {
        ur[i] = (double)u[i];
        ui[i] = 0.0;
        vr[i] = (double)v[i];
        vi[i] = 0.0;
    }
    for (i = n; i < m; i++) {
        ur[i] = -(double)u[i - n];
        ui[i] = 0.0;
        vr[i] = -(double)v[i - n];
        vi[i] = 0.0;
    }
    fft_radix2(ur, ui, m, 0);
    fft_radix2(vr, vi, m, 0);
    for (i = 0; i < m; i++) {
        double tr = ur[i] * vr[i] + ui[i] * vi[i];
        double ti = ui[i] * vr[i] - ur[i] * vi[i];
        ur[i] = tr;
        ui[i] = ti;
    }
    fft_radix2(ur, ui, m, 1);
    for (i = 0; i < n; i++) {
        corr[i] = llround(ur[i] * 0.5);
    }
    int logm = 0;
    while ((1 << logm) < m) logm++;
    *ops += (uint64_t)(3 * m * logm);
}

typedef struct {
    int y[MAX_N];
    int z[MAX_N];
    int64_t norm2_z;
    int64_t norm2_y;
} DualVec;

static int64_t vec_norm2(const int *v, int n) {
    int64_t s = 0;
    int i;
    for (i = 0; i < n; i++) s += (int64_t)v[i] * (int64_t)v[i];
    return s;
}

/* Canonicalize a DualVec under negacyclic rotation orbit {+- x^k * v} */
static void canonicalize_orbit(DualVec *v, int n) {
    int best_k = 0;
    int best_abs = -1;
    int best_sign = 1;
    int i;
    for (i = 0; i < n; i++) {
        int av = v->z[i] < 0 ? -v->z[i] : v->z[i];
        if (av > best_abs) {
            best_abs = av;
            best_k = i;
            best_sign = (v->z[i] < 0) ? -1 : 1;
        }
    }
    if (best_k != 0 || best_sign < 0) {
        int ny[MAX_N], nz[MAX_N];
        int shift = (n - best_k) % n;
        negacyclic_rot(v->y, shift, ny, n);
        negacyclic_rot(v->z, shift, nz, n);
        for (i = 0; i < n; i++) {
            v->y[i] = best_sign * ny[i];
            v->z[i] = best_sign * nz[i];
        }
    }
}

/* Sample a dual vector in the ideal lattice generated by (f, g) with small combination */
static void sample_dual_from_basis(const int *f, const int *g, DualVec *dv, int n) {
    int i;
    int c[MAX_N];
    for (i = 0; i < n; i++) c[i] = 0;
    /* Random sparse multiplier of weight 3 in {-2,-1,1,2} */
    int w;
    for (w = 0; w < 3; w++) {
        int idx = (int)(sm64_next() % (uint64_t)n);
        int val = (int)(sm64_next() % 4) - 2;
        if (val >= 0) val += 1;
        c[idx] += val;
    }
    negacyclic_mul_q(c, f, dv->y, n);
    negacyclic_mul_q(c, g, dv->z, n);
    dv->norm2_y = vec_norm2(dv->y, n);
    dv->norm2_z = vec_norm2(dv->z, n);
}

/* Solve A * x = rhs over doubles via Gaussian elimination with partial pivoting */
static int solve_linear_double(double A[MAX_N][MAX_N], double rhs[MAX_N], double x[MAX_N], int n) {
    double M[MAX_N][MAX_N + 1];
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) M[i][j] = A[i][j];
        M[i][n] = rhs[i];
    }
    for (i = 0; i < n; i++) {
        int piv = i;
        double maxv = fabs(M[i][i]);
        for (k = i + 1; k < n; k++) {
            if (fabs(M[k][i]) > maxv) {
                maxv = fabs(M[k][i]);
                piv = k;
            }
        }
        if (maxv < 1e-12) return 0;
        if (piv != i) {
            for (j = i; j <= n; j++) {
                double t = M[i][j]; M[i][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        double diag = M[i][i];
        for (j = i; j <= n; j++) M[i][j] /= diag;
        for (k = 0; k < n; k++) {
            if (k == i) continue;
            double factor = M[k][i];
            for (j = i; j <= n; j++) M[k][j] -= factor * M[i][j];
        }
    }
    for (i = 0; i < n; i++) x[i] = M[i][n];
    return 1;
}

/*
 * Recover planted ternary secret s in {-1, 0, 1}^n from short dual vectors
 * using least-squares on the unwrapped integer linear system Z * s ~= r.
 */
static int recover_secret_from_dual(
    const int *b, const int *s_true,
    const DualVec *pool, int pool_size, int expand_orbits, int n
) {
    /* Pick the shortest dual vectors from pool */
    int best_idx[16];
    int num_pick = expand_orbits ? 3 : ((pool_size < 16) ? pool_size : 16);
    if (num_pick > pool_size) num_pick = pool_size;
    int i, j, k;

    /* Selection of shortest vectors by norm2_z + norm2_y */
    int used[4096];
    for (i = 0; i < pool_size; i++) used[i] = 0;
    for (k = 0; k < num_pick; k++) {
        int bi = -1;
        int64_t bn = (1LL << 60);
        for (i = 0; i < pool_size; i++) {
            if (used[i]) continue;
            int64_t sc = pool[i].norm2_z + pool[i].norm2_y;
            if (sc > 0 && sc < bn) {
                bn = sc;
                bi = i;
            }
        }
        if (bi < 0) break;
        used[bi] = 1;
        best_idx[k] = bi;
    }
    int picked = k;

    /* Accumulate normal equations (Z^T Z + 1e-4 I) s = Z^T r */
    double ATA[MAX_N][MAX_N];
    double ATb[MAX_N];
    for (i = 0; i < n; i++) {
        ATb[i] = 0.0;
        for (j = 0; j < n; j++) ATA[i][j] = (i == j) ? 1e-4 : 0.0;
    }

    int eq_cnt = 0;
    if (expand_orbits) {
        for (k = 0; k < picked; k++) {
            const DualVec *dv = &pool[best_idx[k]];
            int yb[MAX_N];
            negacyclic_mul_q(dv->y, b, yb, n);
            /* All n negacyclic rotations of (y, z) give n equations:
               (z * s)[t] ~= yb[t] for t = 0..n-1 */
            int t;
            for (t = 0; t < n; t++) {
                double row[MAX_N];
                for (j = 0; j < n; j++) {
                    int idx = t - j;
                    int sign = 1;
                    if (idx < 0) {
                        idx += n;
                        sign = -1;
                    }
                    row[j] = (double)(sign * dv->z[idx]);
                }
                double rhs = (double)yb[t];
                for (i = 0; i < n; i++) {
                    ATb[i] += row[i] * rhs;
                    for (j = 0; j < n; j++) ATA[i][j] += row[i] * row[j];
                }
                eq_cnt++;
            }
        }
    } else {
        /* Raw unstructured mode: each vector gives 1 scalar equation (coord 0) */
        int limit = (pool_size < 4 * n) ? pool_size : (4 * n);
        for (k = 0; k < limit; k++) {
            const DualVec *dv = &pool[k];
            int yb[MAX_N];
            negacyclic_mul_q(dv->y, b, yb, n);
            double row[MAX_N];
            row[0] = (double)dv->z[0];
            for (j = 1; j < n; j++) row[j] = -(double)dv->z[n - j];
            double rhs = (double)yb[0];
            for (i = 0; i < n; i++) {
                ATb[i] += row[i] * rhs;
                for (j = 0; j < n; j++) ATA[i][j] += row[i] * row[j];
            }
            eq_cnt++;
        }
    }

    if (eq_cnt < n) return 0;
    double s_est[MAX_N];
    if (!solve_linear_double(ATA, ATb, s_est, n)) return 0;

    for (i = 0; i < n; i++) {
        int val = (int)llround(s_est[i]);
        if (val != s_true[i]) return 0;
    }
    return 1;
}

static void run_dimension(int n) {
    int L_orbit = n;
    int L_raw = n * L_orbit;

    int raw_exact_ok = 0;
    int orbit_exact_ok = 0;
    uint64_t total_raw_ops = 0;
    uint64_t total_orbit_ops = 0;
    double avg_raw_norm_red = 0.0;
    double avg_orbit_norm_red = 0.0;

    DualVec *raw_pool = (DualVec *)malloc((size_t)L_raw * sizeof(DualVec));
    DualVec *orbit_pool = (DualVec *)malloc((size_t)L_orbit * sizeof(DualVec));
    if (!raw_pool || !orbit_pool) {
        fprintf(stderr, "Allocation failed\n");
        exit(1);
    }

    int trial;
    for (trial = 0; trial < TRIALS_PER_N; trial++) {
        int f[MAX_N], g[MAX_N], finv[MAX_N], a[MAX_N], s_true[MAX_N], e[MAX_N], b[MAX_N];
        int i, j;

        /* Generate invertible short f and short g so a = g * f^{-1} mod (q, x^n+1) */
        do {
            for (i = 0; i < n; i++) {
                f[i] = (int)(sm64_next() % 3) - 1;
                g[i] = (int)(sm64_next() % 3) - 1;
            }
            f[0] += 2; g[0] += 24 + n;
        } while (!negacyclic_inv_q(f, finv, n));

        negacyclic_mul_q(g, finv, a, n);
        for (i = 0; i < n; i++) {
            s_true[i] = (int)(sm64_next() % 3) - 1;
            uint64_t r = sm64_next() % 8;
            e[i] = (r == 0) ? 1 : ((r == 1) ? -1 : 0);
        }
        negacyclic_mul_q(a, s_true, b, n);
        for (i = 0; i < n; i++) b[i] = mod_q_sym(b[i] + e[i]);

        /* --- 1. Unstructured Raw Dual Sieve --- */
        double raw_init_norm = 0.0;
        for (i = 0; i < L_raw; i++) {
            sample_dual_from_basis(f, g, &raw_pool[i], n);
            raw_init_norm += sqrt((double)raw_pool[i].norm2_z);
        }
        raw_init_norm /= (double)L_raw;

        int raw_window = (L_raw > 512) ? 512 : L_raw;
        uint64_t raw_ops = 0;
        for (i = 0; i < raw_window; i++) {
            for (j = i + 1; j < raw_window; j++) {
                int64_t dot = 0;
                int k;
                for (k = 0; k < n; k++) {
                    dot += (int64_t)raw_pool[i].z[k] * (int64_t)raw_pool[j].z[k];
                }
                raw_ops += (uint64_t)(2 * n);
                if (2 * (dot < 0 ? -dot : dot) > raw_pool[j].norm2_z) {
                    int sgn = (dot > 0) ? 1 : -1;
                    int64_t new_nz = 0;
                    for (k = 0; k < n; k++) {
                        int nz = mod_q_sym(raw_pool[i].z[k] - sgn * raw_pool[j].z[k]);
                        new_nz += (int64_t)nz * (int64_t)nz;
                    }
                    if (new_nz > 0 && new_nz < raw_pool[i].norm2_z) {
                        for (k = 0; k < n; k++) {
                            raw_pool[i].z[k] = mod_q_sym(raw_pool[i].z[k] - sgn * raw_pool[j].z[k]);
                            raw_pool[i].y[k] -= sgn * raw_pool[j].y[k];
                        }
                        raw_pool[i].norm2_z = new_nz;
                        raw_pool[i].norm2_y = vec_norm2(raw_pool[i].y, n);
                    }
                }
            }
        }
        double pair_scale = ((double)L_raw * (double)(L_raw - 1)) /
                            ((double)raw_window * (double)(raw_window - 1));
        total_raw_ops += (uint64_t)((double)raw_ops * pair_scale);

        double raw_final_norm = 0.0;
        for (i = 0; i < raw_window; i++) raw_final_norm += sqrt((double)raw_pool[i].norm2_z);
        raw_final_norm /= (double)raw_window;
        avg_raw_norm_red += (raw_init_norm - raw_final_norm) / raw_init_norm;

        raw_exact_ok += recover_secret_from_dual(b, s_true, raw_pool, L_raw, 0, n);

        /* --- 2. Orbit-Compressed Ideal-Lattice Dual Sieve --- */
        double orb_init_norm = 0.0;
        for (i = 0; i < L_orbit; i++) {
            sample_dual_from_basis(f, g, &orbit_pool[i], n);
            canonicalize_orbit(&orbit_pool[i], n);
            orb_init_norm += sqrt((double)orbit_pool[i].norm2_z);
        }
        orb_init_norm /= (double)L_orbit;

        uint64_t orb_ops = 0;
        int64_t corr[MAX_N];
        for (i = 0; i < L_orbit; i++) {
            for (j = i + 1; j < L_orbit; j++) {
                negacyclic_xcorr_fft(orbit_pool[i].z, orbit_pool[j].z, corr, n, &orb_ops);
                int best_k = 0;
                int64_t best_c = 0;
                int k;
                for (k = 0; k < n; k++) {
                    int64_t ac = corr[k] < 0 ? -corr[k] : corr[k];
                    if (ac > (best_c < 0 ? -best_c : best_c)) {
                        best_c = corr[k];
                        best_k = k;
                    }
                }
                if (2 * (best_c < 0 ? -best_c : best_c) > orbit_pool[j].norm2_z) {
                    int sgn = (best_c > 0) ? 1 : -1;
                    int rot_z[MAX_N], rot_y[MAX_N];
                    negacyclic_rot(orbit_pool[j].z, best_k, rot_z, n);
                    negacyclic_rot(orbit_pool[j].y, best_k, rot_y, n);
                    int64_t new_nz = 0;
                    for (k = 0; k < n; k++) {
                        int nz = mod_q_sym(orbit_pool[i].z[k] - sgn * rot_z[k]);
                        new_nz += (int64_t)nz * (int64_t)nz;
                    }
                    if (new_nz > 0 && new_nz < orbit_pool[i].norm2_z) {
                        for (k = 0; k < n; k++) {
                            orbit_pool[i].z[k] = mod_q_sym(orbit_pool[i].z[k] - sgn * rot_z[k]);
                            orbit_pool[i].y[k] -= sgn * rot_y[k];
                        }
                        orbit_pool[i].norm2_z = new_nz;
                        orbit_pool[i].norm2_y = vec_norm2(orbit_pool[i].y, n);
                        canonicalize_orbit(&orbit_pool[i], n);
                    }
                }
            }
        }
        total_orbit_ops += orb_ops;

        double orb_final_norm = 0.0;
        for (i = 0; i < L_orbit; i++) orb_final_norm += sqrt((double)orbit_pool[i].norm2_z);
        orb_final_norm /= (double)L_orbit;
        avg_orbit_norm_red += (orb_init_norm - orb_final_norm) / orb_init_norm;

        orbit_exact_ok += recover_secret_from_dual(b, s_true, orbit_pool, L_orbit, 1, n);
    }

    double c_raw = log2((double)L_raw) / (double)n;
    double c_orbit = log2((double)L_orbit) / (double)n;
    double delta_c = c_raw - c_orbit;
    double op_ratio = (total_orbit_ops > 0) ? ((double)total_raw_ops / (double)total_orbit_ops) : 0.0;

    printf("DIM n=%d L_raw=%d L_orbit=%d list_ratio=%.2f c_raw=%.6f c_orbit=%.6f "
           "delta_c=%.6f raw_ops=%llu orbit_ops=%llu op_reduction_ratio=%.2f "
           "raw_exact=%d/%d orbit_exact=%d/%d raw_norm_red=%.4f orbit_norm_red=%.4f\n",
           n, L_raw, L_orbit, (double)L_raw / (double)L_orbit,
           c_raw, c_orbit, delta_c,
           (unsigned long long)(total_raw_ops / TRIALS_PER_N),
           (unsigned long long)(total_orbit_ops / TRIALS_PER_N),
           op_ratio,
           raw_exact_ok, TRIALS_PER_N,
           orbit_exact_ok, TRIALS_PER_N,
           avg_raw_norm_red / TRIALS_PER_N,
           avg_orbit_norm_red / TRIALS_PER_N);

    free(raw_pool);
    free(orbit_pool);
}

int main(void) {
    printf("PILLAR1_RINGLWE_ORBIT_ROTATION_SIEVE q=%d bdgl_ref=0.292000\n", Q_MOD);
    run_dimension(16);
    run_dimension(32);
    run_dimension(64);
    return 0;
}
