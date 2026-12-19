/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Group Algebra F_2[M_m(F_2)] Leap)
 * CORE_TARGET: Pillar 1 -- Exact Augmentation-Ideal Filtration Depth d(S) and Full Differential Operator L_S(d) Degree Spectrum Anatomy of All Known Champions (S2..S38, Alt4_S8, S22) and Frobenius-Schur Cores
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 8
#define MAXT 64
#define MAXBITS 64
#define MAXPROFS 26

typedef struct {
    const char *name;
    int m;
    int t;
    uint64_t mats[MAXT]; /* bit (r*m + c) = entry (r,c) */
} Witness;

/* ---- F_2 linear algebra helpers ---- */

static int det_f2_rows(const uint8_t *rows, int n) {
    uint8_t a[MAXM];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint8_t tmp = a[col];
            a[col] = a[piv];
            a[piv] = tmp;
        }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

static void mat_mul_f2(const uint8_t *A, const uint8_t *B, uint8_t *C, int k) {
    for (int r = 0; r < k; r++) {
        uint8_t row = 0;
        for (int c = 0; c < k; c++) {
            uint8_t v = 0;
            for (int t = 0; t < k; t++) {
                v ^= (uint8_t)(((A[r] >> t) & 1u) & ((B[t] >> c) & 1u));
            }
            if (v) row |= (uint8_t)(1u << c);
        }
        C[r] = row;
    }
}

static uint64_t rows_to_u64(const uint8_t *rows, int m) {
    uint64_t x = 0;
    for (int r = 0; r < m; r++) {
        x |= ((uint64_t)rows[r]) << (r * m);
    }
    return x;
}

static void build_field_powers(int k, uint8_t powers[16][MAXM], int *out_N) {
    static const uint8_t gen1[1] = {1};
    static const uint8_t gen2[2] = {2, 3};
    static const uint8_t gen3[3] = {2, 4, 3};
    static const uint8_t gen4[4] = {2, 4, 8, 3};
    const uint8_t *g = (k == 1) ? gen1 : (k == 2) ? gen2 : (k == 3) ? gen3 : gen4;
    int N = (1 << k) - 1;
    *out_N = N;
    for (int r = 0; r < k; r++) powers[0][r] = (uint8_t)(1u << r);
    for (int i = 1; i < N; i++) {
        mat_mul_f2(powers[i - 1], g, powers[i], k);
    }
}

static Witness build_odd_witness(const char *name, int k) {
    Witness w;
    memset(&w, 0, sizeof(w));
    w.name = name;
    w.m = 2 * k - 1;
    uint8_t powers[16][MAXM];
    int N = 0;
    build_field_powers(k, powers, &N);
    uint8_t E1[MAXM] = {0}, E2[MAXM] = {0};
    for (int r = 0; r < k - 1; r++) E1[r] = (uint8_t)(1u << r);
    E2[k - 1] = (uint8_t)(1u << (k - 1));
    uint8_t mask_km1 = (uint8_t)((1u << (k - 1)) - 1u);

    for (int i = 0; i < N; i++) {
        uint8_t tmp1[MAXM], tl1[MAXM], tmp2[MAXM], tl2[MAXM];
        mat_mul_f2(powers[i], E1, tmp1, k);
        mat_mul_f2(tmp1, powers[i], tl1, k);
        mat_mul_f2(powers[i], E2, tmp2, k);
        mat_mul_f2(tmp2, powers[i], tl2, k);

        uint8_t r1[MAXM] = {0}, r2[MAXM] = {0};
        for (int r = 0; r < k; r++) {
            r1[r] = (uint8_t)(tl1[r] | ((powers[i][r] & mask_km1) << k));
            r2[r] = (uint8_t)(tl2[r] | ((powers[i][r] & mask_km1) << k));
        }
        for (int r = 0; r < k - 1; r++) {
            r1[k + r] = powers[i][r];
            r2[k + r] = powers[i][r];
        }
        w.mats[w.t++] = rows_to_u64(r1, w.m);
        w.mats[w.t++] = rows_to_u64(r2, w.m);
    }
    return w;
}

static Witness build_even_witness(const char *name, int k, const Witness *Tk, int core_only) {
    Witness w;
    memset(&w, 0, sizeof(w));
    w.name = name;
    w.m = 2 * k;
    uint8_t powers[16][MAXM];
    int N = 0;
    build_field_powers(k, powers, &N);

    for (int i = 0; i < N; i++) {
        const uint8_t *y = powers[i];
        const uint8_t *y2 = powers[(2 * i) % N];
        uint8_t r1[MAXM] = {0}, r2[MAXM] = {0};
        for (int r = 0; r < k; r++) {
            r1[r] = (uint8_t)(y[r] << k);
            r2[r] = (uint8_t)(y2[r] | (y[r] << k));
            r1[k + r] = y[r];
            r2[k + r] = y[r];
        }
        w.mats[w.t++] = rows_to_u64(r1, w.m);
        w.mats[w.t++] = rows_to_u64(r2, w.m);
    }
    if (!core_only && Tk != NULL) {
        uint8_t mask_k = (uint8_t)((1u << k) - 1u);
        for (int j = 0; j < Tk->t; j++) {
            uint8_t rv[MAXM] = {0};
            for (int r = 0; r < k; r++) {
                rv[r] = (uint8_t)((Tk->mats[j] >> (r * k)) & mask_k);
                rv[k + r] = (uint8_t)(1u << (k + r));
            }
            w.mats[w.t++] = rows_to_u64(rv, w.m);
        }
    }
    return w;
}

/* ---- Exhaustive C(2m, m) minor verification ---- */

static int verify_all_minors(const Witness *w, int *out_total) {
    int m = w->m;
    int viol = 0, total = 0;
    int full_mask = 1 << m;

    for (int rmask = 0; rmask < full_mask; rmask++) {
        int k = __builtin_popcount((unsigned)rmask);
        int ridx[MAXM], rn = 0;
        for (int r = 0; r < m; r++) {
            if (rmask & (1 << r)) ridx[rn++] = r;
        }
        for (int cmask = 0; cmask < full_mask; cmask++) {
            if (__builtin_popcount((unsigned)cmask) != k) continue;
            int cidx[MAXM], cn = 0;
            for (int c = 0; c < m; c++) {
                if (cmask & (1 << c)) cidx[cn++] = c;
            }
            total++;
            int s = 0;
            if (k == 0) {
                s = w->t & 1;
            } else {
                for (int i = 0; i < w->t; i++) {
                    uint8_t sub[MAXM];
                    for (int rr = 0; rr < k; rr++) {
                        uint8_t row = 0;
                        uint64_t mat = w->mats[i];
                        int base = ridx[rr] * m;
                        for (int cc = 0; cc < k; cc++) {
                            if ((mat >> (base + cidx[cc])) & 1ULL) {
                                row |= (uint8_t)(1u << cc);
                            }
                        }
                        sub[rr] = row;
                    }
                    s ^= det_f2_rows(sub, k);
                }
            }
            int expected = (k == m) ? 1 : 0;
            if (s != expected) viol++;
        }
    }
    *out_total = total;
    return viol;
}

/* ---- Affine dimension over F_2 ---- */

static int compute_affine_dim(const Witness *w) {
    uint64_t basis[MAXBITS];
    int dim = 0;
    for (int i = 1; i < w->t; i++) {
        uint64_t v = w->mats[i] ^ w->mats[0];
        for (int b = 0; b < dim; b++) {
            if ((v ^ basis[b]) < v) v ^= basis[b];
        }
        if (v) {
            basis[dim++] = v;
            for (int j = dim - 1; j > 0 && basis[j] > basis[j - 1]; j--) {
                uint64_t tmp = basis[j];
                basis[j] = basis[j - 1];
                basis[j - 1] = tmp;
            }
        }
    }
    return dim;
}

/* ---- Exact degree spectrum via coordinate-profile compression ---- */
/*
 * Partition active bit positions pos in {0..m^2-1} into C equivalence classes
 * having identical t-bit incidence vector p_j across S (with multiplicity n_j >= 1).
 * For any mask M with support on class-subset J subseteq {0..C-1}:
 *   c_S(M) = popcount( AND_{j in J} p_j ) mod 2  (depends ONLY on J!).
 * If c_S(J) == 1, the masks M with J(M) == J contribute exact degree polynomial:
 *   P_J(z) = prod_{j in J} ((1 + z)^{n_j} - 1).
 * Summing P_J(z) over all 2^C subsets J gives the 100%-EXACT degree spectrum of L_S(d)
 * in O(C * 2^C) operations, even when m=8 (ambient 2^64)!
 */

typedef struct {
    int d_min;
    int d_max;
    int aff_dim;
    int active_vars;
    int distinct_profs;
    uint64_t total_terms;
    uint64_t deg_counts[MAXBITS + 1];
    int deg2_total;
    int deg2_rook;
    int deg2_nonrook;
    int deg3_total;
    int deg3_rook;
    int mobius_crosscheck_ok; /* 1 if m<=4 direct 2^{m^2} Mobius matches exactly, -1 if m>4 */
} SpectrumResult;

static uint64_t binom_u64(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    uint64_t r = 1;
    for (int i = 0; i < k; i++) {
        r = r * (uint64_t)(n - i) / (uint64_t)(i + 1);
    }
    return r;
}

static void poly_mul_class(uint64_t *dst, const uint64_t *src, int maxdeg, int nj) {
    /* dst = src * ((1+z)^nj - 1), where deg(src) <= maxdeg */
    uint64_t c[MAXBITS + 1];
    for (int k = 1; k <= nj; k++) c[k] = binom_u64(nj, k);
    memset(dst, 0, sizeof(uint64_t) * (size_t)(maxdeg + nj + 1));
    for (int d = 0; d <= maxdeg; d++) {
        uint64_t sv = src[d];
        if (!sv) continue;
        for (int k = 1; k <= nj; k++) {
            dst[d + k] += sv * c[k];
        }
    }
}

static void dfs_profile_spectrum(
    int idx, int C,
    const uint64_t *prof_bits, const int *prof_mult,
    uint64_t cur_and, int cur_deg, const uint64_t *cur_poly,
    uint64_t *acc_deg
) {
    /* Check if cur_and has odd popcount -> wait: we only add at leaves, or on every non-empty?
     * We iterate over all subsets J by branching include/exclude at idx.
     * Pruning: if cur_and == 0, no superset can ever have odd popcount! */
    if (cur_and == 0) return;

    if (idx == C) {
        if (__builtin_popcountll(cur_and) & 1) {
            for (int d = 0; d <= cur_deg; d++) {
                acc_deg[d] += cur_poly[d];
            }
        }
        return;
    }

    /* Branch 0: exclude class idx */
    dfs_profile_spectrum(idx + 1, C, prof_bits, prof_mult, cur_and, cur_deg, cur_poly, acc_deg);

    /* Branch 1: include class idx */
    uint64_t next_and = cur_and & prof_bits[idx];
    if (next_and != 0) {
        uint64_t next_poly[MAXBITS + 1];
        poly_mul_class(next_poly, cur_poly, cur_deg, prof_mult[idx]);
        dfs_profile_spectrum(idx + 1, C, prof_bits, prof_mult, next_and, cur_deg + prof_mult[idx], next_poly, acc_deg);
    }
}

static SpectrumResult analyze_witness(const Witness *w) {
    SpectrumResult res;
    memset(&res, 0, sizeof(res));
    int m = w->m;
    int N = m * m;
    res.aff_dim = compute_affine_dim(w);

    /* Group bit positions by incidence profile across S */
    uint64_t prof_bits[MAXBITS];
    int prof_mult[MAXBITS];
    int C = 0;
    int active = 0;

    for (int pos = 0; pos < N; pos++) {
        uint64_t p = 0;
        for (int i = 0; i < w->t; i++) {
            if ((w->mats[i] >> pos) & 1ULL) p |= (1ULL << i);
        }
        if (p == 0) continue;
        active++;
        int found = -1;
        for (int j = 0; j < C; j++) {
            if (prof_bits[j] == p) {
                found = j;
                break;
            }
        }
        if (found >= 0) {
            prof_mult[found]++;
        } else {
            prof_bits[C] = p;
            prof_mult[C] = 1;
            C++;
        }
    }
    res.active_vars = active;
    res.distinct_profs = C;

    /* Sort profiles by ascending popcount of prof_bits for aggressive DFS pruning */
    for (int i = 0; i < C; i++) {
        for (int j = i + 1; j < C; j++) {
            if (__builtin_popcountll(prof_bits[j]) < __builtin_popcountll(prof_bits[i])) {
                uint64_t tb = prof_bits[i]; prof_bits[i] = prof_bits[j]; prof_bits[j] = tb;
                int tm = prof_mult[i]; prof_mult[i] = prof_mult[j]; prof_mult[j] = tm;
            }
        }
    }

    uint64_t all_S = (w->t == 64) ? ~0ULL : ((1ULL << w->t) - 1ULL);
    uint64_t init_poly[MAXBITS + 1] = {0};
    init_poly[0] = 1;
    dfs_profile_spectrum(0, C, prof_bits, prof_mult, all_S, 0, init_poly, res.deg_counts);

    res.d_min = -1;
    res.d_max = -1;
    for (int d = 0; d <= N; d++) {
        if (res.deg_counts[d] > 0) {
            if (res.d_min < 0) res.d_min = d;
            res.d_max = d;
            res.total_terms += res.deg_counts[d];
        }
    }

    /* Direct degree-2 rook vs non-rook audit */
    for (int p0 = 0; p0 < N; p0++) {
        int r0 = p0 / m, c0 = p0 % m;
        for (int p1 = p0 + 1; p1 < N; p1++) {
            int r1 = p1 / m, c1 = p1 % m;
            uint64_t mask = (1ULL << p0) | (1ULL << p1);
            int parity = 0;
            for (int i = 0; i < w->t; i++) {
                if ((w->mats[i] & mask) == mask) parity ^= 1;
            }
            if (parity) {
                res.deg2_total++;
                if (r0 != r1 && c0 != c1) res.deg2_rook++;
                else res.deg2_nonrook++;
            }
        }
    }

    /* Direct degree-3 rook vs non-rook audit */
    for (int p0 = 0; p0 < N; p0++) {
        int r0 = p0 / m, c0 = p0 % m;
        for (int p1 = p0 + 1; p1 < N; p1++) {
            int r1 = p1 / m, c1 = p1 % m;
            for (int p2 = p1 + 1; p2 < N; p2++) {
                int r2 = p2 / m, c2 = p2 % m;
                uint64_t mask = (1ULL << p0) | (1ULL << p1) | (1ULL << p2);
                int parity = 0;
                for (int i = 0; i < w->t; i++) {
                    if ((w->mats[i] & mask) == mask) parity ^= 1;
                }
                if (parity) {
                    res.deg3_total++;
                    if (r0 != r1 && r0 != r2 && r1 != r2 &&
                        c0 != c1 && c0 != c2 && c1 != c2) {
                        res.deg3_rook++;
                    }
                }
            }
        }
    }

    /* Cross-check against direct 2^{m^2} superset Mobius transform for m <= 4 */
    if (m <= 4) {
        int sz = 1 << N;
        uint8_t *arr = (uint8_t *)calloc((size_t)sz, 1);
        for (int i = 0; i < w->t; i++) arr[w->mats[i]] ^= 1;
        /* Superset zeta transform mod 2: c_S(M) = sum_{A >= M} f(A) mod 2 */
        for (int bit = 0; bit < N; bit++) {
            int step = 1 << bit;
            for (int mask = 0; mask < sz; mask++) {
                if (!(mask & step)) {
                    arr[mask] ^= arr[mask | step];
                }
            }
        }
        uint64_t check[MAXBITS + 1] = {0};
        for (int mask = 0; mask < sz; mask++) {
            if (arr[mask]) check[__builtin_popcount((unsigned)mask)]++;
        }
        free(arr);
        res.mobius_crosscheck_ok = 1;
        for (int d = 0; d <= N; d++) {
            if (check[d] != res.deg_counts[d]) res.mobius_crosscheck_ok = 0;
        }
    } else {
        res.mobius_crosscheck_ok = -1;
    }

    return res;
}

static Witness make_alt4_s8(void) {
    static const int masks[8] = {0, 15, 19, 29, 33, 44, 54, 58};
    Witness w;
    memset(&w, 0, sizeof(w));
    w.name = "Alt4_S8";
    w.m = 4;
    w.t = 8;
    for (int k = 0; k < 8; k++) {
        uint8_t rows[4] = {0, 0, 0, 0};
        int bit = 0;
        for (int i = 0; i < 4; i++) {
            for (int j = i + 1; j < 4; j++) {
                if ((masks[k] >> bit) & 1) {
                    rows[i] |= (uint8_t)(1u << j);
                    rows[j] |= (uint8_t)(1u << i);
                }
                bit++;
            }
        }
        w.mats[k] = rows_to_u64(rows, 4);
    }
    return w;
}

static Witness make_from_hex(const char *name, int m, const uint64_t *arr, int t) {
    Witness w;
    memset(&w, 0, sizeof(w));
    w.name = name;
    w.m = m;
    w.t = t;
    for (int i = 0; i < t; i++) w.mats[i] = arr[i];
    return w;
}

int main(void) {
    static const uint64_t S2_HEX[2] = {0x0ULL, 0x1ULL};
    static const uint64_t S8_HEX[8] = {
        0x0000ULL, 0x0421ULL, 0x4d32ULL, 0x21d9ULL,
        0x4853ULL, 0x326fULL, 0x278dULL, 0x357bULL
    };
    static const uint64_t S22_HEX_D0[22] = {
        0x043138c28ULL, 0x1010b0438ULL, 0x084150230ULL, 0x142188810ULL,
        0x1851e0608ULL, 0x1c60d8a20ULL, 0x0c7068e18ULL, 0x1010b44b9ULL,
        0x0841553b2ULL, 0x14218f8d6ULL, 0x1851e170bULL, 0x1c60dab64ULL,
        0x0c706efddULL, 0x04313bc6fULL, 0x14d434c81ULL, 0x18e435db2ULL,
        0x1cf4370f6ULL, 0x0cb401133ULL, 0x049402d44ULL, 0x10c4361c5ULL,
        0x08a403c77ULL, 0x008400000ULL
    };

    Witness S2 = make_from_hex("S2", 1, S2_HEX, 2);
    Witness S4 = build_even_witness("S4", 1, &S2, 0);
    Witness S6 = build_odd_witness("S6", 2);
    Witness S8 = make_from_hex("S8", 4, S8_HEX, 8);
    Witness Alt4_S8 = make_alt4_s8();
    Witness S14 = build_odd_witness("S14", 3);
    Witness S20 = build_even_witness("S20", 3, &S6, 0);
    Witness S22 = make_from_hex("S22", 6, S22_HEX_D0, 22);
    Witness S30 = build_odd_witness("S30", 4);
    Witness S38 = build_even_witness("S38", 4, &S8, 0);

    Witness core_k2 = build_even_witness("Core_k2_O1U2", 2, NULL, 1);
    Witness core_k3 = build_even_witness("Core_k3_O1U2", 3, NULL, 1);
    Witness core_k4 = build_even_witness("Core_k4_O1U2", 4, NULL, 1);

    Witness all[13] = {
        S2, S4, S6, S8, Alt4_S8, S14, S20, S22, S30, S38,
        core_k2, core_k3, core_k4
    };

    printf("=== PILLAR 1: EXACT AUGMENTATION-IDEAL FILTRATION & L_S(d) ANATOMY ===\n");
    printf("%-13s m  t  minors_viol aff act/N prof  d(S) 2^d  d_max   total_terms  deg2(rk/nrk)  deg3(rk)  mobius\n",
           "Name");

    for (int idx = 0; idx < 13; idx++) {
        const Witness *w = &all[idx];
        int tot_minors = 0;
        int viol = (idx < 10) ? verify_all_minors(w, &tot_minors) : -1;
        SpectrumResult sr = analyze_witness(w);
        printf("%-13s %d %2d  %4d/%-5d  %2d  %2d/%-2d  %2d    %d  %2d    %2d  %12llu  %4d(%2d/%2d)  %5d(%4d)  %s\n",
               w->name, w->m, w->t,
               viol, tot_minors,
               sr.aff_dim, sr.active_vars, w->m * w->m, sr.distinct_profs,
               sr.d_min, 1 << sr.d_min, sr.d_max,
               (unsigned long long)sr.total_terms,
               sr.deg2_total, sr.deg2_rook, sr.deg2_nonrook,
               sr.deg3_total, sr.deg3_rook,
               (sr.mobius_crosscheck_ok == 1) ? "EXACT" : (sr.mobius_crosscheck_ok == 0 ? "FAIL" : "N/A"));
    }

    printf("\n=== FULL DEGREE SPECTRA OF L_S(d) ===\n");
    for (int idx = 0; idx < 13; idx++) {
        const Witness *w = &all[idx];
        SpectrumResult sr = analyze_witness(w);
        printf("SPECTRUM %s (m=%d, t=%d, d=%d, d_max=%d, total=%llu):",
               w->name, w->m, w->t, sr.d_min, sr.d_max, (unsigned long long)sr.total_terms);
        for (int d = sr.d_min; d <= sr.d_max; d++) {
            if (sr.deg_counts[d] > 0) {
                printf(" %d:%llu", d, (unsigned long long)sr.deg_counts[d]);
            }
        }
        printf("\n");
    }

    return 0;
}
