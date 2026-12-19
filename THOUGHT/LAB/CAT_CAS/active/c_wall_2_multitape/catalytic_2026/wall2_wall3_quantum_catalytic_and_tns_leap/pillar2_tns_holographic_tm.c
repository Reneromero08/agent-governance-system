#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_T 1024
#define MAX_HALF 512
#define SVD_DIM 64

static int bit_reverse(int x, int bits) {
    int r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | ((x >> i) & 1);
    }
    return r;
}

static int ilog2_exact(int n) {
    int k = 0;
    while ((1 << k) < n) {
        k++;
    }
    return k;
}

/* Build exact spacetime causal biadjacency matrix G[u][v] in {0, 1}
 * between past A = [0 .. half-1] and future B = [half .. T-1].
 * family:
 *   0 = local_streaming
 *   1 = merge_sort_locality
 *   2 = expander_bitrev_universal
 */
static void build_causal_cut_graph(int family, int T, uint8_t *G) {
    int half = T / 2;
    int logT = ilog2_exact(T);
    memset(G, 0, (size_t)half * (size_t)half);

    if (family == 0) {
        /* local_streaming: 1D stencil window of width 3 crossing t = half.
         * Only the last 3 time steps of A (half-3, half-2, half-1) connect
         * directly to the first 3 time steps of B (0, 1, 2).
         */
        for (int k = 0; k < 3; ++k) {
            int u = half - 3 + k;
            int v = k;
            if (u >= 0 && u < half && v >= 0 && v < half) {
                G[u * half + v] = 1;
            }
        }
        /* Plus finite-state control wire from half-1 to 0 */
        G[(half - 1) * half + 0] = 1;
    } else if (family == 1) {
        /* merge_sort_locality: log2(T) hierarchical merge passes.
         * Level l (0..logT-1) has one active run-boundary crossing t = half
         * connecting u = half - 1 - (1<<l) (clamped) to v = (1<<l) - 1.
         */
        for (int l = 0; l < logT; ++l) {
            int stride = 1 << l;
            int u = half - stride;
            if (u < 0) u = 0;
            int v = stride - 1;
            if (v >= half) v = half - 1;
            G[u * half + v] = 1;
        }
    } else {
        /* expander_bitrev_universal:
         * (a) Bit-reversal permutation across [0..T-1]: if u in [0..half-1]
         *     maps to rev(u) >= half, wire (u, rev(u) - half) crosses the cut.
         * (b) Expander block-jump wires: on blocks of size b = logT, connect
         *     block i in A to expander-permuted block j in B.
         */
        for (int u = 0; u < half; ++u) {
            int rev = bit_reverse(u, logT);
            if (rev >= half) {
                int v = rev - half;
                G[u * half + v] = 1;
            }
        }
        int n_blocks = half / logT;
        if (n_blocks < 1) n_blocks = 1;
        for (int b = 0; b < n_blocks; ++b) {
            int u = b * logT + (b % logT);
            int target_b = (int)(((uint64_t)b * 2654435761ULL >> 24) % (uint64_t)n_blocks);
            int v = target_b * logT + ((b + 1) % logT);
            if (u < half && v < half) {
                G[u * half + v] = 1;
            }
        }
    }
}

/* Exact GF(2) rank of half x half binary matrix using 64-bit bitset Gaussian elimination. */
static int gf2_rank(const uint8_t *G, int n) {
    int words = (n + 63) / 64;
    uint64_t *rows = (uint64_t *)calloc((size_t)n * (size_t)words, sizeof(uint64_t));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (G[i * n + j]) {
                rows[i * words + (j >> 6)] |= (1ULL << (j & 63));
            }
        }
    }
    int rank = 0;
    for (int col = 0; col < n && rank < n; ++col) {
        int w_idx = col >> 6;
        uint64_t bit = 1ULL << (col & 63);
        int pivot = -1;
        for (int r = rank; r < n; ++r) {
            if ((rows[r * words + w_idx] & bit) != 0ULL) {
                pivot = r;
                break;
            }
        }
        if (pivot == -1) {
            continue;
        }
        if (pivot != rank) {
            for (int w = 0; w < words; ++w) {
                uint64_t tmp = rows[rank * words + w];
                rows[rank * words + w] = rows[pivot * words + w];
                rows[pivot * words + w] = tmp;
            }
        }
        for (int r = 0; r < n; ++r) {
            if (r != rank && (rows[r * words + w_idx] & bit) != 0ULL) {
                for (int w = 0; w < words; ++w) {
                    rows[r * words + w] ^= rows[rank * words + w];
                }
            }
        }
        rank++;
    }
    free(rows);
    return rank;
}

/* Exact cyclic Jacobi eigensolver for symmetric d x d matrix A.
 * Overwrites A with diagonal eigenvalues and stores sorted descending eigenvalues in evals.
 */
static void jacobi_symmetric_eigen(double *A, int d, double *evals) {
    const int max_sweeps = 120;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < d; ++p) {
            for (int q = p + 1; q < d; ++q) {
                double apq = fabs(A[p * d + q]);
                if (apq > max_off) {
                    max_off = apq;
                }
            }
        }
        if (max_off < 1e-15) {
            break;
        }
        for (int p = 0; p < d; ++p) {
            for (int q = p + 1; q < d; ++q) {
                double apq = A[p * d + q];
                if (fabs(apq) < 1e-16) {
                    continue;
                }
                double app = A[p * d + p];
                double aqq = A[q * d + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                A[p * d + p] = app - t * apq;
                A[q * d + q] = aqq + t * apq;
                A[p * d + q] = 0.0;
                A[q * d + p] = 0.0;

                for (int r = 0; r < d; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r * d + p];
                        double arq = A[r * d + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        A[r * d + p] = nrp;
                        A[p * d + r] = nrp;
                        A[r * d + q] = nrq;
                        A[q * d + r] = nrq;
                    }
                }
            }
        }
    }
    for (int i = 0; i < d; ++i) {
        evals[i] = A[i * d + i];
        if (evals[i] < 0.0) {
            evals[i] = 0.0;
        }
    }
    /* Sort descending */
    for (int i = 0; i < d; ++i) {
        int best = i;
        for (int j = i + 1; j < d; ++j) {
            if (evals[j] > evals[best]) {
                best = j;
            }
        }
        double tmp = evals[i];
        evals[i] = evals[best];
        evals[best] = tmp;
    }
}

/* Build projected d x d (d = min(half, SVD_DIM)) continuous weighted transfer matrix M,
 * compute rho_A = M * M^T / Tr(M * M^T), and extract exact Schmidt spectrum via Jacobi SVD.
 */
static void compute_continuous_svd_metrics(
    const uint8_t *G, int half, int *out_d, int *out_chi_svd,
    double *out_svn, double *out_s2, double *out_top8_sigma
) {
    int d = (half < SVD_DIM) ? half : SVD_DIM;
    *out_d = d;
    double *M = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    double *rho = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    double *evals = (double *)calloc((size_t)d, sizeof(double));

    /* Fold full half x half causal graph into d x d window by modular block projection
     * (exact when half <= SVD_DIM, i.e., T <= 128, and exact coarse-grained block channel for T > 128).
     */
    double norm2 = 0.0;
    for (int u = 0; u < half; ++u) {
        int ui = (half <= d) ? u : (u * d) / half;
        for (int v = 0; v < half; ++v) {
            if (G[u * half + v]) {
                int vi = (half <= d) ? v : (v * d) / half;
                double w = 1.0 / (1.0 + 0.05 * (double)((u ^ v) % 17));
                M[ui * d + vi] += w;
            }
        }
    }
    for (int i = 0; i < d * d; ++i) {
        norm2 += M[i] * M[i];
    }
    double inv_n = (norm2 > 0.0) ? (1.0 / sqrt(norm2)) : 0.0;
    for (int i = 0; i < d * d; ++i) {
        M[i] *= inv_n;
    }

    /* rho = M * M^T */
    for (int i = 0; i < d; ++i) {
        for (int j = i; j < d; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) {
                s += M[i * d + k] * M[j * d + k];
            }
            rho[i * d + j] = s;
            rho[j * d + i] = s;
        }
    }

    jacobi_symmetric_eigen(rho, d, evals);

    int chi = 0;
    double svn = 0.0;
    double sum_lam2 = 0.0;
    for (int i = 0; i < d; ++i) {
        double lam = evals[i];
        if (lam > 1e-12) {
            chi++;
            svn -= lam * log2(lam);
        }
        sum_lam2 += lam * lam;
    }
    double s2 = (sum_lam2 > 0.0) ? (-log2(sum_lam2)) : 0.0;
    if (fabs(s2) < 1e-15) s2 = 0.0;

    for (int i = 0; i < 8; ++i) {
        out_top8_sigma[i] = (i < d) ? sqrt(evals[i]) : 0.0;
    }

    *out_chi_svd = chi;
    *out_svn = svn;
    *out_s2 = s2;

    free(M);
    free(rho);
    free(evals);
}

int main(void) {
    const char *names[3] = {
        "local_streaming",
        "merge_sort_locality",
        "expander_bitrev_universal"
    };
    int T_list[5] = {64, 128, 256, 512, 1024};

    printf("{\n");
    printf("  \"pillar\": \"pillar2_tns_holographic_tm\",\n");
    printf("  \"tm_families_sweep\": [\n");

    int total = 3 * 5;
    int idx = 0;
    for (int fam = 0; fam < 3; ++fam) {
        for (int ti = 0; ti < 5; ++ti) {
            int T = T_list[ti];
            int half = T / 2;
            int logT = ilog2_exact(T);
            uint8_t *G = (uint8_t *)calloc((size_t)half * (size_t)half, sizeof(uint8_t));
            build_causal_cut_graph(fam, T, G);

            int edge_count = 0;
            for (int i = 0; i < half * half; ++i) {
                edge_count += G[i];
            }
            int r_f2 = gf2_rank(G, half);

            int svd_d = 0, chi_svd = 0;
            double svn = 0.0, s2 = 0.0;
            double top8[8];
            compute_continuous_svd_metrics(G, half, &svd_d, &chi_svd, &svn, &s2, top8);

            int williams_bits = (int)ceil(sqrt((double)T * (double)logT));
            int pebble_bits = r_f2;
            double mps_vs_williams = (double)williams_bits / (double)(r_f2 > 0 ? r_f2 : 1);
            const char *regime = (fam == 0) ? "area_law_O1"
                               : ((fam == 1) ? "log_law_O_logT" : "volume_law_Omega_T_over_logT");

            idx++;
            printf("    {\n");
            printf("      \"family\": \"%s\",\n", names[fam]);
            printf("      \"T\": %d,\n", T);
            printf("      \"log2_T\": %d,\n", logT);
            printf("      \"cut_edges\": %d,\n", edge_count);
            printf("      \"exact_gf2_cut_rank_log2_chi\": %d,\n", r_f2);
            printf("      \"svd_window_dim\": %d,\n", svd_d);
            printf("      \"svd_schmidt_rank_chi\": %d,\n", chi_svd);
            printf("      \"von_neumann_entropy_S_vN\": %.12f,\n", svn);
            printf("      \"renyi2_entropy_S_2\": %.12f,\n", s2);
            printf("      \"williams_space_bits\": %d,\n", williams_bits);
            printf("      \"dynamic_pebble_cut_bits\": %d,\n", pebble_bits);
            printf("      \"williams_to_mps_logchi_ratio\": %.6f,\n", mps_vs_williams);
            printf("      \"entanglement_regime\": \"%s\",\n", regime);
            printf("      \"top8_singular_values\": [");
            for (int k = 0; k < 8; ++k) {
                printf("%.15e%s", top8[k], (k < 7) ? ", " : "");
            }
            printf("]\n");
            printf("    }%s\n", (idx < total) ? "," : "");

            free(G);
        }
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
