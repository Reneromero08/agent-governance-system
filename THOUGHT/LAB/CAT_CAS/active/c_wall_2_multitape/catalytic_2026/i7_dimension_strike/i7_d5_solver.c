/* Exact deterministic sparse GF(2) solver for the m=5 homogeneous degree-5 layer.
 *
 * Builds a canonical 25-column model from a kernel-subspace basis in F_2^25,
 * solves the homogeneous total-degree-5 gluing linear system, and emits either
 * a bit-exact dual proof (UNSAT) or a complete assignment witness (SAT).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>

#define TOTAL_COLS 25
#define M_INPUT 5

static uint32_t comb_table[32][8];

static inline uint32_t ctab(int n, int k) {
    if (k < 0 || k >= 8 || k > n || n < 0 || n >= 32) return 0;
    return comb_table[n][k];
}

static void init_comb(void) {
    memset(comb_table, 0, sizeof(comb_table));
    for (int n = 0; n < 32; n++) {
        comb_table[n][0] = 1;
        for (int k = 1; k <= n && k < 8; k++) {
            comb_table[n][k] = comb_table[n - 1][k - 1] + comb_table[n - 1][k];
        }
    }
}

static inline uint32_t mon_rank_mask(uint32_t mask) {
    uint32_t rank = 0;
    int i = 1;
    while (mask) {
        int c = __builtin_ctz(mask);
        mask &= mask - 1;
        rank += ctab(c, i);
        i++;
    }
    return rank;
}

static uint64_t As[M_INPUT][M_INPUT];
static int g_s;
static int g_m = M_INPUT;

static int det_sub(const uint64_t *cols_m, const int *rows, int dsz, const int *l_cols) {
    uint32_t mat[M_INPUT];
    for (int r = 0; r < dsz; r++) {
        uint32_t v = 0;
        int rs = rows[r];
        for (int ci = 0; ci < dsz; ci++) {
            int c = l_cols[ci];
            if ((cols_m[c] >> rs) & 1ULL) v |= 1u << ci;
        }
        mat[r] = v;
    }
    for (int col = 0; col < dsz; col++) {
        int p = -1;
        for (int r = col; r < dsz; r++) {
            if ((mat[r] >> col) & 1u) {
                p = r;
                break;
            }
        }
        if (p < 0) return 0;
        uint32_t t = mat[col];
        mat[col] = mat[p];
        mat[p] = t;
        for (int r = col + 1; r < dsz; r++) {
            if ((mat[r] >> col) & 1u) mat[r] ^= mat[col];
        }
    }
    return 1;
}

typedef struct {
    uint32_t *a;
    int n;
    int cap;
} Row;

static void row_init(Row *r) {
    r->a = NULL;
    r->n = 0;
    r->cap = 0;
}

static void row_push(Row *r, uint32_t v) {
    if (r->n == r->cap) {
        r->cap = r->cap ? r->cap * 2 : 4;
        r->a = realloc(r->a, sizeof(uint32_t) * (size_t)r->cap);
        if (!r->a) {
            fprintf(stderr, "alloc failure\n");
            exit(2);
        }
    }
    r->a[r->n++] = v;
}

static void row_sort(Row *r) {
    int n = r->n;
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            uint32_t tmp = r->a[i];
            int j = i;
            while (j >= gap && r->a[j - gap] > tmp) {
                r->a[j] = r->a[j - gap];
                j -= gap;
            }
            r->a[j] = tmp;
        }
    }
}

/* Proof-expression DAG. Positive node id indexes left/right; negative node
 * -(eid+1) is an original equation leaf; 0 is the zero expression. */
typedef struct {
    int32_t *left;
    int32_t *right;
    int n;
    int cap;
} ProofDag;

static ProofDag dag;
static int g_track_proof = 1;

static void dag_init(void) {
    dag.left = NULL;
    dag.right = NULL;
    dag.n = 0;
    dag.cap = 0;
}

static int32_t dag_xor(int32_t a, int32_t b) {
    if (a == 0) return b;
    if (b == 0) return a;
    if (a == b) return 0;
    if (dag.n + 2 > dag.cap) {
        int ncap = dag.cap ? dag.cap * 2 : 1024;
        while (ncap <= dag.n + 1) ncap *= 2;
        dag.left = realloc(dag.left, sizeof(int32_t) * (size_t)ncap);
        dag.right = realloc(dag.right, sizeof(int32_t) * (size_t)ncap);
        if (!dag.left || !dag.right) {
            fprintf(stderr, "alloc failure in proof dag\n");
            exit(2);
        }
        dag.cap = ncap;
    }
    int id = ++dag.n;
    dag.left[id] = a;
    dag.right[id] = b;
    return (int32_t)id;
}

static Row *piv = NULL;
static uint8_t *piv_rhs = NULL;
static int32_t *piv_node = NULL;
static uint64_t max_rowlen = 0, total_xors = 0, total_pivots = 0;

/* Returns 1 if the row reduced to a dependency, else 0 (stored as pivot).
 * The row's proof-expression id is maintained in *node; on contradiction the
 * final expression is written to *out_node. */
static int reduce_row(Row *r, int rhs, int32_t *node, int *out_rhs, int32_t *out_node) {
    row_sort(r);
    if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
    while (r->n > 0) {
        uint32_t p = r->a[r->n - 1];
        if (piv[p].n == 0) {
            piv[p].a = malloc(sizeof(uint32_t) * (size_t)r->n);
            if (!piv[p].a) {
                fprintf(stderr, "alloc failure in pivot\n");
                exit(2);
            }
            memcpy(piv[p].a, r->a, sizeof(uint32_t) * (size_t)r->n);
            piv[p].n = r->n;
            piv[p].cap = r->n;
            piv_rhs[p] = (uint8_t)rhs;
            piv_node[p] = *node;
            total_pivots++;
            if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
            return 0;
        }
        Row nr;
        row_init(&nr);
        int i = 0, j = 0, pa = piv[p].n;
        uint32_t *pb = piv[p].a;
        while (i < r->n || j < pa) {
            uint32_t x;
            if (j >= pa) x = r->a[i++];
            else if (i >= r->n) x = pb[j++];
            else if (r->a[i] < pb[j]) x = r->a[i++];
            else if (pb[j] < r->a[i]) x = pb[j++];
            else { i++; j++; continue; }
            row_push(&nr, x);
        }
        rhs ^= piv_rhs[p];
        if (g_track_proof) *node = dag_xor(*node, piv_node[p]);
        else *node = 0;
        free(r->a);
        *r = nr;
        total_xors++;
        if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
        if (r->n > 4000000) {
            fprintf(stderr, "row explosion\n");
            exit(2);
        }
    }
    *out_rhs = rhs;
    *out_node = *node;
    return 1;
}

static int next_comb(int *c, int k, int n) {
    if (k <= 0) return 0;
    int i = k - 1;
    while (i >= 0 && c[i] == n - k + i) i--;
    if (i < 0) return 0;
    c[i]++;
    for (int j = i + 1; j < k; j++) c[j] = c[j - 1] + 1;
    return 1;
}

static int build_columns(const uint32_t *ws, int d, uint64_t *cols) {
    int s = TOTAL_COLS - d;
    int ispiv[TOTAL_COLS];
    memset(ispiv, 0, sizeof(ispiv));
    int pivs[25];
    int np = 0;
    /* Greedy first-independent-column pivot selection guarantees invertible
     * d x d relation submatrix for any independent kernel basis. */
    uint32_t basis[32];
    memset(basis, 0, sizeof(basis));
    for (int c = 0; c < TOTAL_COLS && np < d; c++) {
        uint32_t x = 0;
        for (int a = 0; a < d; a++) {
            if ((ws[a] >> c) & 1u) x |= 1u << a;
        }
        while (x) {
            int hb = 31 - __builtin_clz(x);
            if (basis[hb]) {
                x ^= basis[hb];
            } else {
                basis[hb] = x;
                pivs[np++] = c;
                ispiv[c] = 1;
                break;
            }
        }
    }
    if (np != d) {
        fprintf(stderr, "kernel basis is linearly dependent\n");
        return 0;
    }
    int basis_cols[25], nb = 0;
    for (int c = 0; c < TOTAL_COLS; c++) {
        if (!ispiv[c]) basis_cols[nb++] = c;
    }
    if (nb != s) {
        fprintf(stderr, "internal column count mismatch\n");
        return 0;
    }
    for (int c = 0; c < TOTAL_COLS; c++) cols[c] = 0;
    for (int k = 0; k < nb; k++) cols[basis_cols[k]] = 1ULL << k;
    if (d == 0) return 1;
    /* Solve M * C = R for the special columns, where M[a][b] is bit at
     * pivs[b] of kernel word a. */
    uint32_t M[25];
    uint64_t R[25];
    for (int a = 0; a < d; a++) {
        uint32_t mrow = 0;
        for (int b = 0; b < d; b++) {
            if ((ws[a] >> pivs[b]) & 1u) mrow |= 1u << b;
        }
        M[a] = mrow;
        uint64_t rhs = 0;
        for (int k = 0; k < nb; k++) {
            int c = basis_cols[k];
            if ((ws[a] >> c) & 1u) rhs ^= 1ULL << k;
        }
        R[a] = rhs;
    }
    if (d > 24) {
        fprintf(stderr, "kernel dimension too high\n");
        return 0;
    }
    for (int col = 0; col < d; col++) {
        int p = -1;
        for (int r = col; r < d; r++) {
            if ((M[r] >> col) & 1u) {
                p = r;
                break;
            }
        }
        if (p < 0) {
            fprintf(stderr, "singular relation submatrix\n");
            return 0;
        }
        uint32_t tm = M[col]; M[col] = M[p]; M[p] = tm;
        uint64_t tr = R[col]; R[col] = R[p]; R[p] = tr;
        for (int r = 0; r < d; r++) {
            if (r != col && ((M[r] >> col) & 1u)) {
                M[r] ^= M[col];
                R[r] ^= R[col];
            }
        }
    }
    for (int b = 0; b < d; b++) cols[pivs[b]] = R[b];
    for (int a = 0; a < d; a++) {
        uint64_t acc = 0;
        for (int c = 0; c < TOTAL_COLS; c++) {
            if ((ws[a] >> c) & 1u) acc ^= cols[c];
        }
        if (acc) {
            fprintf(stderr, "relation verification failed\n");
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    int quiet = 0;
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "--quiet") == 0) {
            quiet = 1;
        } else if (strcmp(argv[argi], "--no-proof") == 0) {
            g_track_proof = 0;
        } else {
            fprintf(stderr, "unknown option\n");
            return 1;
        }
        argi++;
    }
    int d = argc - argi;
    if (d < 0 || d > 12) {
        fprintf(stderr, "usage: %s [--quiet] [--no-proof] [kernel_word_1 ... kernel_word_d]\n", argv[0]);
        return 1;
    }
    uint32_t ws[25];
    for (int i = 0; i < d; i++) {
        const char *arg = argv[argi + i];
        if (!*arg || arg[0] == '-' || arg[0] == '+') {
            fprintf(stderr, "bad kernel word\n");
            return 1;
        }
        char *end = NULL;
        errno = 0;
        unsigned long val = strtoul(arg, &end, 0);
        if (errno != 0 || end == arg || !end || *end != '\0' || val >= (1UL << 25)) {
            fprintf(stderr, "bad kernel word\n");
            return 1;
        }
        ws[i] = (uint32_t)val;
    }
    init_comb();
    int s = TOTAL_COLS - d;
    int m = M_INPUT;
    g_s = s;
    g_m = m;
    uint32_t mon_count = ctab(s, m);
    uint32_t nvars = mon_count * (uint32_t)m;
    if (nvars > 400000u) {
        fprintf(stderr, "variable count too high\n");
        return 1;
    }
    uint64_t cols[TOTAL_COLS];
    if (!build_columns(ws, d, cols)) return 1;
    for (int j = 0; j < m; j++) {
        for (int c = 0; c < m; c++) {
            As[j][c] = cols[m * j + c];
        }
    }
    piv = calloc(nvars, sizeof(Row));
    piv_rhs = calloc(nvars, 1);
    piv_node = calloc(nvars, sizeof(int32_t));
    if (!piv || !piv_rhs || !piv_node) {
        fprintf(stderr, "alloc failure\n");
        return 2;
    }
    dag_init();
    uint64_t rows = 0, deps = 0;
    int contradiction = 0;
    int32_t proof_root = 0;
    uint64_t contradiction_eid = 0;
    Row row;
    row_init(&row);
    for (int dsz = 1; dsz <= m && !contradiction; dsz++) {
        int ksz = m - dsz;
        int lc[M_INPUT];
        for (int t = 0; t < dsz; t++) lc[t] = t;
        do {
            uint64_t sup[M_INPUT] = {0, 0, 0, 0, 0};
            for (int j = 0; j < m; j++) {
                uint64_t uu = 0;
                for (int t = 0; t < dsz; t++) uu |= As[j][lc[t]];
                sup[j] = uu;
            }
            int kb[M_INPUT];
            if (ksz > 0) for (int t = 0; t < ksz; t++) kb[t] = t;
            do {
                uint32_t kmask = 0;
                if (ksz > 0) for (int t = 0; t < ksz; t++) kmask |= 1u << kb[t];
                row.n = 0;
                for (int j = 0; j < m; j++) {
                    uint64_t avm = sup[j] & ~(uint64_t)kmask & ((1ULL << s) - 1ULL);
                    int bits[25], nb = 0;
                    uint64_t tmp = avm;
                    while (tmp) {
                        int b = __builtin_ctzll(tmp);
                        tmp &= tmp - 1;
                        bits[nb++] = b;
                    }
                    if (nb < dsz) continue;
                    int idx[M_INPUT];
                    for (int t = 0; t < dsz; t++) idx[t] = t;
                    do {
                        int sb[M_INPUT];
                        uint32_t smask = 0;
                        for (int t = 0; t < dsz; t++) {
                            sb[t] = bits[idx[t]];
                            smask |= 1u << sb[t];
                        }
                        if (det_sub(As[j], sb, dsz, lc)) {
                            uint32_t S = kmask | smask;
                            uint32_t rank = mon_rank_mask(S);
                            row_push(&row, rank * (uint32_t)m + (uint32_t)j);
                        }
                    } while (next_comb(idx, dsz, nb));
                }
                rows++;
                int rhs = (dsz == m) ? 1 : 0;
                int32_t node = -(int32_t)(rows);
                int outrhs = 0;
                int32_t outnode = 0;
                if (reduce_row(&row, rhs, &node, &outrhs, &outnode)) {
                    deps++;
                    if (outrhs) {
                        contradiction = 1;
                        proof_root = outnode;
                        contradiction_eid = rows;
                        break;
                    }
                }
            } while (ksz > 0 && next_comb(kb, ksz, s));
        } while (next_comb(lc, dsz, m));
    }
    if (contradiction) {
        uint64_t neq = rows;
        uint64_t proof_n = 0;
        uint8_t *leaves = NULL;
        if (g_track_proof && proof_root != 0) {
            int32_t *left = dag.left;
            int32_t *right = dag.right;
            uint8_t *parity = calloc((size_t)dag.n + 1, 1);
            leaves = calloc((size_t)neq + 1, 1);
            if (!parity || !leaves) {
                fprintf(stderr, "alloc failure proof\n");
                return 2;
            }
            if (proof_root < 0) {
                uint64_t eid = (uint64_t)(-(int64_t)proof_root - 1);
                if (eid >= neq) {
                    fprintf(stderr, "bad proof leaf\n");
                    return 2;
                }
                leaves[eid] = 1;
            } else {
                parity[proof_root] = 1;
                for (int id = dag.n; id >= 1; id--) {
                    if (!parity[id]) continue;
                    int32_t kids[2] = {left[id], right[id]};
                    for (int k = 0; k < 2; k++) {
                        int32_t ch = kids[k];
                        if (ch == 0) continue;
                        if (ch > 0) {
                            parity[ch] ^= 1;
                        } else {
                            uint64_t eid = (uint64_t)(-(int64_t)ch - 1);
                            if (eid >= neq) {
                                fprintf(stderr, "bad proof leaf\n");
                                return 2;
                            }
                            leaves[eid] ^= 1;
                        }
                    }
                }
            }
            for (uint64_t i = 0; i < neq; i++) proof_n += leaves[i];
            free(parity);
        }
        printf("STATUS UNSAT\n");
        printf("DIM %d\n", d);
        printf("S %d\n", s);
        printf("NVARS %u\n", nvars);
        printf("ROWS %llu\n", (unsigned long long)rows);
        printf("PIVOTS %llu\n", (unsigned long long)total_pivots);
        printf("DEPS %llu\n", (unsigned long long)deps);
        printf("MAXROW %llu\n", (unsigned long long)max_rowlen);
        printf("XORS %llu\n", (unsigned long long)total_xors);
        if (g_track_proof && !quiet) {
            printf("PROOF_COUNT %llu\n", (unsigned long long)proof_n);
            printf("PROOF_IDS");
            if (leaves) {
                for (uint64_t i = 0; i < neq; i++) {
                    if (leaves[i]) printf(" %llu", (unsigned long long)i);
                }
            }
            printf("\n");
        }
        free(leaves);
        (void)contradiction_eid;
    } else {
        uint32_t nwords = (nvars + 63u) / 64u;
        uint64_t *sol = calloc(nwords, sizeof(uint64_t));
        if (!sol) {
            fprintf(stderr, "alloc failure solution\n");
            return 2;
        }
        for (uint32_t p = 0; p < nvars; p++) {
            if (piv[p].n == 0) continue;
            int parity = piv_rhs[p];
            for (int i = 0; i < piv[p].n - 1; i++) {
                uint32_t v = piv[p].a[i];
                if ((sol[v >> 6] >> (v & 63)) & 1ULL) parity ^= 1;
            }
            if (parity) sol[p >> 6] |= 1ULL << (p & 63);
        }
        uint32_t nbytes = (nvars + 7u) / 8u;
        char *hex = malloc((size_t)nbytes * 2u + 1u);
        if (!hex) {
            fprintf(stderr, "alloc failure hex\n");
            return 2;
        }
        static const char digits[] = "0123456789abcdef";
        for (uint32_t i = 0; i < nbytes; i++) {
            uint8_t byte = 0;
            for (int b = 0; b < 8; b++) {
                uint32_t v = i * 8u + (uint32_t)b;
                if (v < nvars && ((sol[v >> 6] >> (v & 63)) & 1ULL)) byte |= (uint8_t)(1u << b);
            }
            hex[2 * i] = digits[byte >> 4];
            hex[2 * i + 1] = digits[byte & 15];
        }
        hex[2u * nbytes] = '\0';
        printf("STATUS SAT\n");
        printf("DIM %d\n", d);
        printf("S %d\n", s);
        printf("NVARS %u\n", nvars);
        printf("ROWS %llu\n", (unsigned long long)rows);
        printf("PIVOTS %llu\n", (unsigned long long)total_pivots);
        printf("DEPS %llu\n", (unsigned long long)deps);
        printf("MAXROW %llu\n", (unsigned long long)max_rowlen);
        printf("XORS %llu\n", (unsigned long long)total_xors);
        if (!quiet) printf("WITNESS %s\n", hex);
        free(hex);
    }
    return 0;
}
