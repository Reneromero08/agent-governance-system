/* Exact deterministic sparse GF(2) solver for the m=6 homogeneous degree-6 layer.
 *
 * Builds a canonical 36-column model from a kernel-subspace basis in F_2^36,
 * solves the homogeneous total-degree-6 gluing linear system (s = 36 - d,
 * nvars = C(s, 6) * 6, rows = sum_{k=1}^6 C(6, k) * C(s, 6 - k)), and emits
 * either a bit-exact dual proof (UNSAT) or a complete assignment witness (SAT).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>

#define TOTAL_COLS 36
#define M_INPUT 6

static uint32_t comb_table[40][8];

static inline uint32_t ctab(int n, int k) {
    if (k < 0 || k >= 8 || k > n || n < 0 || n >= 40) return 0;
    return comb_table[n][k];
}

static void init_comb(void) {
    memset(comb_table, 0, sizeof(comb_table));
    for (int n = 0; n < 40; n++) {
        comb_table[n][0] = 1;
        for (int k = 1; k <= n && k < 8; k++) {
            comb_table[n][k] = comb_table[n - 1][k - 1] + comb_table[n - 1][k];
        }
    }
}

static inline uint32_t mon_rank_mask(uint64_t mask) {
    uint32_t rank = 0;
    int i = 1;
    while (mask) {
        int c = __builtin_ctzll(mask);
        mask &= mask - 1;
        rank += ctab(c, i);
        i++;
    }
    return rank;
}

static uint64_t As[M_INPUT][M_INPUT];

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

/* Chunked arena for storing pivot row uint32_t arrays without per-row malloc overhead. */
#define ARENA_CHUNK_LEN (1u << 23) /* 8M uint32_t = 32 MB per chunk */

typedef struct {
    uint32_t **chunks;
    int nchunks;
    int cap_chunks;
    size_t cur_used;
} U32Arena;

static U32Arena piv_arena;

static void arena_init(U32Arena *ar) {
    ar->chunks = NULL;
    ar->nchunks = 0;
    ar->cap_chunks = 0;
    ar->cur_used = ARENA_CHUNK_LEN;
}

static uint32_t *arena_alloc(U32Arena *ar, size_t n) {
    if (n > ARENA_CHUNK_LEN) {
        uint32_t *p = malloc(sizeof(uint32_t) * n);
        if (!p) {
            fprintf(stderr, "alloc failure in large pivot\n");
            exit(2);
        }
        return p;
    }
    if (ar->nchunks == 0 || ar->cur_used + n > ARENA_CHUNK_LEN) {
        if (ar->nchunks == ar->cap_chunks) {
            ar->cap_chunks = ar->cap_chunks ? ar->cap_chunks * 2 : 16;
            ar->chunks = realloc(ar->chunks, sizeof(uint32_t *) * (size_t)ar->cap_chunks);
            if (!ar->chunks) {
                fprintf(stderr, "alloc failure in arena index\n");
                exit(2);
            }
        }
        uint32_t *chunk = malloc(sizeof(uint32_t) * ARENA_CHUNK_LEN);
        if (!chunk) {
            fprintf(stderr, "alloc failure in arena chunk\n");
            exit(2);
        }
        ar->chunks[ar->nchunks++] = chunk;
        ar->cur_used = 0;
    }
    uint32_t *res = ar->chunks[ar->nchunks - 1] + ar->cur_used;
    ar->cur_used += n;
    return res;
}

typedef struct {
    uint32_t *a;
    int n;
} PivRow;

typedef struct {
    uint32_t *a;
    int n;
    int cap;
} DynRow;

static void dyn_init(DynRow *r, int init_cap) {
    r->cap = init_cap > 0 ? init_cap : 64;
    r->a = malloc(sizeof(uint32_t) * (size_t)r->cap);
    if (!r->a) {
        fprintf(stderr, "alloc failure in dyn row\n");
        exit(2);
    }
    r->n = 0;
}

static inline void dyn_ensure(DynRow *r, int need) {
    if (need > r->cap) {
        int ncap = r->cap;
        while (ncap < need) ncap *= 2;
        r->a = realloc(r->a, sizeof(uint32_t) * (size_t)ncap);
        if (!r->a) {
            fprintf(stderr, "alloc failure in dyn row grow\n");
            exit(2);
        }
        r->cap = ncap;
    }
}

static inline void dyn_push(DynRow *r, uint32_t v) {
    if (r->n == r->cap) dyn_ensure(r, r->n + 1);
    r->a[r->n++] = v;
}

static void dyn_sort_dedup(DynRow *r) {
    int n = r->n;
    if (n <= 1) return;
    /* Shell sort (fast for small/medium rows) */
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
    /* Cancel duplicate pairs over GF(2) if any */
    int out = 0;
    int i = 0;
    while (i < n) {
        if (i + 1 < n && r->a[i] == r->a[i + 1]) {
            i += 2;
        } else {
            r->a[out++] = r->a[i++];
        }
    }
    r->n = out;
}

/* Proof-expression DAG. Positive node id indexes left/right; negative node
 * -(eid+1) is an original equation leaf; 0 is the zero expression. */
typedef struct {
    int32_t *left;
    int32_t *right;
    int32_t n;
    int32_t cap;
} ProofDag;

static ProofDag dag;
static int g_track_proof = 1;

static void dag_init(void) {
    dag.left = NULL;
    dag.right = NULL;
    dag.n = 0;
    dag.cap = 0;
}

static inline int32_t dag_xor(int32_t a, int32_t b) {
    if (a == 0) return b;
    if (b == 0) return a;
    if (a == b) return 0;
    if (dag.n + 2 > dag.cap) {
        int32_t ncap = dag.cap ? dag.cap * 2 : 4096;
        while (ncap <= dag.n + 1) ncap *= 2;
        dag.left = realloc(dag.left, sizeof(int32_t) * (size_t)ncap);
        dag.right = realloc(dag.right, sizeof(int32_t) * (size_t)ncap);
        if (!dag.left || !dag.right) {
            fprintf(stderr, "alloc failure in proof dag\n");
            exit(2);
        }
        dag.cap = ncap;
    }
    int32_t id = ++dag.n;
    dag.left[id] = a;
    dag.right[id] = b;
    return id;
}

static PivRow *piv = NULL;
static uint8_t *piv_rhs = NULL;
static int32_t *piv_node = NULL;
static uint64_t max_rowlen = 0, total_xors = 0, total_pivots = 0;
static uint64_t g_max_xors = 100000000ULL;
static DynRow scratch_b;

static int reduce_row(DynRow *r, int rhs, int32_t *node, int *out_rhs, int32_t *out_node) {
    dyn_sort_dedup(r);
    if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
    while (r->n > 0) {
        uint32_t p = r->a[r->n - 1];
        if (piv[p].n == 0) {
            uint32_t *dst = arena_alloc(&piv_arena, (size_t)r->n);
            memcpy(dst, r->a, sizeof(uint32_t) * (size_t)r->n);
            piv[p].a = dst;
            piv[p].n = r->n;
            piv_rhs[p] = (uint8_t)rhs;
            piv_node[p] = *node;
            total_pivots++;
            if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
            return 0;
        }
        int pa = piv[p].n;
        uint32_t *pb = piv[p].a;
        dyn_ensure(&scratch_b, r->n + pa);
        uint32_t *out = scratch_b.a;
        int i = 0, j = 0, k = 0;
        int rn = r->n;
        uint32_t *ra = r->a;
        while (i < rn && j < pa) {
            uint32_t vi = ra[i];
            uint32_t vj = pb[j];
            if (vi < vj) {
                out[k++] = vi;
                i++;
            } else if (vj < vi) {
                out[k++] = vj;
                j++;
            } else {
                i++;
                j++;
            }
        }
        while (i < rn) out[k++] = ra[i++];
        while (j < pa) out[k++] = pb[j++];
        scratch_b.n = k;
        /* Swap r and scratch_b buffers */
        DynRow tmp = *r;
        *r = scratch_b;
        scratch_b = tmp;

        rhs ^= piv_rhs[p];
        if (g_track_proof) *node = dag_xor(*node, piv_node[p]);
        else *node = 0;
        total_xors++;
        if ((uint64_t)r->n > max_rowlen) max_rowlen = (uint64_t)r->n;
        if (r->n > 4000000) {
            fprintf(stderr, "row explosion\n");
            exit(3);
        }
        if (total_xors > g_max_xors) {
            fprintf(stderr, "xor budget exceeded\n");
            exit(4);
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

static int build_columns(const uint64_t *ws, int d, uint64_t *cols) {
    int s = TOTAL_COLS - d;
    int ispiv[TOTAL_COLS];
    memset(ispiv, 0, sizeof(ispiv));
    int pivs[TOTAL_COLS];
    int np = 0;
    uint64_t basis[64];
    memset(basis, 0, sizeof(basis));
    for (int c = 0; c < TOTAL_COLS && np < d; c++) {
        uint64_t x = 0;
        for (int a = 0; a < d; a++) {
            if ((ws[a] >> c) & 1ULL) x |= 1ULL << a;
        }
        while (x) {
            int hb = 63 - __builtin_clzll(x);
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
    int basis_cols[TOTAL_COLS], nb = 0;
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

    uint64_t M[TOTAL_COLS];
    uint64_t R[TOTAL_COLS];
    for (int a = 0; a < d; a++) {
        uint64_t mrow = 0;
        for (int b = 0; b < d; b++) {
            if ((ws[a] >> pivs[b]) & 1ULL) mrow |= 1ULL << b;
        }
        M[a] = mrow;
        uint64_t rhs = 0;
        for (int k = 0; k < nb; k++) {
            int c = basis_cols[k];
            if ((ws[a] >> c) & 1ULL) rhs ^= 1ULL << k;
        }
        R[a] = rhs;
    }
    for (int col = 0; col < d; col++) {
        int p = -1;
        for (int r = col; r < d; r++) {
            if ((M[r] >> col) & 1ULL) {
                p = r;
                break;
            }
        }
        if (p < 0) {
            fprintf(stderr, "singular relation submatrix\n");
            return 0;
        }
        uint64_t tm = M[col]; M[col] = M[p]; M[p] = tm;
        uint64_t tr = R[col]; R[col] = R[p]; R[p] = tr;
        for (int r = 0; r < d; r++) {
            if (r != col && ((M[r] >> col) & 1ULL)) {
                M[r] ^= M[col];
                R[r] ^= R[col];
            }
        }
    }
    for (int b = 0; b < d; b++) cols[pivs[b]] = R[b];
    for (int a = 0; a < d; a++) {
        uint64_t acc = 0;
        for (int c = 0; c < TOTAL_COLS; c++) {
            if ((ws[a] >> c) & 1ULL) acc ^= cols[c];
        }
        if (acc) {
            fprintf(stderr, "relation verification failed\n");
            return 0;
        }
    }
    return 1;
}

typedef struct {
    uint64_t *masks;
    int n;
    int cap;
} MaskList;

static void mlist_push(MaskList *ml, uint64_t m) {
    if (ml->n == ml->cap) {
        ml->cap = ml->cap ? ml->cap * 2 : 16;
        ml->masks = realloc(ml->masks, sizeof(uint64_t) * (size_t)ml->cap);
        if (!ml->masks) {
            fprintf(stderr, "alloc failure in masklist\n");
            exit(2);
        }
    }
    ml->masks[ml->n++] = m;
}

int main(int argc, char **argv) {
    int quiet = 0;
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "--quiet") == 0) {
            quiet = 1;
        } else if (strcmp(argv[argi], "--no-proof") == 0) {
            g_track_proof = 0;
        } else if (strcmp(argv[argi], "--max-xors") == 0 && argi + 1 < argc) {
            g_max_xors = strtoull(argv[++argi], NULL, 10);
        } else {
            fprintf(stderr, "unknown option\n");
            return 1;
        }
        argi++;
    }
    int d = argc - argi;
    if (d < 0 || d > 20) {
        fprintf(stderr, "usage: %s [--quiet] [--no-proof] [--max-xors N] [kernel_word_1 ... kernel_word_d]\n", argv[0]);
        return 1;
    }
    uint64_t ws[TOTAL_COLS];
    for (int i = 0; i < d; i++) {
        const char *arg = argv[argi + i];
        if (!*arg || arg[0] == '-' || arg[0] == '+') {
            fprintf(stderr, "bad kernel word\n");
            return 1;
        }
        char *end = NULL;
        errno = 0;
        unsigned long long val = strtoull(arg, &end, 0);
        if (errno != 0 || end == arg || !end || *end != '\0' || val >= (1ULL << TOTAL_COLS)) {
            fprintf(stderr, "bad kernel word\n");
            return 1;
        }
        ws[i] = (uint64_t)val;
    }
    init_comb();
    int s = TOTAL_COLS - d;
    int m = M_INPUT;
    uint32_t mon_count = ctab(s, m);
    uint32_t nvars = mon_count * (uint32_t)m;
    uint64_t cols[TOTAL_COLS];
    if (!build_columns(ws, d, cols)) return 1;
    for (int j = 0; j < m; j++) {
        for (int c = 0; c < m; c++) {
            As[j][c] = cols[m * j + c];
        }
    }
    piv = calloc(nvars, sizeof(PivRow));
    piv_rhs = calloc(nvars, 1);
    piv_node = calloc(nvars, sizeof(int32_t));
    if (!piv || !piv_rhs || !piv_node) {
        fprintf(stderr, "alloc failure\n");
        return 2;
    }
    arena_init(&piv_arena);
    dag_init();
    DynRow row;
    dyn_init(&row, 256);
    dyn_init(&scratch_b, 256);

    MaskList valids[M_INPUT];
    memset(valids, 0, sizeof(valids));

    uint64_t rows = 0, deps = 0;
    int contradiction = 0;
    int32_t proof_root = 0;
    uint64_t smask_all = (s == 64) ? ~0ULL : ((1ULL << s) - 1ULL);

    for (int dsz = 1; dsz <= m && !contradiction; dsz++) {
        int ksz = m - dsz;
        int lc[M_INPUT];
        for (int t = 0; t < dsz; t++) lc[t] = t;
        do {
            /* Precompute valid dsz-subsets of sup[j] for each block j */
            for (int j = 0; j < m; j++) {
                valids[j].n = 0;
                uint64_t sup = 0;
                for (int t = 0; t < dsz; t++) sup |= As[j][lc[t]];
                sup &= smask_all;
                int bits[TOTAL_COLS], nb = 0;
                uint64_t tmp = sup;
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
                    uint64_t smask = 0;
                    for (int t = 0; t < dsz; t++) {
                        sb[t] = bits[idx[t]];
                        smask |= 1ULL << sb[t];
                    }
                    if (det_sub(As[j], sb, dsz, lc)) {
                        mlist_push(&valids[j], smask);
                    }
                } while (next_comb(idx, dsz, nb));
            }

            int kb[M_INPUT];
            if (ksz > 0) for (int t = 0; t < ksz; t++) kb[t] = t;
            do {
                uint64_t kmask = 0;
                if (ksz > 0) for (int t = 0; t < ksz; t++) kmask |= 1ULL << kb[t];
                row.n = 0;
                for (int j = 0; j < m; j++) {
                    int vn = valids[j].n;
                    uint64_t *vm = valids[j].masks;
                    for (int vi = 0; vi < vn; vi++) {
                        uint64_t sm = vm[vi];
                        if (sm & kmask) continue;
                        uint32_t rank = mon_rank_mask(kmask | sm);
                        dyn_push(&row, rank * (uint32_t)m + (uint32_t)j);
                    }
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
                for (int32_t id = dag.n; id >= 1; id--) {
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
            uint32_t *pa = piv[p].a;
            int pn = piv[p].n;
            for (int i = 0; i < pn - 1; i++) {
                uint32_t v = pa[i];
                if ((sol[v >> 6] >> (v & 63)) & 1ULL) parity ^= 1;
            }
            if (parity) sol[p >> 6] |= 1ULL << (p & 63);
        }
        printf("STATUS SAT\n");
        printf("DIM %d\n", d);
        printf("S %d\n", s);
        printf("NVARS %u\n", nvars);
        printf("ROWS %llu\n", (unsigned long long)rows);
        printf("PIVOTS %llu\n", (unsigned long long)total_pivots);
        printf("DEPS %llu\n", (unsigned long long)deps);
        printf("MAXROW %llu\n", (unsigned long long)max_rowlen);
        printf("XORS %llu\n", (unsigned long long)total_xors);
        if (!quiet) {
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
            printf("WITNESS %s\n", hex);
            free(hex);
        }
        free(sol);
    }
    return 0;
}
