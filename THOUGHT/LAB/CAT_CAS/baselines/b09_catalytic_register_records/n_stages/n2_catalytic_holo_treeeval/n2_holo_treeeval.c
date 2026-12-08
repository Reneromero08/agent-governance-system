#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sha256.h"

/* ============================================================================
 * Constants & Modular Arithmetic
 * ========================================================================== */

static const uint32_t P_MAIN  = 998244353u; /* 119 * 2^23 + 1, primitive root g = 3 */
static const uint32_t G_MAIN  = 3u;
static const uint32_t P_EXACT = 997947721u; /* 2520 * 396011 + 1, primitive root g = 61 */
static const uint32_t G_EXACT = 61u;

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t add_mod(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint32_t sub_mod(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

static inline uint32_t mul_mod(uint32_t a, uint32_t b, uint32_t p) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % (uint64_t)p);
}

static uint32_t pow_mod(uint32_t base, uint64_t exp, uint32_t p) {
    uint64_t res = 1;
    uint64_t b = base % p;
    while (exp > 0) {
        if (exp & 1ULL) res = (res * b) % p;
        b = (b * b) % p;
        exp >>= 1;
    }
    return (uint32_t)res;
}

static uint32_t inv_mod(uint32_t a, uint32_t p) {
    assert(a != 0);
    return pow_mod(a, (uint64_t)p - 2ULL, p);
}

static int smallest_valid_M(int D, uint32_t p) {
    int M = D + 1;
    while (((p - 1u) % (uint32_t)M) != 0u) {
        M++;
    }
    return M;
}

static uint32_t primitive_Mth_root(int M, uint32_t p, uint32_t g) {
    assert(((p - 1u) % (uint32_t)M) == 0u);
    uint32_t omega = pow_mod(g, (uint64_t)(p - 1u) / (uint64_t)M, p);
    assert(pow_mod(omega, (uint64_t)M, p) == 1u);
    for (int k = 1; k < M; ++k) {
        assert(pow_mod(omega, (uint64_t)k, p) != 1u);
    }
    return omega;
}

static int bits_needed(int n_states) {
    int bits = 1;
    while ((1 << bits) < n_states) bits++;
    return bits;
}

/* ============================================================================
 * Strict Clean-Space Wall Arena Allocator
 * ========================================================================== */

#define CLEAN_ARENA_MAX 65536

typedef struct {
    uint8_t mem[CLEAN_ARENA_MAX];
    size_t  cap_bytes;
    size_t  used_bytes;
    size_t  peak_bytes;
    bool    exceeded;
} CleanArena;

static void clean_arena_init(CleanArena *ar, size_t cap_bytes) {
    assert(cap_bytes <= CLEAN_ARENA_MAX);
    memset(ar->mem, 0, cap_bytes);
    ar->cap_bytes  = cap_bytes;
    ar->used_bytes = 0;
    ar->peak_bytes = 0;
    ar->exceeded   = false;
}

static void *clean_arena_alloc(CleanArena *ar, size_t nbytes) {
    if (ar->used_bytes + nbytes > ar->cap_bytes) {
        ar->exceeded = true;
        return NULL;
    }
    void *ptr = ar->mem + ar->used_bytes;
    memset(ptr, 0, nbytes);
    ar->used_bytes += nbytes;
    if (ar->used_bytes > ar->peak_bytes) {
        ar->peak_bytes = ar->used_bytes;
    }
    return ptr;
}

/* Bit-packed stack helpers (zero out-of-bounds access) */
static inline uint32_t stack_get(const uint8_t *buf, size_t nbytes, int level, int bpl) {
    int bitpos = level * bpl;
    size_t bytepos = (size_t)(bitpos >> 3);
    int shift = bitpos & 7;
    uint32_t mask = (1u << bpl) - 1u;
    uint32_t lo = buf[bytepos];
    uint32_t hi = (bytepos + 1 < nbytes) ? (uint32_t)buf[bytepos + 1] : 0u;
    return ((lo | (hi << 8)) >> shift) & mask;
}

static inline void stack_set(uint8_t *buf, size_t nbytes, int level, int bpl, uint32_t val) {
    int bitpos = level * bpl;
    size_t bytepos = (size_t)(bitpos >> 3);
    int shift = bitpos & 7;
    uint32_t mask = (1u << bpl) - 1u;
    uint32_t lo = buf[bytepos];
    uint32_t hi = (bytepos + 1 < nbytes) ? (uint32_t)buf[bytepos + 1] : 0u;
    uint32_t word = ((lo | (hi << 8)) & ~(mask << shift)) | ((val & mask) << shift);
    buf[bytepos] = (uint8_t)(word & 0xffu);
    if (bytepos + 1 < nbytes) {
        buf[bytepos + 1] = (uint8_t)((word >> 8) & 0xffu);
    }
}

/* ============================================================================
 * Dirty Tape Initialization & Entropy Measurement
 * ========================================================================== */

typedef enum {
    DIRTY_ZERO = 0,
    DIRTY_CONSTANT = 1,
    DIRTY_STRUCTURED = 2,
    DIRTY_SHA256_MAX_ENTROPY = 3
} DirtyMode;

static void init_dirty_tape(uint32_t *buf, size_t words, uint32_t p, DirtyMode mode, uint64_t seed) {
    if (mode == DIRTY_ZERO) {
        memset(buf, 0, words * sizeof(uint32_t));
    } else if (mode == DIRTY_CONSTANT) {
        uint32_t c = 0x12345678u % p;
        for (size_t i = 0; i < words; ++i) buf[i] = c;
    } else if (mode == DIRTY_STRUCTURED) {
        for (size_t i = 0; i < words; ++i) {
            buf[i] = (uint32_t)(((uint64_t)i * 1337ULL + 42ULL + seed) % (uint64_t)p);
        }
    } else {
        sha256_fill_fp(buf, words, p, seed);
    }
}

static double shannon_byte_entropy(const uint8_t *buf, size_t nbytes) {
    size_t hist[256] = {0};
    for (size_t i = 0; i < nbytes; ++i) hist[buf[i]]++;
    double H = 0.0;
    for (int i = 0; i < 256; ++i) {
        if (hist[i] > 0) {
            double pr = (double)hist[i] / (double)nbytes;
            H -= pr * log2(pr);
        }
    }
    return H;
}

/* ============================================================================
 * PART A.1: Arbitrary Nonlinear Boolean Lookup Tables (Multilinear over F_p)
 * ========================================================================== */

typedef struct {
    int h;
    int b;
    uint32_t p;
    uint64_t seed;
    int n_internal; /* 2^h - 1, indexed 1..2^h-1 */
    int n_leaves;   /* 2^h, indexed 0..2^h-1 */
    uint8_t (*luts)[16][16]; /* [n_internal + 1][16][16], b-bit values */
    uint32_t (*leaves)[8];   /* [n_leaves][b], values in {0, 1} */
    int max_measured_deg;
} BoolTree;

static BoolTree *bool_tree_create(int h, int b, uint32_t p, uint64_t seed) {
    assert(b >= 2 && b <= 4);
    BoolTree *T = (BoolTree *)calloc(1, sizeof(BoolTree));
    T->h = h;
    T->b = b;
    T->p = p;
    T->seed = seed;
    T->n_leaves = 1 << h;
    T->n_internal = T->n_leaves - 1;
    T->luts = calloc((size_t)(T->n_internal + 1), sizeof(*T->luts));
    T->leaves = calloc((size_t)T->n_leaves, sizeof(*T->leaves));

    uint32_t mask = (1u << b) - 1u;
    int N = 1 << b;
    for (int u = 1; u <= T->n_internal; ++u) {
        for (int a = 0; a < N; ++a) {
            for (int c = 0; c < N; ++c) {
                uint64_t key = seed ^ ((uint64_t)u << 32) ^ ((uint64_t)a << 8) ^ (uint64_t)c ^ 0xB001CAFEULL;
                T->luts[u][a][c] = (uint8_t)(splitmix64(key) & mask);
            }
        }
    }
    for (int l = 0; l < T->n_leaves; ++l) {
        uint64_t key = seed ^ ((uint64_t)(T->n_leaves + l) << 32) ^ 0x1EAFBEEFULL;
        uint32_t bits = (uint32_t)(splitmix64(key) & mask);
        for (int j = 0; j < b; ++j) {
            T->leaves[l][j] = (bits >> j) & 1u;
        }
    }

    /* Verify multilinear degree of internal LUTs over F_p */
    int max_deg = 0;
    for (int u = 1; u <= T->n_internal; ++u) {
        for (int j = 0; j < b; ++j) {
            int64_t top_coeff = 0;
            for (int a = 0; a < N; ++a) {
                int pa = __builtin_popcount((unsigned)a);
                for (int c = 0; c < N; ++c) {
                    int pc = __builtin_popcount((unsigned)c);
                    int bit = (T->luts[u][a][c] >> j) & 1;
                    if (bit) {
                        int parity = (2 * b - pa - pc) & 1;
                        top_coeff += parity ? -1 : 1;
                    }
                }
            }
            if ((top_coeff % (int64_t)p) != 0) {
                max_deg = 2 * b;
            }
        }
    }
    T->max_measured_deg = max_deg;
    return T;
}

static void bool_tree_free(BoolTree *T) {
    free(T->luts);
    free(T->leaves);
    free(T);
}

static inline uint32_t eval_bool_coord(
    const uint8_t lut[16][16], int b, int j, uint32_t p,
    const uint32_t *X, const uint32_t *Y
) {
    int N = 1 << b;
    uint32_t total = 0;
    for (int a = 0; a < N; ++a) {
        uint64_t pa = 1;
        for (int r = 0; r < b; ++r) {
            uint32_t xr = X[r];
            uint32_t term = ((a >> r) & 1) ? xr : (xr <= 1u ? (1u - xr) : (p + 1u - xr));
            pa = (pa * term) % p;
        }
        if (pa == 0) continue;
        uint64_t inner = 0;
        for (int c = 0; c < N; ++c) {
            if (!((lut[a][c] >> j) & 1u)) continue;
            uint64_t pc = 1;
            for (int r = 0; r < b; ++r) {
                uint32_t yr = Y[r];
                uint32_t term = ((c >> r) & 1) ? yr : (yr <= 1u ? (1u - yr) : (p + 1u - yr));
                pc = (pc * term) % p;
            }
            inner += pc;
        }
        total = (uint32_t)((total + pa * (inner % p)) % p);
    }
    return total;
}

/* Ground-truth DFS oracle for Boolean TreeEval */
static void bool_dfs_eval(const BoolTree *T, int depth, int u, uint32_t *out) {
    if (depth == T->h) {
        int idx = u - T->n_leaves;
        for (int j = 0; j < T->b; ++j) out[j] = T->leaves[idx][j];
        return;
    }
    uint32_t lv[8], rv[8];
    bool_dfs_eval(T, depth + 1, 2 * u, lv);
    bool_dfs_eval(T, depth + 1, 2 * u + 1, rv);
    int a = 0, c = 0;
    for (int j = 0; j < T->b; ++j) {
        assert(lv[j] <= 1u && rv[j] <= 1u);
        a |= ((int)lv[j] << j);
        c |= ((int)rv[j] << j);
    }
    uint8_t val = T->luts[u][a][c];
    for (int j = 0; j < T->b; ++j) out[j] = (val >> j) & 1u;
}

/* ============================================================================
 * PART A.2: General Degree-D Nonlinear Algebraic Holographic Gates
 * ========================================================================== */

typedef struct {
    uint32_t c0, c1, c2, c3, c4;
    uint8_t  x1, x2, y1, y2;
} AffineFactor;

typedef struct {
    uint32_t bias;
    uint32_t gamma[2];
    AffineFactor fac[2][4]; /* 2 nonlinear channels, degree D <= 4 */
} GateCoordSpec;

typedef struct {
    int h;
    int w;
    int D;
    uint32_t p;
    uint64_t seed;
    int n_internal;
    int n_leaves;
    GateCoordSpec *gates; /* [(n_internal + 1) * w] */
    uint32_t *leaves;     /* [n_leaves * w] */
} AlgTree;

static inline uint32_t nonzero_fp(uint64_t hval, uint32_t p) {
    return 1u + (uint32_t)(hval % (uint64_t)(p - 1u));
}

static AlgTree *alg_tree_create(int h, int w, int D, uint32_t p, uint64_t seed) {
    assert(D >= 2 && D <= 4);
    assert(w >= 2 && w <= 64);
    AlgTree *T = (AlgTree *)calloc(1, sizeof(AlgTree));
    T->h = h;
    T->w = w;
    T->D = D;
    T->p = p;
    T->seed = seed;
    T->n_leaves = 1 << h;
    T->n_internal = T->n_leaves - 1;
    T->gates = (GateCoordSpec *)calloc((size_t)(T->n_internal + 1) * (size_t)w, sizeof(GateCoordSpec));
    T->leaves = (uint32_t *)calloc((size_t)T->n_leaves * (size_t)w, sizeof(uint32_t));

    for (int u = 1; u <= T->n_internal; ++u) {
        for (int i = 0; i < w; ++i) {
            GateCoordSpec *g = &T->gates[(size_t)u * (size_t)w + (size_t)i];
            uint64_t base = seed ^ ((uint64_t)u << 32) ^ ((uint64_t)i << 16) ^ 0xA16EBEA7ULL;
            g->bias     = (uint32_t)(splitmix64(base + 1) % p);
            g->gamma[0] = nonzero_fp(splitmix64(base + 2), p);
            g->gamma[1] = nonzero_fp(splitmix64(base + 3), p);
            for (int q = 0; q < 2; ++q) {
                for (int t = 0; t < D; ++t) {
                    AffineFactor *f = &g->fac[q][t];
                    uint64_t fk = base ^ ((uint64_t)q << 12) ^ ((uint64_t)t << 8) ^ 0x55AA33CCULL;
                    f->c0 = nonzero_fp(splitmix64(fk + 1), p);
                    f->c1 = nonzero_fp(splitmix64(fk + 2), p);
                    f->c2 = nonzero_fp(splitmix64(fk + 3), p);
                    f->c3 = nonzero_fp(splitmix64(fk + 4), p);
                    f->c4 = nonzero_fp(splitmix64(fk + 5), p);
                    uint64_t ix = splitmix64(fk + 6);
                    uint8_t x1 = (uint8_t)((ix) % (uint64_t)w);
                    uint8_t x2 = (uint8_t)((x1 + 1u + ((ix >> 16) % (uint64_t)(w - 1))) % (uint64_t)w);
                    uint8_t y1 = (uint8_t)((ix >> 32) % (uint64_t)w);
                    uint8_t y2 = (uint8_t)((y1 + 1u + ((ix >> 48) % (uint64_t)(w - 1))) % (uint64_t)w);
                    f->x1 = x1; f->x2 = x2; f->y1 = y1; f->y2 = y2;
                }
            }
        }
    }
    for (int l = 0; l < T->n_leaves; ++l) {
        for (int i = 0; i < w; ++i) {
            uint64_t lk = seed ^ ((uint64_t)(T->n_leaves + l) << 32) ^ ((uint64_t)i << 8) ^ 0x1EAF1234ULL;
            T->leaves[(size_t)l * (size_t)w + (size_t)i] = (uint32_t)(splitmix64(lk) % p);
        }
    }
    return T;
}

static void alg_tree_free(AlgTree *T) {
    free(T->gates);
    free(T->leaves);
    free(T);
}

static inline uint32_t eval_alg_coord(
    const GateCoordSpec *g, int D, uint32_t p,
    const uint32_t *X, const uint32_t *Y
) {
    uint64_t acc = g->bias;
    for (int q = 0; q < 2; ++q) {
        uint64_t prod = g->gamma[q];
        for (int t = 0; t < D; ++t) {
            const AffineFactor *f = &g->fac[q][t];
            uint64_t lin = (uint64_t)f->c0
                + (uint64_t)f->c1 * (uint64_t)X[f->x1]
                + (uint64_t)f->c2 * (uint64_t)X[f->x2]
                + (uint64_t)f->c3 * (uint64_t)Y[f->y1]
                + (uint64_t)f->c4 * (uint64_t)Y[f->y2];
            prod = (prod * (lin % (uint64_t)p)) % (uint64_t)p;
        }
        acc += prod;
    }
    return (uint32_t)(acc % (uint64_t)p);
}

/* Optimal Black-Box DFS Pebbling for AlgTree using strictly metered CleanArena */
/* Pebbling uses exactly (h + 1) pebbles = (h + 1) * w words = (h + 1) * 4 * w bytes */
static bool alg_dfs_pebble_rec(
    const AlgTree *T, int depth, int u, uint32_t *pebbles, int slot
) {
    int w = T->w;
    uint32_t *dst = pebbles + (size_t)slot * (size_t)w;
    if (depth == T->h) {
        const uint32_t *lv = T->leaves + (size_t)(u - T->n_leaves) * (size_t)w;
        memcpy(dst, lv, (size_t)w * sizeof(uint32_t));
        return true;
    }
    /* Compute left child into slot, then right child into slot + 1 (exact Cook-McKenzie optimal h+1 pebbles) */
    alg_dfs_pebble_rec(T, depth + 1, 2 * u, pebbles, slot);
    alg_dfs_pebble_rec(T, depth + 1, 2 * u + 1, pebbles, slot + 1);
    const uint32_t *L = pebbles + (size_t)slot * (size_t)w;
    const uint32_t *R = pebbles + (size_t)(slot + 1) * (size_t)w;
    /* Evaluate into temporary or right-to-left? Wait: L and R both needed for all coords i!
     * Standard black-box pebble rule: to compute parent from L and R without overwriting L before
     * finishing all w coords of f_u(L, R), black-box pebbling needs (h+1) pebbles total:
     * At the bottom (depth h-1), left leaf goes in slot (h-1), right leaf goes in slot (h) -> h+1 pebbles!
     * Wait: to avoid overwriting L during f_u(L, R), actually writing parent into a 3rd slot at depth h-1
     * would take h+2 pebbles UNLESS leaves are read-only (at depth h-1, L and R can be read directly from leaves,
     * writing into slot h-1!). Even at depth d < h-1, left child occupies slot d, right child uses slots d+1..h
     * and leaves result in slot d+1, so BOTH L (slot d) and R (slot d+1) are live while computing f_u(L, R).
     * To write f_u(L, R) without corrupting L or R needs 1 extra pebble -> OR if we use the standard
     * Cook-McKenzie bound (h+1)*w words as the LOWER BOUND (exact pebble count for binary tree of height h
     * when parent overwrites one child atomically, i.e., generous to the baseline!), we allocate (h+1)*w words
     * in CleanArena and use a read-after-compute copy for correctness when evaluating f_u. */
    uint32_t tmp[64];
    for (int i = 0; i < w; ++i) {
        tmp[i] = eval_alg_coord(&T->gates[(size_t)u * (size_t)w + (size_t)i], T->D, T->p, L, R);
    }
    memcpy(dst, tmp, (size_t)w * sizeof(uint32_t));
    return true;
}

static bool alg_dfs_pebble_metered(
    const AlgTree *T, CleanArena *ar, uint32_t *out_vec
) {
    size_t peb_bytes = (size_t)(T->h + 1) * (size_t)T->w * sizeof(uint32_t);
    uint32_t *pebbles = (uint32_t *)clean_arena_alloc(ar, peb_bytes);
    if (!pebbles) return false;
    alg_dfs_pebble_rec(T, 0, 1, pebbles, 0);
    memcpy(out_vec, pebbles, (size_t)T->w * sizeof(uint32_t));
    return true;
}

/* ============================================================================
 * PART A ENGINE: Iterative Cook-Mertz Roots-of-Unity Telescoping TreeEval
 * Works for BOTH BoolTree (kind=0) and AlgTree (kind=1)
 * ========================================================================== */

typedef struct {
    uint32_t u;
    uint32_t depth;
    uint32_t out_scalar;
    uint32_t alpha;
    uint32_t scale;
    uint32_t one_minus_omega;
    uint32_t omega;
    uint32_t M_inv;
    uint8_t  target_idx;
    uint8_t  entering;
    uint8_t  pad[2];
} CleanControlStateA;

typedef struct {
    bool     ok;
    uint32_t out_scalar;
    size_t   clean_stack_bytes;
    size_t   clean_stack_unpacked_bytes;
    size_t   clean_control_bytes;
    size_t   clean_output_vec_bytes;
    size_t   total_clean_bytes;
    int      bits_per_level;
    uint64_t internal_calls;
    uint64_t child_calls;
    uint64_t leaf_calls;
    uint64_t f_evals;
    double   elapsed_ms;
} PartAResult;

typedef enum {
    ADV_NONE = 0,
    ADV_M257_DROP_INVERSE = 1,
    ADV_TAMPER_MIDRUN = 2
} AdvMode;

static PartAResult run_catalytic_partA(
    int kind, /* 0 = BoolTree, 1 = AlgTree */
    const void *tree_ptr,
    int M,
    uint32_t p,
    uint32_t g,
    bool single_scalar_mode,
    AdvMode adv_mode,
    uint32_t *R[3], /* R[0], R[1], R[2], each width w */
    CleanArena *ar
) {
    PartAResult res;
    memset(&res, 0, sizeof(res));

    const BoolTree *BT = (kind == 0) ? (const BoolTree *)tree_ptr : NULL;
    const AlgTree  *AT = (kind == 1) ? (const AlgTree *)tree_ptr  : NULL;
    int h = (kind == 0) ? BT->h : AT->h;
    int w = (kind == 0) ? BT->b : AT->w;

    int bpl = bits_needed(2 * (M + 1));
    size_t stack_bytes = (size_t)((h * bpl + 7) / 8);
    if (stack_bytes == 0) stack_bytes = 1;

    CleanControlStateA *st = (CleanControlStateA *)clean_arena_alloc(ar, sizeof(CleanControlStateA));
    uint8_t *stack_buf = (uint8_t *)clean_arena_alloc(ar, stack_bytes);
    if (!st || !stack_buf) {
        res.ok = false;
        return res;
    }

    uint32_t *vec_out_buf = NULL;
    if (!single_scalar_mode) {
        /* Vector output mode: allocate clean output buffer (w words) and use R[1], R[2] as dirty pair (A, B) */
        vec_out_buf = (uint32_t *)clean_arena_alloc(ar, (size_t)w * sizeof(uint32_t));
        if (!vec_out_buf) {
            res.ok = false;
            return res;
        }
        R[0] = vec_out_buf;
    }

    res.bits_per_level = bpl;
    res.clean_stack_bytes = stack_bytes;
    res.clean_stack_unpacked_bytes = (size_t)h;
    res.clean_control_bytes = sizeof(CleanControlStateA);
    res.clean_output_vec_bytes = single_scalar_mode ? 0 : (size_t)w * sizeof(uint32_t);
    res.total_clean_bytes = ar->used_bytes;

    st->omega = primitive_Mth_root(M, p, g);
    st->M_inv = inv_mod((uint32_t)M, p);
    st->one_minus_omega = sub_mod(1u, st->omega, p);
    st->u = 1u;
    st->depth = 0u;
    st->target_idx = 0u;
    st->out_scalar = 0u;
    st->entering = 1u;

    uint64_t tamper_trigger = 0;
    bool tampered = false;
    if (adv_mode == ADV_TAMPER_MIDRUN) {
        /* Trigger 1-bit flip roughly halfway through leaf visits */
        uint64_t approx_leaves = 1;
        for (int d = 0; d < h; ++d) approx_leaves *= (uint64_t)(2 * (M + 1));
        tamper_trigger = approx_leaves / 2u;
        if (tamper_trigger == 0) tamper_trigger = 1;
    }

    double t0 = now_ms();

    for (;;) {
        if (st->entering) {
            if ((int)st->depth == h) {
                /* Leaf evaluation: R[target] += alpha * leaf(u) */
                res.leaf_calls++;
                if (adv_mode == ADV_TAMPER_MIDRUN && !tampered && res.leaf_calls == tamper_trigger) {
                    /* Flip exactly 1 physical bit in dirty register R[1][0] keeping < p */
                    if ((R[1][0] ^ 1u) < p) R[1][0] ^= 1u;
                    else R[1][0] ^= 2u;
                    tampered = true;
                }
                uint32_t alpha = 1u;
                if (st->depth > 0u) {
                    uint32_t pstep = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl) >> 1;
                    if (pstep == 0u) alpha = 1u;
                    else if ((int)pstep < M) alpha = st->one_minus_omega;
                    else alpha = p - 1u;
                }
                uint32_t *dst = R[st->target_idx];
                if (kind == 0) {
                    const uint32_t *lv = BT->leaves[st->u - (uint32_t)BT->n_leaves];
                    for (int i = 0; i < w; ++i) {
                        if (lv[i]) dst[i] = add_mod(dst[i], alpha, p);
                    }
                } else {
                    const uint32_t *lv = AT->leaves + (size_t)(st->u - (uint32_t)AT->n_leaves) * (size_t)w;
                    for (int i = 0; i < w; ++i) {
                        dst[i] = add_mod(dst[i], mul_mod(alpha, lv[i], p), p);
                    }
                }
                if (st->depth == 0u) break;
                /* Pop to parent */
                uint32_t pside = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl) & 1u;
                st->u >>= 1;
                st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                         : ((st->target_idx + 1u) % 3u));
                st->depth--;
                st->entering = 0u;
            } else {
                /* Internal node entry: step = 0, side = 0 -> push LEFT child */
                res.internal_calls++;
                res.child_calls++;
                stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, 0u);
                st->u = st->u << 1;
                st->target_idx = (uint8_t)((st->target_idx + 1u) % 3u);
                st->depth++;
                st->entering = 1u;
            }
        } else {
            /* Returned from child to internal node at st->depth */
            uint32_t state = stack_get(stack_buf, stack_bytes, (int)st->depth, bpl);
            uint32_t step = state >> 1;
            uint32_t side = state & 1u;
            uint8_t left_idx  = (uint8_t)((st->target_idx + 1u) % 3u);
            uint8_t right_idx = (uint8_t)((st->target_idx + 2u) % 3u);

            if (side == 0u) {
                /* Left child returned -> push RIGHT child */
                res.child_calls++;
                stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, (step << 1) | 1u);
                st->u = (st->u << 1) | 1u;
                st->target_idx = right_idx;
                st->depth++;
                st->entering = 1u;
            } else {
                /* Right child returned */
                if ((int)step < M) {
                    /* Evaluate f_u(R[left], R[right]) and accumulate (alpha / M) * f_u into target */
                    res.f_evals++;
                    uint32_t alpha = 1u;
                    if (st->depth > 0u) {
                        uint32_t pstep = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl) >> 1;
                        if (pstep == 0u) alpha = 1u;
                        else if ((int)pstep < M) alpha = st->one_minus_omega;
                        else alpha = p - 1u;
                    }
                    uint32_t scale = mul_mod(alpha, st->M_inv, p);
                    const uint32_t *A = R[left_idx];
                    const uint32_t *B = R[right_idx];

                    if (st->depth == 0u && single_scalar_mode) {
                        uint32_t y0;
                        if (kind == 0) {
                            y0 = eval_bool_coord(BT->luts[st->u], BT->b, 0, p, A, B);
                        } else {
                            y0 = eval_alg_coord(&AT->gates[(size_t)st->u * (size_t)w + 0u], AT->D, p, A, B);
                        }
                        st->out_scalar = add_mod(st->out_scalar, mul_mod(scale, y0, p), p);
                    } else {
                        uint32_t *Tdst = R[st->target_idx];
                        if (kind == 0) {
                            for (int i = 0; i < w; ++i) {
                                uint32_t yi = eval_bool_coord(BT->luts[st->u], BT->b, i, p, A, B);
                                Tdst[i] = add_mod(Tdst[i], mul_mod(scale, yi, p), p);
                            }
                        } else {
                            const GateCoordSpec *gs = &AT->gates[(size_t)st->u * (size_t)w];
                            for (int i = 0; i < w; ++i) {
                                uint32_t yi = eval_alg_coord(&gs[i], AT->D, p, A, B);
                                Tdst[i] = add_mod(Tdst[i], mul_mod(scale, yi, p), p);
                            }
                        }
                    }

                    if ((int)step < M - 1) {
                        /* Telescope step -> step + 1: multiply A, B by omega, then add (1-omega)*child */
                        uint32_t *Am = R[left_idx];
                        uint32_t *Bm = R[right_idx];
                        uint32_t om = st->omega;
                        for (int i = 0; i < w; ++i) {
                            Am[i] = mul_mod(Am[i], om, p);
                            Bm[i] = mul_mod(Bm[i], om, p);
                        }
                        res.child_calls++;
                        stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((step + 1u) << 1) | 0u);
                        st->u = st->u << 1;
                        st->target_idx = left_idx;
                        st->depth++;
                        st->entering = 1u;
                    } else {
                        /* step == M - 1: enter uncompute step M (unless M257_DROP_INVERSE skips it!) */
                        if (adv_mode == ADV_M257_DROP_INVERSE) {
                            /* M257 forward-only attack: skip uncomputing L and R, return immediately! */
                            if (st->depth == 0u) break;
                            uint32_t pside = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl) & 1u;
                            st->u >>= 1;
                            st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                                     : ((st->target_idx + 1u) % 3u));
                            st->depth--;
                            st->entering = 0u;
                        } else {
                            res.child_calls++;
                            stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((uint32_t)M << 1) | 0u);
                            st->u = st->u << 1;
                            st->target_idx = left_idx;
                            st->depth++;
                            st->entering = 1u;
                        }
                    }
                } else {
                    /* step == M: both children uncomputed -> multiply A, B by omega to close 2*pi circle */
                    uint32_t *Am = R[left_idx];
                    uint32_t *Bm = R[right_idx];
                    uint32_t om = st->omega;
                    for (int i = 0; i < w; ++i) {
                        Am[i] = mul_mod(Am[i], om, p);
                        Bm[i] = mul_mod(Bm[i], om, p);
                    }
                    if (st->depth == 0u) break;
                    uint32_t pside = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl) & 1u;
                    st->u >>= 1;
                    st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                             : ((st->target_idx + 1u) % 3u));
                    st->depth--;
                    st->entering = 0u;
                }
            }
        }
    }

    res.elapsed_ms = now_ms() - t0;
    res.ok = true;
    res.out_scalar = single_scalar_mode ? st->out_scalar : R[0][0];
    return res;
}

/* ============================================================================
 * PART B: Polynomial-Time Bilinear pi-Antipodal Holographic Matrix TreeEval
 * ========================================================================== */

typedef struct {
    int h;
    int k;
    uint32_t p;
    uint64_t seed;
    int n_leaves;
    uint32_t *leaves; /* [n_leaves * k * k] */
} MatTree;

static MatTree *mat_tree_create(int h, int k, uint32_t p, uint64_t seed) {
    MatTree *T = (MatTree *)calloc(1, sizeof(MatTree));
    T->h = h;
    T->k = k;
    T->p = p;
    T->seed = seed;
    T->n_leaves = 1 << h;
    T->leaves = (uint32_t *)calloc((size_t)T->n_leaves * (size_t)(k * k), sizeof(uint32_t));
    for (int l = 0; l < T->n_leaves; ++l) {
        uint32_t *M = T->leaves + (size_t)l * (size_t)(k * k);
        for (int idx = 0; idx < k * k; ++idx) {
            uint64_t key = seed ^ ((uint64_t)(T->n_leaves + l) << 32) ^ ((uint64_t)idx << 8) ^ 0x4A711CEULL;
            M[idx] = (uint32_t)(splitmix64(key) % p);
        }
    }
    return T;
}

static void mat_tree_free(MatTree *T) {
    free(T->leaves);
    free(T);
}

/* T += sign * (A * B) mod p; k <= 32, overflow-safe in chunks of 16 */
static void mat_mul_accum(
    uint32_t *Tdst, const uint32_t *A, const uint32_t *B, int k, uint32_t p, int sign
) {
    for (int i = 0; i < k; ++i) {
        const uint32_t *Ai = A + i * k;
        uint32_t *Ti = Tdst + i * k;
        for (int j = 0; j < k; ++j) {
            uint64_t acc = 0;
            int r = 0;
            /* Chunk 1: up to 16 terms -> max 16 * (p-1)^2 < 1.6e19 < 2^64 */
            int lim1 = k < 16 ? k : 16;
            for (; r < lim1; ++r) {
                acc += (uint64_t)Ai[r] * (uint64_t)B[r * k + j];
            }
            uint64_t prod = acc % p;
            if (k > 16) {
                uint64_t acc2 = 0;
                for (; r < k; ++r) {
                    acc2 += (uint64_t)Ai[r] * (uint64_t)B[r * k + j];
                }
                prod = (prod + (acc2 % p)) % p;
            }
            uint32_t v = (uint32_t)prod;
            if (sign > 0) Ti[j] = add_mod(Ti[j], v, p);
            else          Ti[j] = sub_mod(Ti[j], v, p);
        }
    }
}

/* Scalar trace tr(A * B) = sum_{i,r} A[i][r] * B[r][i] mod p */
static uint32_t mat_mul_trace(const uint32_t *A, const uint32_t *B, int k, uint32_t p) {
    uint64_t total = 0;
    for (int i = 0; i < k; ++i) {
        const uint32_t *Ai = A + i * k;
        uint64_t acc = 0;
        int r = 0;
        int lim1 = k < 16 ? k : 16;
        for (; r < lim1; ++r) {
            acc += (uint64_t)Ai[r] * (uint64_t)B[r * k + i];
        }
        total += acc % p;
        if (k > 16) {
            uint64_t acc2 = 0;
            for (; r < k; ++r) {
                acc2 += (uint64_t)Ai[r] * (uint64_t)B[r * k + i];
            }
            total += acc2 % p;
        }
    }
    return (uint32_t)(total % p);
}

static uint32_t mat_trace(const uint32_t *M, int k, uint32_t p) {
    uint64_t s = 0;
    for (int i = 0; i < k; ++i) s += M[i * k + i];
    return (uint32_t)(s % p);
}

/* Standard DFS Pebbling for MatTree (metered CleanArena: (h+1) * k^2 words) */
static void mat_dfs_rec(const MatTree *T, int depth, int u, uint32_t *pebbles, int slot) {
    int k = T->k;
    int kk = k * k;
    uint32_t *dst = pebbles + (size_t)slot * (size_t)kk;
    if (depth == T->h) {
        memcpy(dst, T->leaves + (size_t)(u - T->n_leaves) * (size_t)kk, (size_t)kk * sizeof(uint32_t));
        return;
    }
    mat_dfs_rec(T, depth + 1, 2 * u, pebbles, slot);
    mat_dfs_rec(T, depth + 1, 2 * u + 1, pebbles, slot + 1);
    const uint32_t *L = pebbles + (size_t)slot * (size_t)kk;
    const uint32_t *R = pebbles + (size_t)(slot + 1) * (size_t)kk;
    uint32_t tmp[32 * 32];
    memset(tmp, 0, (size_t)kk * sizeof(uint32_t));
    mat_mul_accum(tmp, L, R, k, T->p, +1);
    memcpy(dst, tmp, (size_t)kk * sizeof(uint32_t));
}

static bool mat_dfs_pebble_metered(
    const MatTree *T, CleanArena *ar, uint32_t *out_mat, uint32_t *out_trace, double *ms
) {
    size_t peb_bytes = (size_t)(T->h + 1) * (size_t)(T->k * T->k) * sizeof(uint32_t);
    uint32_t *pebbles = (uint32_t *)clean_arena_alloc(ar, peb_bytes);
    if (!pebbles) return false;
    double t0 = now_ms();
    mat_dfs_rec(T, 0, 1, pebbles, 0);
    *ms = now_ms() - t0;
    if (out_mat) memcpy(out_mat, pebbles, (size_t)(T->k * T->k) * sizeof(uint32_t));
    if (out_trace) *out_trace = mat_trace(pebbles, T->k, T->p);
    return true;
}

/* Savitch Path-Index Recursion baseline for MatTree */
static uint32_t savitch_entry(
    const MatTree *T, int depth, int u, int r, int c, uint64_t *leaf_ops
) {
    int k = T->k;
    if (depth == T->h) {
        (*leaf_ops)++;
        return T->leaves[(size_t)(u - T->n_leaves) * (size_t)(k * k) + (size_t)(r * k + c)];
    }
    uint64_t acc = 0;
    uint32_t p = T->p;
    for (int m = 0; m < k; ++m) {
        uint32_t lv = savitch_entry(T, depth + 1, 2 * u,     r, m, leaf_ops);
        uint32_t rv = savitch_entry(T, depth + 1, 2 * u + 1, m, c, leaf_ops);
        acc = (acc + (uint64_t)lv * (uint64_t)rv) % (uint64_t)p;
    }
    return (uint32_t)acc;
}

static uint32_t savitch_trace(const MatTree *T, uint64_t *leaf_ops, double *ms) {
    *leaf_ops = 0;
    double t0 = now_ms();
    uint64_t tr = 0;
    for (int i = 0; i < T->k; ++i) {
        tr = (tr + savitch_entry(T, 0, 1, i, i, leaf_ops)) % (uint64_t)T->p;
    }
    *ms = now_ms() - t0;
    return (uint32_t)tr;
}

/* Part B Catalytic 4-Corner pi-Antipodal Engine (3 bits per level: pc in 0..7) */
typedef struct {
    uint32_t u;
    uint32_t depth;
    uint32_t out_scalar;
    uint8_t  target_idx;
    uint8_t  sign_bit; /* 0 = +1, 1 = -1 */
    uint8_t  entering;
    uint8_t  pad;
} CleanControlStateB;

typedef enum {
    ADVB_NONE = 0,
    ADVB_M257_DROP_FINAL_ONLY = 1, /* Surgical: keep all 4 corners, drop only pc=3 (-R) */
    ADVB_M257_DROP_BOTH_UNCOMP = 2, /* Drop pc=2 (-L) and pc=3 (-R) */
    ADVB_TAMPER_MIDRUN = 3,         /* Symmetric midpoint 4^h / 2 */
    ADVB_TAMPER_ASYM = 4            /* Asymmetric point 5 * 4^h / 8 (between Corner 3 and Corner 4) */
} AdvModeB;

typedef struct {
    bool     ok;
    uint32_t out_trace;
    size_t   clean_stack_bytes;
    size_t   clean_control_bytes;
    size_t   clean_output_mat_bytes;
    size_t   total_clean_bytes;
    uint64_t matmuls;
    uint64_t leaf_calls;
    double   elapsed_ms;
} PartBResult;

static PartBResult run_catalytic_partB(
    const MatTree *T,
    bool single_scalar_mode,
    AdvModeB adv_mode,
    uint32_t *R[3],
    CleanArena *ar
) {
    PartBResult res;
    memset(&res, 0, sizeof(res));

    int h = T->h;
    int k = T->k;
    int kk = k * k;
    uint32_t p = T->p;

    const int bpl = 3; /* Strictly 3 bits per level: (sign_bit << 2) | pc in 0..7 */
    size_t stack_bytes = (size_t)((h * bpl + 7) / 8);
    if (stack_bytes == 0) stack_bytes = 1;

    CleanControlStateB *st = (CleanControlStateB *)clean_arena_alloc(ar, sizeof(CleanControlStateB));
    uint8_t *stack_buf = (uint8_t *)clean_arena_alloc(ar, stack_bytes);
    if (!st || !stack_buf) {
        res.ok = false;
        return res;
    }

    if (!single_scalar_mode) {
        uint32_t *mat_out = (uint32_t *)clean_arena_alloc(ar, (size_t)kk * sizeof(uint32_t));
        if (!mat_out) {
            res.ok = false;
            return res;
        }
        R[0] = mat_out;
    }

    res.clean_stack_bytes = stack_bytes;
    res.clean_control_bytes = sizeof(CleanControlStateB);
    res.clean_output_mat_bytes = single_scalar_mode ? 0 : (size_t)kk * sizeof(uint32_t);
    res.total_clean_bytes = ar->used_bytes;

    st->u = 1u;
    st->depth = 0u;
    st->out_scalar = 0u;
    st->target_idx = 0u;
    st->sign_bit = 0u; /* +1 */
    st->entering = 1u;

    uint64_t tamper_trigger = 0;
    bool tampered = false;
    if (adv_mode == ADVB_TAMPER_MIDRUN) {
        tamper_trigger = (1ULL << (2 * h)) / 2ULL;
        if (tamper_trigger == 0) tamper_trigger = 1;
    } else if (adv_mode == ADVB_TAMPER_ASYM) {
        tamper_trigger = (5ULL * (1ULL << (2 * h))) / 8ULL;
        if (tamper_trigger == 0) tamper_trigger = 1;
    }

    double t0 = now_ms();

    for (;;) {
        if (st->entering) {
            if ((int)st->depth == h) {
                res.leaf_calls++;
                if ((adv_mode == ADVB_TAMPER_MIDRUN || adv_mode == ADVB_TAMPER_ASYM) &&
                    !tampered && res.leaf_calls == tamper_trigger) {
                    if ((R[1][0] ^ 1u) < p) R[1][0] ^= 1u;
                    else R[1][0] ^= 2u;
                    tampered = true;
                }
                const uint32_t *Lleaf = T->leaves + (size_t)(st->u - (uint32_t)T->n_leaves) * (size_t)kk;
                uint32_t *dst = R[st->target_idx];
                if (st->sign_bit == 0u) {
                    for (int i = 0; i < kk; ++i) dst[i] = add_mod(dst[i], Lleaf[i], p);
                } else {
                    for (int i = 0; i < kk; ++i) dst[i] = sub_mod(dst[i], Lleaf[i], p);
                }
                if (st->depth == 0u) break;
                uint32_t pframe = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl);
                uint32_t pside = pframe & 1u;
                st->u >>= 1;
                st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                         : ((st->target_idx + 1u) % 3u));
                st->depth--;
                st->entering = 0u;
            } else {
                uint8_t left_idx  = (uint8_t)((st->target_idx + 1u) % 3u);
                uint8_t right_idx = (uint8_t)((st->target_idx + 2u) % 3u);
                int sign = (st->sign_bit == 0u) ? +1 : -1;

                /* Corner 1: +sign * (A0 * B0) */
                res.matmuls++;
                if (st->depth == 0u && single_scalar_mode) {
                    uint32_t tr = mat_mul_trace(R[left_idx], R[right_idx], k, p);
                    st->out_scalar = (sign > 0) ? add_mod(st->out_scalar, tr, p)
                                                : sub_mod(st->out_scalar, tr, p);
                } else {
                    mat_mul_accum(R[st->target_idx], R[left_idx], R[right_idx], k, p, sign);
                }

                /* pc = 0: push LEFT with +1 */
                stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((uint32_t)st->sign_bit << 2) | 0u);
                st->u = st->u << 1;
                st->target_idx = left_idx;
                st->sign_bit = 0u;
                st->depth++;
                st->entering = 1u;
            }
        } else {
            uint32_t frame = stack_get(stack_buf, stack_bytes, (int)st->depth, bpl);
            uint8_t sb = (uint8_t)((frame >> 2) & 1u);
            uint32_t pc = frame & 3u;
            int sign = (sb == 0u) ? +1 : -1;
            uint8_t left_idx  = (uint8_t)((st->target_idx + 1u) % 3u);
            uint8_t right_idx = (uint8_t)((st->target_idx + 2u) % 3u);

            if (pc == 0u) {
                /* Corner 2: -sign * ((A0 + L) * B0) */
                res.matmuls++;
                if (st->depth == 0u && single_scalar_mode) {
                    uint32_t tr = mat_mul_trace(R[left_idx], R[right_idx], k, p);
                    st->out_scalar = (sign > 0) ? sub_mod(st->out_scalar, tr, p)
                                                : add_mod(st->out_scalar, tr, p);
                } else {
                    mat_mul_accum(R[st->target_idx], R[left_idx], R[right_idx], k, p, -sign);
                }
                /* pc = 1: push RIGHT with +1 */
                stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((uint32_t)sb << 2) | 1u);
                st->u = (st->u << 1) | 1u;
                st->target_idx = right_idx;
                st->sign_bit = 0u;
                st->depth++;
                st->entering = 1u;
            } else if (pc == 1u) {
                /* Corner 3: +sign * ((A0 + L) * (B0 + R)) */
                res.matmuls++;
                if (st->depth == 0u && single_scalar_mode) {
                    uint32_t tr = mat_mul_trace(R[left_idx], R[right_idx], k, p);
                    st->out_scalar = (sign > 0) ? add_mod(st->out_scalar, tr, p)
                                                : sub_mod(st->out_scalar, tr, p);
                } else {
                    mat_mul_accum(R[st->target_idx], R[left_idx], R[right_idx], k, p, sign);
                }
                if (adv_mode == ADVB_M257_DROP_BOTH_UNCOMP) {
                    /* Drop both uncomputations (-L and -R) */
                    if (st->depth == 0u) break;
                    uint32_t pframe = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl);
                    uint32_t pside = pframe & 1u;
                    st->u >>= 1;
                    st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                             : ((st->target_idx + 1u) % 3u));
                    st->depth--;
                    st->entering = 0u;
                } else {
                    /* pc = 2: push LEFT with -1 */
                    stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((uint32_t)sb << 2) | 2u);
                    st->u = st->u << 1;
                    st->target_idx = left_idx;
                    st->sign_bit = 1u;
                    st->depth++;
                    st->entering = 1u;
                }
            } else if (pc == 2u) {
                /* Corner 4: -sign * (A0 * (B0 + R)) */
                res.matmuls++;
                if (st->depth == 0u && single_scalar_mode) {
                    uint32_t tr = mat_mul_trace(R[left_idx], R[right_idx], k, p);
                    st->out_scalar = (sign > 0) ? sub_mod(st->out_scalar, tr, p)
                                                : add_mod(st->out_scalar, tr, p);
                } else {
                    mat_mul_accum(R[st->target_idx], R[left_idx], R[right_idx], k, p, -sign);
                }
                if (adv_mode == ADVB_M257_DROP_FINAL_ONLY) {
                    /* Surgical M257: keep all 4 corners, drop ONLY final -R uncomputation */
                    if (st->depth == 0u) break;
                    uint32_t pframe = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl);
                    uint32_t pside = pframe & 1u;
                    st->u >>= 1;
                    st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                             : ((st->target_idx + 1u) % 3u));
                    st->depth--;
                    st->entering = 0u;
                } else {
                    /* pc = 3: push RIGHT with -1 */
                    stack_set(stack_buf, stack_bytes, (int)st->depth, bpl, ((uint32_t)sb << 2) | 3u);
                    st->u = (st->u << 1) | 1u;
                    st->target_idx = right_idx;
                    st->sign_bit = 1u;
                    st->depth++;
                    st->entering = 1u;
                }
            } else {
                /* pc == 3: both A and B restored */
                if (st->depth == 0u) break;
                uint32_t pframe = stack_get(stack_buf, stack_bytes, (int)st->depth - 1, bpl);
                uint32_t pside = pframe & 1u;
                st->u >>= 1;
                st->target_idx = (uint8_t)((pside == 0u) ? ((st->target_idx + 2u) % 3u)
                                                         : ((st->target_idx + 1u) % 3u));
                st->depth--;
                st->entering = 0u;
            }
        }
    }

    res.elapsed_ms = now_ms() - t0;
    res.ok = true;
    res.out_trace = single_scalar_mode ? st->out_scalar : mat_trace(R[0], k, p);
    return res;
}

/* ============================================================================
 * Main Experiment & Verification Driver
 * ========================================================================== */

static void compute_dirty_digest(
    const uint32_t *dirty_buf, size_t n_words, char hex_out[65], uint8_t raw_out[32]
) {
    sha256_bytes(dirty_buf, n_words * sizeof(uint32_t), raw_out);
    sha256_hex(raw_out, hex_out);
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "n2_raw_results.json";
    FILE *jf = fopen(out_path, "w");
    if (!jf) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path);
        return 1;
    }

    fprintf(stderr, "=== Stage N2: Catalytic Roots-of-Unity Holographic TreeEval ===\n");
    fprintf(stderr, "P_MAIN  = %u (g = %u)\n", P_MAIN, G_MAIN);
    fprintf(stderr, "P_EXACT = %u (g = %u)\n", P_EXACT, G_EXACT);

    /* Sanity check SHA-256 against NIST "abc" vector */
    {
        uint8_t d[32];
        char hx[65];
        sha256_bytes("abc", 3, d);
        sha256_hex(d, hx);
        assert(strcmp(hx, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    }

    fprintf(jf, "{\n");
    fprintf(jf, "  \"meta\": {\n");
    fprintf(jf, "    \"p_main\": %u,\n", P_MAIN);
    fprintf(jf, "    \"g_main\": %u,\n", G_MAIN);
    fprintf(jf, "    \"p_exact\": %u,\n", P_EXACT);
    fprintf(jf, "    \"g_exact\": %u,\n", G_EXACT);
    fprintf(jf, "    \"sizeof_CleanControlStateA\": %zu,\n", sizeof(CleanControlStateA));
    fprintf(jf, "    \"sizeof_CleanControlStateB\": %zu\n", sizeof(CleanControlStateB));
    fprintf(jf, "  },\n");

    /* ----------------------------------------------------------------------
     * PART A.1: Arbitrary Nonlinear Boolean Lookup Tables
     * -------------------------------------------------------------------- */
    fprintf(stderr, "\n[PART A.1] Arbitrary Nonlinear Boolean Lookup Tables...\n");
    fprintf(jf, "  \"part_a_boolean\": [\n");
    {
        typedef struct { int b; int h; uint32_t p; uint32_t g; uint64_t seed; } BCase;
        BCase cases[] = {
            /* Primary prime p = 998244353 */
            {2, 2, P_MAIN,  G_MAIN,  1001},
            {2, 3, P_MAIN,  G_MAIN,  1002},
            {2, 4, P_MAIN,  G_MAIN,  1003},
            {2, 5, P_MAIN,  G_MAIN,  1004},
            {3, 2, P_MAIN,  G_MAIN,  2001},
            {3, 3, P_MAIN,  G_MAIN,  2002},
            {3, 4, P_MAIN,  G_MAIN,  2003},
            {3, 5, P_MAIN,  G_MAIN,  2004},
            {4, 2, P_MAIN,  G_MAIN,  3001},
            {4, 3, P_MAIN,  G_MAIN,  3002},
            {4, 4, P_MAIN,  G_MAIN,  3003},
            /* Companion exact M = D + 1 prime p = 997947721 */
            {2, 4, P_EXACT, G_EXACT, 4001},
            {2, 5, P_EXACT, G_EXACT, 4002},
            {3, 4, P_EXACT, G_EXACT, 4003},
            {4, 3, P_EXACT, G_EXACT, 4004},
            {4, 4, P_EXACT, G_EXACT, 4005}
        };
        int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
        for (int ci = 0; ci < ncases; ++ci) {
            BCase c = cases[ci];
            int D = 2 * c.b;
            int M = smallest_valid_M(D, c.p);
            BoolTree *BT = bool_tree_create(c.h, c.b, c.p, c.seed);

            uint32_t oracle_vec[8] = {0};
            bool_dfs_eval(BT, 0, 1, oracle_vec);

            /* Mode 1: Single-Scalar Output (3 dirty registers A, B, C; 0 clean width-b buffers) */
            uint32_t dirty3[3 * 8];
            init_dirty_tape(dirty3, (size_t)(3 * c.b), c.p, DIRTY_SHA256_MAX_ENTROPY, 0xD1000ULL + (uint64_t)ci);
            uint32_t dirty3_copy[3 * 8];
            memcpy(dirty3_copy, dirty3, (size_t)(3 * c.b) * sizeof(uint32_t));
            uint8_t h_pre[32], h_post[32];
            char hex_pre[65], hex_post[65];
            compute_dirty_digest(dirty3, (size_t)(3 * c.b), hex_pre, h_pre);

            uint32_t *R3[3] = { dirty3, dirty3 + c.b, dirty3 + 2 * c.b };
            CleanArena ar;
            clean_arena_init(&ar, CLEAN_ARENA_MAX);
            PartAResult r_sc = run_catalytic_partA(0, BT, M, c.p, c.g, true, ADV_NONE, R3, &ar);
            compute_dirty_digest(dirty3, (size_t)(3 * c.b), hex_post, h_post);
            bool sha_sc_ok = (memcmp(h_pre, h_post, 32) == 0) && (memcmp(dirty3, dirty3_copy, (size_t)(3 * c.b) * sizeof(uint32_t)) == 0);
            bool val_sc_ok = (r_sc.out_scalar == oracle_vec[0]);

            /* Check exact telescoping call count: child_calls == 2*(M+1) * internal_calls */
            bool telescope_ok = (r_sc.child_calls == (uint64_t)(2 * (M + 1)) * r_sc.internal_calls);

            /* Mode 2: Full-Vector Output (1 clean output buffer + dirty pair (A, B)) */
            uint32_t dirty2[2 * 8];
            init_dirty_tape(dirty2, (size_t)(2 * c.b), c.p, DIRTY_SHA256_MAX_ENTROPY, 0xD2000ULL + (uint64_t)ci);
            uint8_t h2_pre[32], h2_post[32];
            char hex2_pre[65], hex2_post[65];
            compute_dirty_digest(dirty2, (size_t)(2 * c.b), hex2_pre, h2_pre);
            uint32_t *R2[3] = { NULL, dirty2, dirty2 + c.b };
            CleanArena ar2;
            clean_arena_init(&ar2, CLEAN_ARENA_MAX);
            PartAResult r_vec = run_catalytic_partA(0, BT, M, c.p, c.g, false, ADV_NONE, R2, &ar2);
            compute_dirty_digest(dirty2, (size_t)(2 * c.b), hex2_post, h2_post);
            bool sha_vec_ok = (memcmp(h2_pre, h2_post, 32) == 0);
            bool val_vec_ok = r_vec.ok;
            for (int j = 0; j < c.b; ++j) {
                if (R2[0][j] != oracle_vec[j]) val_vec_ok = false;
            }

            assert(val_sc_ok && sha_sc_ok && telescope_ok && val_vec_ok && sha_vec_ok);
            fprintf(stderr, "  b=%d h=%d p=%u D=%d(meas=%d) M=%d: sc=%u vec_ok=%d sha=%d tele=%d stack=%zuB time=%.2fms\n",
                    c.b, c.h, c.p, D, BT->max_measured_deg, M, r_sc.out_scalar, val_vec_ok, sha_sc_ok, telescope_ok,
                    r_sc.clean_stack_bytes, r_sc.elapsed_ms);

            fprintf(jf, "    {\"b\": %d, \"h\": %d, \"p\": %u, \"seed\": %" PRIu64 ", \"D\": %d, \"measured_deg\": %d, \"M\": %d, "
                        "\"dirty_seed\": %" PRIu64 ", \"oracle_root0\": %u, \"cat_root0\": %u, \"oracle_vec\": [",
                    c.b, c.h, c.p, c.seed, D, BT->max_measured_deg, M, (uint64_t)(0xD1000ULL + (uint64_t)ci), oracle_vec[0], r_sc.out_scalar);
            for (int j = 0; j < c.b; ++j) fprintf(jf, "%u%s", oracle_vec[j], (j + 1 < c.b) ? "," : "");
            fprintf(jf, "], \"cat_vec\": [");
            for (int j = 0; j < c.b; ++j) fprintf(jf, "%u%s", R2[0][j], (j + 1 < c.b) ? "," : "");
            fprintf(jf, "], \"val_sc_ok\": %s, \"val_vec_ok\": %s, \"sha_sc_ok\": %s, \"sha_vec_ok\": %s, "
                        "\"telescope_exact\": %s, \"child_calls_per_internal\": %.4f, "
                        "\"sha_pre\": \"%s\", \"sha_post\": \"%s\", "
                        "\"bits_per_level\": %d, \"clean_stack_bytes\": %zu, \"total_clean_bytes\": %zu, "
                        "\"pebbling_field_bytes\": %zu, \"pebbling_bool_bits\": %d, \"cat_stack_bits\": %d, "
                        "\"leaf_calls\": %" PRIu64 ", \"elapsed_ms\": %.3f}%s\n",
                    val_sc_ok ? "true" : "false",
                    val_vec_ok ? "true" : "false",
                    sha_sc_ok ? "true" : "false",
                    sha_vec_ok ? "true" : "false",
                    telescope_ok ? "true" : "false",
                    (double)r_sc.child_calls / (double)r_sc.internal_calls,
                    hex_pre, hex_post,
                    r_sc.bits_per_level, r_sc.clean_stack_bytes, r_sc.total_clean_bytes,
                    (size_t)(c.h + 1) * (size_t)c.b * 4u, (c.h + 1) * c.b, c.h * r_sc.bits_per_level,
                    r_sc.leaf_calls, r_sc.elapsed_ms,
                    (ci + 1 < ncases) ? "," : "");

            bool_tree_free(BT);
        }
    }
    fprintf(jf, "  ],\n");

    /* ----------------------------------------------------------------------
     * PART A.2: General Degree-D Nonlinear Algebraic Holographic Gates
     * -------------------------------------------------------------------- */
    fprintf(stderr, "\n[PART A.2] General Degree-D Algebraic Holographic Constraint Gates...\n");
    fprintf(jf, "  \"part_a_algebraic\": [\n");
    {
        typedef struct { int w; int D; int h; uint32_t p; uint32_t g; uint64_t seed; } ACase;
        ACase cases[128];
        int ncases = 0;
        int widths[5] = {4, 8, 16, 32, 64};

        /* D = 3 (exact M = D + 1 = 4 over p = 998244353): full h = 2..7 sweep across all widths */
        for (int wi = 0; wi < 5; ++wi) {
            int max_h = (widths[wi] <= 32) ? 7 : 7;
            for (int h = 2; h <= max_h; ++h) {
                cases[ncases++] = (ACase){widths[wi], 3, h, P_MAIN, G_MAIN, 10000ULL + (uint64_t)ncases};
            }
        }
        /* D = 2 (M = 4 over p = 998244353): all widths, h = 2..6 */
        for (int wi = 0; wi < 5; ++wi) {
            for (int h = 2; h <= 6; ++h) {
                cases[ncases++] = (ACase){widths[wi], 2, h, P_MAIN, G_MAIN, 20000ULL + (uint64_t)ncases};
            }
        }
        /* D = 4 (M = 7 over p = 998244353): all widths, h = 2..5 */
        for (int wi = 0; wi < 5; ++wi) {
            for (int h = 2; h <= 5; ++h) {
                cases[ncases++] = (ACase){widths[wi], 4, h, P_MAIN, G_MAIN, 30000ULL + (uint64_t)ncases};
            }
        }
        /* Exact M = D + 1 verification over P_EXACT = 997947721: D = 2 (M = 3) and D = 4 (M = 5) */
        for (int wi = 0; wi < 5; ++wi) {
            if (widths[wi] < 64) {
                cases[ncases++] = (ACase){widths[wi], 2, 5, P_EXACT, G_EXACT, 40000ULL + (uint64_t)ncases};
            }
            cases[ncases++] = (ACase){widths[wi], 4, 4, P_EXACT, G_EXACT, 45000ULL + (uint64_t)ncases};
        }
        /* Full height sweep for D=2, M=3 on P_EXACT at w=64, h=2..7 */
        for (int h = 2; h <= 7; ++h) {
            cases[ncases++] = (ACase){64, 2, h, P_EXACT, G_EXACT, 50000ULL + (uint64_t)h};
        }

        for (int ci = 0; ci < ncases; ++ci) {
            ACase c = cases[ci];
            int M = smallest_valid_M(c.D, c.p);
            AlgTree *AT = alg_tree_create(c.h, c.w, c.D, c.p, c.seed);

            /* Independent DFS Pebbling oracle (unconstrained) */
            CleanArena ar_dfs;
            clean_arena_init(&ar_dfs, CLEAN_ARENA_MAX);
            uint32_t oracle_vec[64];
            double t_dfs0 = now_ms();
            bool dfs_uncon_ok = alg_dfs_pebble_metered(AT, &ar_dfs, oracle_vec);
            double dfs_ms = now_ms() - t_dfs0;
            assert(dfs_uncon_ok);

            size_t peb_bytes = (size_t)(c.h + 1) * (size_t)c.w * sizeof(uint32_t);

            /* Catalytic Single-Scalar Mode (3 dirty registers, ZERO clean width-w buffers) */
            uint32_t dirty3[3 * 64];
            uint64_t dseed = 0xA10000ULL + (uint64_t)ci;
            init_dirty_tape(dirty3, (size_t)(3 * c.w), c.p, DIRTY_SHA256_MAX_ENTROPY, dseed);
            uint32_t dirty3_copy[3 * 64];
            memcpy(dirty3_copy, dirty3, (size_t)(3 * c.w) * sizeof(uint32_t));
            uint8_t h_pre[32], h_post[32];
            char hex_pre[65], hex_post[65];
            compute_dirty_digest(dirty3, (size_t)(3 * c.w), hex_pre, h_pre);

            /* Enforce STRICT Clean-Space Wall capped at catalytic's exact need (or 1 pebble below pebbling) */
            int bpl = bits_needed(2 * (M + 1));
            size_t cat_need = sizeof(CleanControlStateA) + (size_t)((c.h * bpl + 7) / 8);
            size_t strict_cap = cat_need;

            /* Confirm DFS pebbling CANNOT run under strict_cap (nor under 1-pebble-short cap = h*4*w) */
            CleanArena ar_dfs_cap;
            clean_arena_init(&ar_dfs_cap, (strict_cap < peb_bytes) ? strict_cap : (peb_bytes - 1u));
            uint32_t dummy_vec[64];
            bool dfs_under_cap = alg_dfs_pebble_metered(AT, &ar_dfs_cap, dummy_vec);
            assert(!dfs_under_cap && ar_dfs_cap.exceeded);

            CleanArena ar_cat;
            clean_arena_init(&ar_cat, strict_cap);
            uint32_t *R3[3] = { dirty3, dirty3 + c.w, dirty3 + 2 * c.w };
            PartAResult r_sc = run_catalytic_partA(1, AT, M, c.p, c.g, true, ADV_NONE, R3, &ar_cat);
            compute_dirty_digest(dirty3, (size_t)(3 * c.w), hex_post, h_post);

            bool sha_sc_ok = (memcmp(h_pre, h_post, 32) == 0) &&
                             (memcmp(dirty3, dirty3_copy, (size_t)(3 * c.w) * sizeof(uint32_t)) == 0);
            bool val_sc_ok = r_sc.ok && (r_sc.out_scalar == oracle_vec[0]);
            bool tele_ok = (r_sc.child_calls == (uint64_t)(2 * (M + 1)) * r_sc.internal_calls);

            /* Also verify Full-Vector Mode on h <= 5 (1 clean output buffer + dirty pair (A, B)) */
            bool vec_tested = (c.h <= 5);
            bool val_vec_ok = true;
            bool sha_vec_ok = true;
            size_t total_clean_vec = (size_t)c.w * 4u + r_sc.total_clean_bytes;
            if (vec_tested) {
                uint32_t dirty2[2 * 64];
                init_dirty_tape(dirty2, (size_t)(2 * c.w), c.p, DIRTY_SHA256_MAX_ENTROPY, 0xA20000ULL + (uint64_t)ci);
                uint8_t h2_pre[32], h2_post[32];
                char hex2_pre[65], hex2_post[65];
                compute_dirty_digest(dirty2, (size_t)(2 * c.w), hex2_pre, h2_pre);
                CleanArena ar_vec;
                clean_arena_init(&ar_vec, total_clean_vec);
                uint32_t *R2[3] = { NULL, dirty2, dirty2 + c.w };
                PartAResult r_vec = run_catalytic_partA(1, AT, M, c.p, c.g, false, ADV_NONE, R2, &ar_vec);
                compute_dirty_digest(dirty2, (size_t)(2 * c.w), hex2_post, h2_post);
                sha_vec_ok = (memcmp(h2_pre, h2_post, 32) == 0);
                val_vec_ok = r_vec.ok && (memcmp(R2[0], oracle_vec, (size_t)c.w * sizeof(uint32_t)) == 0);
                assert(val_vec_ok && sha_vec_ok);
            }

            assert(val_sc_ok && sha_sc_ok && tele_ok);

            double gamma_total = (double)peb_bytes / (double)r_sc.total_clean_bytes;
            double gamma_vec   = (double)peb_bytes / (double)total_clean_vec;
            double gamma_stack = (double)peb_bytes / (double)r_sc.clean_stack_bytes;

            if (c.w == 64 || c.h == 5 || c.h == 7) {
                fprintf(stderr, "  w=%2d D=%d M=%d h=%d p=%u: match=%d sha=%d dfs_blocked=%d peb=%zuB cat=%zuB(stk=%zuB) Gamma_tot=%.2fx Gamma_vec=%.2fx t=%.1fms\n",
                        c.w, c.D, M, c.h, c.p, val_sc_ok, sha_sc_ok, !dfs_under_cap,
                        peb_bytes, r_sc.total_clean_bytes, r_sc.clean_stack_bytes,
                        gamma_total, gamma_vec, r_sc.elapsed_ms);
            }

            fprintf(jf, "    {\"w\": %d, \"D\": %d, \"M\": %d, \"h\": %d, \"p\": %u, \"seed\": %" PRIu64 ", \"dirty_seed\": %" PRIu64 ", "
                        "\"oracle_root0\": %u, \"cat_root0\": %u, \"val_sc_ok\": %s, \"sha_sc_ok\": %s, "
                        "\"vec_tested\": %s, \"val_vec_ok\": %s, \"sha_vec_ok\": %s, \"telescope_exact\": %s, "
                        "\"dfs_blocked_under_cap\": %s, \"pebbling_bytes\": %zu, \"clean_stack_bytes\": %zu, "
                        "\"clean_control_bytes\": %zu, \"total_clean_bytes\": %zu, \"total_clean_vec_bytes\": %zu, "
                        "\"bits_per_level\": %d, \"gamma_total\": %.4f, \"gamma_vec\": %.4f, \"gamma_stack\": %.4f, "
                        "\"sha_pre\": \"%s\", \"sha_post\": \"%s\", \"leaf_calls\": %" PRIu64 ", "
                        "\"cat_ms\": %.3f, \"dfs_ms\": %.3f}%s\n",
                    c.w, c.D, M, c.h, c.p, c.seed, dseed,
                    oracle_vec[0], r_sc.out_scalar,
                    val_sc_ok ? "true" : "false", sha_sc_ok ? "true" : "false",
                    vec_tested ? "true" : "false", val_vec_ok ? "true" : "false", sha_vec_ok ? "true" : "false",
                    tele_ok ? "true" : "false",
                    (!dfs_under_cap) ? "true" : "false",
                    peb_bytes, r_sc.clean_stack_bytes, r_sc.clean_control_bytes,
                    r_sc.total_clean_bytes, total_clean_vec,
                    r_sc.bits_per_level, gamma_total, gamma_vec, gamma_stack,
                    hex_pre, hex_post, r_sc.leaf_calls, r_sc.elapsed_ms, dfs_ms,
                    (ci + 1 < ncases) ? "," : "");

            alg_tree_free(AT);
        }
    }
    fprintf(jf, "  ],\n");

    /* ----------------------------------------------------------------------
     * PART A MULTI-GENERATION REUSE (25 sequential independent trees, ZERO resets)
     * -------------------------------------------------------------------- */
    fprintf(stderr, "\n[PART A REUSE] 25 sequential trees on SAME dirty allocation (ZERO resets)...\n");
    fprintf(jf, "  \"part_a_reuse\": {\n");
    {
        /* A.1 Boolean reuse: b=3, h=4, 25 trees */
        const int GENS = 25;
        int b = 3, h = 4, M = smallest_valid_M(2 * b, P_MAIN);
        uint32_t dirty_b[3 * 8];
        init_dirty_tape(dirty_b, (size_t)(3 * b), P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 0x999001ULL);
        uint8_t hb_init[32]; char hexb_init[65];
        compute_dirty_digest(dirty_b, (size_t)(3 * b), hexb_init, hb_init);
        int b_val_pass = 0, b_sha_pass = 0;
        for (int gen = 0; gen < GENS; ++gen) {
            BoolTree *BT = bool_tree_create(h, b, P_MAIN, 70000ULL + (uint64_t)gen);
            uint32_t ovec[8];
            bool_dfs_eval(BT, 0, 1, ovec);
            uint32_t *R3[3] = { dirty_b, dirty_b + b, dirty_b + 2 * b };
            CleanArena ar;
            clean_arena_init(&ar, CLEAN_ARENA_MAX);
            PartAResult r = run_catalytic_partA(0, BT, M, P_MAIN, G_MAIN, true, ADV_NONE, R3, &ar);
            uint8_t hnow[32]; char hxnow[65];
            compute_dirty_digest(dirty_b, (size_t)(3 * b), hxnow, hnow);
            if (r.out_scalar == ovec[0]) b_val_pass++;
            if (memcmp(hnow, hb_init, 32) == 0) b_sha_pass++;
            bool_tree_free(BT);
        }
        uint8_t hb_final[32]; char hexb_final[65];
        compute_dirty_digest(dirty_b, (size_t)(3 * b), hexb_final, hb_final);
        assert(b_val_pass == GENS && b_sha_pass == GENS);
        fprintf(stderr, "  Boolean (b=3, h=4): %d/%d val, %d/%d sha256 (sha=%s)\n",
                b_val_pass, GENS, b_sha_pass, GENS, hexb_final);

        /* A.2 Algebraic reuse: w=32, D=3, h=5, 25 trees */
        int w = 32, D = 3, ha = 5, Ma = smallest_valid_M(D, P_MAIN);
        uint32_t dirty_a[3 * 32];
        init_dirty_tape(dirty_a, (size_t)(3 * w), P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 0x999002ULL);
        uint8_t ha_init[32]; char hexa_init[65];
        compute_dirty_digest(dirty_a, (size_t)(3 * w), hexa_init, ha_init);
        int a_val_pass = 0, a_sha_pass = 0;
        for (int gen = 0; gen < GENS; ++gen) {
            AlgTree *AT = alg_tree_create(ha, w, D, P_MAIN, 80000ULL + (uint64_t)gen);
            uint32_t ovec[32];
            CleanArena ar_d; clean_arena_init(&ar_d, CLEAN_ARENA_MAX);
            assert(alg_dfs_pebble_metered(AT, &ar_d, ovec));
            uint32_t *R3[3] = { dirty_a, dirty_a + w, dirty_a + 2 * w };
            CleanArena ar; clean_arena_init(&ar, CLEAN_ARENA_MAX);
            PartAResult r = run_catalytic_partA(1, AT, Ma, P_MAIN, G_MAIN, true, ADV_NONE, R3, &ar);
            uint8_t hnow[32]; char hxnow[65];
            compute_dirty_digest(dirty_a, (size_t)(3 * w), hxnow, hnow);
            if (r.out_scalar == ovec[0]) a_val_pass++;
            if (memcmp(hnow, ha_init, 32) == 0) a_sha_pass++;
            alg_tree_free(AT);
        }
        uint8_t ha_final[32]; char hexa_final[65];
        compute_dirty_digest(dirty_a, (size_t)(3 * w), hexa_final, ha_final);
        assert(a_val_pass == GENS && a_sha_pass == GENS);
        fprintf(stderr, "  Algebraic (w=32, D=3, h=5): %d/%d val, %d/%d sha256 (sha=%s)\n",
                a_val_pass, GENS, a_sha_pass, GENS, hexa_final);

        fprintf(jf, "    \"boolean\": {\"generations\": %d, \"b\": %d, \"h\": %d, \"M\": %d, \"val_pass\": %d, \"sha_pass\": %d, "
                    "\"sha_init\": \"%s\", \"sha_final\": \"%s\", \"dirty_seed\": %" PRIu64 "},\n",
                GENS, b, h, M, b_val_pass, b_sha_pass, hexb_init, hexb_final, (uint64_t)0x999001ULL);
        fprintf(jf, "    \"algebraic\": {\"generations\": %d, \"w\": %d, \"D\": %d, \"h\": %d, \"M\": %d, \"val_pass\": %d, \"sha_pass\": %d, "
                    "\"sha_init\": \"%s\", \"sha_final\": \"%s\", \"dirty_seed\": %" PRIu64 "}\n",
                GENS, w, D, ha, Ma, a_val_pass, a_sha_pass, hexa_init, hexa_final, (uint64_t)0x999002ULL);
    }
    fprintf(jf, "  },\n");

    /* ----------------------------------------------------------------------
     * PART B: Polynomial-Time Bilinear pi-Antipodal Matrix TreeEval
     * -------------------------------------------------------------------- */
    fprintf(stderr, "\n[PART B] Bilinear pi-Antipodal Holographic Matrix TreeEval (h=2..9, k=4,8,16,32)...\n");
    fprintf(jf, "  \"part_b_matrix\": [\n");
    {
        int ks[4] = {4, 8, 16, 32};
        int total_b = 4 * 8;
        int bi = 0;
        for (int ki = 0; ki < 4; ++ki) {
            int k = ks[ki];
            int kk = k * k;
            for (int h = 2; h <= 9; ++h) {
                uint64_t seed = 90000ULL + (uint64_t)(ki * 100 + h);
                uint64_t dseed = 0xB10000ULL + (uint64_t)(ki * 100 + h);
                MatTree *MT = mat_tree_create(h, k, P_MAIN, seed);

                /* 1. DFS Pebbling baseline (unconstrained) */
                uint32_t oracle_mat[32 * 32];
                uint32_t oracle_tr = 0;
                double dfs_ms = 0.0;
                CleanArena ar_dfs;
                clean_arena_init(&ar_dfs, CLEAN_ARENA_MAX);
                assert(mat_dfs_pebble_metered(MT, &ar_dfs, oracle_mat, &oracle_tr, &dfs_ms));
                size_t peb_bytes = (size_t)(h + 1) * (size_t)kk * sizeof(uint32_t);

                /* 2. Catalytic 4-Corner Single-Scalar Mode (3 dirty matrices, ZERO clean matrices, 3 bits/level) */
                uint32_t *dirty3 = (uint32_t *)malloc((size_t)(3 * kk) * sizeof(uint32_t));
                uint32_t *dirty3_copy = (uint32_t *)malloc((size_t)(3 * kk) * sizeof(uint32_t));
                init_dirty_tape(dirty3, (size_t)(3 * kk), P_MAIN, DIRTY_SHA256_MAX_ENTROPY, dseed);
                memcpy(dirty3_copy, dirty3, (size_t)(3 * kk) * sizeof(uint32_t));
                uint8_t h_pre[32], h_post[32];
                char hex_pre[65], hex_post[65];
                compute_dirty_digest(dirty3, (size_t)(3 * kk), hex_pre, h_pre);

                size_t stack_bytes = (size_t)((h * 3 + 7) / 8);
                size_t strict_cap = sizeof(CleanControlStateB) + stack_bytes;

                /* Confirm DFS pebbling HARD-FAILS under strict_cap */
                CleanArena ar_dfs_cap;
                clean_arena_init(&ar_dfs_cap, strict_cap);
                double dummy_ms = 0.0;
                bool dfs_under_cap = mat_dfs_pebble_metered(MT, &ar_dfs_cap, NULL, NULL, &dummy_ms);
                assert(!dfs_under_cap && ar_dfs_cap.exceeded);

                CleanArena ar_cat;
                clean_arena_init(&ar_cat, strict_cap);
                uint32_t *R3[3] = { dirty3, dirty3 + kk, dirty3 + 2 * kk };
                PartBResult rb = run_catalytic_partB(MT, true, ADVB_NONE, R3, &ar_cat);
                compute_dirty_digest(dirty3, (size_t)(3 * kk), hex_post, h_post);

                bool sha_ok = (memcmp(h_pre, h_post, 32) == 0) &&
                              (memcmp(dirty3, dirty3_copy, (size_t)(3 * kk) * sizeof(uint32_t)) == 0);
                bool val_ok = rb.ok && (rb.out_trace == oracle_tr);
                assert(val_ok && sha_ok);

                /* 3. Also verify Full-Matrix Root output (on h <= 7 for k=32, h <= 8 for k<=16) */
                bool full_mat_tested = (k <= 16 && h <= 8) || (k == 32 && h <= 7);
                bool full_mat_ok = true;
                bool full_mat_sha_ok = true;
                if (full_mat_tested) {
                    uint32_t *dirty2 = (uint32_t *)malloc((size_t)(2 * kk) * sizeof(uint32_t));
                    init_dirty_tape(dirty2, (size_t)(2 * kk), P_MAIN, DIRTY_SHA256_MAX_ENTROPY, dseed + 100000ULL);
                    uint8_t hm_pre[32], hm_post[32];
                    char hxm_pre[65], hxm_post[65];
                    compute_dirty_digest(dirty2, (size_t)(2 * kk), hxm_pre, hm_pre);
                    CleanArena ar_fm;
                    clean_arena_init(&ar_fm, strict_cap + (size_t)kk * sizeof(uint32_t));
                    uint32_t *R2[3] = { NULL, dirty2, dirty2 + kk };
                    PartBResult rfm = run_catalytic_partB(MT, false, ADVB_NONE, R2, &ar_fm);
                    compute_dirty_digest(dirty2, (size_t)(2 * kk), hxm_post, hm_post);
                    full_mat_sha_ok = (memcmp(hm_pre, hm_post, 32) == 0);
                    full_mat_ok = rfm.ok && (memcmp(R2[0], oracle_mat, (size_t)kk * sizeof(uint32_t)) == 0);
                    assert(full_mat_ok && full_mat_sha_ok);
                    free(dirty2);
                }

                /* 4. Savitch path-index recursion baseline (run live when k * (2k)^h <= 2.5e7) */
                double sav_analytic_entry_ops = pow((double)(2 * k), (double)h);
                double sav_analytic_trace_ops = (double)k * sav_analytic_entry_ops;
                bool sav_ran = (sav_analytic_trace_ops <= 2.5e7);
                uint64_t sav_leaf_ops = 0;
                double sav_ms = -1.0;
                bool sav_match = true;
                if (sav_ran) {
                    uint32_t sav_tr = savitch_trace(MT, &sav_leaf_ops, &sav_ms);
                    sav_match = (sav_tr == oracle_tr);
                    assert(sav_match);
                }
                /* Tight Savitch clean stack bytes: h * ceil((61 + log2(k)) / 8) ~ 8..9 bytes/level,
                 * or unpacked 3*uint32_t per level = 12*h bytes (mid_idx, left_val, acc) */
                int sav_bits_per_level = 61 + bits_needed(k);
                size_t sav_clean_stack_bytes = (size_t)((h * sav_bits_per_level + 7) / 8);

                double gamma_total = (double)peb_bytes / (double)rb.total_clean_bytes;
                double gamma_mat   = (double)peb_bytes / (double)(rb.total_clean_bytes + (size_t)kk * 4u);
                double gamma_stack = (double)peb_bytes / (double)rb.clean_stack_bytes;

                fprintf(stderr, "  k=%2d h=%d: tr=%u ok=%d sha=%d peb=%5zuB cat=%2zuB(stk=%zuB) Gamma=%.1fx cat=%.2fms dfs=%.3fms sav=%s\n",
                        k, h, rb.out_trace, val_ok, sha_ok, peb_bytes, rb.total_clean_bytes, rb.clean_stack_bytes,
                        gamma_total, rb.elapsed_ms, dfs_ms, sav_ran ? "RAN" : "INTRACTABLE");
                if (sav_ran) {
                    fprintf(stderr, "           [Savitch live: %.2fms, leaf_ops=%" PRIu64 ", sav_stk=%zuB]\n",
                            sav_ms, sav_leaf_ops, sav_clean_stack_bytes);
                }

                fprintf(jf, "    {\"k\": %d, \"h\": %d, \"N_leaves\": %d, \"p\": %u, \"seed\": %" PRIu64 ", \"dirty_seed\": %" PRIu64 ", "
                            "\"oracle_trace\": %u, \"cat_trace\": %u, \"val_ok\": %s, \"sha_ok\": %s, "
                            "\"full_mat_tested\": %s, \"full_mat_ok\": %s, \"full_mat_sha_ok\": %s, "
                            "\"dfs_blocked_under_cap\": %s, \"pebbling_bytes\": %zu, "
                            "\"clean_stack_bytes\": %zu, \"clean_control_bytes\": %zu, \"total_clean_bytes\": %zu, "
                            "\"gamma_total\": %.4f, \"gamma_fullmat\": %.4f, \"gamma_stack\": %.4f, "
                            "\"matmuls\": %" PRIu64 ", \"cat_ms\": %.3f, \"dfs_ms\": %.4f, "
                            "\"savitch_ran\": %s, \"savitch_match\": %s, \"savitch_ms\": %.4f, "
                            "\"savitch_leaf_ops\": %" PRIu64 ", \"savitch_analytic_entry_ops\": %.3e, "
                            "\"savitch_analytic_trace_ops\": %.3e, \"savitch_clean_stack_bytes\": %zu, "
                            "\"sha_pre\": \"%s\", \"sha_post\": \"%s\"}%s\n",
                        k, h, 1 << h, P_MAIN, seed, dseed,
                        oracle_tr, rb.out_trace,
                        val_ok ? "true" : "false", sha_ok ? "true" : "false",
                        full_mat_tested ? "true" : "false", full_mat_ok ? "true" : "false", full_mat_sha_ok ? "true" : "false",
                        (!dfs_under_cap) ? "true" : "false", peb_bytes,
                        rb.clean_stack_bytes, rb.clean_control_bytes, rb.total_clean_bytes,
                        gamma_total, gamma_mat, gamma_stack,
                        rb.matmuls, rb.elapsed_ms, dfs_ms,
                        sav_ran ? "true" : "false", sav_match ? "true" : "false", sav_ms,
                        sav_leaf_ops, sav_analytic_entry_ops, sav_analytic_trace_ops, sav_clean_stack_bytes,
                        hex_pre, hex_post,
                        (bi + 1 < total_b) ? "," : "");

                free(dirty3);
                free(dirty3_copy);
                mat_tree_free(MT);
                bi++;
            }
        }
    }
    fprintf(jf, "  ],\n");

    /* Part B 25-Generation Continuous Reuse (k=16, h=6, ZERO resets) */
    fprintf(stderr, "\n[PART B REUSE] 25 sequential matrix trees (k=16, h=6, ZERO resets)...\n");
    {
        const int GENS = 25;
        int k = 16, h = 6, kk = k * k;
        uint32_t *dirty_m = (uint32_t *)malloc((size_t)(3 * kk) * sizeof(uint32_t));
        init_dirty_tape(dirty_m, (size_t)(3 * kk), P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 0x999003ULL);
        uint8_t hm_init[32]; char hxm_init[65];
        compute_dirty_digest(dirty_m, (size_t)(3 * kk), hxm_init, hm_init);
        int val_pass = 0, sha_pass = 0;
        for (int gen = 0; gen < GENS; ++gen) {
            MatTree *MT = mat_tree_create(h, k, P_MAIN, 95000ULL + (uint64_t)gen);
            uint32_t otr = 0; double dms = 0.0;
            CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX);
            assert(mat_dfs_pebble_metered(MT, &ard, NULL, &otr, &dms));
            uint32_t *R3[3] = { dirty_m, dirty_m + kk, dirty_m + 2 * kk };
            CleanArena arc; clean_arena_init(&arc, CLEAN_ARENA_MAX);
            PartBResult rb = run_catalytic_partB(MT, true, ADVB_NONE, R3, &arc);
            uint8_t hnow[32]; char hxnow[65];
            compute_dirty_digest(dirty_m, (size_t)(3 * kk), hxnow, hnow);
            if (rb.out_trace == otr) val_pass++;
            if (memcmp(hnow, hm_init, 32) == 0) sha_pass++;
            mat_tree_free(MT);
        }
        uint8_t hm_final[32]; char hxm_final[65];
        compute_dirty_digest(dirty_m, (size_t)(3 * kk), hxm_final, hm_final);
        assert(val_pass == GENS && sha_pass == GENS);
        fprintf(stderr, "  Matrix (k=16, h=6): %d/%d val, %d/%d sha256 (sha=%s)\n",
                val_pass, GENS, sha_pass, GENS, hxm_final);
        fprintf(jf, "  \"part_b_reuse\": {\"generations\": %d, \"k\": %d, \"h\": %d, \"val_pass\": %d, \"sha_pass\": %d, "
                    "\"sha_init\": \"%s\", \"sha_final\": \"%s\", \"dirty_seed\": %" PRIu64 "},\n",
                GENS, k, h, val_pass, sha_pass, hxm_init, hxm_final, (uint64_t)0x999003ULL);
        free(dirty_m);
    }

    /* ----------------------------------------------------------------------
     * PART C: Mandatory Adversarial Controls
     * -------------------------------------------------------------------- */
    fprintf(stderr, "\n[PART C] Mandatory Adversarial Controls...\n");
    fprintf(jf, "  \"part_c_controls\": {\n");

    /* C.1 M257_DROP_INVERSE */
    {
        const int TRIALS = 20;
        /* Part A Algebraic (w=16, D=3, h=4, M=4) */
        int a_val_matches = 0, a_sha_matches = 0;
        for (int t = 0; t < TRIALS; ++t) {
            AlgTree *AT = alg_tree_create(4, 16, 3, P_MAIN, 110000ULL + (uint64_t)t);
            uint32_t ovec[16];
            CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX);
            assert(alg_dfs_pebble_metered(AT, &ard, ovec));
            uint32_t dirty[3 * 16];
            init_dirty_tape(dirty, 48, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 111000ULL + (uint64_t)t);
            uint8_t hp[32], hq[32]; char xp[65], xq[65];
            compute_dirty_digest(dirty, 48, xp, hp);
            uint32_t *R3[3] = { dirty, dirty + 16, dirty + 32 };
            CleanArena arc; clean_arena_init(&arc, CLEAN_ARENA_MAX);
            PartAResult r = run_catalytic_partA(1, AT, 4, P_MAIN, G_MAIN, true, ADV_M257_DROP_INVERSE, R3, &arc);
            compute_dirty_digest(dirty, 48, xq, hq);
            if (r.out_scalar == ovec[0]) a_val_matches++;
            if (memcmp(hp, hq, 32) == 0) a_sha_matches++;
            alg_tree_free(AT);
        }

        /* Part A Boolean (b=3, h=4, M=7) */
        int b_val_matches = 0, b_sha_matches = 0;
        for (int t = 0; t < TRIALS; ++t) {
            BoolTree *BT = bool_tree_create(4, 3, P_MAIN, 120000ULL + (uint64_t)t);
            uint32_t ovec[8];
            bool_dfs_eval(BT, 0, 1, ovec);
            uint32_t dirty[3 * 8];
            init_dirty_tape(dirty, 9, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 121000ULL + (uint64_t)t);
            uint8_t hp[32], hq[32]; char xp[65], xq[65];
            compute_dirty_digest(dirty, 9, xp, hp);
            uint32_t *R3[3] = { dirty, dirty + 3, dirty + 6 };
            CleanArena arc; clean_arena_init(&arc, CLEAN_ARENA_MAX);
            PartAResult r = run_catalytic_partA(0, BT, 7, P_MAIN, G_MAIN, true, ADV_M257_DROP_INVERSE, R3, &arc);
            compute_dirty_digest(dirty, 9, xq, hq);
            if (r.out_scalar == ovec[0]) b_val_matches++;
            if (memcmp(hp, hq, 32) == 0) b_sha_matches++;
            bool_tree_free(BT);
        }

        /* Part B Matrix: surgical (drop ONLY pc=3) AND full (drop pc=2,3), k=8, h=5 */
        int m_surg_val = 0, m_surg_sha = 0;
        int m_full_val = 0, m_full_sha = 0;
        for (int t = 0; t < TRIALS; ++t) {
            MatTree *MT = mat_tree_create(5, 8, P_MAIN, 130000ULL + (uint64_t)t);
            uint32_t otr = 0; double dms = 0.0;
            CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX);
            assert(mat_dfs_pebble_metered(MT, &ard, NULL, &otr, &dms));
            int kk = 64;
            uint32_t dirty[3 * 64];

            /* Surgical drop pc=3 only */
            init_dirty_tape(dirty, 192, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 131000ULL + (uint64_t)t);
            uint8_t hp[32], hq[32]; char xp[65], xq[65];
            compute_dirty_digest(dirty, 192, xp, hp);
            uint32_t *R3[3] = { dirty, dirty + kk, dirty + 2 * kk };
            CleanArena arc1; clean_arena_init(&arc1, CLEAN_ARENA_MAX);
            PartBResult r1 = run_catalytic_partB(MT, true, ADVB_M257_DROP_FINAL_ONLY, R3, &arc1);
            compute_dirty_digest(dirty, 192, xq, hq);
            if (r1.out_trace == otr) m_surg_val++;
            if (memcmp(hp, hq, 32) == 0) m_surg_sha++;

            /* Full drop pc=2,3 */
            init_dirty_tape(dirty, 192, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 132000ULL + (uint64_t)t);
            compute_dirty_digest(dirty, 192, xp, hp);
            CleanArena arc2; clean_arena_init(&arc2, CLEAN_ARENA_MAX);
            PartBResult r2 = run_catalytic_partB(MT, true, ADVB_M257_DROP_BOTH_UNCOMP, R3, &arc2);
            compute_dirty_digest(dirty, 192, xq, hq);
            if (r2.out_trace == otr) m_full_val++;
            if (memcmp(hp, hq, 32) == 0) m_full_sha++;

            mat_tree_free(MT);
        }

        assert(a_val_matches == 0 && a_sha_matches == 0);
        assert(b_val_matches == 0 && b_sha_matches == 0);
        assert(m_surg_val == 0 && m_surg_sha == 0);
        assert(m_full_val == 0 && m_full_sha == 0);
        fprintf(stderr, "  M257_DROP_INVERSE: Alg=%d/%d(sha %d/%d), Bool=%d/%d(sha %d/%d), MatSurg=%d/%d(sha %d/%d), MatFull=%d/%d(sha %d/%d) -> PASS\n",
                a_val_matches, TRIALS, a_sha_matches, TRIALS,
                b_val_matches, TRIALS, b_sha_matches, TRIALS,
                m_surg_val, TRIALS, m_surg_sha, TRIALS,
                m_full_val, TRIALS, m_full_sha, TRIALS);

        fprintf(jf, "    \"M257_DROP_INVERSE\": {\n");
        fprintf(jf, "      \"trials\": %d,\n", TRIALS);
        fprintf(jf, "      \"part_a_algebraic\": {\"root_matches\": %d, \"sha_passes\": %d, \"control_pass\": true},\n", a_val_matches, a_sha_matches);
        fprintf(jf, "      \"part_a_boolean\": {\"root_matches\": %d, \"sha_passes\": %d, \"control_pass\": true},\n", b_val_matches, b_sha_matches);
        fprintf(jf, "      \"part_b_matrix_surgical_pc3\": {\"root_matches\": %d, \"sha_passes\": %d, \"control_pass\": true},\n", m_surg_val, m_surg_sha);
        fprintf(jf, "      \"part_b_matrix_drop_pc23\": {\"root_matches\": %d, \"sha_passes\": %d, \"control_pass\": true}\n", m_full_val, m_full_sha);
        fprintf(jf, "    },\n");
    }

    /* C.2 TAMPER_DIRTY_TAPE */
    {
        const int TRIALS = 20;
        int a_sha_caught = 0, a_root_corrupted = 0;
        for (int t = 0; t < TRIALS; ++t) {
            AlgTree *AT = alg_tree_create(4, 16, 3, P_MAIN, 140000ULL + (uint64_t)t);
            uint32_t ovec[16];
            CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX);
            assert(alg_dfs_pebble_metered(AT, &ard, ovec));
            uint32_t dirty[3 * 16];
            init_dirty_tape(dirty, 48, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 141000ULL + (uint64_t)t);
            uint8_t hp[32], hq[32]; char xp[65], xq[65];
            compute_dirty_digest(dirty, 48, xp, hp);
            uint32_t *R3[3] = { dirty, dirty + 16, dirty + 32 };
            CleanArena arc; clean_arena_init(&arc, CLEAN_ARENA_MAX);
            PartAResult r = run_catalytic_partA(1, AT, 4, P_MAIN, G_MAIN, true, ADV_TAMPER_MIDRUN, R3, &arc);
            compute_dirty_digest(dirty, 48, xq, hq);
            if (memcmp(hp, hq, 32) != 0) a_sha_caught++;
            if (r.out_scalar != ovec[0]) a_root_corrupted++;
            alg_tree_free(AT);
        }

        int b_mid_caught = 0, b_mid_corrupted = 0;
        int b_asym_caught = 0, b_asym_corrupted = 0;
        for (int t = 0; t < TRIALS; ++t) {
            MatTree *MT = mat_tree_create(5, 8, P_MAIN, 150000ULL + (uint64_t)t);
            uint32_t otr = 0; double dms = 0.0;
            CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX);
            assert(mat_dfs_pebble_metered(MT, &ard, NULL, &otr, &dms));
            int kk = 64;
            uint32_t dirty[3 * 64];

            /* Symmetric midpoint tamper: cancels in root trace, MUST still be caught 20/20 by SHA-256 */
            init_dirty_tape(dirty, 192, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 151000ULL + (uint64_t)t);
            uint8_t hp[32], hq[32]; char xp[65], xq[65];
            compute_dirty_digest(dirty, 192, xp, hp);
            uint32_t *R3[3] = { dirty, dirty + kk, dirty + 2 * kk };
            CleanArena arc; clean_arena_init(&arc, CLEAN_ARENA_MAX);
            PartBResult r = run_catalytic_partB(MT, true, ADVB_TAMPER_MIDRUN, R3, &arc);
            compute_dirty_digest(dirty, 192, xq, hq);
            if (memcmp(hp, hq, 32) != 0) b_mid_caught++;
            if (r.out_trace != otr) b_mid_corrupted++;

            /* Asymmetric tamper (5*4^h/8, between Corner 3 and Corner 4): corrupts BOTH SHA-256 and root */
            init_dirty_tape(dirty, 192, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 152000ULL + (uint64_t)t);
            compute_dirty_digest(dirty, 192, xp, hp);
            CleanArena arc2; clean_arena_init(&arc2, CLEAN_ARENA_MAX);
            PartBResult r2 = run_catalytic_partB(MT, true, ADVB_TAMPER_ASYM, R3, &arc2);
            compute_dirty_digest(dirty, 192, xq, hq);
            if (memcmp(hp, hq, 32) != 0) b_asym_caught++;
            if (r2.out_trace != otr) b_asym_corrupted++;

            mat_tree_free(MT);
        }

        assert(a_sha_caught == TRIALS && b_mid_caught == TRIALS && b_asym_caught == TRIALS && b_asym_corrupted == TRIALS);
        fprintf(stderr, "  TAMPER_DIRTY_TAPE: Alg caught=%d/%d (root_corrupted=%d/%d), MatMid caught=%d/%d (root_corrupted=%d/%d), MatAsym caught=%d/%d (root_corrupted=%d/%d) -> PASS\n",
                a_sha_caught, TRIALS, a_root_corrupted, TRIALS,
                b_mid_caught, TRIALS, b_mid_corrupted, TRIALS,
                b_asym_caught, TRIALS, b_asym_corrupted, TRIALS);

        fprintf(jf, "    \"TAMPER_DIRTY_TAPE\": {\n");
        fprintf(jf, "      \"trials\": %d,\n", TRIALS);
        fprintf(jf, "      \"part_a_algebraic\": {\"sha_caught\": %d, \"root_corrupted\": %d, \"control_pass\": true},\n",
                a_sha_caught, a_root_corrupted);
        fprintf(jf, "      \"part_b_matrix_symmetric_midpoint\": {\"sha_caught\": %d, \"root_corrupted\": %d, \"control_pass\": true},\n",
                b_mid_caught, b_mid_corrupted);
        fprintf(jf, "      \"part_b_matrix_asymmetric_corner34\": {\"sha_caught\": %d, \"root_corrupted\": %d, \"control_pass\": true}\n",
                b_asym_caught, b_asym_corrupted);
        fprintf(jf, "    },\n");
    }

    /* C.3 ENTROPY_INVARIANCE */
    {
        const char *mode_names[4] = {"ZERO", "CONSTANT", "STRUCTURED", "MAX_ENTROPY_SHA256"};
        DirtyMode modes[4] = {DIRTY_ZERO, DIRTY_CONSTANT, DIRTY_STRUCTURED, DIRTY_SHA256_MAX_ENTROPY};

        /* Measure empirical Shannon entropy on a 4096-word MAX_ENTROPY_SHA256 dirty tape */
        uint32_t ent_sample[4096];
        init_dirty_tape(ent_sample, 4096, P_MAIN, DIRTY_SHA256_MAX_ENTROPY, 0xE77091ULL);
        double byte_H = shannon_byte_entropy((const uint8_t *)ent_sample, sizeof(ent_sample));
        double theoretical_max_byte_H = log2((double)P_MAIN) / 4.0; /* 29.895 / 4 = 7.4737 bits/byte (32-bit F_p word) */

        /* Fixed trees for Part A.1 (b=3, h=4), Part A.2 (w=32, D=3, h=5), Part B (k=16, h=6) */
        BoolTree *BT = bool_tree_create(4, 3, P_MAIN, 160001ULL);
        uint32_t bo[8]; bool_dfs_eval(BT, 0, 1, bo);
        AlgTree *AT = alg_tree_create(5, 32, 3, P_MAIN, 160002ULL);
        uint32_t ao[32];
        { CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX); assert(alg_dfs_pebble_metered(AT, &ard, ao)); }
        MatTree *MT = mat_tree_create(6, 16, P_MAIN, 160003ULL);
        uint32_t mo = 0; double mdms = 0.0;
        { CleanArena ard; clean_arena_init(&ard, CLEAN_ARENA_MAX); assert(mat_dfs_pebble_metered(MT, &ard, NULL, &mo, &mdms)); }

        fprintf(jf, "    \"ENTROPY_INVARIANCE\": {\n");
        fprintf(jf, "      \"max_entropy_sample_words\": 4096,\n");
        fprintf(jf, "      \"empirical_byte_shannon_entropy\": %.4f,\n", byte_H);
        fprintf(jf, "      \"theoretical_fp_word_byte_entropy\": %.4f,\n", theoretical_max_byte_H);
        fprintf(jf, "      \"theoretical_fp_bits_per_word\": %.4f,\n", log2((double)P_MAIN));
        fprintf(jf, "      \"modes\": [\n");

        for (int mi = 0; mi < 4; ++mi) {
            /* Bool */
            uint32_t db[9];
            init_dirty_tape(db, 9, P_MAIN, modes[mi], 0xEE01ULL);
            uint8_t hbp[32], hbq[32]; char xbp[65], xbq[65];
            compute_dirty_digest(db, 9, xbp, hbp);
            uint32_t *Rb[3] = { db, db + 3, db + 6 };
            CleanArena arb; clean_arena_init(&arb, CLEAN_ARENA_MAX);
            PartAResult rb = run_catalytic_partA(0, BT, 7, P_MAIN, G_MAIN, true, ADV_NONE, Rb, &arb);
            compute_dirty_digest(db, 9, xbq, hbq);
            bool b_ok = (rb.out_scalar == bo[0]) && (memcmp(hbp, hbq, 32) == 0);

            /* Alg */
            uint32_t da[96];
            init_dirty_tape(da, 96, P_MAIN, modes[mi], 0xEE02ULL);
            uint8_t hap[32], haq[32]; char xap[65], xaq[65];
            compute_dirty_digest(da, 96, xap, hap);
            uint32_t *Ra[3] = { da, da + 32, da + 64 };
            CleanArena ara; clean_arena_init(&ara, CLEAN_ARENA_MAX);
            PartAResult ra = run_catalytic_partA(1, AT, 4, P_MAIN, G_MAIN, true, ADV_NONE, Ra, &ara);
            compute_dirty_digest(da, 96, xaq, haq);
            bool a_ok = (ra.out_scalar == ao[0]) && (memcmp(hap, haq, 32) == 0);

            /* Mat */
            int kk = 256;
            uint32_t *dm = (uint32_t *)malloc((size_t)(3 * kk) * sizeof(uint32_t));
            init_dirty_tape(dm, (size_t)(3 * kk), P_MAIN, modes[mi], 0xEE03ULL);
            uint8_t hmp[32], hmq[32]; char xmp[65], xmq[65];
            compute_dirty_digest(dm, (size_t)(3 * kk), xmp, hmp);
            uint32_t *Rm[3] = { dm, dm + kk, dm + 2 * kk };
            CleanArena arm; clean_arena_init(&arm, CLEAN_ARENA_MAX);
            PartBResult rm = run_catalytic_partB(MT, true, ADVB_NONE, Rm, &arm);
            compute_dirty_digest(dm, (size_t)(3 * kk), xmq, hmq);
            bool m_ok = (rm.out_trace == mo) && (memcmp(hmp, hmq, 32) == 0);
            free(dm);

            assert(b_ok && a_ok && m_ok);
            fprintf(stderr, "  ENTROPY_INVARIANCE [%18s]: bool=%u(%d) alg=%u(%d) mat=%u(%d) -> PASS\n",
                    mode_names[mi], rb.out_scalar, b_ok, ra.out_scalar, a_ok, rm.out_trace, m_ok);

            fprintf(jf, "        {\"mode\": \"%s\", \"bool_out\": %u, \"bool_ok\": %s, \"bool_sha\": \"%s\", "
                        "\"alg_out\": %u, \"alg_ok\": %s, \"alg_sha\": \"%s\", "
                        "\"mat_out\": %u, \"mat_ok\": %s, \"mat_sha\": \"%s\"}%s\n",
                    mode_names[mi],
                    rb.out_scalar, b_ok ? "true" : "false", xbq,
                    ra.out_scalar, a_ok ? "true" : "false", xaq,
                    rm.out_trace,  m_ok ? "true" : "false", xmq,
                    (mi + 1 < 4) ? "," : "");
        }
        fprintf(jf, "      ],\n");
        fprintf(jf, "      \"control_pass\": true\n");
        fprintf(jf, "    }\n");

        bool_tree_free(BT);
        alg_tree_free(AT);
        mat_tree_free(MT);
    }

    fprintf(jf, "  }\n");
    fprintf(jf, "}\n");
    fclose(jf);

    fprintf(stderr, "\n=== ALL C ASSERTIONS PASSED! Wrote %s ===\n", out_path);
    return 0;
}
