/*
 * wall4_sparsification_seth_leap.c
 *
 * C-Wall 4 High-Leap Strike: Weak ETH / Sparse 3-SAT 2^{Omega(n)} Barrier
 *   Pillar 1: Exact IPZ Sparsification Lemma + Exact 1-UIP CDCL Resolution
 *             Width-Size Tradeoff (Ben-Sasson-Wigderson) on Random Critical
 *             3-SAT (m = 4.26n, n = 16..34) & Tseitin-3-SAT Controls +
 *             Exact Schoning / Biased-Walk (HKZZ-style) Hitting-Time Scaling
 *   Pillar 2: Williams ACC0-SAT Split-(n/2, n/2) Batched Polynomial & Exact
 *             Strassen-MM Collapse Audit (n = 12..24): Critical 3-CNF vs.
 *             Bounded-Cutwidth 3-CNF vs. ACC0/MOD6-Filtered Crossing
 *   Pillar 3: Catalytic-Space DPLL / Unit-Propagation Evaluator over an Opaque
 *             SplitMix64 Catalytic Tape Verified Bit-for-Bit with FIPS 180-4
 *             SHA-256 + --kill-corrupt-tape and --kill-skip-uncompute Controls
 *
 * MOONSHOT_BRANCH: c_wall_4_sparsification_seth_leap
 * CORE_TARGET: weak_eth_sparse_3sat_ipz_williams_catalytic_barrier
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -o wall4_leap \
 *              wall4_sparsification_seth_leap.c -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * 1. Deterministic SplitMix64 PRNG
 * ========================================================================= */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t rng_bound(uint64_t *state, uint32_t bound) {
    return (uint32_t)(splitmix64_next(state) % (uint64_t)bound);
}

static double rng_unit(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * 2. Exact FIPS 180-4 SHA-256 Implementation
 * ========================================================================= */
static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    for (int j = 0; j < 8; ++j) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - 8 * j)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t hash[32], char hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[2 * i]     = HEX[(hash[i] >> 4) & 0xF];
        hex[2 * i + 1] = HEX[hash[i] & 0xF];
    }
    hex[64] = '\0';
}

static void sha256_u64_tape(const uint64_t *tape, size_t nwords, uint8_t hash[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t buf[8];
    for (size_t i = 0; i < nwords; ++i) {
        uint64_t w = tape[i];
        buf[0] = (uint8_t)((w >> 56) & 0xFFu);
        buf[1] = (uint8_t)((w >> 48) & 0xFFu);
        buf[2] = (uint8_t)((w >> 40) & 0xFFu);
        buf[3] = (uint8_t)((w >> 32) & 0xFFu);
        buf[4] = (uint8_t)((w >> 24) & 0xFFu);
        buf[5] = (uint8_t)((w >> 16) & 0xFFu);
        buf[6] = (uint8_t)((w >> 8) & 0xFFu);
        buf[7] = (uint8_t)(w & 0xFFu);
        sha256_update(&ctx, buf, 8);
    }
    sha256_final(&ctx, hash);
}

/* =========================================================================
 * 3. CNF Data Structures & Generators (Random 3-SAT & Tseitin-3-SAT)
 * ========================================================================= */
#define MAX_VARS 64

typedef struct {
    int lits[3];
} Clause3;

typedef struct {
    int n;
    int m;
    Clause3 *clauses;
} Cnf3;

static Cnf3 cnf3_alloc(int n, int m) {
    Cnf3 f;
    f.n = n;
    f.m = m;
    f.clauses = (Clause3 *)malloc((size_t)(m > 0 ? m : 1) * sizeof(Clause3));
    if (!f.clauses) { fprintf(stderr, "OOM\n"); exit(1); }
    return f;
}

static void cnf3_free(Cnf3 *f) {
    free(f->clauses);
    f->clauses = NULL;
    f->m = 0;
}

static Cnf3 gen_random_3sat(int n, int m, uint64_t *rng) {
    Cnf3 f = cnf3_alloc(n, m);
    for (int i = 0; i < m; ++i) {
        int v0 = (int)rng_bound(rng, (uint32_t)n);
        int v1, v2;
        do { v1 = (int)rng_bound(rng, (uint32_t)n); } while (v1 == v0);
        do { v2 = (int)rng_bound(rng, (uint32_t)n); } while (v2 == v0 || v2 == v1);
        f.clauses[i].lits[0] = (v0 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[i].lits[1] = (v1 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[i].lits[2] = (v2 << 1) | (int)(splitmix64_next(rng) & 1ULL);
    }
    return f;
}

/* Add the 4 3-clauses encoding x_a XOR x_b XOR x_c == parity (0 or 1).
 * A 3-clause is falsified when all 3 literals are false.
 * For XOR == 0, forbidden assignments have odd parity (111, 100, 010, 001).
 * For XOR == 1, forbidden assignments have even parity (000, 110, 101, 011). */
static void add_xor3_clauses(Cnf3 *f, int *idx, int a, int b, int c, int parity) {
    for (int mask = 0; mask < 8; ++mask) {
        int b0 = (mask >> 0) & 1;
        int b1 = (mask >> 1) & 1;
        int b2 = (mask >> 2) & 1;
        if ((b0 ^ b1 ^ b2) != parity) {
            /* Forbid (x_a=b0, x_b=b1, x_c=b2): lit is (v<<1)|b_v (negated if b_v==1) */
            f->clauses[*idx].lits[0] = (a << 1) | b0;
            f->clauses[*idx].lits[1] = (b << 1) | b1;
            f->clauses[*idx].lits[2] = (c << 1) | b2;
            (*idx)++;
        }
    }
}

/* Bounded-treewidth (tw=3) 3-regular Prism/Ladder Tseitin-3-SAT (guaranteed UNSAT).
 * k >= 3, |V| = 2k, |E| = 3k = n, m = 4*|V| = 8k clauses. */
static Cnf3 gen_tseitin_ladder_3sat(int k) {
    int n = 3 * k;
    int m = 8 * k;
    Cnf3 f = cnf3_alloc(n, m);
    int idx = 0;
    for (int i = 0; i < k; ++i) {
        int top_prev = (i + k - 1) % k;
        int top_curr = i;
        int rung     = 2 * k + i;
        int bot_prev = k + ((i + k - 1) % k);
        int bot_curr = k + i;
        /* Top vertex i: odd charge at i==0 only */
        add_xor3_clauses(&f, &idx, top_prev, top_curr, rung, (i == 0) ? 1 : 0);
        /* Bottom vertex i: even charge */
        add_xor3_clauses(&f, &idx, bot_prev, bot_curr, rung, 0);
    }
    return f;
}

/* Random 3-regular Expander Tseitin-3-SAT (guaranteed UNSAT).
 * |V| = 2k, |E| = 3k = n, m = 8k clauses. */
static Cnf3 gen_tseitin_expander_3sat(int k, uint64_t *rng) {
    int V = 2 * k;
    int E = 3 * k;
    int adj[64][3];
    int deg[64];
    int ok = 0;
    /* Configuration model with rejection for simple 3-regular graph */
    for (int attempt = 0; attempt < 2000 && !ok; ++attempt) {
        int stubs[192];
        int ns = 0;
        for (int v = 0; v < V; ++v) {
            deg[v] = 0;
            for (int r = 0; r < 3; ++r) stubs[ns++] = v;
        }
        for (int i = ns - 1; i > 0; --i) {
            int j = (int)rng_bound(rng, (uint32_t)(i + 1));
            int tmp = stubs[i]; stubs[i] = stubs[j]; stubs[j] = tmp;
        }
        int simple = 1;
        int has_edge[64][64];
        memset(has_edge, 0, sizeof(has_edge));
        for (int e = 0; e < E; ++e) {
            int u = stubs[2 * e];
            int v = stubs[2 * e + 1];
            if (u == v || has_edge[u][v]) { simple = 0; break; }
            has_edge[u][v] = has_edge[v][u] = 1;
            adj[u][deg[u]++] = e;
            adj[v][deg[v]++] = e;
        }
        if (simple) {
            /* Check connectivity via BFS */
            int vis[64];
            memset(vis, 0, sizeof(vis));
            int q[64], qh = 0, qt = 0;
            vis[0] = 1; q[qt++] = 0;
            while (qh < qt) {
                int u = q[qh++];
                for (int v = 0; v < V; ++v) {
                    if (has_edge[u][v] && !vis[v]) { vis[v] = 1; q[qt++] = v; }
                }
            }
            if (qt == V) ok = 1;
        }
    }
    if (!ok) {
        /* Fallback to ladder if random retries ever fail */
        return gen_tseitin_ladder_3sat(k);
    }
    Cnf3 f = cnf3_alloc(E, 4 * V);
    int idx = 0;
    for (int v = 0; v < V; ++v) {
        add_xor3_clauses(&f, &idx, adj[v][0], adj[v][1], adj[v][2], (v == 0) ? 1 : 0);
    }
    return f;
}

static int verify_model(const Cnf3 *f, const int8_t *val) {
    for (int i = 0; i < f->m; ++i) {
        int sat = 0;
        for (int j = 0; j < 3; ++j) {
            int lit = f->clauses[i].lits[j];
            int v = lit >> 1;
            int neg = lit & 1;
            if ((val[v] ^ neg) == 1) { sat = 1; break; }
        }
        if (!sat) return 0;
    }
    return 1;
}

/* =========================================================================
 * 4. Exact CDCL Solver with 1-UIP Clause Learning & BSW Width/Size Tracking
 * ========================================================================= */
typedef struct {
    int sat;
    uint64_t decisions;
    uint64_t conflicts;
    uint64_t res_steps;
    uint64_t learned_clauses;
    int max_learned_width;
    int max_res_width;
    double mean_learned_width;
    size_t peak_bytes;
} CdclStats;

typedef struct {
    int len;
    int lits[MAX_VARS];
} DynClause;

typedef struct {
    int n;
    int num_orig;
    int num_clauses;
    int cap_clauses;
    DynClause *db;
    int8_t val[MAX_VARS];      /* -1 unassigned, 0 false, 1 true */
    int level[MAX_VARS];
    int reason[MAX_VARS];
    int trail[MAX_VARS];
    int trail_lim[MAX_VARS + 1];
    int trail_sz;
    int qhead;
    int dl;
    double activity[MAX_VARS];
    double var_inc;
    int seen[MAX_VARS];
} CdclSolver;

static inline int lit_val(const CdclSolver *s, int lit) {
    int8_t v = s->val[lit >> 1];
    if (v < 0) return -1;
    return v ^ (lit & 1);
}

static void cdcl_enqueue(CdclSolver *s, int lit, int reason_cid) {
    int v = lit >> 1;
    s->val[v] = (int8_t)(1 ^ (lit & 1));
    s->level[v] = s->dl;
    s->reason[v] = reason_cid;
    s->trail[s->trail_sz++] = lit;
}

static void cdcl_backtrack(CdclSolver *s, int target_dl) {
    if (s->dl <= target_dl) return;
    int limit = s->trail_lim[target_dl + 1];
    for (int i = s->trail_sz - 1; i >= limit; --i) {
        int v = s->trail[i] >> 1;
        s->val[v] = -1;
        s->reason[v] = -1;
        s->level[v] = -1;
    }
    s->trail_sz = limit;
    s->qhead = limit;
    s->dl = target_dl;
}

static int cdcl_add_clause(CdclSolver *s, const int *lits, int len) {
    if (s->num_clauses >= s->cap_clauses) {
        s->cap_clauses *= 2;
        s->db = (DynClause *)realloc(s->db, (size_t)s->cap_clauses * sizeof(DynClause));
        if (!s->db) { fprintf(stderr, "OOM\n"); exit(1); }
    }
    int cid = s->num_clauses++;
    s->db[cid].len = len;
    for (int i = 0; i < len; ++i) s->db[cid].lits[i] = lits[i];
    return cid;
}

static int cdcl_propagate(CdclSolver *s) {
    while (s->qhead < s->trail_sz) {
        s->qhead++;
        for (int cid = 0; cid < s->num_clauses; ++cid) {
            const DynClause *c = &s->db[cid];
            int sat = 0;
            int unassigned_cnt = 0;
            int last_unassigned = -1;
            for (int j = 0; j < c->len; ++j) {
                int lv = lit_val(s, c->lits[j]);
                if (lv == 1) { sat = 1; break; }
                if (lv < 0) {
                    unassigned_cnt++;
                    last_unassigned = c->lits[j];
                    if (unassigned_cnt > 1) break;
                }
            }
            if (sat) continue;
            if (unassigned_cnt == 0) return cid;
            if (unassigned_cnt == 1) {
                cdcl_enqueue(s, last_unassigned, cid);
            }
        }
    }
    return -1;
}

static void cdcl_bump_var(CdclSolver *s, int v) {
    s->activity[v] += s->var_inc;
    if (s->activity[v] > 1e100) {
        for (int i = 0; i < s->n; ++i) s->activity[i] *= 1e-100;
        s->var_inc *= 1e-100;
    }
}

static int cdcl_solve(const Cnf3 *f, CdclStats *st, int8_t *out_model) {
    CdclSolver s;
    memset(&s, 0, sizeof(s));
    s.n = f->n;
    s.num_orig = f->m;
    s.cap_clauses = (f->m < 256) ? 512 : f->m * 4;
    s.db = (DynClause *)malloc((size_t)s.cap_clauses * sizeof(DynClause));
    if (!s.db) { fprintf(stderr, "OOM\n"); exit(1); }
    for (int i = 0; i < s.n; ++i) {
        s.val[i] = -1;
        s.level[i] = -1;
        s.reason[i] = -1;
        s.activity[i] = 0.0;
    }
    s.var_inc = 1.0;

    for (int i = 0; i < f->m; ++i) {
        cdcl_add_clause(&s, f->clauses[i].lits, 3);
        for (int j = 0; j < 3; ++j) s.activity[f->clauses[i].lits[j] >> 1] += 1.0;
    }

    memset(st, 0, sizeof(*st));
    st->max_res_width = 3;
    uint64_t sum_learned_w = 0;
    int learnt[MAX_VARS];

    /* Initial propagation at level 0 */
    int confl = cdcl_propagate(&s);
    if (confl >= 0) {
        st->sat = 0;
        st->conflicts = 1;
        st->res_steps = 1;
        st->peak_bytes = sizeof(CdclSolver) + (size_t)s.cap_clauses * sizeof(DynClause);
        free(s.db);
        return 0;
    }

    while (1) {
        /* Pick highest-activity unassigned variable */
        int best_v = -1;
        double best_act = -1.0;
        for (int v = 0; v < s.n; ++v) {
            if (s.val[v] < 0 && s.activity[v] > best_act) {
                best_act = s.activity[v];
                best_v = v;
            }
        }
        if (best_v < 0) {
            /* All variables assigned -> SAT */
            if (!verify_model(f, s.val)) {
                fprintf(stderr, "INTERNAL ERROR: CDCL returned invalid model!\n");
                exit(1);
            }
            if (out_model) memcpy(out_model, s.val, (size_t)s.n);
            st->sat = 1;
            st->mean_learned_width = st->learned_clauses > 0
                ? (double)sum_learned_w / (double)st->learned_clauses : 0.0;
            st->peak_bytes = sizeof(CdclSolver) + (size_t)s.cap_clauses * sizeof(DynClause);
            free(s.db);
            return 1;
        }

        s.dl++;
        s.trail_lim[s.dl] = s.trail_sz;
        st->decisions++;
        cdcl_enqueue(&s, (best_v << 1) | 0, -1);

        while ((confl = cdcl_propagate(&s)) >= 0) {
            st->conflicts++;
            if (s.dl == 0) {
                st->sat = 0;
                st->res_steps++;
                st->mean_learned_width = st->learned_clauses > 0
                    ? (double)sum_learned_w / (double)st->learned_clauses : 0.0;
                st->peak_bytes = sizeof(CdclSolver) + (size_t)s.cap_clauses * sizeof(DynClause);
                free(s.db);
                return 0;
            }

            /* 1-UIP Conflict Analysis */
            memset(s.seen, 0, (size_t)s.n * sizeof(int));
            int path_c = 0;
            int learnt_len = 1; /* slot 0 reserved for asserting 1-UIP literal */
            int p = -1;
            int cid = confl;
            int idx = s.trail_sz - 1;

            do {
                const DynClause *c = &s.db[cid];
                for (int j = 0; j < c->len; ++j) {
                    int q = c->lits[j];
                    if (q == p) continue;
                    int v = q >> 1;
                    if (!s.seen[v] && s.level[v] > 0) {
                        s.seen[v] = 1;
                        cdcl_bump_var(&s, v);
                        if (s.level[v] == s.dl) {
                            path_c++;
                        } else {
                            learnt[learnt_len++] = q;
                        }
                    }
                }
                while (!s.seen[s.trail[idx] >> 1]) idx--;
                p = s.trail[idx--];
                cid = s.reason[p >> 1];
                s.seen[p >> 1] = 0;
                path_c--;
                st->res_steps++;
                int curr_w = path_c + learnt_len;
                if (curr_w > st->max_res_width) st->max_res_width = curr_w;
            } while (path_c > 0);

            learnt[0] = p ^ 1;
            int bt_level = 0;
            for (int j = 1; j < learnt_len; ++j) {
                int lv = s.level[learnt[j] >> 1];
                if (lv > bt_level) bt_level = lv;
            }

            st->learned_clauses++;
            sum_learned_w += (uint64_t)learnt_len;
            if (learnt_len > st->max_learned_width) st->max_learned_width = learnt_len;
            if (learnt_len > st->max_res_width) st->max_res_width = learnt_len;

            s.var_inc *= (1.0 / 0.95);
            int new_cid = cdcl_add_clause(&s, learnt, learnt_len);
            cdcl_backtrack(&s, bt_level);
            cdcl_enqueue(&s, learnt[0], new_cid);
        }
    }
}

/* =========================================================================
 * 5. Pillar 1B: Exact IPZ Sparsification Lemma Engine
 * ========================================================================= */
typedef struct {
    int len; /* 1, 2, or 3 */
    int lits[3];
} SmallClause;

typedef struct {
    uint64_t leaves;
    uint64_t branches;
    int max_leaf_deg;
    int any_leaf_sat;
    int check_sat;
    int n;
    int theta1;
    int theta2;
    uint64_t leaf_cap;
    int hit_cap;
} IpzCtx;

/* Fast exact DPLL for small leaves (n <= 20) to verify SAT-equivalence */
static int small_dpll(int n, const SmallClause *cls, int m, int8_t *val) {
    /* Unit propagation loop */
    int changed = 1;
    int trail[MAX_VARS];
    int tsz = 0;
    while (changed) {
        changed = 0;
        for (int i = 0; i < m; ++i) {
            int sat = 0, un = 0, ulit = -1;
            for (int j = 0; j < cls[i].len; ++j) {
                int l = cls[i].lits[j];
                int8_t v = val[l >> 1];
                if (v >= 0) {
                    if ((v ^ (l & 1)) == 1) { sat = 1; break; }
                } else {
                    un++; ulit = l;
                }
            }
            if (sat) continue;
            if (un == 0) {
                for (int k = 0; k < tsz; ++k) val[trail[k]] = -1;
                return 0;
            }
            if (un == 1) {
                int v = ulit >> 1;
                val[v] = (int8_t)(1 ^ (ulit & 1));
                trail[tsz++] = v;
                changed = 1;
            }
        }
    }
    int pick = -1;
    for (int v = 0; v < n; ++v) { if (val[v] < 0) { pick = v; break; } }
    if (pick < 0) {
        for (int k = 0; k < tsz; ++k) val[trail[k]] = -1;
        return 1;
    }
    val[pick] = 1;
    if (small_dpll(n, cls, m, val)) {
        val[pick] = -1;
        for (int k = 0; k < tsz; ++k) val[trail[k]] = -1;
        return 1;
    }
    val[pick] = 0;
    int res = small_dpll(n, cls, m, val);
    val[pick] = -1;
    for (int k = 0; k < tsz; ++k) val[trail[k]] = -1;
    return res;
}

static int clause_contains_lit(const SmallClause *c, int lit) {
    for (int j = 0; j < c->len; ++j) {
        if (c->lits[j] == lit) return 1;
    }
    return 0;
}

static void ipz_recurse(IpzCtx *ctx, const SmallClause *cls, int m) {
    if (ctx->leaves >= ctx->leaf_cap) {
        ctx->hit_cap = 1;
        return;
    }

    /* 1) Look for a 2-literal heart in 3-clauses with frequency >= theta2 */
    int best_pair_cnt = 0;
    int best_l1 = -1, best_l2 = -1;
    /* Count 1-literal frequencies in 3-clauses simultaneously */
    int freq1[2 * MAX_VARS];
    memset(freq1, 0, (size_t)(2 * ctx->n) * sizeof(int));
    for (int i = 0; i < m; ++i) {
        if (cls[i].len == 3) {
            freq1[cls[i].lits[0]]++;
            freq1[cls[i].lits[1]]++;
            freq1[cls[i].lits[2]]++;
        }
    }

    int best_l = -1, best_cnt = 0;
    for (int l = 0; l < 2 * ctx->n; ++l) {
        if (freq1[l] > best_cnt) {
            best_cnt = freq1[l];
            best_l = l;
        }
    }

    /* Check pair hearts only if any literal has freq >= theta2 */
    if (best_cnt >= ctx->theta2) {
        for (int i = 0; i < m; ++i) {
            if (cls[i].len != 3) continue;
            for (int a = 0; a < 3; ++a) {
                for (int b = a + 1; b < 3; ++b) {
                    int l1 = cls[i].lits[a], l2 = cls[i].lits[b];
                    if (freq1[l1] < ctx->theta2 || freq1[l2] < ctx->theta2) continue;
                    int cnt = 0;
                    for (int k = i; k < m; ++k) {
                        if (cls[k].len == 3 &&
                            clause_contains_lit(&cls[k], l1) &&
                            clause_contains_lit(&cls[k], l2)) {
                            cnt++;
                        }
                    }
                    if (cnt > best_pair_cnt) {
                        best_pair_cnt = cnt;
                        best_l1 = l1;
                        best_l2 = l2;
                    }
                }
            }
        }
    }

    if (best_pair_cnt >= ctx->theta2) {
        ctx->branches++;
        SmallClause *b1 = (SmallClause *)malloc((size_t)(m + 1) * sizeof(SmallClause));
        SmallClause *b2 = (SmallClause *)malloc((size_t)(m + 1) * sizeof(SmallClause));
        if (!b1 || !b2) { fprintf(stderr, "OOM\n"); exit(1); }
        int m1 = 0, m2 = 0;
        /* Branch 1: add heart {best_l1, best_l2}, drop all clauses containing both */
        b1[m1].len = 2; b1[m1].lits[0] = best_l1; b1[m1].lits[1] = best_l2; m1++;
        for (int i = 0; i < m; ++i) {
            if (clause_contains_lit(&cls[i], best_l1) && clause_contains_lit(&cls[i], best_l2)) {
                /* In branch 2, replace with petal (the remaining literal) */
                if (cls[i].len == 3) {
                    int pet = -1;
                    for (int j = 0; j < 3; ++j) {
                        if (cls[i].lits[j] != best_l1 && cls[i].lits[j] != best_l2) {
                            pet = cls[i].lits[j];
                        }
                    }
                    b2[m2].len = 1; b2[m2].lits[0] = pet; m2++;
                }
            } else {
                b1[m1++] = cls[i];
                b2[m2++] = cls[i];
            }
        }
        ipz_recurse(ctx, b1, m1);
        ipz_recurse(ctx, b2, m2);
        free(b1);
        free(b2);
        return;
    }

    if (best_cnt >= ctx->theta1) {
        ctx->branches++;
        SmallClause *b1 = (SmallClause *)malloc((size_t)(m + 1) * sizeof(SmallClause));
        SmallClause *b2 = (SmallClause *)malloc((size_t)(m + 1) * sizeof(SmallClause));
        if (!b1 || !b2) { fprintf(stderr, "OOM\n"); exit(1); }
        int m1 = 0, m2 = 0;
        /* Branch 1: add unit heart {best_l}, subsume all clauses containing best_l */
        b1[m1].len = 1; b1[m1].lits[0] = best_l; m1++;
        for (int i = 0; i < m; ++i) {
            if (clause_contains_lit(&cls[i], best_l)) {
                if (cls[i].len == 3) {
                    SmallClause pet;
                    pet.len = 0;
                    for (int j = 0; j < 3; ++j) {
                        if (cls[i].lits[j] != best_l) pet.lits[pet.len++] = cls[i].lits[j];
                    }
                    b2[m2++] = pet;
                } else {
                    b2[m2++] = cls[i];
                }
            } else {
                b1[m1++] = cls[i];
                b2[m2++] = cls[i];
            }
        }
        ipz_recurse(ctx, b1, m1);
        ipz_recurse(ctx, b2, m2);
        free(b1);
        free(b2);
        return;
    }

    /* Leaf reached: no 3-clause flower >= theta remains */
    ctx->leaves++;
    if (best_cnt > ctx->max_leaf_deg) ctx->max_leaf_deg = best_cnt;
    if (ctx->check_sat && !ctx->any_leaf_sat) {
        int8_t val[MAX_VARS];
        for (int v = 0; v < ctx->n; ++v) val[v] = -1;
        if (small_dpll(ctx->n, cls, m, val)) {
            ctx->any_leaf_sat = 1;
        }
    }
}

/* =========================================================================
 * 6. Pillar 1C: Exact Schoning & Biased-Walk (HKZZ/WalkSAT-style) Solver
 * ========================================================================= */
static uint64_t run_walk_solver(const Cnf3 *f, int biased, uint64_t *rng,
                                uint64_t max_flips, int *found) {
    int n = f->n, m = f->m;
    int8_t val[MAX_VARS];
    int unsat[512];
    uint64_t total_flips = 0;
    *found = 0;

    while (total_flips < max_flips) {
        for (int v = 0; v < n; ++v) val[v] = (int8_t)(splitmix64_next(rng) & 1ULL);
        int max_steps = 3 * n;
        for (int step = 0; step < max_steps && total_flips < max_flips; ++step) {
            int nu = 0;
            for (int i = 0; i < m; ++i) {
                int sat = 0;
                for (int j = 0; j < 3; ++j) {
                    int l = f->clauses[i].lits[j];
                    if ((val[l >> 1] ^ (l & 1)) == 1) { sat = 1; break; }
                }
                if (!sat) unsat[nu++] = i;
            }
            if (nu == 0) {
                *found = 1;
                return total_flips;
            }
            int cid = unsat[rng_bound(rng, (uint32_t)nu)];
            int flip_v;
            if (!biased) {
                flip_v = f->clauses[cid].lits[rng_bound(rng, 3u)] >> 1;
            } else {
                /* Compute break count for each of the 3 literals in cid */
                int brk[3] = {0, 0, 0};
                int best_j = 0;
                for (int j = 0; j < 3; ++j) {
                    int v = f->clauses[cid].lits[j] >> 1;
                    int bc = 0;
                    for (int k = 0; k < m; ++k) {
                        int sat_cnt = 0, v_sat = 0;
                        for (int t = 0; t < 3; ++t) {
                            int l = f->clauses[k].lits[t];
                            if ((val[l >> 1] ^ (l & 1)) == 1) {
                                sat_cnt++;
                                if ((l >> 1) == v) v_sat = 1;
                            }
                        }
                        if (sat_cnt == 1 && v_sat) bc++;
                    }
                    brk[j] = bc;
                    if (brk[j] < brk[best_j]) best_j = j;
                }
                if (brk[best_j] == 0) {
                    flip_v = f->clauses[cid].lits[best_j] >> 1;
                } else if (rng_unit(rng) < 0.40) {
                    flip_v = f->clauses[cid].lits[rng_bound(rng, 3u)] >> 1;
                } else {
                    flip_v = f->clauses[cid].lits[best_j] >> 1;
                }
            }
            val[flip_v] ^= 1;
            total_flips++;
        }
    }
    return total_flips;
}

/* =========================================================================
 * 7. Pillar 2: Williams Split-(n/2, n/2) Batched Polynomial & Strassen-MM
 * ========================================================================= */
static uint64_t g_strassen_muls = 0;

static void strassen_rec(int d, const int32_t *A, int lda,
                         const int32_t *B, int ldb,
                         int32_t *C, int ldc) {
    if (d <= 16) {
        for (int i = 0; i < d; ++i) {
            for (int k = 0; k < d; ++k) {
                int32_t aik = A[i * lda + k];
                if (aik == 0) {
                    g_strassen_muls += (uint64_t)d;
                    continue;
                }
                for (int j = 0; j < d; ++j) {
                    C[i * ldc + j] += aik * B[k * ldb + j];
                }
                g_strassen_muls += (uint64_t)d;
            }
        }
        return;
    }
    int h = d / 2;
    size_t sz = (size_t)h * (size_t)h;
    int32_t *buf = (int32_t *)calloc(9 * sz, sizeof(int32_t));
    if (!buf) { fprintf(stderr, "OOM\n"); exit(1); }
    int32_t *M1 = buf + 0 * sz;
    int32_t *M2 = buf + 1 * sz;
    int32_t *M3 = buf + 2 * sz;
    int32_t *M4 = buf + 3 * sz;
    int32_t *M5 = buf + 4 * sz;
    int32_t *M6 = buf + 5 * sz;
    int32_t *M7 = buf + 6 * sz;
    int32_t *TA = buf + 7 * sz;
    int32_t *TB = buf + 8 * sz;

    const int32_t *A11 = A;
    const int32_t *A12 = A + h;
    const int32_t *A21 = A + h * lda;
    const int32_t *A22 = A + h * lda + h;
    const int32_t *B11 = B;
    const int32_t *B12 = B + h;
    const int32_t *B21 = B + h * ldb;
    const int32_t *B22 = B + h * ldb + h;

    /* M1 = (A11 + A22)(B11 + B22) */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j) {
            TA[i * h + j] = A11[i * lda + j] + A22[i * lda + j];
            TB[i * h + j] = B11[i * ldb + j] + B22[i * ldb + j];
        }
    strassen_rec(h, TA, h, TB, h, M1, h);

    /* M2 = (A21 + A22) B11 */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j)
            TA[i * h + j] = A21[i * lda + j] + A22[i * lda + j];
    strassen_rec(h, TA, h, B11, ldb, M2, h);

    /* M3 = A11 (B12 - B22) */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j)
            TB[i * h + j] = B12[i * ldb + j] - B22[i * ldb + j];
    strassen_rec(h, A11, lda, TB, h, M3, h);

    /* M4 = A22 (B21 - B11) */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j)
            TB[i * h + j] = B21[i * ldb + j] - B11[i * ldb + j];
    strassen_rec(h, A22, lda, TB, h, M4, h);

    /* M5 = (A11 + A12) B22 */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j)
            TA[i * h + j] = A11[i * lda + j] + A12[i * lda + j];
    strassen_rec(h, TA, h, B22, ldb, M5, h);

    /* M6 = (A21 - A11)(B11 + B12) */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j) {
            TA[i * h + j] = A21[i * lda + j] - A11[i * lda + j];
            TB[i * h + j] = B11[i * ldb + j] + B12[i * ldb + j];
        }
    strassen_rec(h, TA, h, TB, h, M6, h);

    /* M7 = (A12 - A22)(B21 + B22) */
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < h; ++j) {
            TA[i * h + j] = A12[i * lda + j] - A22[i * lda + j];
            TB[i * h + j] = B21[i * ldb + j] + B22[i * ldb + j];
        }
    strassen_rec(h, TA, h, TB, h, M7, h);

    /* Accumulate into C */
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < h; ++j) {
            int idx = i * h + j;
            C[i * ldc + j]               += M1[idx] + M4[idx] - M5[idx] + M7[idx];
            C[i * ldc + (j + h)]         += M3[idx] + M5[idx];
            C[(i + h) * ldc + j]         += M2[idx] + M4[idx];
            C[(i + h) * ldc + (j + h)]   += M1[idx] - M2[idx] + M3[idx] + M6[idx];
        }
    }
    free(buf);
}

/* Compute exact F_2 rank of an R x K binary matrix stored as 2 uint64_t words per row */
typedef struct { uint64_t lo, hi; } Bits128;

static int f2_rank_128(const Bits128 *rows, int nrows, int ncols) {
    Bits128 basis[128];
    int has_basis[128];
    memset(has_basis, 0, sizeof(has_basis));
    int rank = 0;
    for (int r = 0; r < nrows; ++r) {
        Bits128 cur = rows[r];
        for (int c = 0; c < ncols; ++c) {
            int bit = (c < 64) ? (int)((cur.lo >> c) & 1ULL) : (int)((cur.hi >> (c - 64)) & 1ULL);
            if (!bit) continue;
            if (!has_basis[c]) {
                basis[c] = cur;
                has_basis[c] = 1;
                rank++;
                break;
            }
            cur.lo ^= basis[c].lo;
            cur.hi ^= basis[c].hi;
        }
    }
    return rank;
}

static int cmp_bits128(const void *a, const void *b) {
    const Bits128 *x = (const Bits128 *)a;
    const Bits128 *y = (const Bits128 *)b;
    if (x->hi != y->hi) return (x->hi < y->hi) ? -1 : 1;
    if (x->lo != y->lo) return (x->lo < y->lo) ? -1 : 1;
    return 0;
}

typedef struct {
    int sat;
    int m_left;
    int m_right;
    int m_cross;
    int s_left;
    int s_right;
    int unique_left;
    int unique_right;
    int f2_rank;
    uint64_t strassen_muls;
    uint64_t naive_muls;
} SplitMmResult;

static SplitMmResult eval_split_mm_3cnf(const Cnf3 *f) {
    SplitMmResult res;
    memset(&res, 0, sizeof(res));
    int n = f->n;
    int nL = n / 2;
    int nR = n - nL;
    int NL = 1 << nL;
    int NR = 1 << nR;

    int left_cls[256], right_cls[256], cross_cls[128];
    int mL = 0, mR = 0, mC = 0;
    for (int i = 0; i < f->m; ++i) {
        int hasL = 0, hasR = 0;
        for (int j = 0; j < 3; ++j) {
            int v = f->clauses[i].lits[j] >> 1;
            if (v < nL) hasL = 1; else hasR = 1;
        }
        if (hasL && !hasR) left_cls[mL++] = i;
        else if (!hasL && hasR) right_cls[mR++] = i;
        else if (mC < 128) cross_cls[mC++] = i;
    }
    res.m_left = mL;
    res.m_right = mR;
    res.m_cross = mC;

    Bits128 *sigL = (Bits128 *)malloc((size_t)NL * sizeof(Bits128));
    Bits128 *sigR = (Bits128 *)malloc((size_t)NR * sizeof(Bits128));
    if (!sigL || !sigR) { fprintf(stderr, "OOM\n"); exit(1); }

    /* Filter left half by Phi_L and compute crossing falsification signatures */
    int sL = 0;
    for (int x = 0; x < NL; ++x) {
        int ok = 1;
        for (int k = 0; k < mL; ++k) {
            const Clause3 *c = &f->clauses[left_cls[k]];
            int sat = 0;
            for (int j = 0; j < 3; ++j) {
                int v = c->lits[j] >> 1;
                int neg = c->lits[j] & 1;
                if ((((x >> v) & 1) ^ neg) == 1) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        if (!ok) continue;
        Bits128 sig = {0ULL, 0ULL};
        for (int j = 0; j < mC; ++j) {
            const Clause3 *c = &f->clauses[cross_cls[j]];
            int left_sat = 0;
            for (int t = 0; t < 3; ++t) {
                int v = c->lits[t] >> 1;
                if (v < nL) {
                    int neg = c->lits[t] & 1;
                    if ((((x >> v) & 1) ^ neg) == 1) { left_sat = 1; break; }
                }
            }
            if (!left_sat) {
                if (j < 64) sig.lo |= (1ULL << j);
                else sig.hi |= (1ULL << (j - 64));
            }
        }
        sigL[sL++] = sig;
    }

    /* Filter right half by Phi_R and compute crossing falsification signatures */
    int sR = 0;
    for (int y = 0; y < NR; ++y) {
        int ok = 1;
        for (int k = 0; k < mR; ++k) {
            const Clause3 *c = &f->clauses[right_cls[k]];
            int sat = 0;
            for (int j = 0; j < 3; ++j) {
                int v = (c->lits[j] >> 1) - nL;
                int neg = c->lits[j] & 1;
                if ((((y >> v) & 1) ^ neg) == 1) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        if (!ok) continue;
        Bits128 sig = {0ULL, 0ULL};
        for (int j = 0; j < mC; ++j) {
            const Clause3 *c = &f->clauses[cross_cls[j]];
            int right_sat = 0;
            for (int t = 0; t < 3; ++t) {
                int v = c->lits[t] >> 1;
                if (v >= nL) {
                    int neg = c->lits[t] & 1;
                    if ((((y >> (v - nL)) & 1) ^ neg) == 1) { right_sat = 1; break; }
                }
            }
            if (!right_sat) {
                if (j < 64) sig.lo |= (1ULL << j);
                else sig.hi |= (1ULL << (j - 64));
            }
        }
        sigR[sR++] = sig;
    }

    res.s_left = sL;
    res.s_right = sR;
    if (sL == 0 || sR == 0) {
        res.sat = 0;
        free(sigL); free(sigR);
        return res;
    }

    /* Deduplicate crossing signatures */
    qsort(sigL, (size_t)sL, sizeof(Bits128), cmp_bits128);
    int uL = 1;
    for (int i = 1; i < sL; ++i) {
        if (sigL[i].lo != sigL[uL - 1].lo || sigL[i].hi != sigL[uL - 1].hi) {
            sigL[uL++] = sigL[i];
        }
    }
    qsort(sigR, (size_t)sR, sizeof(Bits128), cmp_bits128);
    int uR = 1;
    for (int i = 1; i < sR; ++i) {
        if (sigR[i].lo != sigR[uR - 1].lo || sigR[i].hi != sigR[uR - 1].hi) {
            sigR[uR++] = sigR[i];
        }
    }

    res.unique_left = uL;
    res.unique_right = uR;
    res.f2_rank = f2_rank_128(sigL, uL, mC);
    res.naive_muls = (uint64_t)uL * (uint64_t)uR * (uint64_t)(mC > 0 ? mC : 1);

    if (mC == 0) {
        res.sat = 1;
        res.strassen_muls = 0;
        free(sigL); free(sigR);
        return res;
    }

    /* Choose power-of-2 tile size B for exact tiled Strassen-MM */
    int B = 16;
    while (B < 128 && B < mC && (B < uL || B < uR)) B <<= 1;

    int32_t *tileA = (int32_t *)malloc((size_t)B * (size_t)B * sizeof(int32_t));
    int32_t *tileB = (int32_t *)malloc((size_t)B * (size_t)B * sizeof(int32_t));
    int32_t *tileC = (int32_t *)malloc((size_t)B * (size_t)B * sizeof(int32_t));
    if (!tileA || !tileB || !tileC) { fprintf(stderr, "OOM\n"); exit(1); }

    g_strassen_muls = 0;
    int found_zero = 0;

    for (int i0 = 0; i0 < uL; i0 += B) {
        int i_lim = (i0 + B < uL) ? (i0 + B) : uL;
        for (int j0 = 0; j0 < uR; j0 += B) {
            int j_lim = (j0 + B < uR) ? (j0 + B) : uR;
            memset(tileC, 0, (size_t)B * (size_t)B * sizeof(int32_t));
            for (int k0 = 0; k0 < mC; k0 += B) {
                int k_lim = (k0 + B < mC) ? (k0 + B) : mC;
                memset(tileA, 0, (size_t)B * (size_t)B * sizeof(int32_t));
                memset(tileB, 0, (size_t)B * (size_t)B * sizeof(int32_t));
                for (int i = i0; i < i_lim; ++i) {
                    for (int k = k0; k < k_lim; ++k) {
                        int bit = (k < 64) ? (int)((sigL[i].lo >> k) & 1ULL)
                                           : (int)((sigL[i].hi >> (k - 64)) & 1ULL);
                        tileA[(i - i0) * B + (k - k0)] = bit;
                    }
                }
                for (int k = k0; k < k_lim; ++k) {
                    for (int j = j0; j < j_lim; ++j) {
                        int bit = (k < 64) ? (int)((sigR[j].lo >> k) & 1ULL)
                                           : (int)((sigR[j].hi >> (k - 64)) & 1ULL);
                        tileB[(k - k0) * B + (j - j0)] = bit;
                    }
                }
                strassen_rec(B, tileA, B, tileB, B, tileC, B);
            }
            for (int i = 0; i < i_lim - i0; ++i) {
                for (int j = 0; j < j_lim - j0; ++j) {
                    if (tileC[i * B + j] == 0) found_zero = 1;
                }
            }
        }
    }

    res.sat = found_zero;
    res.strassen_muls = g_strassen_muls;
    free(tileA); free(tileB); free(tileC);
    free(sigL); free(sigR);
    return res;
}

/* Generate bounded-cutwidth 3-CNF (same total density ~4.26n, exactly k_cross crossing clauses) */
static Cnf3 gen_bounded_cutwidth_3sat(int n, int m_total, int k_cross, uint64_t *rng) {
    int nL = n / 2;
    int nR = n - nL;
    int m_local = m_total - k_cross;
    int mL = m_local / 2;
    int mR = m_local - mL;
    Cnf3 f = cnf3_alloc(n, m_total);
    int idx = 0;
    for (int i = 0; i < mL; ++i) {
        int v0 = (int)rng_bound(rng, (uint32_t)nL);
        int v1, v2;
        do { v1 = (int)rng_bound(rng, (uint32_t)nL); } while (v1 == v0);
        do { v2 = (int)rng_bound(rng, (uint32_t)nL); } while (v2 == v0 || v2 == v1);
        f.clauses[idx].lits[0] = (v0 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[1] = (v1 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[2] = (v2 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        idx++;
    }
    for (int i = 0; i < mR; ++i) {
        int v0 = nL + (int)rng_bound(rng, (uint32_t)nR);
        int v1, v2;
        do { v1 = nL + (int)rng_bound(rng, (uint32_t)nR); } while (v1 == v0);
        do { v2 = nL + (int)rng_bound(rng, (uint32_t)nR); } while (v2 == v0 || v2 == v1);
        f.clauses[idx].lits[0] = (v0 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[1] = (v1 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[2] = (v2 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        idx++;
    }
    for (int i = 0; i < k_cross; ++i) {
        int v0 = (int)rng_bound(rng, (uint32_t)nL);
        int v1 = nL + (int)rng_bound(rng, (uint32_t)nR);
        int v2;
        if (i & 1) {
            do { v2 = (int)rng_bound(rng, (uint32_t)nL); } while (v2 == v0);
        } else {
            do { v2 = nL + (int)rng_bound(rng, (uint32_t)nR); } while (v2 == v1);
        }
        f.clauses[idx].lits[0] = (v0 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[1] = (v1 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        f.clauses[idx].lits[2] = (v2 << 1) | (int)(splitmix64_next(rng) & 1ULL);
        idx++;
    }
    return f;
}

/* ACC0/MOD6-filtered crossing formula: local 3-CNFs on x_L and x_R +
 * crossing MOD6 linear gate (sum a_i x_i + sum b_j x_j == target mod 6).
 * Crossing indicator collapses to 6-state matrix (rank <= 6). */
static SplitMmResult eval_split_mm_mod6(int n, int m_local, uint64_t *rng) {
    SplitMmResult res;
    memset(&res, 0, sizeof(res));
    int nL = n / 2;
    int nR = n - nL;
    int NL = 1 << nL;
    int NR = 1 << nR;
    Cnf3 f = gen_bounded_cutwidth_3sat(n, m_local, 0, rng);
    res.m_left = m_local / 2;
    res.m_right = m_local - res.m_left;
    res.m_cross = 6; /* 6 residue channels mod 6 */

    int coeff[MAX_VARS];
    for (int v = 0; v < n; ++v) coeff[v] = 1 + (int)rng_bound(rng, 5u);
    int target = (int)rng_bound(rng, 6u);

    int seenL[6] = {0}, seenR[6] = {0};
    int sL = 0, sR = 0;
    for (int x = 0; x < NL; ++x) {
        int ok = 1;
        for (int k = 0; k < res.m_left; ++k) {
            const Clause3 *c = &f.clauses[k];
            int sat = 0;
            for (int j = 0; j < 3; ++j) {
                int v = c->lits[j] >> 1, neg = c->lits[j] & 1;
                if ((((x >> v) & 1) ^ neg) == 1) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        if (!ok) continue;
        sL++;
        int sum = 0;
        for (int v = 0; v < nL; ++v) if ((x >> v) & 1) sum += coeff[v];
        seenL[sum % 6] = 1;
    }
    for (int y = 0; y < NR; ++y) {
        int ok = 1;
        for (int k = res.m_left; k < m_local; ++k) {
            const Clause3 *c = &f.clauses[k];
            int sat = 0;
            for (int j = 0; j < 3; ++j) {
                int v = (c->lits[j] >> 1) - nL, neg = c->lits[j] & 1;
                if ((((y >> v) & 1) ^ neg) == 1) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        if (!ok) continue;
        sR++;
        int sum = 0;
        for (int v = 0; v < nR; ++v) if ((y >> v) & 1) sum += coeff[nL + v];
        seenR[sum % 6] = 1;
    }

    int uL = 0, uR = 0;
    int rL[6], rR[6];
    for (int r = 0; r < 6; ++r) {
        if (seenL[r]) rL[uL++] = r;
        if (seenR[r]) rR[uR++] = r;
    }
    res.s_left = sL;
    res.s_right = sR;
    res.unique_left = uL;
    res.unique_right = uR;
    res.f2_rank = uL; /* One-hot over Z_6 residues => rank == uL <= 6 */
    res.naive_muls = (uint64_t)uL * (uint64_t)uR * 6ULL;

    /* 6x6 indicator MM: A[i, r] = 1 iff rL[i] == r; B[r, j] = 1 iff (r + rR[j]) % 6 == target */
    int32_t A[64], B[64], C[64];
    memset(A, 0, sizeof(A));
    memset(B, 0, sizeof(B));
    memset(C, 0, sizeof(C));
    for (int i = 0; i < uL; ++i) A[i * 8 + rL[i]] = 1;
    for (int r = 0; r < 6; ++r)
        for (int j = 0; j < uR; ++j)
            if ((r + rR[j]) % 6 == target) B[r * 8 + j] = 1;

    g_strassen_muls = 0;
    strassen_rec(8, A, 8, B, 8, C, 8);
    int sat = 0;
    for (int i = 0; i < uL; ++i)
        for (int j = 0; j < uR; ++j)
            if (C[i * 8 + j] > 0) sat = 1;
    res.sat = sat;
    res.strassen_muls = g_strassen_muls;
    cnf3_free(&f);
    return res;
}

/* =========================================================================
 * 8. Pillar 3: Catalytic-Space DPLL / Unit-Propagation Evaluator
 *    Verified Bit-for-Bit with FIPS 180-4 SHA-256
 * ========================================================================= */
#define CAT_TAPE_WORDS 4096
#define CAT_TAPE_SEED  0xCAFEBABE20261217ULL

typedef struct {
    uint64_t assigned_mask;
    uint64_t val_mask;
    uint64_t nodes;
    uint64_t tape_writes;
    uint64_t tape_uncomputes;
    int n;
    int m;
    int skip_uncompute_flag;
    int skipped_once;
} CatCleanState;

static int cat_dpll_rec(const Cnf3 *f, uint64_t *tape, CatCleanState *st, int depth) {
    st->nodes++;
    uint64_t saved_assigned = st->assigned_mask;
    uint64_t saved_val = st->val_mask;
    uint64_t prop_mask = 0ULL;
    uint64_t prop_val = 0ULL;

    /* Unit propagation using reversible catalytic tape updates */
    int changed = 1;
    int conflict = 0;
    uint64_t clause_acc_delta = 0ULL;

    while (changed && !conflict) {
        changed = 0;
        for (int c = 0; c < f->m; ++c) {
            int sat = 0, un = 0, ulit = -1;
            for (int j = 0; j < 3; ++j) {
                int l = f->clauses[c].lits[j];
                int v = l >> 1;
                if ((st->assigned_mask >> v) & 1ULL) {
                    int bit = (int)((st->val_mask >> v) & 1ULL);
                    if ((bit ^ (l & 1)) == 1) { sat = 1; break; }
                } else {
                    un++;
                    ulit = l;
                }
            }
            if (sat) continue;
            if (un == 0) {
                conflict = 1;
                break;
            }
            if (un == 1) {
                int v = ulit >> 1;
                int b = 1 ^ (ulit & 1);
                st->assigned_mask |= (1ULL << v);
                if (b) st->val_mask |= (1ULL << v);
                else   st->val_mask &= ~(1ULL << v);
                prop_mask |= (1ULL << v);
                if (b) prop_val |= (1ULL << v);

                /* Reversible catalytic tape borrow: fold propagation into opaque tape */
                uint64_t tag = ((uint64_t)(c + 1) << 32) ^ ((uint64_t)(v + 1) << 8) ^ (uint64_t)(b + 1);
                tape[c % CAT_TAPE_WORDS] += tag;
                st->tape_writes++;
                clause_acc_delta += tag;
                changed = 1;
            }
        }
    }

    /* Fold per-level propagation frame into catalytic tape */
    size_t frame_slot = (size_t)(f->m + depth) % CAT_TAPE_WORDS;
    uint64_t frame_word = (prop_mask ^ (prop_val << 1) ^ (uint64_t)(depth + 0x5A5A));
    tape[frame_slot] ^= frame_word;
    st->tape_writes++;

    int result = 0;
    if (!conflict) {
        /* Pick first unassigned variable in first unsatisfied clause (or lowest unassigned) */
        int pick = -1;
        for (int c = 0; c < f->m && pick < 0; ++c) {
            int sat = 0;
            int cand = -1;
            for (int j = 0; j < 3; ++j) {
                int l = f->clauses[c].lits[j];
                int v = l >> 1;
                if ((st->assigned_mask >> v) & 1ULL) {
                    if ((((int)((st->val_mask >> v) & 1ULL)) ^ (l & 1)) == 1) { sat = 1; break; }
                } else if (cand < 0) {
                    cand = v;
                }
            }
            if (!sat && cand >= 0) pick = cand;
        }
        if (pick < 0) {
            result = 1;
        } else {
            size_t vslot = (size_t)(f->m + 128 + pick) % CAT_TAPE_WORDS;
            uint64_t vtag = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)depth << 16) ^ (uint64_t)pick;

            /* Branch 1: pick = 1 */
            tape[vslot] += vtag;
            st->tape_writes++;
            st->assigned_mask |= (1ULL << pick);
            st->val_mask |= (1ULL << pick);
            result = cat_dpll_rec(f, tape, st, depth + 1);
            st->assigned_mask &= ~(1ULL << pick);
            st->val_mask &= ~(1ULL << pick);
            tape[vslot] -= vtag;
            st->tape_uncomputes++;

            if (!result) {
                /* Branch 0: pick = 0 */
                tape[vslot] ^= vtag;
                st->tape_writes++;
                st->assigned_mask |= (1ULL << pick);
                st->val_mask &= ~(1ULL << pick);
                result = cat_dpll_rec(f, tape, st, depth + 1);
                st->assigned_mask &= ~(1ULL << pick);
                tape[vslot] ^= vtag;
                st->tape_uncomputes++;
            }
        }
    }

    /* Exact Uncomputation of catalytic tape frame & per-clause propagation borrows */
    if (st->skip_uncompute_flag && !st->skipped_once && depth == 0) {
        /* Intentional kill-switch: skip uncomputing root frame */
        st->skipped_once = 1;
    } else {
        tape[frame_slot] ^= frame_word;
        st->tape_uncomputes++;
    }

    /* Uncompute per-clause propagation tags by replaying the exact propagation delta */
    if (prop_mask != 0ULL) {
        st->assigned_mask = saved_assigned;
        st->val_mask = saved_val;
        int u_changed = 1;
        uint64_t u_acc = 0ULL;
        while (u_changed) {
            u_changed = 0;
            for (int c = 0; c < f->m; ++c) {
                int sat = 0, un = 0, ulit = -1;
                for (int j = 0; j < 3; ++j) {
                    int l = f->clauses[c].lits[j];
                    int v = l >> 1;
                    if ((st->assigned_mask >> v) & 1ULL) {
                        if ((((int)((st->val_mask >> v) & 1ULL)) ^ (l & 1)) == 1) { sat = 1; break; }
                    } else {
                        un++; ulit = l;
                    }
                }
                if (sat || un != 1) continue;
                int v = ulit >> 1;
                if (!((prop_mask >> v) & 1ULL)) continue;
                int b = 1 ^ (ulit & 1);
                st->assigned_mask |= (1ULL << v);
                if (b) st->val_mask |= (1ULL << v);
                else   st->val_mask &= ~(1ULL << v);
                uint64_t tag = ((uint64_t)(c + 1) << 32) ^ ((uint64_t)(v + 1) << 8) ^ (uint64_t)(b + 1);
                tape[c % CAT_TAPE_WORDS] -= tag;
                st->tape_uncomputes++;
                u_acc += tag;
                u_changed = 1;
            }
        }
        (void)u_acc;
        (void)clause_acc_delta;
    }
    st->assigned_mask = saved_assigned;
    st->val_mask = saved_val;
    return result;
}

/* =========================================================================
 * 9. Main Driver & JSON Emitter
 * ========================================================================= */
int main(int argc, char **argv) {
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt_tape = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
        else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    /* Self-check FIPS 180-4 SHA-256 on NIST vector "abc" */
    {
        Sha256Ctx ctx;
        uint8_t dig[32];
        char hex[65];
        sha256_init(&ctx);
        sha256_update(&ctx, (const uint8_t *)"abc", 3);
        sha256_final(&ctx, dig);
        sha256_hex(dig, hex);
        if (strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0) {
            fprintf(stderr, "FATAL: SHA-256 NIST self-test failed: %s\n", hex);
            return 1;
        }
    }

    /* If a kill-switch is requested, run Pillar 3 directly and verify non-zero exit */
    if (kill_corrupt_tape || kill_skip_uncompute) {
        uint64_t tape[CAT_TAPE_WORDS];
        uint64_t tseed = CAT_TAPE_SEED;
        for (size_t i = 0; i < CAT_TAPE_WORDS; ++i) tape[i] = splitmix64_next(&tseed);
        uint8_t h_before[32], h_after[32];
        char hex_before[65], hex_after[65];
        sha256_u64_tape(tape, CAT_TAPE_WORDS, h_before);
        sha256_hex(h_before, hex_before);

        uint64_t rng = 0x202612170003ULL;
        Cnf3 f = gen_random_3sat(18, 77, &rng);
        CatCleanState st;
        memset(&st, 0, sizeof(st));
        st.n = f.n;
        st.m = f.m;
        st.skip_uncompute_flag = kill_skip_uncompute;
        (void)cat_dpll_rec(&f, tape, &st, 0);
        cnf3_free(&f);

        if (kill_corrupt_tape) {
            tape[1337] ^= 1ULL; /* Flip 1 bit in opaque catalytic tape */
        }

        sha256_u64_tape(tape, CAT_TAPE_WORDS, h_after);
        sha256_hex(h_after, hex_after);
        if (memcmp(h_before, h_after, 32) != 0) {
            fprintf(stderr,
                    "CATALYTIC_INTEGRITY_FAIL: mode=%s before=%s after=%s writes=%llu uncomputes=%llu\n",
                    kill_corrupt_tape ? "kill-corrupt-tape" : "kill-skip-uncompute",
                    hex_before, hex_after,
                    (unsigned long long)st.tape_writes,
                    (unsigned long long)st.tape_uncomputes);
            return kill_corrupt_tape ? 2 : 3;
        }
        fprintf(stderr, "ERROR: kill-switch failed to trigger integrity failure!\n");
        return 0;
    }

    /* Normal full 3-pillar execution -> emit clean JSON to stdout */
    printf("{\n");

    /* ---------------------------------------------------------------------
     * PILLAR 1: Random Critical 3-SAT (m = 4.26n, n = 16..34) +
     *           Tseitin-3-SAT Controls + IPZ Sparsification + Schoning/Biased
     * --------------------------------------------------------------------- */
    printf("  \"pillar1_ipz_cdcl_bsw_walk\": {\n");

    /* 1A: Random Critical 3-SAT CDCL + BSW + Schoning/Biased-Walk */
    printf("    \"critical_3sat_cdcl_walk\": [\n");
    const int p1_ns[] = {16, 18, 20, 22, 24, 26, 28, 30, 32, 34};
    const int p1_trials[] = {24, 24, 24, 24, 24, 20, 16, 12, 10, 8};
    const int num_p1_ns = (int)(sizeof(p1_ns) / sizeof(p1_ns[0]));
    uint64_t rng1 = 0x202612170001ULL;

    for (int ni = 0; ni < num_p1_ns; ++ni) {
        int n = p1_ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int trials = p1_trials[ni];
        int sat_cnt = 0, unsat_cnt = 0;
        double sum_res_all = 0.0, sum_res_unsat = 0.0;
        double sum_learnt_unsat = 0.0, sum_dec_unsat = 0.0;
        double sum_maxw_unsat = 0.0, sum_maxresw_unsat = 0.0;
        double sum_log2_schon = 0.0, sum_log2_biased = 0.0;
        int walk_hits_schon = 0, walk_hits_biased = 0;

        for (int t = 0; t < trials; ++t) {
            Cnf3 f = gen_random_3sat(n, m, &rng1);
            CdclStats st;
            int sat = cdcl_solve(&f, &st, NULL);
            sum_res_all += (double)st.res_steps;
            if (sat) {
                sat_cnt++;
                /* Run Schoning & Biased-Walk on SAT instances */
                int found_s = 0, found_b = 0;
                uint64_t flips_s = run_walk_solver(&f, 0, &rng1, 2000000ULL, &found_s);
                uint64_t flips_b = run_walk_solver(&f, 1, &rng1, 2000000ULL, &found_b);
                if (found_s) {
                    walk_hits_schon++;
                    sum_log2_schon += log2((double)(flips_s > 0 ? flips_s : 1));
                }
                if (found_b) {
                    walk_hits_biased++;
                    sum_log2_biased += log2((double)(flips_b > 0 ? flips_b : 1));
                }
            } else {
                unsat_cnt++;
                sum_res_unsat += (double)st.res_steps;
                sum_learnt_unsat += (double)st.learned_clauses;
                sum_dec_unsat += (double)st.decisions;
                sum_maxw_unsat += (double)st.max_learned_width;
                sum_maxresw_unsat += (double)st.max_res_width;
            }
            cnf3_free(&f);
        }

        double mean_res_unsat = unsat_cnt > 0 ? sum_res_unsat / (double)unsat_cnt : 0.0;
        double mean_learnt_unsat = unsat_cnt > 0 ? sum_learnt_unsat / (double)unsat_cnt : 0.0;
        double mean_dec_unsat = unsat_cnt > 0 ? sum_dec_unsat / (double)unsat_cnt : 0.0;
        double mean_maxw_unsat = unsat_cnt > 0 ? sum_maxw_unsat / (double)unsat_cnt : 0.0;
        double mean_maxresw_unsat = unsat_cnt > 0 ? sum_maxresw_unsat / (double)unsat_cnt : 0.0;
        double bsw_exp_term = (mean_maxresw_unsat > 3.0)
            ? ((mean_maxresw_unsat - 3.0) * (mean_maxresw_unsat - 3.0)) / (double)n : 0.0;
        double gmean_schon = walk_hits_schon > 0 ? pow(2.0, sum_log2_schon / (double)walk_hits_schon) : 0.0;
        double gmean_biased = walk_hits_biased > 0 ? pow(2.0, sum_log2_biased / (double)walk_hits_biased) : 0.0;

        printf("      {\"n\": %d, \"m\": %d, \"trials\": %d, \"sat\": %d, \"unsat\": %d, "
               "\"mean_res_steps_all\": %.3f, \"mean_res_steps_unsat\": %.3f, "
               "\"mean_learned_unsat\": %.3f, \"mean_decisions_unsat\": %.3f, "
               "\"mean_max_learned_width_unsat\": %.3f, \"mean_max_res_width_unsat\": %.3f, "
               "\"bsw_w_minus_3_sq_over_n\": %.4f, "
               "\"schoning_hits\": %d, \"schoning_gmean_flips\": %.3f, "
               "\"biased_walk_hits\": %d, \"biased_walk_gmean_flips\": %.3f}%s\n",
               n, m, trials, sat_cnt, unsat_cnt,
               sum_res_all / (double)trials, mean_res_unsat,
               mean_learnt_unsat, mean_dec_unsat,
               mean_maxw_unsat, mean_maxresw_unsat,
               bsw_exp_term,
               walk_hits_schon, gmean_schon,
               walk_hits_biased, gmean_biased,
               (ni + 1 < num_p1_ns) ? "," : "");
    }
    printf("    ],\n");

    /* 1B: Structured Tseitin-3-SAT Controls (Bounded-Treewidth Ladder vs Random 3-Regular Expander) */
    printf("    \"tseitin_3sat_controls\": [\n");
    const int ts_ks[] = {6, 7, 8, 9, 10, 11};
    const int num_ts_ks = (int)(sizeof(ts_ks) / sizeof(ts_ks[0]));
    uint64_t rng_ts = 0x202612170002ULL;

    for (int ki = 0; ki < num_ts_ks; ++ki) {
        int k = ts_ks[ki];
        int n = 3 * k;
        int m = 8 * k;

        /* Ladder (tw = 3) */
        Cnf3 fl = gen_tseitin_ladder_3sat(k);
        CdclStats stl;
        int sat_l = cdcl_solve(&fl, &stl, NULL);
        cnf3_free(&fl);

        /* Expander (average over 4 random 3-regular graphs) */
        int exp_trials = 4;
        int exp_all_unsat = 1;
        double sum_exp_res = 0.0, sum_exp_learnt = 0.0, sum_exp_maxw = 0.0, sum_exp_maxresw = 0.0;
        for (int t = 0; t < exp_trials; ++t) {
            Cnf3 fe = gen_tseitin_expander_3sat(k, &rng_ts);
            CdclStats ste;
            int sat_e = cdcl_solve(&fe, &ste, NULL);
            if (sat_e != 0) exp_all_unsat = 0;
            sum_exp_res += (double)ste.res_steps;
            sum_exp_learnt += (double)ste.learned_clauses;
            sum_exp_maxw += (double)ste.max_learned_width;
            sum_exp_maxresw += (double)ste.max_res_width;
            cnf3_free(&fe);
        }
        double em_res = sum_exp_res / (double)exp_trials;
        double em_learnt = sum_exp_learnt / (double)exp_trials;
        double em_maxw = sum_exp_maxw / (double)exp_trials;
        double em_maxresw = sum_exp_maxresw / (double)exp_trials;

        printf("      {\"k\": %d, \"n\": %d, \"m\": %d, "
               "\"ladder_sat\": %d, \"ladder_res_steps\": %llu, \"ladder_learned\": %llu, "
               "\"ladder_max_res_width\": %d, "
               "\"expander_all_unsat\": %d, \"expander_mean_res_steps\": %.3f, "
               "\"expander_mean_learned\": %.3f, \"expander_mean_max_learned_width\": %.3f, "
               "\"expander_mean_max_res_width\": %.3f}%s\n",
               k, n, m,
               sat_l, (unsigned long long)stl.res_steps, (unsigned long long)stl.learned_clauses,
               stl.max_res_width,
               exp_all_unsat, em_res, em_learnt, em_maxw, em_maxresw,
               (ki + 1 < num_ts_ks) ? "," : "");
    }
    printf("    ],\n");

    /* 1C: Exact IPZ Sparsification Lemma Blowup on Critical 3-SAT (m = 4.26n) */
    printf("    \"ipz_sparsification_blowup\": [\n");
    const int ipz_ns[] = {16, 18, 20, 22, 24, 26};
    const int num_ipz_ns = (int)(sizeof(ipz_ns) / sizeof(ipz_ns[0]));
    uint64_t rng_ipz = 0x202612170004ULL;
    int ipz_sat_equiv_checked = 0, ipz_sat_equiv_passed = 0;

    for (int ni = 0; ni < num_ipz_ns; ++ni) {
        int n = ipz_ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int trials = 8;
        double sum_leaves_t5 = 0.0, sum_log2_t5 = 0.0;
        double sum_leaves_t6 = 0.0, sum_log2_t6 = 0.0;
        int max_ldeg_t5 = 0, max_ldeg_t6 = 0;
        int equiv_ok = 1;

        for (int t = 0; t < trials; ++t) {
            Cnf3 f = gen_random_3sat(n, m, &rng_ipz);
            SmallClause cls[256];
            for (int i = 0; i < m; ++i) {
                cls[i].len = 3;
                cls[i].lits[0] = f.clauses[i].lits[0];
                cls[i].lits[1] = f.clauses[i].lits[1];
                cls[i].lits[2] = f.clauses[i].lits[2];
            }
            int ref_sat = -1;
            if (n <= 20) {
                CdclStats tmp;
                ref_sat = cdcl_solve(&f, &tmp, NULL);
            }

            IpzCtx c5;
            memset(&c5, 0, sizeof(c5));
            c5.n = n; c5.theta1 = 5; c5.theta2 = 3;
            c5.leaf_cap = 200000ULL;
            c5.check_sat = (n <= 20) ? 1 : 0;
            ipz_recurse(&c5, cls, m);
            sum_leaves_t5 += (double)c5.leaves;
            sum_log2_t5 += log2((double)(c5.leaves > 0 ? c5.leaves : 1));
            if (c5.max_leaf_deg > max_ldeg_t5) max_ldeg_t5 = c5.max_leaf_deg;

            if (n <= 20) {
                ipz_sat_equiv_checked++;
                if (c5.any_leaf_sat == ref_sat) ipz_sat_equiv_passed++;
                else equiv_ok = 0;
            }

            IpzCtx c6;
            memset(&c6, 0, sizeof(c6));
            c6.n = n; c6.theta1 = 6; c6.theta2 = 3;
            c6.leaf_cap = 200000ULL;
            c6.check_sat = 0;
            ipz_recurse(&c6, cls, m);
            sum_leaves_t6 += (double)c6.leaves;
            sum_log2_t6 += log2((double)(c6.leaves > 0 ? c6.leaves : 1));
            if (c6.max_leaf_deg > max_ldeg_t6) max_ldeg_t6 = c6.max_leaf_deg;

            cnf3_free(&f);
        }

        printf("      {\"n\": %d, \"m\": %d, \"trials\": %d, "
               "\"theta5_mean_leaves\": %.3f, \"theta5_mean_log2_leaves\": %.4f, \"theta5_max_leaf_deg\": %d, "
               "\"theta6_mean_leaves\": %.3f, \"theta6_mean_log2_leaves\": %.4f, \"theta6_max_leaf_deg\": %d, "
               "\"sat_equiv_ok\": %d}%s\n",
               n, m, trials,
               sum_leaves_t5 / (double)trials, sum_log2_t5 / (double)trials, max_ldeg_t5,
               sum_leaves_t6 / (double)trials, sum_log2_t6 / (double)trials, max_ldeg_t6,
               equiv_ok,
               (ni + 1 < num_ipz_ns) ? "," : "");
    }
    printf("    ],\n");
    printf("    \"ipz_sat_equiv_checked\": %d,\n", ipz_sat_equiv_checked);
    printf("    \"ipz_sat_equiv_passed\": %d\n", ipz_sat_equiv_passed);
    printf("  },\n");

    /* ---------------------------------------------------------------------
     * PILLAR 2: Williams ACC0-SAT Split-(n/2, n/2) Batched Poly & Strassen-MM
     * --------------------------------------------------------------------- */
    printf("  \"pillar2_williams_split_strassen_mm\": {\n");
    printf("    \"scaling\": [\n");
    const int p2_ns[] = {12, 14, 16, 18, 20, 22, 24};
    const int num_p2_ns = (int)(sizeof(p2_ns) / sizeof(p2_ns[0]));
    uint64_t rng2 = 0x202612170005ULL;
    int p2_cdcl_checked = 0, p2_cdcl_agreed = 0;

    for (int ni = 0; ni < num_p2_ns; ++ni) {
        int n = p2_ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int trials = (n <= 20) ? 6 : 4;

        double c_mcross = 0, c_uL = 0, c_uR = 0, c_rank = 0, c_smul = 0, c_nmul = 0;
        double b_mcross = 0, b_uL = 0, b_uR = 0, b_rank = 0, b_smul = 0, b_nmul = 0;
        double a_mcross = 0, a_uL = 0, a_uR = 0, a_rank = 0, a_smul = 0, a_nmul = 0;

        for (int t = 0; t < trials; ++t) {
            /* (a) Random critical 3-CNF (m = 4.26n) */
            Cnf3 fc = gen_random_3sat(n, m, &rng2);
            SplitMmResult rc = eval_split_mm_3cnf(&fc);
            CdclStats stc;
            int sat_c = cdcl_solve(&fc, &stc, NULL);
            p2_cdcl_checked++;
            if (rc.sat == sat_c) p2_cdcl_agreed++;
            c_mcross += rc.m_cross; c_uL += rc.unique_left; c_uR += rc.unique_right;
            c_rank += rc.f2_rank; c_smul += (double)rc.strassen_muls; c_nmul += (double)rc.naive_muls;
            cnf3_free(&fc);

            /* (b) Bounded-cutwidth 3-CNF (k_cross = 4, same total m = 4.26n) */
            Cnf3 fb = gen_bounded_cutwidth_3sat(n, m, 4, &rng2);
            SplitMmResult rb = eval_split_mm_3cnf(&fb);
            CdclStats stb;
            int sat_b = cdcl_solve(&fb, &stb, NULL);
            p2_cdcl_checked++;
            if (rb.sat == sat_b) p2_cdcl_agreed++;
            b_mcross += rb.m_cross; b_uL += rb.unique_left; b_uR += rb.unique_right;
            b_rank += rb.f2_rank; b_smul += (double)rb.strassen_muls; b_nmul += (double)rb.naive_muls;
            cnf3_free(&fb);

            /* (c) Low-degree ACC0/MOD6-filtered crossing formula */
            SplitMmResult ra = eval_split_mm_mod6(n, m - 4, &rng2);
            a_mcross += ra.m_cross; a_uL += ra.unique_left; a_uR += ra.unique_right;
            a_rank += ra.f2_rank; a_smul += (double)ra.strassen_muls; a_nmul += (double)ra.naive_muls;
        }

        double dt = (double)trials;
        printf("      {\"n\": %d, \"m\": %d, \"trials\": %d, "
               "\"critical_mean_m_cross\": %.2f, \"critical_mean_unique_L\": %.2f, \"critical_mean_unique_R\": %.2f, "
               "\"critical_mean_f2_rank\": %.2f, \"critical_mean_strassen_muls\": %.1f, \"critical_mean_naive_muls\": %.1f, "
               "\"cutwidth4_mean_m_cross\": %.2f, \"cutwidth4_mean_unique_L\": %.2f, \"cutwidth4_mean_unique_R\": %.2f, "
               "\"cutwidth4_mean_f2_rank\": %.2f, \"cutwidth4_mean_strassen_muls\": %.1f, "
               "\"mod6_mean_m_cross\": %.2f, \"mod6_mean_unique_L\": %.2f, \"mod6_mean_unique_R\": %.2f, "
               "\"mod6_mean_f2_rank\": %.2f, \"mod6_mean_strassen_muls\": %.1f}%s\n",
               n, m, trials,
               c_mcross / dt, c_uL / dt, c_uR / dt, c_rank / dt, c_smul / dt, c_nmul / dt,
               b_mcross / dt, b_uL / dt, b_uR / dt, b_rank / dt, b_smul / dt,
               a_mcross / dt, a_uL / dt, a_uR / dt, a_rank / dt, a_smul / dt,
               (ni + 1 < num_p2_ns) ? "," : "");
    }
    printf("    ],\n");
    printf("    \"cdcl_agreement_checked\": %d,\n", p2_cdcl_checked);
    printf("    \"cdcl_agreement_passed\": %d\n", p2_cdcl_agreed);
    printf("  },\n");

    /* ---------------------------------------------------------------------
     * PILLAR 3: Catalytic-Space DPLL / Unit-Propagation Evaluator
     *           (FIPS 180-4 SHA-256 Verified over SplitMix64 Tape)
     * --------------------------------------------------------------------- */
    printf("  \"pillar3_catalytic_dpll_sha256\": {\n");
    uint64_t tape[CAT_TAPE_WORDS];
    uint64_t tseed = CAT_TAPE_SEED;
    for (size_t i = 0; i < CAT_TAPE_WORDS; ++i) tape[i] = splitmix64_next(&tseed);

    uint8_t h_before[32], h_after[32];
    char hex_before[65], hex_after[65];
    sha256_u64_tape(tape, CAT_TAPE_WORDS, h_before);
    sha256_hex(h_before, hex_before);

    const int p3_ns[] = {16, 18, 20, 22, 24, 26, 28, 30, 32};
    const int num_p3_ns = (int)(sizeof(p3_ns) / sizeof(p3_ns[0]));
    uint64_t rng3 = 0x202612170006ULL;
    int cat_checked = 0, cat_agreed = 0;
    uint64_t total_writes = 0, total_uncomputes = 0;
    size_t max_cdcl_bytes = 0;

    printf("    \"tape_words\": %d,\n", CAT_TAPE_WORDS);
    printf("    \"tape_bytes\": %d,\n", CAT_TAPE_WORDS * 8);
    printf("    \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)CAT_TAPE_SEED);
    printf("    \"clean_state_bytes\": %zu,\n", sizeof(CatCleanState));
    printf("    \"tape_sha256_before\": \"%s\",\n", hex_before);
    printf("    \"scaling\": [\n");

    for (int ni = 0; ni < num_p3_ns; ++ni) {
        int n = p3_ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int trials = 16;
        double sum_nodes = 0.0, sum_log2_nodes = 0.0;
        double sum_nodes_unsat = 0.0, sum_log2_nodes_unsat = 0.0;
        double sum_cdcl_bytes = 0.0;
        int n_sat = 0, n_unsat = 0;

        for (int t = 0; t < trials; ++t) {
            Cnf3 f = gen_random_3sat(n, m, &rng3);
            CdclStats st_ref;
            int sat_ref = cdcl_solve(&f, &st_ref, NULL);
            if (st_ref.peak_bytes > max_cdcl_bytes) max_cdcl_bytes = st_ref.peak_bytes;
            sum_cdcl_bytes += (double)st_ref.peak_bytes;

            CatCleanState cst;
            memset(&cst, 0, sizeof(cst));
            cst.n = n;
            cst.m = m;
            int sat_cat = cat_dpll_rec(&f, tape, &cst, 0);

            cat_checked++;
            if (sat_cat == sat_ref) cat_agreed++;
            double l2n = log2((double)(cst.nodes > 0 ? cst.nodes : 1));
            if (sat_cat) {
                n_sat++;
            } else {
                n_unsat++;
                sum_nodes_unsat += (double)cst.nodes;
                sum_log2_nodes_unsat += l2n;
            }

            sum_nodes += (double)cst.nodes;
            sum_log2_nodes += l2n;
            total_writes += cst.tape_writes;
            total_uncomputes += cst.tape_uncomputes;
            cnf3_free(&f);
        }

        double m_unsat = n_unsat > 0 ? sum_nodes_unsat / (double)n_unsat : 0.0;
        double ml2_unsat = n_unsat > 0 ? sum_log2_nodes_unsat / (double)n_unsat : 0.0;
        printf("      {\"n\": %d, \"m\": %d, \"trials\": %d, \"sat\": %d, \"unsat\": %d, "
               "\"mean_cat_nodes\": %.3f, \"mean_log2_cat_nodes\": %.4f, "
               "\"mean_cat_nodes_unsat\": %.3f, \"mean_log2_cat_nodes_unsat\": %.4f, "
               "\"mean_cdcl_peak_bytes\": %.1f}%s\n",
               n, m, trials, n_sat, n_unsat,
               sum_nodes / (double)trials, sum_log2_nodes / (double)trials,
               m_unsat, ml2_unsat,
               sum_cdcl_bytes / (double)trials,
               (ni + 1 < num_p3_ns) ? "," : "");
    }
    printf("    ],\n");

    sha256_u64_tape(tape, CAT_TAPE_WORDS, h_after);
    sha256_hex(h_after, hex_after);
    int sha_exact = (memcmp(h_before, h_after, 32) == 0) ? 1 : 0;

    printf("    \"tape_sha256_after\": \"%s\",\n", hex_after);
    printf("    \"sha256_bit_exact_match\": %d,\n", sha_exact);
    printf("    \"total_tape_writes\": %llu,\n", (unsigned long long)total_writes);
    printf("    \"total_tape_uncomputes\": %llu,\n", (unsigned long long)total_uncomputes);
    printf("    \"cdcl_agreement_checked\": %d,\n", cat_checked);
    printf("    \"cdcl_agreement_passed\": %d,\n", cat_agreed);
    printf("    \"max_cdcl_peak_bytes\": %zu,\n", max_cdcl_bytes);
    printf("    \"clean_space_compression_ratio\": %.2f\n",
           (double)max_cdcl_bytes / (double)sizeof(CatCleanState));
    printf("  }\n");
    printf("}\n");

    if (!sha_exact) {
        fprintf(stderr, "FATAL: Catalytic tape SHA-256 mismatch on normal run!\n");
        return 4;
    }
    return 0;
}
