/*
 * pillar1_williams_poly_circuit_sat.c
 *
 * Constructive Mechanism 1: Williams-Style Polynomial-Method Batch-Evaluation
 * Circuit-SAT Solver in C99.
 *
 * Covers three circuit families across n = 14, 16, 18, 20, 22:
 *   1. AC0[2] / GF(2) parity-AND circuits (with degree sweep d = 2..d_max)
 *   2. Sym+ threshold-of-AND circuits over Z_p (p = 65521)
 *   3. Sparse k-CNF (3-CNF) circuits via variable-split + bit-packed RMM
 *
 * Verifies 100% exact SAT/UNSAT witness parity against an independent
 * exhaustive truth-table reference evaluator.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SplitMix64 deterministic PRNG */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1U);
        c++;
    }
    return c;
}

static uint64_t nchoosek(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    uint64_t r = 1;
    for (int i = 1; i <= k; i++) {
        r = r * (uint64_t)(n - k + i) / (uint64_t)i;
    }
    return r;
}

static uint64_t sum_binom(int n, int d) {
    uint64_t s = 0;
    int lim = d < n ? d : n;
    for (int k = 0; k <= lim; k++) {
        s += nchoosek(n, k);
    }
    return s;
}

/* =========================================================================
 * Family 1: AC0[2] / GF(2) Parity-AND Circuit
 *   C(x) = XOR_{t=0}^{num_terms-1} AND_{i in terms[t]} x_i  (mod 2)
 * ========================================================================= */

typedef struct {
    int n;
    int degree;
    int num_terms;
    uint32_t *terms; /* bitmask of variables in each AND gate */
} Gf2Circuit;

static int gf2_eval_point(const Gf2Circuit *c, uint32_t x) {
    int acc = 0;
    for (int i = 0; i < c->num_terms; i++) {
        uint32_t m = c->terms[i];
        if ((x & m) == m) {
            acc ^= 1;
        }
    }
    return acc;
}

/* Independent 64-way bit-sliced exact exhaustive truth-table verifier */
static int gf2_bruteforce_sat(const Gf2Circuit *c, uint32_t *witness_out) {
    uint32_t total = 1U << c->n;
    uint32_t chunks = total >> 6;
    for (uint32_t blk = 0; blk < chunks; blk++) {
        uint32_t base = blk << 6;
        uint64_t val = 0ULL;
        for (int t = 0; t < c->num_terms; t++) {
            uint32_t m = c->terms[t];
            uint32_t hi = m >> 6;
            if (((base >> 6) & hi) != hi) {
                continue;
            }
            uint32_t lo = m & 63U;
            /* Evaluate lo mask across 64 lanes */
            uint64_t lane = ~0ULL;
            if (lo & 1U)  lane &= 0xAAAAAAAAAAAAAAAAULL;
            if (lo & 2U)  lane &= 0xCCCCCCCCCCCCCCCCULL;
            if (lo & 4U)  lane &= 0xF0F0F0F0F0F0F0F0ULL;
            if (lo & 8U)  lane &= 0xFF00FF00FF00FF00ULL;
            if (lo & 16U) lane &= 0xFFFF0000FFFF0000ULL;
            if (lo & 32U) lane &= 0xFFFFFFFF00000000ULL;
            val ^= lane;
        }
        if (val != 0ULL) {
            for (int b = 0; b < 64; b++) {
                if ((val >> b) & 1ULL) {
                    *witness_out = base | (uint32_t)b;
                    return 1;
                }
            }
        }
    }
    *witness_out = 0U;
    return 0;
}

typedef struct {
    int sat;
    uint32_t witness;
    int n1;
    int n2;
    uint64_t k_monomials;
    uint64_t ops_word;
    uint64_t ops_scalar;
} WilliamsResult;

/*
 * Williams Polynomial-Method Batch-Evaluation Solver for GF(2) Parity-AND:
 * Split x = (u, v) with |u| = n1 (low bits), |v| = n2 (high bits).
 * Write C(u, v) = sum_{S subset [n2], |S| <= d} Q_S(u) * prod_{j in S} v_j.
 * Pack 64 inner monomials S per uint64_t word, accumulate outer ANF
 * coefficients for all S, then batch-evaluate Q_S(u) for ALL u in {0,1}^{n1}
 * simultaneously via 64-bit word-packed Fast Mobius Transform (FMT).
 * C is SAT iff some Q_S(u) == 1; taking minimal |S| with Q_S(u*) == 1 gives
 * an exact witness (u*, v* = S).
 */
static WilliamsResult gf2_williams_solve(const Gf2Circuit *c) {
    WilliamsResult res;
    memset(&res, 0, sizeof(res));

    /* Choose split (n1, n2) minimizing word-packed FMT work:
     * W(n2, d) * n1 * 2^{n1} */
    int best_n1 = c->n;
    int best_n2 = 0;
    double best_cost = 1e30;
    for (int n2 = 0; n2 <= c->n - 4; n2++) {
        int n1 = c->n - n2;
        uint64_t k = sum_binom(n2, c->degree);
        if (k > 65536ULL) continue; /* keep monomial table bounded */
        uint64_t w = (k + 63ULL) / 64ULL;
        double cost = (double)w * (double)(n1 > 0 ? n1 : 1) * (double)(1ULL << n1)
                    + (double)c->num_terms;
        if (cost < best_cost) {
            best_cost = cost;
            best_n1 = n1;
            best_n2 = n2;
        }
    }

    int n1 = best_n1;
    int n2 = best_n2;
    uint32_t outer_sz = 1U << n1;
    uint32_t inner_sz = 1U << n2;
    uint32_t u_mask_all = outer_sz - 1U;

    /* Index all inner monomials S subset [n2] with |S| <= d in increasing
     * order of cardinality |S| so lowest-index set bit is minimal degree. */
    int32_t *v_to_idx = (int32_t *)malloc((size_t)inner_sz * sizeof(int32_t));
    uint32_t *idx_to_v = NULL;
    if (!v_to_idx) {
        fprintf(stderr, "OOM v_to_idx\n");
        exit(1);
    }
    for (uint32_t v = 0; v < inner_sz; v++) v_to_idx[v] = -1;

    uint64_t k_mon = sum_binom(n2, c->degree);
    idx_to_v = (uint32_t *)malloc((size_t)k_mon * sizeof(uint32_t));
    if (!idx_to_v) {
        fprintf(stderr, "OOM idx_to_v\n");
        exit(1);
    }
    uint64_t idx_cnt = 0;
    for (int deg = 0; deg <= c->degree && deg <= n2; deg++) {
        for (uint32_t v = 0; v < inner_sz; v++) {
            if (popcount32(v) == deg) {
                v_to_idx[v] = (int32_t)idx_cnt;
                idx_to_v[idx_cnt] = v;
                idx_cnt++;
            }
        }
    }

    uint64_t words = (idx_cnt + 63ULL) / 64ULL;
    uint64_t *tbl = (uint64_t *)calloc((size_t)outer_sz * (size_t)words, sizeof(uint64_t));
    if (!tbl) {
        fprintf(stderr, "OOM tbl\n");
        exit(1);
    }

    uint64_t ops_word = 0;
    uint64_t ops_scalar = 0;

    /* Accumulate polynomial terms into ANF table */
    for (int t = 0; t < c->num_terms; t++) {
        uint32_t m = c->terms[t];
        uint32_t u = m & u_mask_all;
        uint32_t v = m >> n1;
        int32_t k = v_to_idx[v];
        if (k >= 0) {
            uint64_t w = (uint64_t)k >> 6;
            uint64_t b = (uint64_t)k & 63ULL;
            tbl[(uint64_t)u * words + w] ^= (1ULL << b);
            ops_word++;
            ops_scalar++;
        }
    }

    /* 64-bit word-packed Fast Mobius Transform (FMT) over GF(2) on u */
    for (int bit = 0; bit < n1; bit++) {
        uint32_t step = 1U << bit;
        for (uint32_t mask = 0; mask < outer_sz; mask++) {
            if (mask & step) {
                uint64_t *dst = &tbl[(uint64_t)mask * words];
                const uint64_t *src = &tbl[(uint64_t)(mask ^ step) * words];
                for (uint64_t w = 0; w < words; w++) {
                    dst[w] ^= src[w];
                }
                ops_word += words;
                ops_scalar += idx_cnt;
            }
        }
    }

    /* Scan for first non-zero word -> minimal-degree S gives exact witness */
    int found = 0;
    uint32_t witness = 0U;
    for (uint32_t u = 0; u < outer_sz && !found; u++) {
        const uint64_t *row = &tbl[(uint64_t)u * words];
        for (uint64_t w = 0; w < words; w++) {
            ops_word++;
            if (row[w] != 0ULL) {
                uint64_t bits = row[w];
                int b = 0;
                while (((bits >> b) & 1ULL) == 0ULL) b++;
                uint64_t mon_id = (w << 6) + (uint64_t)b;
                uint32_t v = idx_to_v[mon_id];
                witness = u | (v << n1);
                found = 1;
                break;
            }
        }
    }

    free(tbl);
    free(idx_to_v);
    free(v_to_idx);

    res.sat = found;
    res.witness = witness;
    res.n1 = n1;
    res.n2 = n2;
    res.k_monomials = idx_cnt;
    res.ops_word = ops_word;
    res.ops_scalar = ops_scalar;
    return res;
}

/* =========================================================================
 * Family 2: Sym+ Threshold-of-AND Circuits over Z_p (p = 65521)
 *   C(x) = [ sum_{t=0}^{M-1} AND_{i in pos_t} x_i * AND_{j in neg_t} (1-x_j) >= tau ]
 * ========================================================================= */

typedef struct {
    int n;
    int degree;
    int num_terms;
    int tau;
    uint32_t *pos_mask;
    uint32_t *neg_mask;
} SymPlusCircuit;

static int symplus_eval_point(const SymPlusCircuit *c, uint32_t x) {
    int sum = 0;
    for (int t = 0; t < c->num_terms; t++) {
        if (((x & c->pos_mask[t]) == c->pos_mask[t]) &&
            ((x & c->neg_mask[t]) == 0U)) {
            sum++;
        }
    }
    return sum >= c->tau ? 1 : 0;
}

static int symplus_bruteforce_sat(const SymPlusCircuit *c, uint32_t *witness_out) {
    uint32_t total = 1U << c->n;
    for (uint32_t x = 0; x < total; x++) {
        if (symplus_eval_point(c, x)) {
            *witness_out = x;
            return 1;
        }
    }
    *witness_out = 0U;
    return 0;
}

/*
 * Williams-style Z_p FMT Batch-Evaluation Solver for Sym+ Threshold-of-AND:
 * Split x = (u, v) with |u| = n1, |v| = n2.
 * Group terms by distinct inner literal masks (v_pos, v_neg) -> B groups.
 * For each group b, expand its outer polynomial c_b(u) over Z_p across ALL
 * u in {0,1}^{n1} via integer Fast Mobius Transform (FMT):
 *   A term with (u_pos, u_neg) is expanded using (1 - u_j) over Z_p
 *   (or dual Mobius transform: accumulate at u_pos with inclusion-exclusion
 *   on u_neg, then run upward FMT).
 * For each u, compute exact upper bound UB(u) = sum_b c_b(u).
 * If UB(u) < tau, prune all 2^{n2} inner assignments immediately!
 * Otherwise, evaluate S(u, v) over v in {0,1}^{n2} via inner FMT over Z_p.
 */
static WilliamsResult symplus_williams_solve(const SymPlusCircuit *c) {
    WilliamsResult res;
    memset(&res, 0, sizeof(res));

    int n1 = c->n / 2;
    int n2 = c->n - n1;
    uint32_t outer_sz = 1U << n1;
    uint32_t inner_sz = 1U << n2;
    uint32_t u_all = outer_sz - 1U;

    /* Identify distinct inner masks (v_pos, v_neg) */
    uint32_t *g_vpos = (uint32_t *)malloc((size_t)c->num_terms * sizeof(uint32_t));
    uint32_t *g_vneg = (uint32_t *)malloc((size_t)c->num_terms * sizeof(uint32_t));
    int *term_grp = (int *)malloc((size_t)c->num_terms * sizeof(int));
    if (!g_vpos || !g_vneg || !term_grp) {
        fprintf(stderr, "OOM symplus groups\n");
        exit(1);
    }
    int num_grp = 0;
    for (int t = 0; t < c->num_terms; t++) {
        uint32_t vp = c->pos_mask[t] >> n1;
        uint32_t vn = c->neg_mask[t] >> n1;
        int found = -1;
        for (int g = 0; g < num_grp; g++) {
            if (g_vpos[g] == vp && g_vneg[g] == vn) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = num_grp++;
            g_vpos[found] = vp;
            g_vneg[found] = vn;
        }
        term_grp[t] = found;
    }

    int32_t *c_tbl = (int32_t *)calloc((size_t)num_grp * (size_t)outer_sz, sizeof(int32_t));
    int32_t *inner_buf = (int32_t *)malloc((size_t)inner_sz * sizeof(int32_t));
    if (!c_tbl || !inner_buf) {
        fprintf(stderr, "OOM symplus tables\n");
        exit(1);
    }

    uint64_t ops = 0;
    const int32_t MOD_P = 65521;

    /* Populate outer ANF over Z_p for each group b:
     * prod_{i in up} u_i * prod_{j in un} (1 - u_j)
     * = sum_{S subset un} (-1)^{|S|} prod_{i in up U S} u_i */
    for (int t = 0; t < c->num_terms; t++) {
        uint32_t up = c->pos_mask[t] & u_all;
        uint32_t un = c->neg_mask[t] & u_all;
        int g = term_grp[t];
        int32_t *row = &c_tbl[(size_t)g * (size_t)outer_sz];
        /* Iterate over all subsets S of un */
        uint32_t sub = un;
        for (;;) {
            int sign = (popcount32(sub) & 1) ? -1 : 1;
            int32_t v = row[up | sub] + sign;
            if (v >= MOD_P) v -= MOD_P;
            if (v < 0) v += MOD_P;
            row[up | sub] = v;
            ops++;
            if (sub == 0U) break;
            sub = (sub - 1U) & un;
        }
    }

    /* Fast Mobius Transform (FMT) over Z_p for each group */
    for (int g = 0; g < num_grp; g++) {
        int32_t *row = &c_tbl[(size_t)g * (size_t)outer_sz];
        for (int bit = 0; bit < n1; bit++) {
            uint32_t step = 1U << bit;
            for (uint32_t mask = 0; mask < outer_sz; mask++) {
                if (mask & step) {
                    int32_t v = row[mask] + row[mask ^ step];
                    if (v >= MOD_P) v -= MOD_P;
                    row[mask] = v;
                    ops++;
                }
            }
        }
    }

    /* Check upper bound UB(u) for each u; only run inner FMT if UB(u) >= tau */
    int sat = 0;
    uint32_t witness = 0U;
    for (uint32_t u = 0; u < outer_sz && !sat; u++) {
        int32_t ub = 0;
        for (int g = 0; g < num_grp; g++) {
            ub += c_tbl[(size_t)g * (size_t)outer_sz + u];
        }
        ops += (uint64_t)num_grp;
        if (ub < c->tau) {
            continue;
        }
        /* Evaluate S(u, v) for all v via inner FMT over Z_p */
        memset(inner_buf, 0, (size_t)inner_sz * sizeof(int32_t));
        for (int g = 0; g < num_grp; g++) {
            int32_t coeff = c_tbl[(size_t)g * (size_t)outer_sz + u];
            if (coeff == 0) continue;
            uint32_t vp = g_vpos[g];
            uint32_t vn = g_vneg[g];
            uint32_t sub = vn;
            for (;;) {
                int32_t delta = (popcount32(sub) & 1) ? (MOD_P - coeff) : coeff;
                int32_t val = inner_buf[vp | sub] + delta;
                if (val >= MOD_P) val -= MOD_P;
                inner_buf[vp | sub] = val;
                ops++;
                if (sub == 0U) break;
                sub = (sub - 1U) & vn;
            }
        }
        for (int bit = 0; bit < n2; bit++) {
            uint32_t step = 1U << bit;
            for (uint32_t mask = 0; mask < inner_sz; mask++) {
                if (mask & step) {
                    int32_t val = inner_buf[mask] + inner_buf[mask ^ step];
                    if (val >= MOD_P) val -= MOD_P;
                    inner_buf[mask] = val;
                    ops++;
                }
            }
        }
        for (uint32_t v = 0; v < inner_sz; v++) {
            ops++;
            if (inner_buf[v] >= c->tau) {
                sat = 1;
                witness = u | (v << n1);
                break;
            }
        }
    }

    free(inner_buf);
    free(c_tbl);
    free(term_grp);
    free(g_vneg);
    free(g_vpos);

    res.sat = sat;
    res.witness = witness;
    res.n1 = n1;
    res.n2 = n2;
    res.k_monomials = (uint64_t)num_grp;
    res.ops_word = ops;
    res.ops_scalar = ops;
    return res;
}

/* =========================================================================
 * Family 3: Sparse k-CNF (3-CNF) Circuits via Split + Bit-Packed RMM
 * ========================================================================= */

typedef struct {
    int n;
    int m;
    int *lits; /* 3*m literals: var = abs(lit)-1, neg = (lit < 0) */
} CnfCircuit;

static int cnf_eval_point(const CnfCircuit *c, uint32_t x) {
    for (int i = 0; i < c->m; i++) {
        int sat_clause = 0;
        for (int k = 0; k < 3; k++) {
            int lit = c->lits[3 * i + k];
            int v = (lit > 0 ? lit : -lit) - 1;
            int bit = (int)((x >> v) & 1U);
            if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                sat_clause = 1;
                break;
            }
        }
        if (!sat_clause) return 0;
    }
    return 1;
}

static int cnf_bruteforce_sat(const CnfCircuit *c, uint32_t *witness_out) {
    uint32_t total = 1U << c->n;
    for (uint32_t x = 0; x < total; x++) {
        if (cnf_eval_point(c, x)) {
            *witness_out = x;
            return 1;
        }
    }
    *witness_out = 0U;
    return 0;
}

/*
 * Williams-style Split + Bit-Packed Rectangular Matrix Multiplication (RMM)
 * for Sparse 3-CNF:
 * Split x = (u, v), |u| = n1 = n/2, |v| = n2 = n - n1.
 * Filter valid_u via pure-u clauses and valid_v via pure-v clauses.
 * For mixed clauses C_{uv}, pack violation indicators into 64-bit word
 * matrices A (|valid_u| x W) and B (|valid_v| x W).
 * A pair (u, v) satisfies all clauses iff A[i] & B[j] == 0 (orthogonal
 * vectors / Boolean RMM).
 */
static WilliamsResult cnf_williams_rmm_solve(const CnfCircuit *c) {
    WilliamsResult res;
    memset(&res, 0, sizeof(res));

    int n1 = c->n / 2;
    int n2 = c->n - n1;
    uint32_t outer_sz = 1U << n1;
    uint32_t inner_sz = 1U << n2;

    int *pure_u = (int *)malloc((size_t)c->m * sizeof(int));
    int *pure_v = (int *)malloc((size_t)c->m * sizeof(int));
    int *mixed = (int *)malloc((size_t)c->m * sizeof(int));
    int nu = 0, nv = 0, nm = 0;

    for (int i = 0; i < c->m; i++) {
        int has_u = 0, has_v = 0;
        for (int k = 0; k < 3; k++) {
            int lit = c->lits[3 * i + k];
            int v = (lit > 0 ? lit : -lit) - 1;
            if (v < n1) has_u = 1;
            else has_v = 1;
        }
        if (has_u && !has_v) pure_u[nu++] = i;
        else if (!has_u && has_v) pure_v[nv++] = i;
        else mixed[nm++] = i;
    }

    uint64_t ops_word = 0;
    uint64_t ops_scalar = 0;

    /* Extract valid_u using pure_u clauses */
    uint32_t *valid_u = (uint32_t *)malloc((size_t)outer_sz * sizeof(uint32_t));
    uint32_t cnt_u = 0;
    for (uint32_t u = 0; u < outer_sz; u++) {
        int ok = 1;
        for (int idx = 0; idx < nu; idx++) {
            int ci = pure_u[idx];
            int sat_c = 0;
            ops_word++;
            ops_scalar++;
            for (int k = 0; k < 3; k++) {
                int lit = c->lits[3 * ci + k];
                int var = (lit > 0 ? lit : -lit) - 1;
                int bit = (int)((u >> var) & 1U);
                if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                    sat_c = 1;
                    break;
                }
            }
            if (!sat_c) {
                ok = 0;
                break;
            }
        }
        if (ok) valid_u[cnt_u++] = u;
    }

    /* Extract valid_v using pure_v clauses */
    uint32_t *valid_v = (uint32_t *)malloc((size_t)inner_sz * sizeof(uint32_t));
    uint32_t cnt_v = 0;
    for (uint32_t v = 0; v < inner_sz; v++) {
        int ok = 1;
        for (int idx = 0; idx < nv; idx++) {
            int ci = pure_v[idx];
            int sat_c = 0;
            ops_word++;
            ops_scalar++;
            for (int k = 0; k < 3; k++) {
                int lit = c->lits[3 * ci + k];
                int var = (lit > 0 ? lit : -lit) - 1 - n1;
                int bit = (int)((v >> var) & 1U);
                if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                    sat_c = 1;
                    break;
                }
            }
            if (!sat_c) {
                ok = 0;
                break;
            }
        }
        if (ok) valid_v[cnt_v++] = v;
    }

    int sat = 0;
    uint32_t witness = 0U;
    uint64_t words = ((uint64_t)nm + 63ULL) / 64ULL;
    if (words == 0ULL) words = 1ULL;

    if (cnt_u > 0 && cnt_v > 0) {
        if (nm == 0) {
            sat = 1;
            witness = valid_u[0] | (valid_v[0] << n1);
        } else {
            uint64_t *A = (uint64_t *)calloc((size_t)cnt_u * (size_t)words, sizeof(uint64_t));
            uint64_t *B = (uint64_t *)calloc((size_t)cnt_v * (size_t)words, sizeof(uint64_t));
            if (!A || !B) {
                fprintf(stderr, "OOM RMM matrices\n");
                exit(1);
            }
            /* Fill A: bit j set iff valid_u[i] falsifies u-part of mixed[j] */
            for (uint32_t i = 0; i < cnt_u; i++) {
                uint32_t u = valid_u[i];
                for (int j = 0; j < nm; j++) {
                    int ci = mixed[j];
                    int sat_u = 0;
                    for (int k = 0; k < 3; k++) {
                        int lit = c->lits[3 * ci + k];
                        int var = (lit > 0 ? lit : -lit) - 1;
                        if (var < n1) {
                            int bit = (int)((u >> var) & 1U);
                            if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                                sat_u = 1;
                                break;
                            }
                        }
                    }
                    if (!sat_u) {
                        A[(size_t)i * words + (size_t)(j >> 6)] |= (1ULL << (j & 63));
                    }
                }
                ops_word += words;
                ops_scalar += (uint64_t)nm;
            }
            /* Fill B: bit j set iff valid_v[i] falsifies v-part of mixed[j] */
            for (uint32_t i = 0; i < cnt_v; i++) {
                uint32_t v = valid_v[i];
                for (int j = 0; j < nm; j++) {
                    int ci = mixed[j];
                    int sat_v = 0;
                    for (int k = 0; k < 3; k++) {
                        int lit = c->lits[3 * ci + k];
                        int var = (lit > 0 ? lit : -lit) - 1;
                        if (var >= n1) {
                            int bit = (int)((v >> (var - n1)) & 1U);
                            if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                                sat_v = 1;
                                break;
                            }
                        }
                    }
                    if (!sat_v) {
                        B[(size_t)i * words + (size_t)(j >> 6)] |= (1ULL << (j & 63));
                    }
                }
                ops_word += words;
                ops_scalar += (uint64_t)nm;
            }

            /* Rectangular bit-packed orthogonal-vectors multiplication */
            for (uint32_t i = 0; i < cnt_u && !sat; i++) {
                const uint64_t *a_row = &A[(size_t)i * words];
                for (uint32_t j = 0; j < cnt_v; j++) {
                    const uint64_t *b_row = &B[(size_t)j * words];
                    uint64_t collide = 0ULL;
                    for (uint64_t w = 0; w < words; w++) {
                        collide |= (a_row[w] & b_row[w]);
                        ops_word++;
                        if (collide) break;
                    }
                    ops_scalar += (uint64_t)nm;
                    if (collide == 0ULL) {
                        sat = 1;
                        witness = valid_u[i] | (valid_v[j] << n1);
                        break;
                    }
                }
            }
            free(B);
            free(A);
        }
    }

    free(valid_v);
    free(valid_u);
    free(mixed);
    free(pure_v);
    free(pure_u);

    res.sat = sat;
    res.witness = witness;
    res.n1 = n1;
    res.n2 = n2;
    res.k_monomials = (uint64_t)nm;
    res.ops_word = ops_word;
    res.ops_scalar = ops_scalar;
    return res;
}

/* =========================================================================
 * Instance Generators & Benchmark Driver
 * ========================================================================= */

static Gf2Circuit make_gf2_circuit(int n, int deg, int num_terms, int force_unsat, uint64_t *rng) {
    Gf2Circuit c;
    c.n = n;
    c.degree = deg;
    c.num_terms = force_unsat ? (num_terms * 2) : num_terms;
    c.terms = (uint32_t *)malloc((size_t)c.num_terms * sizeof(uint32_t));
    for (int t = 0; t < num_terms; t++) {
        int d = 1 + (int)(sm64_next(rng) % (uint64_t)deg);
        uint32_t mask = 0U;
        for (int k = 0; k < d; k++) {
            int var = (int)(sm64_next(rng) % (uint64_t)n);
            mask |= (1U << var);
        }
        c.terms[t] = mask;
        if (force_unsat) {
            /* Duplicate every term so algebraic sum mod 2 is identically 0 */
            c.terms[num_terms + t] = mask;
        }
    }
    return c;
}

static SymPlusCircuit make_symplus_circuit(int n, int deg, int num_terms, int make_sat, uint64_t *rng) {
    SymPlusCircuit c;
    c.n = n;
    c.degree = deg;
    c.num_terms = num_terms;
    c.pos_mask = (uint32_t *)calloc((size_t)num_terms, sizeof(uint32_t));
    c.neg_mask = (uint32_t *)calloc((size_t)num_terms, sizeof(uint32_t));

    uint32_t target = (uint32_t)(sm64_next(rng) & ((1ULL << n) - 1ULL));
    int sat_count = 0;
    for (int t = 0; t < num_terms; t++) {
        uint32_t pm = 0U, nm = 0U;
        for (int k = 0; k < deg; k++) {
            int var = (int)(sm64_next(rng) % (uint64_t)n);
            if ((pm | nm) & (1U << var)) continue;
            int bit = (int)((target >> var) & 1U);
            if (make_sat && t < num_terms / 2) {
                if (bit) pm |= (1U << var);
                else nm |= (1U << var);
            } else {
                if (sm64_next(rng) & 1ULL) pm |= (1U << var);
                else nm |= (1U << var);
            }
        }
        c.pos_mask[t] = pm;
        c.neg_mask[t] = nm;
        if (((target & pm) == pm) && ((target & nm) == 0U)) {
            sat_count++;
        }
    }
    if (make_sat) {
        c.tau = sat_count > 1 ? sat_count : 1;
    } else {
        /* High threshold unlikely to be met (still verified by brute force) */
        c.tau = num_terms - 1;
    }
    return c;
}

static CnfCircuit make_sparse_cnf(int n, int m, int planted, uint64_t *rng) {
    CnfCircuit c;
    c.n = n;
    c.m = m;
    c.lits = (int *)malloc((size_t)(3 * m) * sizeof(int));
    uint32_t sol = (uint32_t)(sm64_next(rng) & ((1ULL << n) - 1ULL));
    for (int i = 0; i < m; i++) {
        int vars[3];
        vars[0] = (int)(sm64_next(rng) % (uint64_t)n);
        do { vars[1] = (int)(sm64_next(rng) % (uint64_t)n); } while (vars[1] == vars[0]);
        do { vars[2] = (int)(sm64_next(rng) % (uint64_t)n); } while (vars[2] == vars[0] || vars[2] == vars[1]);
        int ok = 0;
        while (!ok) {
            for (int k = 0; k < 3; k++) {
                int sign = (sm64_next(rng) & 1ULL) ? 1 : -1;
                c.lits[3 * i + k] = sign * (vars[k] + 1);
            }
            if (!planted) {
                ok = 1;
            } else {
                for (int k = 0; k < 3; k++) {
                    int lit = c.lits[3 * i + k];
                    int v = (lit > 0 ? lit : -lit) - 1;
                    int bit = (int)((sol >> v) & 1U);
                    if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                        ok = 1;
                        break;
                    }
                }
            }
        }
    }
    return c;
}

int main(void) {
    const int scales[5] = {14, 16, 18, 20, 22};
    uint64_t rng = 0x20261218CAFEBABEULL;

    int total_checks = 0;
    int exact_matches = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_williams_poly_circuit_sat\",\n");

    /* 1. AC0[2] / GF(2) Parity-AND at degree d = 3 across n = 14..22 */
    printf("  \"ac0_gf2_d3\": [\n");
    for (int si = 0; si < 5; si++) {
        int n = scales[si];
        int deg = 3;
        int num_inst = 4; /* 2 SAT + 2 UNSAT */
        uint64_t sum_ops_w = 0, sum_ops_s = 0;
        int sat_cnt = 0;
        int n1_last = 0, n2_last = 0;
        uint64_t k_last = 0;
        for (int inst = 0; inst < num_inst; inst++) {
            int force_unsat = (inst >= 2);
            Gf2Circuit c = make_gf2_circuit(n, deg, 3 * n, force_unsat, &rng);
            uint32_t bf_w = 0;
            int bf_sat = gf2_bruteforce_sat(&c, &bf_w);
            WilliamsResult wr = gf2_williams_solve(&c);
            int ok = (wr.sat == bf_sat);
            if (wr.sat) {
                if (!gf2_eval_point(&c, wr.witness)) ok = 0;
                sat_cnt++;
            }
            total_checks++;
            if (ok) exact_matches++;
            sum_ops_w += wr.ops_word;
            sum_ops_s += wr.ops_scalar;
            n1_last = wr.n1;
            n2_last = wr.n2;
            k_last = wr.k_monomials;
            free(c.terms);
        }
        double avg_w = (double)sum_ops_w / (double)num_inst;
        double avg_s = (double)sum_ops_s / (double)num_inst;
        double brute = (double)(1ULL << n);
        double c_word = log2(avg_w > 1.0 ? avg_w : 1.0) / (double)n;
        double c_scalar = log2(avg_s > 1.0 ? avg_s : 1.0) / (double)n;
        double ratio_w = brute / (avg_w > 1.0 ? avg_w : 1.0);
        printf("    {\"n\": %d, \"degree\": %d, \"n1\": %d, \"n2\": %d, \"k_monomials\": %llu, "
               "\"sat_count\": %d, \"instances\": %d, \"ops_word\": %.1f, \"ops_scalar\": %.1f, "
               "\"c_word\": %.4f, \"c_scalar\": %.4f, \"savings_factor_word\": %.2f}%s\n",
               n, deg, n1_last, n2_last, (unsigned long long)k_last,
               sat_cnt, num_inst, avg_w, avg_s, c_word, c_scalar, ratio_w,
               (si < 4 ? "," : ""));
    }
    printf("  ],\n");

    /* 2. Degree threshold sweep on AC0[2]/GF(2) at n = 18 and n = 20 */
    printf("  \"degree_threshold_sweep\": [\n");
    const int sweep_ns[2] = {18, 20};
    int sweep_idx = 0;
    int sweep_total = 2 * 8;
    for (int ni = 0; ni < 2; ni++) {
        int n = sweep_ns[ni];
        for (int deg = 2; deg <= 9; deg++) {
            /* Force UNSAT so full FMT + full scan runs (worst-case exact work) */
            Gf2Circuit c = make_gf2_circuit(n, deg, 3 * n, 1, &rng);
            uint32_t bf_w = 0;
            int bf_sat = gf2_bruteforce_sat(&c, &bf_w);
            WilliamsResult wr = gf2_williams_solve(&c);
            int ok = (wr.sat == bf_sat);
            total_checks++;
            if (ok) exact_matches++;
            double brute = (double)(1ULL << n);
            double c_word = log2((double)(wr.ops_word > 1 ? wr.ops_word : 1)) / (double)n;
            double c_scalar = log2((double)(wr.ops_scalar > 1 ? wr.ops_scalar : 1)) / (double)n;
            double ratio_w = brute / (double)(wr.ops_word > 1 ? wr.ops_word : 1);
            int breaches = (wr.ops_word < (1ULL << n)) ? 1 : 0;
            sweep_idx++;
            printf("    {\"n\": %d, \"degree\": %d, \"n1\": %d, \"n2\": %d, \"k_monomials\": %llu, "
                   "\"ops_word\": %llu, \"ops_scalar\": %llu, \"c_word\": %.4f, \"c_scalar\": %.4f, "
                   "\"savings_factor_word\": %.2f, \"breaches_2n\": %s}%s\n",
                   n, deg, wr.n1, wr.n2, (unsigned long long)wr.k_monomials,
                   (unsigned long long)wr.ops_word, (unsigned long long)wr.ops_scalar,
                   c_word, c_scalar, ratio_w, breaches ? "true" : "false",
                   (sweep_idx < sweep_total ? "," : ""));
            free(c.terms);
        }
    }
    printf("  ],\n");

    /* 3. Sym+ Threshold-of-AND circuits across n = 14..22 */
    printf("  \"sym_plus_threshold\": [\n");
    for (int si = 0; si < 5; si++) {
        int n = scales[si];
        int deg = 3;
        int num_terms = 2 * n;
        int num_inst = 4; /* 2 SAT + 2 UNSAT */
        uint64_t sum_ops = 0;
        int sat_cnt = 0;
        int n1_last = 0, n2_last = 0;
        for (int inst = 0; inst < num_inst; inst++) {
            int make_sat = (inst < 2);
            SymPlusCircuit c = make_symplus_circuit(n, deg, num_terms, make_sat, &rng);
            uint32_t bf_w = 0;
            int bf_sat = symplus_bruteforce_sat(&c, &bf_w);
            WilliamsResult wr = symplus_williams_solve(&c);
            int ok = (wr.sat == bf_sat);
            if (wr.sat) {
                if (!symplus_eval_point(&c, wr.witness)) ok = 0;
                sat_cnt++;
            }
            total_checks++;
            if (ok) exact_matches++;
            sum_ops += wr.ops_word;
            n1_last = wr.n1;
            n2_last = wr.n2;
            free(c.pos_mask);
            free(c.neg_mask);
        }
        double avg_ops = (double)sum_ops / (double)num_inst;
        double brute = (double)(1ULL << n);
        double c_exp = log2(avg_ops > 1.0 ? avg_ops : 1.0) / (double)n;
        double ratio = brute / (avg_ops > 1.0 ? avg_ops : 1.0);
        printf("    {\"n\": %d, \"degree\": %d, \"num_terms\": %d, \"n1\": %d, \"n2\": %d, "
               "\"sat_count\": %d, \"instances\": %d, \"ops\": %.1f, \"c_exp\": %.4f, "
               "\"savings_factor\": %.2f}%s\n",
               n, deg, num_terms, n1_last, n2_last, sat_cnt, num_inst,
               avg_ops, c_exp, ratio, (si < 4 ? "," : ""));
    }
    printf("  ],\n");

    /* 4. Sparse 3-CNF circuits across n = 14..22 */
    printf("  \"sparse_3cnf_rmm\": [\n");
    for (int si = 0; si < 5; si++) {
        int n = scales[si];
        int m = (int)llround(4.26 * (double)n);
        int num_inst = 4; /* 2 planted + 2 random */
        uint64_t sum_ops_w = 0, sum_ops_s = 0;
        int sat_cnt = 0;
        for (int inst = 0; inst < num_inst; inst++) {
            int planted = (inst < 2);
            CnfCircuit c = make_sparse_cnf(n, m, planted, &rng);
            uint32_t bf_w = 0;
            int bf_sat = cnf_bruteforce_sat(&c, &bf_w);
            WilliamsResult wr = cnf_williams_rmm_solve(&c);
            int ok = (wr.sat == bf_sat);
            if (wr.sat) {
                if (!cnf_eval_point(&c, wr.witness)) ok = 0;
                sat_cnt++;
            }
            total_checks++;
            if (ok) exact_matches++;
            sum_ops_w += wr.ops_word;
            sum_ops_s += wr.ops_scalar;
            free(c.lits);
        }
        double avg_w = (double)sum_ops_w / (double)num_inst;
        double avg_s = (double)sum_ops_s / (double)num_inst;
        double brute = (double)(1ULL << n);
        double c_word = log2(avg_w > 1.0 ? avg_w : 1.0) / (double)n;
        double ratio_w = brute / (avg_w > 1.0 ? avg_w : 1.0);
        printf("    {\"n\": %d, \"m\": %d, \"sat_count\": %d, \"instances\": %d, "
               "\"ops_word\": %.1f, \"ops_scalar\": %.1f, \"c_word\": %.4f, "
               "\"savings_factor_word\": %.2f}%s\n",
               n, m, sat_cnt, num_inst, avg_w, avg_s, c_word, ratio_w,
               (si < 4 ? "," : ""));
    }
    printf("  ],\n");

    printf("  \"total_checks\": %d,\n", total_checks);
    printf("  \"exact_matches\": %d,\n", exact_matches);
    printf("  \"parity_pct\": %.2f\n",
           total_checks > 0 ? (100.0 * (double)exact_matches / (double)total_checks) : 0.0);
    printf("}\n");

    return (exact_matches == total_checks) ? 0 : 1;
}
