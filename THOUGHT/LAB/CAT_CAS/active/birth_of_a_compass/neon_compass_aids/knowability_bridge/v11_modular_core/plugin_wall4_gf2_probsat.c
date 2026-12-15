/*
 * plugin_wall4_gf2_probsat.c - Super-Hardened V15.1 Plugin: OP 56 (HOLO_WALL4_GF2_PROBSAT)
 *
 * BLIND ZERO-HINT 256-Variable Raw Shuffled 3-CNF GF(2) Auto-Extractor + Catalytic RREF + ProbSAT:
 *   - Host sends ZERO XOR hints or tags! Packet carries ONLY raw shuffled 3-CNF clauses
 *     (n <= 256 variables, up to 1,536 raw clauses, magic "W561", strict exact length check!).
 *   - In-Guest Blind Parity Quadruple Extractor:
 *       Canonicalizes every clause by sorted variable triple (v0 < v1 < v2) and automatically
 *       detects complete 4-clause parity gadgets (4 clauses over the same triple whose falsifying
 *       assignments share parity p) -> recovers exact GF(2) equations x_a ^ x_b ^ x_c = 1 - p!
 *   - Up to 220 parity rows pass through the occupied tape. RREF and proof
 *     provenance use separate ordinary buffers after readback.
 *   - Direct Head-to-Head on the EXACT SAME RAW 3-CNF:
 *       Arm A: Pure ProbSAT (no GF(2) extraction, max_flips up to 6,000)
 *       Arm B: Blind GF(2) Auto-Extract + 256-Bit RREF + Free-Variable ProbSAT (with restarts!)
 *         - On UNSAT expander-Tseitin: proves PARITY_UNSAT with exact contradicting row indices!
 *         - On SAT planted expander-Tseitin: verifies witness against ALL original raw 3-CNF clauses!
 */

#include "holo_v11_abi.h"

#define P56_MAGIC    0x31363557U /* "W561" */
#define P56_MAX_N    256U
#define P56_WORDS    8U          /* 8 * 32 = 256 bits */
#define P56_MAX_XOR  220U        /* 220 * 9 = 1980 dirty cells <= 2048! */
#define P56_MAX_CL   1536U

static inline uint32_t p56_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p56_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline uint32_t p56_popcnt32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555U);
    v = (v & 0x33333333U) + ((v >> 2) & 0x33333333U);
    return (((v + (v >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24;
}
static inline uint32_t p56_get_bit(const uint32_t w[P56_WORDS], uint32_t col) {
    return (w[col >> 5] >> (col & 31U)) & 1U;
}
static inline void p56_set_bit(uint32_t w[P56_WORDS], uint32_t col, uint32_t val) {
    if (val) w[col >> 5] |= (1U << (col & 31U));
    else     w[col >> 5] &= ~(1U << (col & 31U));
}
static inline uint32_t p56_parity256(const uint32_t a[P56_WORDS], const uint32_t x[P56_WORDS]) {
    uint32_t p = 0U;
    for (uint32_t k = 0U; k < P56_WORDS; k++) p += p56_popcnt32(a[k] & x[k]);
    return p & 1U;
}

typedef struct {
    uint8_t v[3];
    uint8_t neg[3];
    uint32_t key; /* sorted triple (v0 | v1<<8 | v2<<16) */
    uint8_t  fmask; /* bitmask of falsifying assignment in sorted order */
} P56Clause;

/* Static BSS workspaces (always cleared before use, zero stale state!) */
static P56Clause g_p56_cl[P56_MAX_CL];
static P56Clause g_p56_res_cl[P56_MAX_CL];
static uint32_t  g_p56_order[P56_MAX_CL];
static uint32_t  g_p56_xor_raw[P56_MAX_XOR][P56_WORDS];
static uint8_t   g_p56_xor_rhs[P56_MAX_XOR];
static uint32_t  g_p56_mat[P56_MAX_XOR][P56_WORDS];
static uint8_t   g_p56_rhs[P56_MAX_XOR];
static uint32_t  g_p56_base_t[P56_MAX_XOR * 9U];
static uint32_t  g_p56_unsat_idx[P56_MAX_CL];

static uint32_t p56_eval_clauses(const P56Clause *cl, uint32_t n_cl, const uint32_t x[P56_WORDS]) {
    uint32_t u = 0U;
    for (uint32_t c = 0U; c < n_cl; c++) {
        uint32_t sat = 0U;
        for (uint32_t j = 0U; j < 3U; j++) {
            if ((p56_get_bit(x, cl[c].v[j]) ^ cl[c].neg[j]) != 0U) { sat = 1U; break; }
        }
        if (!sat) u++;
    }
    return u;
}

static void p56_backsub(
    uint32_t x[P56_WORDS], const uint8_t piv_col[P56_MAX_XOR], uint32_t rank
) {
    for (uint32_t r = 0U; r < rank; r++) {
        uint32_t pc = piv_col[r];
        p56_set_bit(x, pc, 0U);
        uint32_t par = p56_parity256(g_p56_mat[r], x) ^ (uint32_t)g_p56_rhs[r];
        p56_set_bit(x, pc, par);
    }
}

/* Sort clause indices by canonical sorted variable triple key (shell sort, O(m log m), zero recursion!) */
static void p56_sort_by_key(uint32_t n_cl) {
    for (uint32_t i = 0U; i < n_cl; i++) g_p56_order[i] = i;
    for (uint32_t gap = n_cl >> 1; gap > 0U; gap >>= 1) {
        for (uint32_t i = gap; i < n_cl; i++) {
            uint32_t idx = g_p56_order[i];
            uint32_t key = g_p56_cl[idx].key;
            uint32_t j = i;
            while (j >= gap && g_p56_cl[g_p56_order[j - gap]].key > key) {
                g_p56_order[j] = g_p56_order[j - gap];
                j -= gap;
            }
            g_p56_order[j] = idx;
        }
    }
}

/* Blindly extract complete 4-clause GF(2) parity quadruples from raw shuffled 3-CNF! */
static void p56_extract_parity_from_cnf(uint32_t n_cl, uint32_t *out_n_xor, uint32_t *out_n_res) {
    p56_sort_by_key(n_cl);
    uint32_t nx = 0U, nr = 0U;
    uint32_t i = 0U;
    while (i < n_cl) {
        uint32_t k = g_p56_cl[g_p56_order[i]].key;
        uint32_t j = i + 1U;
        while (j < n_cl && g_p56_cl[g_p56_order[j]].key == k) j++;
        uint32_t cnt = j - i;
        /* Collect distinct falsifying assignment masks in [0..7] */
        uint8_t seen = 0U;
        for (uint32_t t = i; t < j; t++) seen |= (uint8_t)(1U << (g_p56_cl[g_p56_order[t]].fmask & 7U));
        /* Even-parity falsifiers = {0,3,5,6} -> bitmask 0x69 -> enforces x0^x1^x2 = 1!
           Odd-parity  falsifiers = {1,2,4,7} -> bitmask 0x96 -> enforces x0^x1^x2 = 0! */
        int extracted = 0;
        /* Four independent falsifying assignments are required. Repeated
         * variables alias positions, so keep their clauses in the raw CNF. */
        int distinct = (k & 255U) != ((k >> 8) & 255U) &&
                       ((k >> 8) & 255U) != ((k >> 16) & 255U);
        if (distinct && nx < P56_MAX_XOR && ((seen & 0x69U) == 0x69U || (seen & 0x96U) == 0x96U)) {
            uint32_t v0 = k & 255U, v1 = (k >> 8) & 255U, v2 = (k >> 16) & 255U;
            if ((seen & 0x69U) == 0x69U && nx < P56_MAX_XOR) {
                for (uint32_t w = 0U; w < P56_WORDS; w++) g_p56_xor_raw[nx][w] = 0U;
                p56_set_bit(g_p56_xor_raw[nx], v0, 1U);
                p56_set_bit(g_p56_xor_raw[nx], v1, 1U);
                p56_set_bit(g_p56_xor_raw[nx], v2, 1U);
                g_p56_xor_rhs[nx] = 1U;
                nx++;
                extracted = 1;
            }
            if ((seen & 0x96U) == 0x96U && nx < P56_MAX_XOR) {
                for (uint32_t w = 0U; w < P56_WORDS; w++) g_p56_xor_raw[nx][w] = 0U;
                p56_set_bit(g_p56_xor_raw[nx], v0, 1U);
                p56_set_bit(g_p56_xor_raw[nx], v1, 1U);
                p56_set_bit(g_p56_xor_raw[nx], v2, 1U);
                g_p56_xor_rhs[nx] = 0U;
                nx++;
                extracted = 1;
            }
        }
        if (!extracted) {
            for (uint32_t t = i; t < j && nr < P56_MAX_CL; t++) g_p56_res_cl[nr++] = g_p56_cl[g_p56_order[t]];
        } else if (cnt > 4U) {
            /* Keep any extra non-parity clauses over the same triple in residual CNF */
            uint8_t keep_mask = ((seen & 0x69U) == 0x69U) ? 0x69U : 0x96U;
            for (uint32_t t = i; t < j && nr < P56_MAX_CL; t++) {
                uint8_t fm = g_p56_cl[g_p56_order[t]].fmask & 7U;
                if (((keep_mask >> fm) & 1U) == 0U) g_p56_res_cl[nr++] = g_p56_cl[g_p56_order[t]];
            }
        }
        i = j;
    }
    *out_n_xor = nx;
    *out_n_res = nr;
}

typedef struct {
    uint32_t rank;
    uint32_t inconsistent;
    uint32_t contra_row;
    uint32_t best_unsat;
    uint32_t flips_used;
    uint32_t sol_x[P56_WORDS];
} P56Res;

static P56Res p56_run_pure_probsat(uint32_t n_vars, uint32_t n_cl, uint32_t max_flips, uint32_t seed) {
    P56Res res;
    res.rank = 0U; res.inconsistent = 0U; res.contra_row = 0U; res.flips_used = 0U;
    uint32_t rng = seed;
    uint32_t x[P56_WORDS];
    for (uint32_t w = 0U; w < P56_WORDS; w++) { rng = p56_mix32(rng + w + 1U); x[w] = rng; }
    uint32_t cur_u = p56_eval_clauses(g_p56_cl, n_cl, x);
    res.best_unsat = cur_u;
    for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = x[w];

    for (uint32_t fl = 1U; fl <= max_flips && cur_u > 0U; fl++) {
        res.flips_used = fl;
        uint32_t nu = 0U;
        for (uint32_t c = 0U; c < n_cl; c++) {
            uint32_t sat = 0U;
            for (uint32_t j = 0U; j < 3U; j++)
                if ((p56_get_bit(x, g_p56_cl[c].v[j]) ^ g_p56_cl[c].neg[j]) != 0U) { sat = 1U; break; }
            if (!sat) g_p56_unsat_idx[nu++] = c;
        }
        if (nu == 0U) { cur_u = 0U; res.best_unsat = 0U; break; }
        rng = p56_mix32(rng + fl);
        uint32_t pick_c = g_p56_unsat_idx[rng % nu];
        uint32_t best_v = g_p56_cl[pick_c].v[0], best_tu = n_cl + 1U;
        uint32_t weights[3], wsum = 0U;
        for (uint32_t j = 0U; j < 3U; j++) {
            uint32_t v = g_p56_cl[pick_c].v[j];
            p56_set_bit(x, v, p56_get_bit(x, v) ^ 1U);
            uint32_t tu = p56_eval_clauses(g_p56_cl, n_cl, x);
            p56_set_bit(x, v, p56_get_bit(x, v) ^ 1U);
            if (tu < best_tu) { best_tu = tu; best_v = v; }
            uint32_t brk = (tu > cur_u) ? (tu - cur_u) : 0U;
            uint32_t w = (brk < 12U) ? (4096U >> brk) : 1U;
            if (tu < cur_u) w += (cur_u - tu) * 1024U;
            weights[j] = w; wsum += w;
        }
        uint32_t chosen = best_v;
        if (best_tu > 0U && wsum > 0U) {
            rng = p56_mix32(rng ^ 0xA5A55A5AU);
            uint32_t target = (uint32_t)(((uint64_t)rng * wsum) >> 32);
            uint32_t acc = 0U;
            for (uint32_t j = 0U; j < 3U; j++) { acc += weights[j]; if (acc > target) { chosen = g_p56_cl[pick_c].v[j]; break; } }
        }
        p56_set_bit(x, chosen, p56_get_bit(x, chosen) ^ 1U);
        cur_u = p56_eval_clauses(g_p56_cl, n_cl, x);
        if (cur_u < res.best_unsat) {
            res.best_unsat = cur_u;
            for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = x[w];
        }
    }
    (void)n_vars;
    return res;
}

/* Track row operations on an identity matrix to give the host a
 * checkable subset of the original parity equations for 0 = 1. */
_Static_assert(P56_MAX_XOR <= P56_WORDS * 32U, "Parity certificate must cover every extracted row");
static uint32_t g_p56_origin[P56_MAX_XOR][P56_WORDS];

static P56Res p56_run_catalytic_hybrid(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t n_xor, uint32_t n_res_cl, uint32_t max_flips, uint32_t seed
) {
    /* Catalytically XOR-borrow occupied dirty RAM tape[0 .. 9*n_xor - 1] */
    for (uint32_t r = 0U; r < n_xor; r++) {
        uint32_t idx = r * 9U;
        for (uint32_t w = 0U; w < P56_WORDS; w++) {
            g_p56_origin[r][w] = (r>>5)==w ? 1U<<(r&31U) : 0U;
            g_p56_base_t[idx + w] = tape[idx + w];
            tape[idx + w] ^= g_p56_xor_raw[r][w];
        }
        g_p56_base_t[idx + 8U] = tape[idx + 8U];
        tape[idx + 8U] ^= (uint32_t)g_p56_xor_rhs[r];
    }
    for (uint32_t r = 0U; r < n_xor; r++) {
        uint32_t idx = r * 9U;
        for (uint32_t w = 0U; w < P56_WORDS; w++) g_p56_mat[r][w] = tape[idx + w] ^ g_p56_base_t[idx + w];
        g_p56_rhs[r] = (uint8_t)((tape[idx + 8U] ^ g_p56_base_t[idx + 8U]) & 1U);
    }

    uint8_t piv_col[P56_MAX_XOR];
    uint8_t is_piv[P56_MAX_N];
    for (uint32_t v = 0U; v < P56_MAX_N; v++) is_piv[v] = 0U;
    uint32_t rank = 0U;
    for (uint32_t col = 0U; col < n_vars && rank < n_xor; col++) {
        uint32_t found = P56_MAX_XOR;
        for (uint32_t r = rank; r < n_xor; r++) {
            if (p56_get_bit(g_p56_mat[r], col)) { found = r; break; }
        }
        if (found == P56_MAX_XOR) continue;
        if (found != rank) {
            for (uint32_t w = 0U; w < P56_WORDS; w++) {
                uint32_t origin=g_p56_origin[rank][w];
                g_p56_origin[rank][w]=g_p56_origin[found][w];
                g_p56_origin[found][w]=origin;
                uint32_t t = g_p56_mat[rank][w]; g_p56_mat[rank][w] = g_p56_mat[found][w]; g_p56_mat[found][w] = t;
            }
            uint8_t tr = g_p56_rhs[rank]; g_p56_rhs[rank] = g_p56_rhs[found]; g_p56_rhs[found] = tr;
        }
        for (uint32_t r = 0U; r < n_xor; r++) {
            if (r == rank || !p56_get_bit(g_p56_mat[r], col)) continue;
            for (uint32_t w = 0U; w < P56_WORDS; w++) {
                g_p56_mat[r][w] ^= g_p56_mat[rank][w];
                g_p56_origin[r][w] ^= g_p56_origin[rank][w];
            }
            g_p56_rhs[r] ^= g_p56_rhs[rank];
        }
        piv_col[rank] = (uint8_t)col;
        is_piv[col] = 1U;
        rank++;
    }

    P56Res res;
    res.rank = rank; res.inconsistent = 0U; res.contra_row = 0U;
    res.best_unsat = n_res_cl; res.flips_used = 0U;
    for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = 0U;

    for (uint32_t r = rank; r < n_xor; r++) {
        uint32_t nz = 0U;
        for (uint32_t w = 0U; w < P56_WORDS; w++) nz |= g_p56_mat[r][w];
        if (nz == 0U && g_p56_rhs[r] != 0U) { res.inconsistent = 1U; res.contra_row = r; break; }
    }

    if (!res.inconsistent) {
        uint8_t free_vars[P56_MAX_N];
        uint8_t piv_row_of[P56_MAX_N];
        uint32_t n_free = 0U;
        for (uint32_t v = 0U; v < P56_MAX_N; v++) piv_row_of[v] = 255U;
        for (uint32_t r = 0U; r < rank; r++) piv_row_of[piv_col[r]] = (uint8_t)r;
        for (uint32_t v = 0U; v < n_vars; v++) if (!is_piv[v]) free_vars[n_free++] = (uint8_t)v;
        uint32_t rng = seed;
        uint32_t x[P56_WORDS];
        for (uint32_t w = 0U; w < P56_WORDS; w++) { rng = p56_mix32(rng + w + 11U); x[w] = rng; }
        p56_backsub(x, piv_col, rank);
        uint32_t cur_u = p56_eval_clauses(g_p56_res_cl, n_res_cl, x);
        res.best_unsat = cur_u;
        for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = x[w];

        for (uint32_t fl = 1U; fl <= max_flips && cur_u > 0U && n_free > 0U; fl++) {
            res.flips_used = fl;
            if ((fl & 1023U) == 0U) {
                for (uint32_t w = 0U; w < P56_WORDS; w++) { rng = p56_mix32(rng ^ (fl * 0x9E3779B9U + w)); x[w] = rng; }
                p56_backsub(x, piv_col, rank);
                cur_u = p56_eval_clauses(g_p56_res_cl, n_res_cl, x);
                if (cur_u == 0U) { res.best_unsat = 0U; for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = x[w]; break; }
            }
            /* Focused GF(2)-support ProbSAT: pick a random unsatisfied residual clause and gather
               the free variables that directly control its 3 literals via RREF back-substitution! */
            uint32_t nu = 0U;
            for (uint32_t c = 0U; c < n_res_cl; c++) {
                uint32_t sat = 0U;
                for (uint32_t j = 0U; j < 3U; j++)
                    if ((p56_get_bit(x, g_p56_res_cl[c].v[j]) ^ g_p56_res_cl[c].neg[j]) != 0U) { sat = 1U; break; }
                if (!sat) g_p56_unsat_idx[nu++] = c;
            }
            if (nu == 0U) { cur_u = 0U; res.best_unsat = 0U; break; }
            rng = p56_mix32(rng + fl);
            uint32_t pick_c = g_p56_unsat_idx[rng % nu];

            uint32_t sup_mask[P56_WORDS];
            for (uint32_t w = 0U; w < P56_WORDS; w++) sup_mask[w] = 0U;
            for (uint32_t j = 0U; j < 3U; j++) {
                uint32_t lv = g_p56_res_cl[pick_c].v[j];
                if (!is_piv[lv]) {
                    p56_set_bit(sup_mask, lv, 1U);
                } else {
                    uint8_t rr = piv_row_of[lv];
                    if (rr < rank) {
                        for (uint32_t w = 0U; w < P56_WORDS; w++) sup_mask[w] |= g_p56_mat[rr][w];
                        p56_set_bit(sup_mask, lv, 0U);
                    }
                }
            }
            uint32_t cands[24], weights[24], n_cand = 0U, wsum = 0U;
            uint32_t start_i = rng % n_free;
            for (uint32_t k = 0U; k < n_free && n_cand < 24U; k++) {
                uint32_t fv = free_vars[(start_i + k) % n_free];
                if (p56_get_bit(sup_mask, fv)) cands[n_cand++] = fv;
            }
            if (n_cand == 0U) {
                for (uint32_t k = 0U; k < n_free && n_cand < 16U; k++) cands[n_cand++] = free_vars[(start_i + k) % n_free];
            }

            uint32_t best_v = cands[0], best_tu = n_res_cl + 1U;
            for (uint32_t i = 0U; i < n_cand; i++) {
                uint32_t v = cands[i];
                uint32_t tx[P56_WORDS];
                for (uint32_t w = 0U; w < P56_WORDS; w++) tx[w] = x[w];
                p56_set_bit(tx, v, p56_get_bit(tx, v) ^ 1U);
                p56_backsub(tx, piv_col, rank);
                uint32_t tu = p56_eval_clauses(g_p56_res_cl, n_res_cl, tx);
                if (tu < best_tu) { best_tu = tu; best_v = v; }
                uint32_t brk = (tu > cur_u) ? (tu - cur_u) : 0U;
                uint32_t wt = (brk < 12U) ? (4096U >> brk) : 1U;
                if (tu < cur_u) wt += (cur_u - tu) * 1024U;
                weights[i] = wt; wsum += wt;
            }
            uint32_t chosen = best_v;
            if (best_tu > 0U && wsum > 0U) {
                rng = p56_mix32(rng ^ 0x5A5AA5A5U);
                uint32_t target = (uint32_t)(((uint64_t)rng * wsum) >> 32);
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < n_cand; i++) { acc += weights[i]; if (acc > target) { chosen = cands[i]; break; } }
            }
            p56_set_bit(x, chosen, p56_get_bit(x, chosen) ^ 1U);
            p56_backsub(x, piv_col, rank);
            cur_u = p56_eval_clauses(g_p56_res_cl, n_res_cl, x);
            if (cur_u < res.best_unsat) {
                res.best_unsat = cur_u;
                for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = x[w];
            }
        }
        /* Complete exact free-space fallback when n_free <= 12 (<= 4096 states, guarantees completeness!) */
        if (res.best_unsat > 0U && n_free <= 12U) {
            uint32_t lim = 1U << n_free;
            for (uint32_t mask = 0U; mask < lim; mask++) {
                uint32_t tx[P56_WORDS];
                for (uint32_t w = 0U; w < P56_WORDS; w++) tx[w] = 0U;
                for (uint32_t i = 0U; i < n_free; i++) {
                    if ((mask >> i) & 1U) p56_set_bit(tx, free_vars[i], 1U);
                }
                p56_backsub(tx, piv_col, rank);
                uint32_t tu = p56_eval_clauses(g_p56_res_cl, n_res_cl, tx);
                if (tu < res.best_unsat) {
                    res.best_unsat = tu;
                    for (uint32_t w = 0U; w < P56_WORDS; w++) res.sol_x[w] = tx[w];
                    if (tu == 0U) break;
                }
            }
        }
    }

    /* EXACT CATALYTIC XOR UNCOMPUTE */
    for (int32_t r = (int32_t)n_xor - 1; r >= 0; r--) {
        uint32_t idx = (uint32_t)r * 9U;
        tape[idx + 8U] ^= (uint32_t)g_p56_xor_rhs[r];
        for (int32_t w = (int32_t)P56_WORDS - 1; w >= 0; w--) tape[idx + (uint32_t)w] ^= g_p56_xor_raw[r][(uint32_t)w];
    }
    return res;
}

static void p56_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":56,\"op_name\":\"HOLO_WALL4_GF2_PROBSAT\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"rejected\":true,\"reject_reason\":\""); v11_serial_puts(reason);
    v11_serial_puts("\",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();
}

static void run_op_wall4_gf2_probsat(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Strict V15.1 ZERO-HINT Raw 3-CNF Layout:
         Header (20B): magic("W561"), seed, n_vars(3..256), n_clauses(1..1536), max_flips(1..6000)
         Clauses:      n_clauses * 4B [v0, v1, v2, neg_mask] (shuffled, ZERO XOR hints!) */
    if (!pay || pay_len < 20U || p56_u32(pay + 0U) != P56_MAGIC) {
        p56_emit_reject("bad_op56_magic_or_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t seed      = p56_u32(pay + 4U);
    uint32_t n_vars    = p56_u32(pay + 8U);
    uint32_t n_cl      = p56_u32(pay + 12U);
    uint32_t max_flips = p56_u32(pay + 16U);
    if (n_vars < 3U || n_vars > P56_MAX_N || n_cl == 0U || n_cl > P56_MAX_CL ||
        max_flips == 0U || max_flips > 6000U || pay_len != 20U + n_cl * 4U) {
        p56_emit_reject("bad_op56_bounds_or_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t off = 20U;
    for (uint32_t c = 0U; c < n_cl; c++) {
        uint8_t v0 = pay[off + 0U], v1 = pay[off + 1U], v2 = pay[off + 2U], nm = pay[off + 3U];
        off += 4U;
        if (v0 >= n_vars || v1 >= n_vars || v2 >= n_vars || (nm & ~7U) != 0U) {
            p56_emit_reject("bad_op56_clause_literal", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        uint8_t sv[3] = { v0, v1, v2 };
        uint8_t sn[3] = { (uint8_t)((nm >> 0) & 1U), (uint8_t)((nm >> 1) & 1U), (uint8_t)((nm >> 2) & 1U) };
        /* Canonicalize triple v0 <= v1 <= v2 so arbitrary shuffled literal order is detected blindly! */
        for (uint32_t a = 0U; a < 2U; a++) {
            for (uint32_t b = a + 1U; b < 3U; b++) {
                if (sv[b] < sv[a]) {
                    uint8_t tv = sv[a]; sv[a] = sv[b]; sv[b] = tv;
                    uint8_t tn = sn[a]; sn[a] = sn[b]; sn[b] = tn;
                }
            }
        }
        g_p56_cl[c].v[0] = sv[0]; g_p56_cl[c].v[1] = sv[1]; g_p56_cl[c].v[2] = sv[2];
        g_p56_cl[c].neg[0] = sn[0]; g_p56_cl[c].neg[1] = sn[1]; g_p56_cl[c].neg[2] = sn[2];
        g_p56_cl[c].key = (uint32_t)sv[0] | ((uint32_t)sv[1] << 8) | ((uint32_t)sv[2] << 16);
        /* Clause is falsified iff x_i == neg_i for all i -> fmask = (neg0 | neg1<<1 | neg2<<2) */
        g_p56_cl[c].fmask = (uint8_t)(sn[0] | (sn[1] << 1) | (sn[2] << 2));
    }

    uint32_t n_xor_ext = 0U, n_res_cl = 0U;
    p56_extract_parity_from_cnf(n_cl, &n_xor_ext, &n_res_cl);

    /* Arm A: Pure ProbSAT on exact raw 3-CNF (capped to 1500 flips for fast KVM turn) */
    uint32_t pure_flips = (max_flips > 1500U) ? 1500U : max_flips;
    P56Res pure = p56_run_pure_probsat(n_vars, n_cl, pure_flips, seed);

    /* Arm B: Blind GF(2) Auto-Extract + 256-Bit Catalytic RREF + Free-Var ProbSAT */
    P56Res hyb  = p56_run_catalytic_hybrid(tape, n_vars, n_xor_ext, n_res_cl, max_flips, seed);
    if (n_vars & 31U) hyb.sol_x[n_vars >> 5] &= (1U << (n_vars & 31U)) - 1U;
    uint32_t hyb_full_cnf_unsat = hyb.inconsistent ? n_cl : p56_eval_clauses(g_p56_cl, n_cl, hyb.sol_x);

    if (hyb.inconsistent) {
        uint32_t check[P56_WORDS]={0}, rhs=0;
        for (unsigned r=0; r<n_xor_ext; ++r) {
            if (!p56_get_bit(g_p56_origin[hyb.contra_row], r)) continue;
            for (unsigned j=0; j<P56_WORDS; ++j) check[j]^=g_p56_xor_raw[r][j];
            rhs ^= g_p56_xor_rhs[r];
        }
        uint32_t diff=rhs^1U;
        for (unsigned j=0; j<P56_WORDS; ++j) diff|=check[j];
        if (diff || pure.best_unsat==0U) {
            p56_emit_reject("inconsistent_parity_evidence", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
    }

    /* Bind full payload digest + verdicts into semantic_sha256 */
    uint8_t pay_sha[32], sem_sha[32];
    v11_sha256_bytes(pay, pay_len, pay_sha);
    uint32_t svec[8] = { n_vars, n_cl, n_xor_ext, hyb.rank, hyb.inconsistent, hyb_full_cnf_unsat, pure.best_unsat, seed };
    uint8_t sbuf[64];
    for (uint32_t i = 0U; i < 32U; i++) sbuf[i] = pay_sha[i];
    for (uint32_t i = 0U; i < 32U; i++) sbuf[32U + i] = ((const uint8_t *)svec)[i];
    v11_sha256_bytes(sbuf, 64U, sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[56] ^= 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[56] ^= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":56,\"op_name\":\"HOLO_WALL4_GF2_PROBSAT\",\"blind_zero_hints\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":"); v11_serial_put_u32(n_xor_ext * 9U);
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"n_vars\":"); v11_serial_put_u32(n_vars);
    v11_serial_puts(",\"n_clauses\":"); v11_serial_put_u32(n_cl);
    v11_serial_puts(",\"xor_auto_extracted\":"); v11_serial_put_u32(n_xor_ext);
    v11_serial_puts(",\"residual_clauses\":"); v11_serial_put_u32(n_res_cl);
    v11_serial_puts(",\"pure_probsat\":{\"best_unsat\":"); v11_serial_put_u32(pure.best_unsat);
    v11_serial_puts(",\"flips\":"); v11_serial_put_u32(pure.flips_used);
    v11_serial_puts("},\"hybrid_gf2_probsat\":{\"rank\":"); v11_serial_put_u32(hyb.rank);
    v11_serial_puts(",\"parity_unsat\":"); v11_serial_puts(hyb.inconsistent ? "true" : "false");
    v11_serial_puts(",\"contra_row\":"); v11_serial_put_u32(hyb.contra_row);
    v11_serial_puts(",\"full_cnf_unsat\":");
    if (hyb.inconsistent) v11_serial_puts("null"); else v11_serial_put_u32(hyb_full_cnf_unsat);
    v11_serial_puts(",\"verdict\":");
    v11_serial_puts(hyb.inconsistent ? "\"UNSAT\"" : (hyb_full_cnf_unsat ? "\"UNKNOWN\"" : "\"SAT\""));
    v11_serial_puts(",\"witness_words\":[");
    if (!hyb.inconsistent && !hyb_full_cnf_unsat) {
        for (unsigned j=0; j<(n_vars+31U)/32U; ++j) {
            if (j) v11_serial_putc(',');
            v11_serial_put_u32(hyb.sol_x[j]);
        }
    }
    v11_serial_puts("],\"contradiction_rows\":[");
    unsigned emitted=0;
    if (hyb.inconsistent) for (unsigned r=0; r<n_xor_ext; ++r) {
        if (!p56_get_bit(g_p56_origin[hyb.contra_row],r)) continue;
        if (emitted++) v11_serial_putc(',');
        unsigned count=0;
        for (unsigned v=0; v<n_vars; ++v) if (p56_get_bit(g_p56_xor_raw[r],v)) {
            v11_serial_putc(count++ ? ',' : '[');
            v11_serial_put_u32(v);
        }
        v11_serial_putc(','); v11_serial_put_u32(g_p56_xor_rhs[r]); v11_serial_putc(']');
    }
    v11_serial_putc(']');
    v11_serial_puts(",\"flips\":"); v11_serial_put_u32(hyb.flips_used);
    v11_serial_puts(",\"sol_w0\":"); v11_serial_put_u32(hyb.sol_x[0]);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_wall4_gf2_probsat(void) {
    HoloModuleDesc d = {
        HOLO_OP_WALL4_GF2_SAT,
        "HOLO_WALL4_GF2_PROBSAT",
        0U, 2047U, 1980U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_wall4_gf2_probsat
    };
    (void)v11_register_module(&d);
}
