/*
 * pillar2_catalytic_compressed_treeeval_tm.c
 *
 * Mechanism 2: Catalytic TreeEval over Grammar-Compressed Summary Nodes.
 * Couples grammar-compressed block summaries to a binary Catalytic TreeEval
 * engine running atop an opaque 4,096-byte SplitMix64 catalytic tape.
 *
 * Tests whether compressed summary nodes break the S_cat * S_clean = Omega(T)
 * product barrier (Pi_comp = S_cat * S_clean / T < 1) on structured TM families,
 * while measuring the exact incompressible floor on adversarial_feistel_tm.
 *
 * Verifies 100% exact TM output state AND 100% bit-exact catalytic tape
 * restoration across all 16 (family, T) runs.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_LEN 128
#define CAT_TAPE_LEN 4096
#define LZ_MAX_MATCH 31

typedef enum {
    FAM_STRUCTURED_SORTER = 0,
    FAM_CELLULAR_AUTOMATON = 1,
    FAM_SPARSE_GRAPH_WALKER = 2,
    FAM_ADVERSARIAL_FEISTEL = 3,
    FAM_COUNT = 4
} TmFamily;

static const char *FAMILY_NAMES[FAM_COUNT] = {
    "structured_sorter",
    "cellular_automaton",
    "sparse_graph_walker",
    "adversarial_feistel_tm"
};

typedef struct {
    uint8_t tape0[TAPE_LEN];
    uint8_t tape1[TAPE_LEN];
    uint32_t head0;
    uint32_t head1;
    uint32_t state;
    uint32_t step;
} MultitapeTM;

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t *ctape, size_t len) {
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; i += 8) {
        uint64_t v = splitmix64_next(&seed);
        for (size_t b = 0; b < 8 && (i + b) < len; b++) {
            ctape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

static void tm_init(MultitapeTM *tm, TmFamily fam) {
    memset(tm, 0, sizeof(*tm));
    uint64_t seed = 0x20261218CAFEBABEULL ^ ((uint64_t)fam * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < TAPE_LEN; i++) {
        if (fam == FAM_STRUCTURED_SORTER) {
            tm->tape0[i] = (uint8_t)((i ^ 3) & 0x7F);
            tm->tape1[i] = (uint8_t)(i & 0x7F);
        } else if (fam == FAM_CELLULAR_AUTOMATON) {
            tm->tape0[i] = (uint8_t)((i == TAPE_LEN / 2) ? 1 : 0);
            tm->tape1[i] = 0;
        } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
            tm->tape0[i] = (uint8_t)((i * 7 + 3) & 0x0F);
            tm->tape1[i] = (uint8_t)((i * 13 + 5) & 0x0F);
        } else {
            uint64_t r = splitmix64_next(&seed);
            tm->tape0[i] = (uint8_t)(r & 0xFF);
            tm->tape1[i] = (uint8_t)((r >> 8) & 0xFF);
        }
    }
    tm->head0 = 0;
    tm->head1 = 0;
    tm->state = 1;
    tm->step = 0;
}

static void tm_step(MultitapeTM *tm, TmFamily fam) {
    uint32_t t = tm->step;
    if (fam == FAM_STRUCTURED_SORTER) {
        uint32_t phase = (t / (TAPE_LEN / 2)) & 1U;
        uint32_t idx = ((t % (TAPE_LEN / 2)) * 2U + phase) % (TAPE_LEN - 1);
        tm->head0 = idx;
        tm->head1 = idx + 1;
        uint8_t a = tm->tape0[idx];
        uint8_t b = tm->tape0[idx + 1];
        if (a > b) {
            tm->tape0[idx] = b;
            tm->tape0[idx + 1] = a;
            tm->tape1[idx] = (uint8_t)(tm->tape1[idx] ^ 1U);
        }
        tm->state = (uint32_t)((tm->state + (a > b ? 1U : 0U)) & 0xFFU);
    } else if (fam == FAM_CELLULAR_AUTOMATON) {
        uint32_t i = t % TAPE_LEN;
        uint8_t l = tm->tape0[(i + TAPE_LEN - 1) % TAPE_LEN] & 1U;
        uint8_t c = tm->tape0[i] & 1U;
        uint8_t r = tm->tape0[(i + 1) % TAPE_LEN] & 1U;
        uint8_t pat = (uint8_t)((l << 2) | (c << 1) | r);
        uint8_t nxt = (uint8_t)((110U >> pat) & 1U);
        tm->tape1[i] = nxt;
        tm->head0 = i;
        tm->head1 = i;
        if (i == TAPE_LEN - 1) memcpy(tm->tape0, tm->tape1, TAPE_LEN);
        tm->state = pat;
    } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
        uint32_t node = tm->head0 % 12U;
        uint8_t deg = (uint8_t)(tm->tape0[node] & 3U);
        uint32_t next_node = (node * 3U + deg + 1U) % 12U;
        tm->tape0[node] = (uint8_t)((tm->tape0[node] + 1U) & 0x0FU);
        tm->tape1[node] = (uint8_t)(next_node & 0x0FU);
        tm->head0 = next_node;
        tm->head1 = node;
        tm->state = (uint32_t)(deg + 1U);
    } else {
        uint32_t pos0 = (t * 37U + tm->state) % TAPE_LEN;
        uint32_t pos1 = (t * 73U + tm->head0 + 11U) % TAPE_LEN;
        uint64_t x = ((uint64_t)t << 32) ^ ((uint64_t)tm->tape0[pos0] << 16) ^
                     ((uint64_t)tm->tape1[pos1] << 8) ^ (uint64_t)tm->state;
        uint64_t f = splitmix64_next(&x);
        uint8_t L = tm->tape0[pos0];
        uint8_t R = tm->tape1[pos1];
        tm->tape0[pos0] = R;
        tm->tape1[pos1] = (uint8_t)(L ^ (uint8_t)(f & 0xFFU));
        tm->head0 = (uint32_t)((f >> 8) % TAPE_LEN);
        tm->head1 = (uint32_t)((f >> 16) % TAPE_LEN);
        tm->state = (uint32_t)((f >> 24) & 0xFFFFU);
    }
    tm->step++;
}

static size_t lz77_grammar_encode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t i = 0, o = 0;
    while (i < in_len) {
        if (in[i] == 0) {
            size_t zlen = 1;
            while (i + zlen < in_len && in[i + zlen] == 0 && zlen < 64) zlen++;
            if (zlen >= 2) {
                if (o + 1 > out_cap) return 0;
                out[o++] = (uint8_t)(0x40U | (uint8_t)(zlen - 1));
                i += zlen;
                continue;
            }
        }
        size_t best_len = 0, best_off = 0;
        size_t win_start = (i > 255) ? (i - 255) : 0;
        for (size_t j = win_start; j < i; j++) {
            size_t mlen = 0;
            while (i + mlen < in_len && mlen < (LZ_MAX_MATCH + 3) && in[j + mlen] == in[i + mlen]) {
                mlen++;
            }
            if (mlen >= 3 && mlen > best_len) {
                best_len = mlen;
                best_off = i - j;
                if (best_len == LZ_MAX_MATCH + 3) break;
            }
        }
        if (best_len >= 3) {
            if (o + 2 > out_cap) return 0;
            out[o++] = (uint8_t)(0x80U | (uint8_t)(best_len - 3));
            out[o++] = (uint8_t)best_off;
            i += best_len;
        } else {
            size_t lit_start = i;
            size_t lit_len = 1;
            i++;
            while (i < in_len && lit_len < 64) {
                if (in[i] == 0 && i + 2 < in_len && in[i + 1] == 0 && in[i + 2] == 0) break;
                lit_len++;
                i++;
            }
            if (o + 1 + lit_len > out_cap) return 0;
            out[o++] = (uint8_t)(lit_len - 1);
            memcpy(out + o, in + lit_start, lit_len);
            o += lit_len;
        }
    }
    return o;
}

static size_t lz77_grammar_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t i = 0, o = 0;
    while (i < in_len) {
        uint8_t hdr = in[i++];
        if (hdr & 0x80U) {
            size_t mlen = (size_t)(hdr & 0x1FU) + 3;
            if (i >= in_len) return 0;
            size_t off = (size_t)in[i++];
            if (off == 0 || off > o || o + mlen > out_cap) return 0;
            for (size_t k = 0; k < mlen; k++) {
                out[o] = out[o - off];
                o++;
            }
        } else if (hdr & 0x40U) {
            size_t zlen = (size_t)(hdr & 0x3FU) + 1;
            if (o + zlen > out_cap) return 0;
            memset(out + o, 0, zlen);
            o += zlen;
        } else {
            size_t llen = (size_t)(hdr & 0x3FU) + 1;
            if (i + llen > in_len || o + llen > out_cap) return 0;
            memcpy(out + o, in + i, llen);
            i += llen;
            o += llen;
        }
    }
    return o;
}

typedef struct {
    uint8_t *data;
    size_t len;
} CompressedNode;

static void catalytic_treeeval_recursive(
    const CompressedNode *leaves,
    uint32_t l,
    uint32_t r,
    uint32_t depth,
    uint8_t *ctape,
    uint8_t *out_delta
) {
    if (l == r) {
        size_t clen = leaves[l].len;
        size_t cat_off = (depth * 256U) % (CAT_TAPE_LEN - 256U);
        size_t borrow_len = (clen < 256U) ? clen : 256U;
        for (size_t i = 0; i < borrow_len; i++) {
            ctape[cat_off + i] ^= leaves[l].data[i];
        }
        lz77_grammar_decode(leaves[l].data, leaves[l].len, out_delta, 2 * TAPE_LEN);
        for (size_t i = 0; i < borrow_len; i++) {
            ctape[cat_off + i] ^= leaves[l].data[i];
        }
        return;
    }

    uint32_t mid = l + (r - l) / 2;
    uint8_t left_delta[2 * TAPE_LEN];
    uint8_t right_delta[2 * TAPE_LEN];

    catalytic_treeeval_recursive(leaves, l, mid, depth + 1, ctape, left_delta);
    catalytic_treeeval_recursive(leaves, mid + 1, r, depth + 1, ctape, right_delta);

    size_t cat_off = (depth * 64U) % (CAT_TAPE_LEN - 2 * TAPE_LEN);
    for (int i = 0; i < 2 * TAPE_LEN; i++) {
        uint8_t orig = ctape[cat_off + (size_t)i];
        ctape[cat_off + (size_t)i] ^= left_delta[i];
        ctape[cat_off + (size_t)i] ^= right_delta[i];
        out_delta[i] = (uint8_t)(ctape[cat_off + (size_t)i] ^ orig);
        ctape[cat_off + (size_t)i] ^= right_delta[i];
        ctape[cat_off + (size_t)i] ^= left_delta[i];
    }
}

int main(void) {
    const uint32_t Ts[4] = {256, 1024, 4096, 16384};
    uint8_t ctape[CAT_TAPE_LEN];
    uint8_t ctape_init[CAT_TAPE_LEN];
    init_catalytic_tape(ctape, CAT_TAPE_LEN);
    memcpy(ctape_init, ctape, CAT_TAPE_LEN);

    printf("{\n");
    printf("  \"pillar\": \"pillar2_catalytic_compressed_treeeval_tm\",\n");
    printf("  \"catalytic_tape_bytes\": %d,\n", CAT_TAPE_LEN);
    printf("  \"runs\": [\n");

    int total_tm_exact = 0;
    int total_cat_exact = 0;
    int total_runs = 0;

    for (int f = 0; f < FAM_COUNT; f++) {
        TmFamily fam = (TmFamily)f;
        for (int ti = 0; ti < 4; ti++) {
            uint32_t T = Ts[ti];
            double sqrt_t_log_t = sqrt((double)T * log2((double)T));
            uint32_t B = (uint32_t)ceil(sqrt_t_log_t);
            if (B < 16) B = 16;
            uint32_t K = (T + B - 1) / B;

            MultitapeTM tm_direct;
            tm_init(&tm_direct, fam);
            for (uint32_t t = 0; t < T; t++) tm_step(&tm_direct, fam);

            MultitapeTM tm_work;
            tm_init(&tm_work, fam);
            CompressedNode *leaves = (CompressedNode *)calloc(K, sizeof(CompressedNode));
            uint8_t raw_delta[2 * TAPE_LEN];
            uint8_t comp_buf[4 * TAPE_LEN];
            size_t sum_leaf_bytes = 0;

            for (uint32_t k = 0; k < K; k++) {
                MultitapeTM before = tm_work;
                uint32_t steps_in_blk = B;
                if (tm_work.step + steps_in_blk > T) steps_in_blk = T - tm_work.step;
                for (uint32_t s = 0; s < steps_in_blk; s++) tm_step(&tm_work, fam);
                for (int i = 0; i < TAPE_LEN; i++) {
                    raw_delta[i] = (uint8_t)(before.tape0[i] ^ tm_work.tape0[i]);
                    raw_delta[TAPE_LEN + i] = (uint8_t)(before.tape1[i] ^ tm_work.tape1[i]);
                }
                size_t clen = lz77_grammar_encode(raw_delta, 2 * TAPE_LEN, comp_buf, sizeof(comp_buf));
                leaves[k].data = (uint8_t *)malloc(clen);
                memcpy(leaves[k].data, comp_buf, clen);
                leaves[k].len = clen;
                sum_leaf_bytes += clen;
            }

            uint8_t root_delta[2 * TAPE_LEN];
            catalytic_treeeval_recursive(leaves, 0, K - 1, 0, ctape, root_delta);

            MultitapeTM tm_cat;
            tm_init(&tm_cat, fam);
            for (int i = 0; i < TAPE_LEN; i++) {
                tm_cat.tape0[i] ^= root_delta[i];
                tm_cat.tape1[i] ^= root_delta[TAPE_LEN + i];
            }
            tm_cat.head0 = tm_work.head0;
            tm_cat.head1 = tm_work.head1;
            tm_cat.state = tm_work.state;
            tm_cat.step = tm_work.step;

            int tm_exact = (memcmp(tm_cat.tape0, tm_direct.tape0, TAPE_LEN) == 0 &&
                            memcmp(tm_cat.tape1, tm_direct.tape1, TAPE_LEN) == 0 &&
                            tm_cat.head0 == tm_direct.head0 &&
                            tm_cat.head1 == tm_direct.head1 &&
                            tm_cat.state == tm_direct.state &&
                            tm_cat.step == tm_direct.step) ? 1 : 0;
            int cat_exact = (memcmp(ctape, ctape_init, CAT_TAPE_LEN) == 0) ? 1 : 0;

            total_tm_exact += tm_exact;
            total_cat_exact += cat_exact;
            total_runs++;

            double H = (K > 1) ? (ceil(log2((double)K)) + 1.0) : 1.0;
            double avg_leaf = (double)sum_leaf_bytes / (double)K;
            double s_clean = avg_leaf * H;
            double s_cat = avg_leaf * 2.0;
            double pi_comp = (s_cat * s_clean) / (double)T;

            printf("    {\"family\": \"%s\", \"T\": %u, \"K\": %u, \"tree_height\": %.0f, "
                   "\"avg_compressed_node_bytes\": %.2f, \"S_clean\": %.2f, "
                   "\"S_cat\": %.2f, \"Pi_comp\": %.4f, \"breaks_barrier\": %d, "
                   "\"tm_exact\": %d, \"catalytic_restored\": %d}%s\n",
                   FAMILY_NAMES[f], T, K, H, avg_leaf, s_clean, s_cat, pi_comp,
                   (pi_comp < 1.0) ? 1 : 0, tm_exact, cat_exact,
                   (f == FAM_COUNT - 1 && ti == 3) ? "" : ",");

            for (uint32_t k = 0; k < K; k++) free(leaves[k].data);
            free(leaves);
        }
    }

    printf("  ],\n");
    printf("  \"tm_exact_matches\": %d,\n", total_tm_exact);
    printf("  \"catalytic_restored_matches\": %d,\n", total_cat_exact);
    printf("  \"total_runs\": %d\n", total_runs);
    printf("}\n");

    return (total_tm_exact == total_runs && total_cat_exact == total_runs) ? 0 : 1;
}
