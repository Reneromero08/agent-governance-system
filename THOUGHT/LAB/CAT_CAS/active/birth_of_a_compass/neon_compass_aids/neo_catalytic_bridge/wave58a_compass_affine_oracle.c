/* Wave 58A: Fast Native C Exact Affine-Recourse & Relay-Floor Verifier for Compass.
 * Pure 7-bit ASCII, zero AVX/AVX2/BMI1/BMI2, zero /dev/shm.
 * Matches COMPASS twill_proof.py (compass-counterfactual/057) bit-for-bit:
 *   - 2,123 maximal 9-sample relay schedules (relay_cost)
 *   - 131,072 omniscient 2-step affine/XOR completions of 6-round prefix (affine_recourse)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int extend_site(int i, int p) {
    int y = i >> 4;
    int x = i & 15;
    if (p == 0) {
        return (y << 4) | ((x + 1) & 15);
    } else {
        return (((y + 1) & 15) << 4) | x;
    }
}

static inline int popcount64_sw(uint64_t v) {
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    return (int)((((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
}

/* Exact relay_cost across all n_pat maximal 9-sample offset patterns.
 * bits: length 256 (0/1).
 * patterns: flattened n_pat * 9 * 2 int32 (dx, dy) pairs.
 */
int relay_cost_c(const uint8_t *bits, const int32_t *patterns, int n_pat) {
    int best = 32768;
    uint16_t counts[512];
    for (int p = 0; p < n_pat; p++) {
        memset(counts, 0, sizeof(counts));
        const int32_t *pat = patterns + p * 18;
        for (int i = 0; i < 256; i++) {
            int y = i >> 4;
            int x = i & 15;
            int code = 0;
            for (int k = 0; k < 9; k++) {
                int dx = pat[2 * k];
                int dy = pat[2 * k + 1];
                int nx = (x + dx) & 15;
                int ny = (y + dy) & 15;
                code = (code << 1) | (bits[(ny << 4) | nx] & 1);
            }
            counts[code]++;
        }
        int cost = 0;
        for (int c = 0; c < 512; c++) {
            int n = counts[c];
            if (n > 1) {
                cost += (n * (n - 1)) >> 1;
            }
        }
        if (cost < best) {
            best = cost;
            if (best == 0) {
                break;
            }
        }
    }
    return best;
}

static void build_span(
    const uint8_t *hist,
    const uint16_t *pair_i,
    const uint16_t *pair_j,
    int n_pairs,
    int n_words,
    uint64_t *span /* 128 * n_words */
) {
    memset(span, 0, (size_t)n_words * sizeof(uint64_t));
    uint64_t *bit_vec = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));
    if (!bit_vec) {
        return;
    }
    int cur = 1;
    for (int b = 0; b < 7; b++) {
        memset(bit_vec, 0, (size_t)n_words * sizeof(uint64_t));
        for (int k = 0; k < n_pairs; k++) {
            uint8_t diff = hist[pair_i[k]] ^ hist[pair_j[k]];
            if ((diff >> b) & 1) {
                bit_vec[k >> 6] |= (1ULL << (k & 63));
            }
        }
        for (int s = 0; s < cur; s++) {
            const uint64_t *src = span + (size_t)s * (size_t)n_words;
            uint64_t *dst = span + (size_t)(s + cur) * (size_t)n_words;
            for (int w = 0; w < n_words; w++) {
                dst[w] = src[w] ^ bit_vec[w];
            }
        }
        cur <<= 1;
    }
    free(bit_vec);
}

/* Exact 131,072-case 2-step omniscient affine/XOR recourse from a 6-round prefix (0..127). */
int affine_recourse_c(const uint8_t *prefix) {
    /* Bucket sites by 7-bit prefix value (0..127). */
    uint16_t bucket_sites[128][256];
    uint16_t bucket_len[128];
    memset(bucket_len, 0, sizeof(bucket_len));
    for (int i = 0; i < 256; i++) {
        uint8_t v = prefix[i] & 127;
        bucket_sites[v][bucket_len[v]++] = (uint16_t)i;
    }
    int n_pairs = 0;
    for (int v = 0; v < 128; v++) {
        int n = bucket_len[v];
        if (n > 1) {
            n_pairs += (n * (n - 1)) >> 1;
        }
    }
    if (n_pairs == 0) {
        return 0;
    }

    uint16_t *pair_i = (uint16_t *)malloc((size_t)n_pairs * sizeof(uint16_t));
    uint16_t *pair_j = (uint16_t *)malloc((size_t)n_pairs * sizeof(uint16_t));
    if (!pair_i || !pair_j) {
        free(pair_i);
        free(pair_j);
        return -1;
    }
    int idx = 0;
    for (int v = 0; v < 128; v++) {
        int n = bucket_len[v];
        for (int a = 0; a < n; a++) {
            for (int b = a + 1; b < n; b++) {
                pair_i[idx] = bucket_sites[v][a];
                pair_j[idx] = bucket_sites[v][b];
                idx++;
            }
        }
    }

    int n_words = (n_pairs + 63) >> 6;
    uint8_t h1[2][256];
    uint8_t h2[2][2][256];
    for (int p = 0; p < 2; p++) {
        for (int i = 0; i < 256; i++) {
            h1[p][i] = prefix[extend_site(i, p)];
        }
    }
    for (int p = 0; p < 2; p++) {
        for (int q = 0; q < 2; q++) {
            for (int i = 0; i < 256; i++) {
                h2[p][q][i] = h1[p][extend_site(i, q)];
            }
        }
    }

    size_t span_sz = (size_t)128 * (size_t)n_words;
    uint64_t *one0 = (uint64_t *)malloc(span_sz * sizeof(uint64_t));
    uint64_t *one1 = (uint64_t *)malloc(span_sz * sizeof(uint64_t));
    uint64_t *del = (uint64_t *)malloc(span_sz * sizeof(uint64_t));
    if (!one0 || !one1 || !del) {
        free(pair_i);
        free(pair_j);
        free(one0);
        free(one1);
        free(del);
        return -1;
    }

    build_span(h1[0], pair_i, pair_j, n_pairs, n_words, one0);
    build_span(h1[1], pair_i, pair_j, n_pairs, n_words, one1);
    uint64_t *ones[2] = {one0, one1};

    int best_gain = 0;
    for (int p = 0; p < 2; p++) {
        for (int q = 0; q < 2; q++) {
            build_span(h2[p][q], pair_i, pair_j, n_pairs, n_words, del);
            const uint64_t *sp_p = ones[p];
            const uint64_t *sp_q = ones[q];
            for (int m1 = 0; m1 < 128; m1++) {
                const uint64_t *first = sp_p + (size_t)m1 * (size_t)n_words;
                const uint64_t *hop = del + (size_t)m1 * (size_t)n_words;
                for (int m2 = 0; m2 < 128; m2++) {
                    const uint64_t *val = sp_q + (size_t)m2 * (size_t)n_words;
                    int g1 = 0;
                    int g2 = 0;
                    for (int w = 0; w < n_words; w++) {
                        uint64_t f = first[w];
                        uint64_t v = val[w];
                        g1 += popcount64_sw(f | v);
                        g2 += popcount64_sw(f | (v ^ hop[w]));
                    }
                    if (g1 > best_gain) {
                        best_gain = g1;
                    }
                    if (g2 > best_gain) {
                        best_gain = g2;
                    }
                }
            }
        }
    }

    free(pair_i);
    free(pair_j);
    free(one0);
    free(one1);
    free(del);
    return n_pairs - best_gain;
}
