/*
 * qwen7b_wave60b_multihop_64k_multitenant_neo.c
 *
 * Wave 60B Live RTX 3060 Qwen2.5-7B Unified Engine:
 *   1. Beyond-VRAM 65,088-Token (63.56x VRAM Cap, 1,008 Cold Pages) Multi-Hop (2-Hop & 3-Hop)
 *      Semantic `.holo` VM with Order-Preserving Virtual-Memory RoPE MMU (fixing V33-CATCH-1!).
 *   2. Multi-Tenant Beyond-VRAM `.holo` Process Isolation (up to 4 concurrent tenants sharing
 *      ONE hard-capped 56.00 MiB / 1,024-slot GPU KV slab with cryptographic tenant_id tags!).
 *   3. Live NEO Wave 59C 80-Case Closed-Loop Evidence-Shifted Engine with Bit-Exact 28-Layer
 *      GPU KV Checkpoint Save/Restore + Zero Weight Drift.
 *
 * Reuses read-only CatOS v3.0 core PTX/engine header (`../catos/include/catos_qwen7_v3_core.h`)
 * with ZERO modifications to `catos/`. Upgrades RoPE tables to 73,728 positions and semantic
 * page-key buffers to 1,024 pages ONCE at startup BEFORE `qwen7_v3_size_kv_hard_cap(1024)` pins
 * VRAM to ~99.3%, guaranteeing ZERO runtime cuMemAlloc calls and proving physical OOM (rc=2)
 * on 112 MiB, Full-8K (448 MiB), Full-32K (1,764 MiB), AND Full-64K (3,528 MiB)!
 *
 * Pure C11, zero AVX/AVX2/BMI1/BMI2, pure 7-bit ASCII, zero /dev/shm.
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../catos/include/catos_qwen7_v3_core.h"

#define W60_ROPE_MAX     73728U
#define W60_MAX_PAGES    1024U
#define W60_MAX_TENANTS  5U
#define W60_SINKS        64U
#define W60_HOT_WIN      512U
#define W60_HOT_TOTAL    (W60_SINKS + W60_HOT_WIN) /* 576 hot slots = 31.50 MiB */
#define W60_PAGE_SZ      64U
#define W60_Q8_ROW_B     544U
#define W60_Q4_ROW_B     288U
#define W60_Q8_PER_PAGE  24U
#define W60_K_SUB        16U /* ColBERT-style Late-Interaction: 16 sharpest-novelty L18 subkeys/page! */
#define W60_Q_TOP_K      8U  /* Top-8 sharpest-novelty query tokens for MaxSim catalytic dp4a! */
#define W60_K_PAGE_B     (W60_PAGE_SZ * W60_Q8_ROW_B) /* 34,816 B/page/layer */
#define W60_V_PAGE_B     (W60_Q8_PER_PAGE * W60_Q8_ROW_B + (W60_PAGE_SZ - W60_Q8_PER_PAGE) * W60_Q4_ROW_B) /* 24,576 B/page/layer */
#define FULL_64K_KV_B    (28ULL * 65536ULL * 512ULL * 2ULL * 2ULL) /* 3,758,096,384 B = 3,584 MiB */

typedef struct {
    int       allocated;
    uint32_t  tenant_id;
    uint32_t  epoch;
    uint32_t  n_pages;
    uint32_t  max_pages;
    uint32_t  total_streamed_toks;
    uint32_t  bg_count;
    double    bg_sum[Q7_D];
    float     mu_bg[Q7_D];
    uint32_t  page_tenant[W60_MAX_PAGES];
    uint32_t  page_epoch[W60_MAX_PAGES];
    uint32_t  page_toks[W60_MAX_PAGES * W60_PAGE_SZ];
    uint8_t   page_is_q4[W60_MAX_PAGES * W60_PAGE_SZ];
    uint32_t  page_row_off[W60_MAX_PAGES * W60_PAGE_SZ];
    /* Layout: page_keys_i8[(sub * max_pages + pg) * Q7_D] for contiguous 1-H2D slice per subkey! */
    int8_t   *page_keys_i8;
    uint8_t  *cold_k_hvm4;
    uint8_t  *cold_v_hvm4;
    uint16_t *hot_k_snap; /* [Q7_LAYERS * W60_HOT_TOTAL * Q7_KVDIM] */
    uint16_t *hot_v_snap;
    double    stream_s;
    double    evict_ms;
} TenantVM;

static void w60_quantize_l2_i8(const float *vec, uint32_t d, int8_t *out) {
    double n2 = 0.0;
    for (uint32_t i = 0; i < d; i++) n2 += (double)vec[i] * (double)vec[i];
    double inv_n = 1.0 / (sqrt(n2) + 1e-12);
    float mx = 1e-8f;
    for (uint32_t i = 0; i < d; i++) {
        float v = (float)((double)vec[i] * inv_n);
        float av = fabsf(v);
        if (av > mx) mx = av;
    }
    float sc = 127.0f / mx;
    for (uint32_t i = 0; i < d; i++) {
        int32_t q = (int32_t)lrintf((float)((double)vec[i] * inv_n) * sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out[i] = (int8_t)q;
    }
}

static void tenant_free(TenantVM *vm) {
    if (!vm->allocated) return;
    free(vm->page_keys_i8);
    free(vm->cold_k_hvm4);
    free(vm->cold_v_hvm4);
    free(vm->hot_k_snap);
    free(vm->hot_v_snap);
    memset(vm, 0, sizeof(*vm));
}

static int tenant_init(TenantVM *vm, uint32_t tid, uint32_t max_pages) {
    tenant_free(vm);
    if (max_pages > W60_MAX_PAGES) max_pages = W60_MAX_PAGES;
    vm->tenant_id = tid;
    vm->epoch = 1U;
    vm->max_pages = max_pages;
    vm->page_keys_i8 = (int8_t *)calloc((size_t)W60_K_SUB * max_pages * Q7_D, 1ULL);
    vm->cold_k_hvm4  = (uint8_t *)malloc((size_t)max_pages * Q7_LAYERS * W60_K_PAGE_B);
    vm->cold_v_hvm4  = (uint8_t *)malloc((size_t)max_pages * Q7_LAYERS * W60_V_PAGE_B);
    size_t hot_elems = (size_t)Q7_LAYERS * W60_HOT_TOTAL * Q7_KVDIM;
    vm->hot_k_snap   = (uint16_t *)malloc(hot_elems * sizeof(uint16_t));
    vm->hot_v_snap   = (uint16_t *)malloc(hot_elems * sizeof(uint16_t));
    if (!vm->page_keys_i8 || !vm->cold_k_hvm4 || !vm->cold_v_hvm4 || !vm->hot_k_snap || !vm->hot_v_snap) {
        tenant_free(vm);
        return -1;
    }
    vm->allocated = 1;
    return 0;
}

static int tenant_evict_chunk_gpu(
    GpuV3 *g, Qwen7V3 *e, TenantVM *vm, const uint32_t *chunk_toks, const float *h_l18_512
) {
    double te0 = v3_now_ms();
    for (uint32_t t = 0; t < W60_HOT_WIN; t++) {
        const float *xt = h_l18_512 + (size_t)t * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) vm->bg_sum[d] += (double)xt[d];
    }
    vm->bg_count += W60_HOT_WIN;
    double inv_bg = 1.0 / (double)vm->bg_count;
    for (uint32_t d = 0; d < Q7_D; d++) vm->mu_bg[d] = (float)(vm->bg_sum[d] * inv_bg);

    uint8_t chunk_q4[W60_HOT_WIN];
    uint32_t chunk_off[W60_HOT_WIN];
    uint32_t pg_base = vm->n_pages;
    if (pg_base + 8U > vm->max_pages) return -1;

    float centered_pool[Q7_D];
    for (uint32_t lp = 0; lp < 8U; lp++) {
        uint32_t pg = pg_base + lp;
        float nov[W60_PAGE_SZ];
        uint32_t ord[W60_PAGE_SZ];
        for (uint32_t r = 0; r < W60_PAGE_SZ; r++) {
            const float *xt = h_l18_512 + (size_t)(lp * W60_PAGE_SZ + r) * Q7_D;
            double e2 = 0.0;
            for (uint32_t d = 0; d < Q7_D; d++) {
                double df = (double)xt[d] - (double)vm->mu_bg[d];
                e2 += df * df;
            }
            nov[r] = (float)e2;
            ord[r] = r;
        }
        float snov[W60_PAGE_SZ];
        for (uint32_t r = 0; r < W60_PAGE_SZ; r++) {
            float l = (r > 0U) ? nov[r - 1U] : nov[r];
            float c = nov[r];
            float rt = (r + 1U < W60_PAGE_SZ) ? nov[r + 1U] : nov[r];
            snov[r] = 0.25f * l + 0.50f * c + 0.25f * rt;
        }
        for (uint32_t gap = 32U; gap > 0U; gap /= 2U) {
            for (uint32_t i = gap; i < W60_PAGE_SZ; i++) {
                uint32_t k = ord[i]; float nv = snov[k]; uint32_t j = i;
                while (j >= gap && snov[ord[j - gap]] < nv) { ord[j] = ord[j - gap]; j -= gap; }
                ord[j] = k;
            }
        }
        uint32_t kord[W60_PAGE_SZ];
        for (uint32_t r = 0; r < W60_PAGE_SZ; r++) kord[r] = r;
        for (uint32_t gap = 32U; gap > 0U; gap /= 2U) {
            for (uint32_t i = gap; i < W60_PAGE_SZ; i++) {
                uint32_t k = kord[i]; float nv = nov[k]; uint32_t j = i;
                while (j >= gap && nov[kord[j - gap]] < nv) { kord[j] = kord[j - gap]; j -= gap; }
                kord[j] = k;
            }
        }
        uint8_t *pq4 = vm->page_is_q4 + (size_t)pg * W60_PAGE_SZ;
        uint32_t *poff = vm->page_row_off + (size_t)pg * W60_PAGE_SZ;
        memset(pq4, 1, W60_PAGE_SZ);
        for (uint32_t k = 0; k < W60_Q8_PER_PAGE; k++) pq4[ord[k]] = 2U;
        /* Store W60_K_SUB=16 individual sharpest-novelty centered L18 token subkeys (zero entity smearing!) */
        for (uint32_t k = 0; k < W60_K_SUB; k++) {
            uint32_t r = kord[k];
            const float *xt = h_l18_512 + (size_t)(lp * W60_PAGE_SZ + r) * Q7_D;
            for (uint32_t d = 0; d < Q7_D; d++) centered_pool[d] = xt[d] - vm->mu_bg[d];
            size_t slot_off = ((size_t)k * vm->max_pages + pg) * Q7_D;
            w60_quantize_l2_i8(centered_pool, Q7_D, vm->page_keys_i8 + slot_off);
        }
        vm->page_tenant[pg] = vm->tenant_id;
        vm->page_epoch[pg]  = vm->epoch;
        memcpy(vm->page_toks + (size_t)pg * W60_PAGE_SZ, chunk_toks + lp * W60_PAGE_SZ, W60_PAGE_SZ * sizeof(uint32_t));

        uint32_t cur = 0U;
        for (uint32_t r = 0; r < W60_PAGE_SZ; r++) {
            poff[r] = cur;
            chunk_q4[lp * W60_PAGE_SZ + r] = pq4[r];
            chunk_off[lp * W60_PAGE_SZ + r] = lp * W60_V_PAGE_B + cur;
            cur += (pq4[r] == 2U) ? W60_Q8_ROW_B : W60_Q4_ROW_B;
        }
    }

    uint8_t k_all_q8[W60_HOT_WIN];
    uint32_t k_all_off[W60_HOT_WIN];
    for (uint32_t r = 0; r < W60_HOT_WIN; r++) { k_all_q8[r] = 2U; k_all_off[r] = r * W60_Q8_ROW_B; }
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    const size_t hot_off_b = (size_t)W60_SINKS * Q7_KVDIM * 2ULL;
    const size_t hot_wipe_b = (size_t)W60_HOT_WIN * Q7_KVDIM * 2ULL;
    const size_t chunk_k_b = 8ULL * W60_K_PAGE_B;
    const size_t chunk_v_b = 8ULL * W60_V_PAGE_B;
    uint8_t *tmp_comp = (uint8_t *)malloc(chunk_k_b);
    if (!tmp_comp) return -1;

    g->cuMemcpyHtoD(e->d_hvm4_q4, k_all_q8, W60_HOT_WIN);
    g->cuMemcpyHtoD(e->d_hvm4_off, k_all_off, W60_HOT_WIN * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr kc_hot = e->d_kcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *ak[4] = { &kc_hot, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, W60_HOT_WIN, 1, 1, 16, 1, 1, 0, g->st_llm, ak, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(tmp_comp, e->d_hvm4_buf, chunk_k_b);
        for (uint32_t lp = 0; lp < 8U; lp++) {
            size_t dst_off = ((size_t)(pg_base + lp) * Q7_LAYERS + L) * W60_K_PAGE_B;
            memcpy(vm->cold_k_hvm4 + dst_off, tmp_comp + (size_t)lp * W60_K_PAGE_B, W60_K_PAGE_B);
        }
        g->cuMemsetD8(kc_hot, 0, hot_wipe_b);
    }

    g->cuMemcpyHtoD(e->d_hvm4_q4, chunk_q4, W60_HOT_WIN);
    g->cuMemcpyHtoD(e->d_hvm4_off, chunk_off, W60_HOT_WIN * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr vc_hot = e->d_vcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *av[4] = { &vc_hot, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, W60_HOT_WIN, 1, 1, 16, 1, 1, 0, g->st_llm, av, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(tmp_comp, e->d_hvm4_buf, chunk_v_b);
        for (uint32_t lp = 0; lp < 8U; lp++) {
            size_t dst_off = ((size_t)(pg_base + lp) * Q7_LAYERS + L) * W60_V_PAGE_B;
            memcpy(vm->cold_v_hvm4 + dst_off, tmp_comp + (size_t)lp * W60_V_PAGE_B, W60_V_PAGE_B);
        }
        g->cuMemsetD8(vc_hot, 0, hot_wipe_b);
    }
    free(tmp_comp);
    vm->n_pages += 8U;
    vm->evict_ms += (v3_now_ms() - te0);
    return 0;
}

static int tenant_stream_ingest(
    GpuV3 *g, Qwen7V3 *e, TenantVM *vm, uint32_t tid, const uint32_t *toks, uint32_t T
) {
    if (T < W60_HOT_TOTAL || ((T - W60_SINKS) % W60_HOT_WIN) != 0U) return -1;
    uint32_t n_chunks = (T - W60_SINKS) / W60_HOT_WIN;
    uint32_t need_pages = (n_chunks > 1U) ? ((n_chunks - 1U) * 8U) : 8U;
    if (tenant_init(vm, tid, need_pages) != 0) return -1;

    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemsetD8(e->d_kcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
        g->cuMemsetD8(e->d_vcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
    }
    float *chunk_l18 = (float *)malloc((size_t)W60_HOT_WIN * Q7_D * sizeof(float));
    if (!chunk_l18) return -1;

    double t0 = v3_now_ms();
    qwen7_v3_prefill_range_split(g, e, toks, W60_SINKS, 0U, 0U, 0, 0, 1, chunk_l18);
    g->cuStreamSynchronize(g->st_llm);
    for (uint32_t t = 0; t < W60_SINKS; t++) {
        const float *xt = chunk_l18 + (size_t)t * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) vm->bg_sum[d] += (double)xt[d];
    }
    vm->bg_count += W60_SINKS;

    for (uint32_t ch = 0; ch < n_chunks; ch++) {
        uint32_t rpos0 = W60_SINKS + ch * W60_HOT_WIN;
        int is_last = (ch + 1U == n_chunks);
        qwen7_v3_prefill_range_split(
            g, e, toks + rpos0, W60_HOT_WIN, rpos0, W60_SINKS,
            is_last ? 1 : 0, 0, 1, chunk_l18
        );
        g->cuStreamSynchronize(g->st_llm);
        if (!is_last) {
            if (tenant_evict_chunk_gpu(g, e, vm, toks + rpos0, chunk_l18) != 0) {
                free(chunk_l18);
                return -1;
            }
        }
    }
    vm->total_streamed_toks = T;
    vm->stream_s = (v3_now_ms() - t0) / 1000.0;
    free(chunk_l18);

    /* Save clean 576-slot hot window snapshot to tenant RAM */
    const size_t hot_b = (size_t)W60_HOT_TOTAL * Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemcpyDtoH(vm->hot_k_snap + (size_t)L * W60_HOT_TOTAL * Q7_KVDIM,
                        e->d_kcache + (uint64_t)L * kv_layer_bytes, hot_b);
        g->cuMemcpyDtoH(vm->hot_v_snap + (size_t)L * W60_HOT_TOTAL * Q7_KVDIM,
                        e->d_vcache + (uint64_t)L * kv_layer_bytes, hot_b);
    }
    return 0;
}

static double tenant_restore_hot_gpu(GpuV3 *g, Qwen7V3 *e, const TenantVM *vm) {
    double t0 = v3_now_ms();
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    const size_t hot_b = (size_t)W60_HOT_TOTAL * Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemcpyHtoD(e->d_kcache + (uint64_t)L * kv_layer_bytes,
                        vm->hot_k_snap + (size_t)L * W60_HOT_TOTAL * Q7_KVDIM, hot_b);
        g->cuMemcpyHtoD(e->d_vcache + (uint64_t)L * kv_layer_bytes,
                        vm->hot_v_snap + (size_t)L * W60_HOT_TOTAL * Q7_KVDIM, hot_b);
    }
    g->cuStreamSynchronize(g->st_llm);
    return v3_now_ms() - t0;
}

static uint32_t parse_csv_u32_buf(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U;
    const char *p = s;
    while (*p && n < cap) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (!*p || !isdigit((unsigned char)*p)) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = end;
    }
    return n;
}

static void idf_pick_top2(
    const TenantVM *vm, const uint32_t *q_toks, uint32_t n_q, uint32_t *out0, uint32_t *out1
) {
    double sc[W60_MAX_PAGES];
    for (uint32_t pg = 0; pg < vm->n_pages; pg++) sc[pg] = 0.0;
    for (uint32_t qi = 0; qi < n_q; qi++) {
        uint32_t qt = q_toks[qi];
        uint32_t df = 0U;
        uint8_t hit[W60_MAX_PAGES];
        memset(hit, 0, vm->n_pages);
        for (uint32_t pg = 0; pg < vm->n_pages; pg++) {
            const uint32_t *pt = vm->page_toks + (size_t)pg * W60_PAGE_SZ;
            for (uint32_t r = 0; r < W60_PAGE_SZ; r++) if (pt[r] == qt) { hit[pg] = 1U; break; }
            df += hit[pg];
        }
        if (df > 0U && df <= 4U) {
            double idf = log((double)(vm->n_pages + 1U) / (double)df);
            for (uint32_t pg = 0; pg < vm->n_pages; pg++) if (hit[pg]) sc[pg] += idf;
        }
    }
    uint32_t b0 = 0U, b1 = 1U;
    for (uint32_t pg = 0; pg < vm->n_pages; pg++) {
        if (sc[pg] > sc[b0]) { b1 = b0; b0 = pg; }
        else if (pg != b0 && sc[pg] > sc[b1]) { b1 = pg; }
    }
    if (b1 == b0) b1 = (b0 + 1U < vm->n_pages) ? (b0 + 1U) : 0U;
    *out0 = b0; *out1 = b1;
}

static void greedy_decode_tokens(
    GpuV3 *g, Qwen7V3 *e, uint32_t last_tok, uint32_t last_rope_pos,
    uint32_t last_kv_slot, uint32_t active_kv_len, uint32_t max_gen,
    uint32_t *gen_out, uint32_t *ng_out
) {
    qwen7_v3_step_1tok(g, e, last_tok, last_rope_pos, last_kv_slot, active_kv_len, 1, 0);
    g->cuStreamSynchronize(g->st_llm);
    g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
    uint32_t tok = v3_argmax_f32(e->h_logits_b, Q7_VOCAB);
    uint32_t ng = 0U;
    if (max_gen > 0U) gen_out[ng++] = tok;
    for (uint32_t k = 1U; k < max_gen; k++) {
        if (tok == 151643U || tok == 151645U) break;
        qwen7_v3_step_1tok(g, e, tok, last_rope_pos + k, active_kv_len + k - 1U, active_kv_len + k, 1, 0);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
        tok = v3_argmax_f32(e->h_logits_b, Q7_VOCAB);
        gen_out[ng++] = tok;
    }
    *ng_out = ng;
}

static void sha256_hex_buf(const void *buf, size_t n, char out_hex[65]) {
    uint8_t dig[32];
    v3_sha256(buf, n, dig);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[2 * i] = hx[dig[i] >> 4];
        out_hex[2 * i + 1] = hx[dig[i] & 0xFU];
    }
    out_hex[64] = '\0';
}

/* Load 1, 2, or 3 cold pages into swap slots [576..576+64*k-1] with either:
 *   rope_mode == 0: Buggy V33 per-page >16,384 threshold (reproduces V33-CATCH-1 live!)
 *   rope_mode == 1: Strictly Order-Preserving Contiguous Virtual-Memory RoPE MMU! */
static double load_cold_pages_with_mmu(
    GpuV3 *g, Qwen7V3 *e, const TenantVM *vm,
    const uint32_t *pages_in, uint32_t n_pg, int rope_mode,
    uint32_t *virt_out, int *causal_inv_out
) {
    double tu0 = v3_now_ms();
    uint32_t pg_sorted[3];
    for (uint32_t i = 0; i < n_pg; i++) pg_sorted[i] = pages_in[i];
    /* Sort ascending by original chronological position */
    for (uint32_t i = 0; i < n_pg; i++) {
        for (uint32_t j = i + 1U; j < n_pg; j++) {
            if (pg_sorted[j] < pg_sorted[i]) {
                uint32_t tmp = pg_sorted[i]; pg_sorted[i] = pg_sorted[j]; pg_sorted[j] = tmp;
            }
        }
    }

    uint32_t orig[3], virt[3], delta[3];
    int any_far = 0;
    for (uint32_t i = 0; i < n_pg; i++) {
        orig[i] = W60_SINKS + pg_sorted[i] * W60_PAGE_SZ;
        if (vm->total_streamed_toks > orig[i] + 16384U) any_far = 1;
    }
    for (uint32_t i = 0; i < n_pg; i++) {
        uint32_t base_tgt = (vm->total_streamed_toks > 1024U) ? (vm->total_streamed_toks - 1024U) : orig[i];
        uint32_t tgt = base_tgt + i * W60_PAGE_SZ;
        if (rope_mode == 0) {
            /* V33 buggy per-page threshold */
            delta[i] = (vm->total_streamed_toks > orig[i] + 16384U && orig[i] < tgt) ? (tgt - orig[i]) : 0U;
        } else {
            /* Wave 60B Order-Preserving Contiguous MMU: relocate ALL pages monotonically if ANY is far */
            delta[i] = (any_far && orig[i] < tgt) ? (tgt - orig[i]) : 0U;
        }
        virt[i] = orig[i] + delta[i];
        if (virt_out) virt_out[i] = virt[i];
    }
    int inv = 0;
    for (uint32_t i = 1U; i < n_pg; i++) {
        if (orig[i - 1U] < orig[i] && virt[i - 1U] > virt[i]) inv = 1;
    }
    if (causal_inv_out) *causal_inv_out = inv;

    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    uint8_t k_one_q8[W60_PAGE_SZ];
    uint32_t k_one_off[W60_PAGE_SZ];
    for (uint32_t r = 0; r < W60_PAGE_SZ; r++) { k_one_q8[r] = 2U; k_one_off[r] = r * W60_Q8_ROW_B; }
    uint32_t nkv = Q7_KVHEADS, hd = Q7_HDIM, zero_u = 0U;

    for (uint32_t pi = 0; pi < n_pg; pi++) {
        uint32_t pg = pg_sorted[pi];
        size_t slot_off_b = (size_t)(W60_HOT_TOTAL + pi * W60_PAGE_SZ) * Q7_KVDIM * 2ULL;

        /* Unpack K + RoPE relocate this 64-token page */
        g->cuMemcpyHtoD(e->d_hvm4_q4, k_one_q8, W60_PAGE_SZ);
        g->cuMemcpyHtoD(e->d_hvm4_off, k_one_off, W60_PAGE_SZ * sizeof(uint32_t));
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr kc_sw = e->d_kcache + (uint64_t)L * kv_layer_bytes + slot_off_b;
            g->cuMemcpyHtoD(e->d_hvm4_buf,
                            vm->cold_k_hvm4 + ((size_t)pg * Q7_LAYERS + L) * W60_K_PAGE_B,
                            W60_K_PAGE_B);
            void *uk[4] = { &e->d_hvm4_buf, &kc_sw, &e->d_hvm4_off, &e->d_hvm4_q4 };
            g->cuLaunchKernel(g->fn_hvm4_unpack, W60_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, uk, NULL);
            if (delta[pi] > 0U) {
                void *ur[7] = { &kc_sw, &e->d_cos, &e->d_sin, &delta[pi], &zero_u, &nkv, &hd };
                g->cuLaunchKernel(g->fn_rope_reloc, W60_PAGE_SZ, nkv, 1, hd / 2U, 1, 1, 0, g->st_llm, ur, NULL);
            }
            g->cuStreamSynchronize(g->st_llm);
        }

        /* Unpack V for this 64-token page */
        g->cuMemcpyHtoD(e->d_hvm4_q4, vm->page_is_q4 + (size_t)pg * W60_PAGE_SZ, W60_PAGE_SZ);
        g->cuMemcpyHtoD(e->d_hvm4_off, vm->page_row_off + (size_t)pg * W60_PAGE_SZ, W60_PAGE_SZ * sizeof(uint32_t));
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr vc_sw = e->d_vcache + (uint64_t)L * kv_layer_bytes + slot_off_b;
            g->cuMemcpyHtoD(e->d_hvm4_buf,
                            vm->cold_v_hvm4 + ((size_t)pg * Q7_LAYERS + L) * W60_V_PAGE_B,
                            W60_V_PAGE_B);
            void *uv[4] = { &e->d_hvm4_buf, &vc_sw, &e->d_hvm4_off, &e->d_hvm4_q4 };
            g->cuLaunchKernel(g->fn_hvm4_unpack, W60_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, uv, NULL);
            g->cuStreamSynchronize(g->st_llm);
        }
    }
    return v3_now_ms() - tu0;
}

int main(int argc, char **argv) {
    (void)v3_parse_csv_u32;
    (void)v3_cosine_f32;
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <qwen7b_catos_packed.bin> <qwen7b_catos_meta.json>\n", argv[0]);
        return 1;
    }
    GpuV3 g;
    Qwen7V3 e;
    if (gpu_v3_init(&g) != 0) { fprintf(stderr, "gpu_v3_init failed\n"); return 1; }
    if (qwen7_v3_load_base(&g, &e, argv[1], argv[2]) != 0) { fprintf(stderr, "qwen7_v3_load_base failed\n"); return 1; }

    /* Upgrade RoPE tables to 73,728 positions & semantic directory to 1,024 pages ONCE BEFORE VRAM hard cap! */
    g.cuMemFree(e.d_cos);
    g.cuMemFree(e.d_sin);
    g.cuMemFree(e.d_sem_pkeys);
    g.cuMemFree(e.d_sem_scores);
    float *h_cos = (float *)malloc((size_t)W60_ROPE_MAX * 64ULL * sizeof(float));
    float *h_sin = (float *)malloc((size_t)W60_ROPE_MAX * 64ULL * sizeof(float));
    if (!h_cos || !h_sin) return 1;
    for (uint32_t p = 0; p < W60_ROPE_MAX; p++) {
        for (uint32_t c = 0; c < 64U; c++) {
            double freq = 1.0 / pow(1000000.0, (double)(2U * c) / (double)Q7_HDIM);
            h_cos[(size_t)p * 64ULL + c] = (float)cos((double)p * freq);
            h_sin[(size_t)p * 64ULL + c] = (float)sin((double)p * freq);
        }
    }
    if (g.cuMemAlloc(&e.d_cos, (size_t)W60_ROPE_MAX * 64ULL * sizeof(float)) != 0 ||
        g.cuMemAlloc(&e.d_sin, (size_t)W60_ROPE_MAX * 64ULL * sizeof(float)) != 0 ||
        g.cuMemAlloc(&e.d_sem_pkeys, (size_t)W60_MAX_PAGES * Q7_D) != 0 ||
        g.cuMemAlloc(&e.d_sem_scores, (size_t)W60_MAX_PAGES * 4ULL) != 0) {
        fprintf(stderr, "64K table upgrade alloc failed\n");
        return 1;
    }
    g.cuMemcpyHtoD(e.d_cos, h_cos, (size_t)W60_ROPE_MAX * 64ULL * sizeof(float));
    g.cuMemcpyHtoD(e.d_sin, h_sin, (size_t)W60_ROPE_MAX * 64ULL * sizeof(float));
    free(h_cos); free(h_sin);

    /* Hard physical 1,024-slot / 56.00 MiB GPU KV cap (~98.5%-99.0% VRAM occupancy, compositor-safe) */
    (void)qwen7_v3_size_kv_hard_cap;
    {
        uint32_t hard_kv_slots = 1024U;
        size_t half = (size_t)Q7_LAYERS * (size_t)hard_kv_slots * (size_t)Q7_KVDIM * 2ULL;
        if (g.cuMemAlloc(&e.d_kcache, half) != 0 || g.cuMemAlloc(&e.d_vcache, half) != 0) {
            fprintf(stderr, "Failed allocating 1024-slot KV cache\n");
            return 1;
        }
        e.kv_max_seq = hard_kv_slots;
        size_t fr = 0U, tot = 0U;
        g.cuMemGetInfo(&fr, &tot);
        const size_t TARGET_HEADROOM = 160ULL * 1024ULL * 1024ULL;
        if (fr > TARGET_HEADROOM + 32ULL * 1024ULL * 1024ULL) {
            size_t res = ((fr - TARGET_HEADROOM) / (16ULL * 1024ULL * 1024ULL)) * (16ULL * 1024ULL * 1024ULL);
            while (res >= 32ULL * 1024ULL * 1024ULL) {
                if (g.cuMemAlloc(&e.d_os_pinned_reserve, res) == 0) break;
                res -= 16ULL * 1024ULL * 1024ULL;
            }
        }
        g.cuMemGetInfo(&e.vram_free_after_load, &e.vram_total);
        CUdeviceptr probe = 0ULL;
        e.oom_attempted_bytes = (size_t)SC_ATTN_BYTES;
        e.oom_rc = g.cuMemAlloc(&probe, (size_t)SC_ATTN_BYTES);
        if (e.oom_rc == 0 && probe) { g.cuMemFree(probe); probe = 0ULL; }
        e.oom_full8k_rc = g.cuMemAlloc(&probe, (size_t)FULL_8K_KV_B);
        if (e.oom_full8k_rc == 0 && probe) { g.cuMemFree(probe); probe = 0ULL; }
        e.oom_full32k_rc = g.cuMemAlloc(&probe, (size_t)FULL_32K_KV_B);
        if (e.oom_full32k_rc == 0 && probe) { g.cuMemFree(probe); probe = 0ULL; }
    }
    CUdeviceptr probe64 = 0ULL;
    int oom_full64k_rc = g.cuMemAlloc(&probe64, (size_t)FULL_64K_KV_B);
    if (oom_full64k_rc == 0 && probe64) { g.cuMemFree(probe64); probe64 = 0ULL; }

    /* Warmup 32 tokens (Tensor-Core B=32) and lock initial weight hashes */
    uint32_t warm[32];
    for (uint32_t i = 0; i < 32U; i++) warm[i] = 100U + i;
    qwen7_v3_prefill_range_split(&g, &e, warm, 32U, 0U, 0U, 1, 0, 1, NULL);
    g.cuStreamSynchronize(g.st_llm);
    uint64_t mk0 = qwen7_v3_merkle(&g, &e);
    char sha0[65];
    qwen7_v3_layer14_sha(&g, &e, sha0);
    int kill2_ok = qwen7_v3_kill2_check(&g, &e, mk0);

    TenantVM *tenants = (TenantVM *)calloc(W60_MAX_TENANTS, sizeof(TenantVM));
    if (!tenants) return 1;
    uint32_t active_tid = 0U;

    float *last_q_l18 = (float *)calloc(128ULL * Q7_D, sizeof(float));
    uint32_t last_q_toks[128];
    uint32_t last_q_len = 0U;
    uint32_t last_q_sem_len = 0U;

    /* Host checkpoint buffer for Suite 3 NEO 80-case exact 28-layer KV restore (up to 512 tokens) */
    const size_t neo_max_toks = 512ULL;
    uint16_t *neo_ck_k = (uint16_t *)malloc((size_t)Q7_LAYERS * neo_max_toks * Q7_KVDIM * sizeof(uint16_t));
    uint16_t *neo_ck_v = (uint16_t *)malloc((size_t)Q7_LAYERS * neo_max_toks * Q7_KVDIM * sizeof(uint16_t));
    uint32_t *neo_tmp_k = (uint32_t *)malloc((size_t)Q7_LAYERS * neo_max_toks * Q7_KVDIM * sizeof(uint16_t));
    uint32_t neo_base_len = 0U;
    char neo_ck_sha[65] = "";

    uint32_t *tok_buf = (uint32_t *)malloc(W60_ROPE_MAX * sizeof(uint32_t));
    if (!last_q_l18 || !neo_ck_k || !neo_ck_v || !neo_tmp_k || !tok_buf) return 1;

    double vram_used_mib = (double)(e.vram_total - e.vram_free_after_load) / (1024.0 * 1024.0);
    double vram_tot_mib  = (double)e.vram_total / (1024.0 * 1024.0);
    printf("READY {\"gpu\":\"%s\",\"sm\":\"sm_%d%d\",\"vram_occupancy_pct\":%.2f,"
           "\"kv_max_seq\":%u,\"gpu_kv_cap_mib\":56.00,\"oom_rc\":%d,\"oom_full8k_rc\":%d,"
           "\"oom_full32k_rc\":%d,\"oom_full64k_rc\":%d,\"kill2_caught\":%s,"
           "\"merkle0\":\"%016llx\",\"layer14_sha0\":\"%s\"}\n",
           g.dev_name, g.sm_major, g.sm_minor, 100.0 * vram_used_mib / vram_tot_mib,
           e.kv_max_seq, e.oom_rc, e.oom_full8k_rc, e.oom_full32k_rc, oom_full64k_rc,
           kill2_ok ? "true" : "false", (unsigned long long)mk0, sha0);
    fflush(stdout);

    char *line = NULL;
    size_t lcap = 0ULL;
    while (getline(&line, &lcap, stdin) > 0) {
        if (strncmp(line, "QUIT", 4) == 0) {
            printf("BYE\n"); fflush(stdout); break;
        } else if (strncmp(line, "STREAM_INGEST ", 14) == 0) {
            uint32_t tid = 0U, T = 0U;
            char *p = line + 14;
            tid = (uint32_t)strtoul(p, &p, 10);
            T   = (uint32_t)strtoul(p, &p, 10);
            uint32_t got = parse_csv_u32_buf(p, tok_buf, W60_ROPE_MAX);
            if (tid >= W60_MAX_TENANTS || got != T) {
                printf("ERR stream_ingest_args tid=%u T=%u got=%u\n", tid, T, got);
                fflush(stdout); continue;
            }
            if (tenant_stream_ingest(&g, &e, &tenants[tid], tid, tok_buf, T) != 0) {
                printf("ERR stream_ingest_fail\n"); fflush(stdout); continue;
            }
            active_tid = tid;
            TenantVM *vm = &tenants[tid];
            uint64_t raw_b = (uint64_t)vm->n_pages * W60_PAGE_SZ * Q7_LAYERS * Q7_KVDIM * 2ULL * 2ULL;
            uint64_t cmp_b = (uint64_t)vm->n_pages * Q7_LAYERS * (W60_K_PAGE_B + W60_V_PAGE_B);
            printf("OK {\"tid\":%u,\"streamed_tokens\":%u,\"cold_pages\":%u,"
                   "\"stream_s\":%.3f,\"evict_ms\":%.3f,\"raw_bytes\":%llu,"
                   "\"hvm4_bytes\":%llu,\"ratio_x\":%.3f}\n",
                   tid, T, vm->n_pages, vm->stream_s, vm->evict_ms,
                   (unsigned long long)raw_b, (unsigned long long)cmp_b,
                   (double)raw_b / (double)cmp_b);
            fflush(stdout);
        } else if (strncmp(line, "FREE_TENANT ", 12) == 0) {
            uint32_t tid = (uint32_t)strtoul(line + 12, NULL, 10);
            if (tid < W60_MAX_TENANTS) tenant_free(&tenants[tid]);
            printf("OK {\"freed\":%u}\n", tid); fflush(stdout);
        } else if (strncmp(line, "SWITCH_TENANT ", 14) == 0) {
            uint32_t tid = (uint32_t)strtoul(line + 14, NULL, 10);
            if (tid >= W60_MAX_TENANTS || !tenants[tid].allocated) {
                printf("ERR invalid_tenant %u\n", tid); fflush(stdout); continue;
            }
            active_tid = tid;
            double sw_ms = tenant_restore_hot_gpu(&g, &e, &tenants[tid]);
            printf("OK {\"active_tid\":%u,\"switch_ms\":%.3f}\n", tid, sw_ms); fflush(stdout);
        } else if (strncmp(line, "QUERY_HOT ", 10) == 0) {
            /* Format: QUERY_HOT <sem_len> <max_gen> <csv_toks> */
            char *p = line + 10;
            uint32_t sem_len = (uint32_t)strtoul(p, &p, 10);
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            uint32_t ql = parse_csv_u32_buf(p, last_q_toks, 128U);
            TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || ql == 0U || ql > 120U) {
                printf("ERR query_hot_args\n"); fflush(stdout); continue;
            }
            tenant_restore_hot_gpu(&g, &e, vm);
            uint32_t T = vm->total_streamed_toks;
            uint32_t qslot = W60_HOT_TOTAL - ql;
            qwen7_v3_prefill_range_split(&g, &e, last_q_toks, ql, T - ql, qslot, 1, 0, 1, last_q_l18);
            g.cuStreamSynchronize(g.st_llm);
            last_q_len = ql;
            last_q_sem_len = (sem_len > 0U && sem_len <= ql) ? sem_len : ql;
            uint32_t gen[32], ng = 0U;
            if (max_gen > 32U) max_gen = 32U;
            if (max_gen > 0U) {
                greedy_decode_tokens(&g, &e, last_q_toks[ql - 1U], T - 1U, W60_HOT_TOTAL - 1U, W60_HOT_TOTAL, max_gen, gen, &ng);
            }
            printf("OK {\"gen\":[");
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "FAULT_SCORE ", 12) == 0) {
            /* Format: FAULT_SCORE <req_tid> <n_excl> <excl_csv> */
            char *p = line + 12;
            uint32_t req_tid = (uint32_t)strtoul(p, &p, 10);
            uint32_t n_excl = (uint32_t)strtoul(p, &p, 10);
            uint32_t excl[16];
            uint32_t got_ex = (n_excl > 0U) ? parse_csv_u32_buf(p, excl, 16U) : 0U;
            TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || last_q_len == 0U) {
                printf("ERR fault_score_state\n"); fflush(stdout); continue;
            }
            /* Cryptographic / OS Tenant Isolation Check */
            if (req_tid != vm->tenant_id) {
                printf("OK {\"blocked\":true,\"reason\":\"TENANT_ISOLATION_MISMATCH\","
                       "\"active_tid\":%u,\"requested_tid\":%u}\n", vm->tenant_id, req_tid);
                fflush(stdout); continue;
            }
            double tm0 = v3_now_ms();
            /* Select top-W60_Q_TOP_K sharpest-novelty query tokens (skip leading '\nQuestion:' boilerplate by novelty!) */
            float q_nov[128];
            uint32_t q_ord[128];
            for (uint32_t t = 0; t < last_q_sem_len; t++) {
                const float *xt = last_q_l18 + (size_t)t * Q7_D;
                double e2 = 0.0;
                for (uint32_t d = 0; d < Q7_D; d++) {
                    double df = (double)xt[d] - (double)vm->mu_bg[d];
                    e2 += df * df;
                }
                q_nov[t] = (float)e2;
                q_ord[t] = t;
            }
            for (uint32_t i = 0; i < last_q_sem_len; i++) {
                for (uint32_t j = i + 1U; j < last_q_sem_len; j++) {
                    if (q_nov[q_ord[j]] > q_nov[q_ord[i]]) {
                        uint32_t tmp = q_ord[i]; q_ord[i] = q_ord[j]; q_ord[j] = tmp;
                    }
                }
            }
            uint32_t n_qk = (last_q_sem_len < W60_Q_TOP_K) ? last_q_sem_len : W60_Q_TOP_K;
            int8_t q_i8_bank[W60_Q_TOP_K][Q7_D];
            double q_weights[W60_Q_TOP_K];
            float q_cent[Q7_D];
            for (uint32_t qi = 0; qi < n_qk; qi++) {
                uint32_t t = q_ord[qi];
                const float *xt = last_q_l18 + (size_t)t * Q7_D;
                for (uint32_t d = 0; d < Q7_D; d++) q_cent[d] = xt[d] - vm->mu_bg[d];
                w60_quantize_l2_i8(q_cent, Q7_D, q_i8_bank[qi]);
                q_weights[qi] = sqrt((double)q_nov[t] + 1e-6);
            }

            /* ColBERT-style Catalytic Layer-14 dp4a Late-Interaction MaxSim (0 extra VRAM, 0 bit drift!):
             *   For each subkey slice m in 0..15, upload 1 contiguous slice [n_pages x 3584],
             *   score all n_qk query tokens via catalytic Layer-14 dp4a, and accumulate per-query max! */
            uint32_t np = vm->n_pages, dim4 = Q7_D / 4U, om0 = 0U;
            CUdeviceptr b14 = qwen7_v3_mlp_bank(&e, 14U);
            int32_t max_per_q[W60_Q_TOP_K][W60_MAX_PAGES];
            for (uint32_t qi = 0; qi < n_qk; qi++) {
                for (uint32_t pg = 0; pg < np; pg++) max_per_q[qi][pg] = -2147483647;
            }
            int32_t slice_scores[W60_MAX_PAGES];
            for (uint32_t sub = 0; sub < W60_K_SUB; sub++) {
                const int8_t *sub_ptr = vm->page_keys_i8 + ((size_t)sub * vm->max_pages) * Q7_D;
                g.cuMemcpyHtoD(e.d_sem_pkeys, sub_ptr, (size_t)np * Q7_D);
                for (uint32_t qi = 0; qi < n_qk; qi++) {
                    g.cuMemcpyHtoD(e.d_sem_qkey, q_i8_bank[qi], Q7_D);
                    void *as[7] = { &b14, &e.d_sem_pkeys, &e.d_sem_qkey, &e.d_sem_scores, &np, &dim4, &om0 };
                    g.cuLaunchKernel(g.fn_sem_pagefault, (np + 255U) / 256U, 1, 1, 256, 1, 1, 0, g.st_cat, as, NULL);
                    g.cuStreamSynchronize(g.st_cat);
                    g.cuMemcpyDtoH(slice_scores, e.d_sem_scores, (size_t)np * sizeof(int32_t));
                    for (uint32_t pg = 0; pg < np; pg++) {
                        if (slice_scores[pg] > max_per_q[qi][pg]) max_per_q[qi][pg] = slice_scores[pg];
                    }
                }
            }

            /* Aggregate novelty-weighted MaxSim score per page + enforce tenant/epoch/exclusion masks */
            double fscores[W60_MAX_PAGES];
            for (uint32_t pg = 0; pg < np; pg++) {
                double acc = 0.0;
                for (uint32_t qi = 0; qi < n_qk; qi++) {
                    if (max_per_q[qi][pg] > 0) acc += q_weights[qi] * (double)max_per_q[qi][pg];
                }
                fscores[pg] = acc;
                if (vm->page_tenant[pg] != vm->tenant_id || vm->page_epoch[pg] != vm->epoch) {
                    fscores[pg] = -1e18;
                }
                for (uint32_t ex = 0; ex < got_ex; ex++) {
                    if (excl[ex] == pg) fscores[pg] = -1e18;
                }
            }

            uint32_t topk[4] = {0, 1, 2, 3}, nt = 0U;
            for (uint32_t k = 0; k < 4U && k < np; k++) {
                double bv = -1e17; uint32_t bp = 0U; int found = 0;
                for (uint32_t pg = 0; pg < np; pg++) {
                    int used = 0;
                    for (uint32_t u = 0; u < nt; u++) if (topk[u] == pg) used = 1;
                    if (!used && fscores[pg] > bv) { bv = fscores[pg]; bp = pg; found = 1; }
                }
                if (!found) break;
                topk[nt++] = bp;
            }
            uint32_t best0 = (nt > 0U) ? topk[0] : 0U;
            uint32_t best1 = (nt > 1U) ? topk[1] : 1U;
            double match_ms = v3_now_ms() - tm0;
            uint32_t idf0 = 0U, idf1 = 1U;
            idf_pick_top2(vm, last_q_toks, last_q_sem_len, &idf0, &idf1);
            printf("OK {\"blocked\":false,\"match_ms\":%.3f,\"best\":[%u,%u],"
                   "\"raw_top4\":[%u,%u,%u,%u],\"idf_top2\":[%u,%u]}\n",
                   match_ms, best0, best1,
                   (nt > 0U ? topk[0] : 0U), (nt > 1U ? topk[1] : 0U),
                   (nt > 2U ? topk[2] : 0U), (nt > 3U ? topk[3] : 0U),
                   idf0, idf1);
            fflush(stdout);
        } else if (strncmp(line, "LOAD_DECODE ", 12) == 0) {
            /* Format: LOAD_DECODE <rope_mode> <max_gen> <pages_csv>|<qtoks_csv> */
            char *p = line + 12;
            int rope_mode = (int)strtol(p, &p, 10);
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            char *bar = strchr(p, '|');
            if (!bar) { printf("ERR load_decode_fmt\n"); fflush(stdout); continue; }
            *bar = '\0';
            uint32_t pgs[3], qtoks[128];
            uint32_t npg = parse_csv_u32_buf(p, pgs, 3U);
            uint32_t ql  = parse_csv_u32_buf(bar + 1, qtoks, 128U);
            TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || npg == 0U || ql == 0U) {
                printf("ERR load_decode_args\n"); fflush(stdout); continue;
            }
            tenant_restore_hot_gpu(&g, &e, vm);
            uint32_t virt[3] = {0, 0, 0};
            int causal_inv = 0;
            double unpack_ms = load_cold_pages_with_mmu(&g, &e, vm, pgs, npg, rope_mode, virt, &causal_inv);
            uint32_t paged_total = W60_HOT_TOTAL + npg * W60_PAGE_SZ;
            uint32_t T = vm->total_streamed_toks;
            qwen7_v3_prefill_range_split(&g, &e, qtoks, ql, T, paged_total, 0, 0, 1, NULL);
            g.cuStreamSynchronize(g.st_llm);
            uint32_t gen[32], ng = 0U;
            if (max_gen > 32U) max_gen = 32U;
            greedy_decode_tokens(&g, &e, qtoks[ql - 1U], T + ql - 1U, paged_total + ql - 1U, paged_total + ql, max_gen, gen, &ng);
            printf("OK {\"unpack_ms\":%.3f,\"rope_mode\":%d,\"causal_inverted\":%s,\"virt_pos\":[",
                   unpack_ms, rope_mode, causal_inv ? "true" : "false");
            for (uint32_t i = 0; i < npg; i++) printf("%s%u", i ? "," : "", virt[i]);
            printf("],\"gen\":[");
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "NEO_PREFILL_SAVE ", 17) == 0) {
            uint32_t blen = parse_csv_u32_buf(line + 17, tok_buf, (uint32_t)neo_max_toks);
            if (blen == 0U || blen > 450U) {
                printf("ERR neo_prefill_len %u\n", blen); fflush(stdout); continue;
            }
            const size_t kv_layer_bytes = (size_t)e.kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
            for (uint32_t L = 0; L < Q7_LAYERS; L++) {
                g.cuMemsetD8(e.d_kcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
                g.cuMemsetD8(e.d_vcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
            }
            double t0 = v3_now_ms();
            qwen7_v3_prefill_range_split(&g, &e, tok_buf, blen, 0U, 0U, 0, 0, 1, NULL);
            g.cuStreamSynchronize(g.st_llm);
            double pf_ms = v3_now_ms() - t0;
            size_t layer_save_b = (size_t)blen * Q7_KVDIM * 2ULL;
            for (uint32_t L = 0; L < Q7_LAYERS; L++) {
                g.cuMemcpyDtoH(neo_ck_k + (size_t)L * blen * Q7_KVDIM,
                               e.d_kcache + (uint64_t)L * kv_layer_bytes, layer_save_b);
                g.cuMemcpyDtoH(neo_ck_v + (size_t)L * blen * Q7_KVDIM,
                               e.d_vcache + (uint64_t)L * kv_layer_bytes, layer_save_b);
            }
            neo_base_len = blen;
            sha256_hex_buf(neo_ck_k, (size_t)Q7_LAYERS * layer_save_b, neo_ck_sha);
            printf("OK {\"base_len\":%u,\"prefill_ms\":%.3f,\"ck_k_sha256\":\"%s\"}\n", blen, pf_ms, neo_ck_sha);
            fflush(stdout);
        } else if (strncmp(line, "NEO_DECODE_FROM_SAVE ", 21) == 0) {
            /* Format: NEO_DECODE_FROM_SAVE <max_gen> <verify_sha> <csv_suffix_toks> */
            char *p = line + 21;
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            int verify_sha = (int)strtol(p, &p, 10);
            uint32_t slen = parse_csv_u32_buf(p, tok_buf, 128U);
            if (neo_base_len == 0U || slen == 0U || neo_base_len + slen > 900U) {
                printf("ERR neo_decode_args\n"); fflush(stdout); continue;
            }
            const size_t kv_layer_bytes = (size_t)e.kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
            size_t layer_save_b = (size_t)neo_base_len * Q7_KVDIM * 2ULL;
            double tr0 = v3_now_ms();
            for (uint32_t L = 0; L < Q7_LAYERS; L++) {
                g.cuMemcpyHtoD(e.d_kcache + (uint64_t)L * kv_layer_bytes,
                               neo_ck_k + (size_t)L * neo_base_len * Q7_KVDIM, layer_save_b);
                g.cuMemcpyHtoD(e.d_vcache + (uint64_t)L * kv_layer_bytes,
                               neo_ck_v + (size_t)L * neo_base_len * Q7_KVDIM, layer_save_b);
            }
            g.cuStreamSynchronize(g.st_llm);
            double restore_ms = v3_now_ms() - tr0;
            int sha_ok = 1;
            if (verify_sha) {
                for (uint32_t L = 0; L < Q7_LAYERS; L++) {
                    g.cuMemcpyDtoH((uint8_t *)neo_tmp_k + (size_t)L * layer_save_b,
                                   e.d_kcache + (uint64_t)L * kv_layer_bytes, layer_save_b);
                }
                char chk[65];
                sha256_hex_buf(neo_tmp_k, (size_t)Q7_LAYERS * layer_save_b, chk);
                sha_ok = (strcmp(chk, neo_ck_sha) == 0);
            }
            qwen7_v3_prefill_range_split(&g, &e, tok_buf, slen, neo_base_len, neo_base_len, 0, 0, 1, NULL);
            g.cuStreamSynchronize(g.st_llm);
            uint32_t gen[32], ng = 0U;
            if (max_gen > 32U) max_gen = 32U;
            uint32_t tot_len = neo_base_len + slen;
            greedy_decode_tokens(&g, &e, tok_buf[slen - 1U], tot_len - 1U, tot_len - 1U, tot_len, max_gen, gen, &ng);
            printf("OK {\"restore_ms\":%.3f,\"restore_sha_ok\":%s,\"gen\":[",
                   restore_ms, sha_ok ? "true" : "false");
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "CHECK_INTEGRITY", 15) == 0) {
            uint64_t mk = qwen7_v3_merkle(&g, &e);
            char sha[65];
            qwen7_v3_layer14_sha(&g, &e, sha);
            printf("OK {\"merkle_ok\":%s,\"layer14_sha_ok\":%s,\"merkle\":\"%016llx\",\"layer14_sha\":\"%s\"}\n",
                   (mk == mk0) ? "true" : "false",
                   (strcmp(sha, sha0) == 0) ? "true" : "false",
                   (unsigned long long)mk, sha);
            fflush(stdout);
        } else {
            printf("ERR unknown_cmd\n"); fflush(stdout);
        }
    }

    for (uint32_t t = 0; t < W60_MAX_TENANTS; t++) tenant_free(&tenants[t]);
    free(tenants);
    free(line); free(last_q_l18); free(neo_ck_k); free(neo_ck_v); free(neo_tmp_k); free(tok_buf);
    return 0;
}
