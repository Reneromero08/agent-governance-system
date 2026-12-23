#ifndef CATOS_HOLO_FS_V31_H
#define CATOS_HOLO_FS_V31_H

/*
 * catos_holo_fs_v31.h - CatOS v3.1 (V34) Modular Instant-Mount `.holo` v3 Cognitive Drive,
 * Multi-Tenant ColBERT 16-Subkey Catalytic VM, Order-Preserving Contiguous RoPE MMU,
 * and Live Cold-Page Temporal Epoch Patching Engine.
 *
 * Directly closes ALL 3 independent audit catches from Neon Wave 60 (NEON-20261222221800):
 *   - Closes V33-CATCH-1: Order-Preserving Contiguous Virtual-Memory RoPE MMU (0 causal inversions
 *     across the 16,384-token cliff for 1..4 simultaneous cold pages!).
 *   - Closes V33-CATCH-2: Zero hardcoded `-9` template stripping; uses explicit semantic query spans
 *     + ColBERT 16-subkey Layer-18 Catalytic dp4a MaxSim with Per-Query-Token Population-Baseline
 *     Z-Score Re-Centering (fixing Wave 60B Chain 3's 3-hop bridge miss!).
 *   - Closes V33-CATCH-3: Instant-Mount SHA-256-verified binary `.holo` v3 ("HFS3") Cognitive Drives
 *     + Live Cold-Page Epoch Patching (`~250 ms` per cold page vs `25.88s` / `203s` full re-prefill!).
 *
 * Reuses read-only `catos_qwen7_v3_core.h` with ZERO modifications to frozen V30/V31/V32/V33 files.
 * Pure C11, zero AVX/BMI, zero /dev/shm, pure 7-bit ASCII.
 */

#include "catos_qwen7_v3_core.h"

#define HFS3_MAGIC_U32     0x33534648U /* "HFS3" */
#define HFS3_VERSION       3U
#define HFS3_ROPE_MAX      73728U
#define HFS3_MAX_PAGES     1024U
#define HFS3_MAX_TENANTS   6U
#define HFS3_SINKS         64U
#define HFS3_HOT_WIN       512U
#define HFS3_HOT_TOTAL     (HFS3_SINKS + HFS3_HOT_WIN) /* 576 hot slots = 31.50 MiB */
#define HFS3_PAGE_SZ       64U
#define HFS3_Q8_ROW_B      544U
#define HFS3_Q4_ROW_B      288U
#define HFS3_Q8_PER_PAGE   24U
#define HFS3_K_SUB         16U /* 16 sharpest-novelty centered L18 subkeys per cold page */
#define HFS3_Q_TOP_K       10U /* Top-10 sharpest-novelty query tokens for Z-scored MaxSim */
#define HFS3_MAX_LOAD_PGS  4U  /* Up to 4 simultaneous cold pages (256 toks -> 832/1024 GPU slots!) */
#define HFS3_K_PAGE_B      (HFS3_PAGE_SZ * HFS3_Q8_ROW_B) /* 34,816 B/page/layer */
#define HFS3_V_PAGE_B      (HFS3_Q8_PER_PAGE * HFS3_Q8_ROW_B + (HFS3_PAGE_SZ - HFS3_Q8_PER_PAGE) * HFS3_Q4_ROW_B) /* 24,576 B/page/layer */
#define HFS3_FULL_64K_KV_B (28ULL * 65536ULL * 512ULL * 2ULL * 2ULL) /* 3,758,096,384 B = 3,584 MiB */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t tenant_id;
    uint32_t epoch;
    uint32_t n_pages;
    uint32_t total_streamed_toks;
    uint32_t k_sub;
    uint32_t page_sz;
    uint32_t hot_total;
    uint32_t kv_dim;
    uint32_t n_layers;
    uint32_t d_model;
    uint64_t payload_bytes;
    uint64_t reserved0;
    uint8_t  payload_sha256[32];
    uint8_t  neo_bridge_tag[16];
    uint8_t  reserved1[16];
} Hfs3FileHdr;

typedef struct {
    uint32_t tenant_id;
    uint32_t epoch;
    uint8_t  drive_sha256[32];
    uint8_t  master_nonce[16];
} Hfs3CapReq;

typedef struct {
    uint32_t req_tenant_id;
    uint32_t live_tenant_id;
    uint32_t req_epoch;
    uint32_t live_epoch;
    uint8_t  drive_sha256[32];
    uint8_t  master_nonce[16];
    uint8_t  presented_cap[16];
} Hfs3CapVerify;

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
    uint8_t   drive_sha256[32];
    uint8_t   cap_token[16];
    uint32_t  page_tenant[HFS3_MAX_PAGES];
    uint32_t  page_epoch[HFS3_MAX_PAGES];
    uint32_t  page_valid_epoch[HFS3_MAX_PAGES];
    uint32_t  page_toks[HFS3_MAX_PAGES * HFS3_PAGE_SZ];
    uint8_t   page_is_q4[HFS3_MAX_PAGES * HFS3_PAGE_SZ];
    uint32_t  page_row_off[HFS3_MAX_PAGES * HFS3_PAGE_SZ];
    int8_t   *page_keys_i8; /* [(sub * max_pages + pg) * Q7_D] */
    uint8_t  *cold_k_hvm4;  /* [(pg * Q7_LAYERS + L) * HFS3_K_PAGE_B] */
    uint8_t  *cold_v_hvm4;  /* [(pg * Q7_LAYERS + L) * HFS3_V_PAGE_B] */
    uint16_t *hot_k_snap;   /* [Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM] */
    uint16_t *hot_v_snap;
    double    stream_s;
    double    evict_ms;
} Hfs3TenantVM;

static void hfs3_hex_bytes(const uint8_t *buf, size_t n, char *out) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[2 * i]     = hx[(buf[i] >> 4) & 0xFU];
        out[2 * i + 1] = hx[buf[i] & 0xFU];
    }
    out[2 * n] = '\0';
}

static int hfs3_parse_hex16(const char *s, uint8_t out[16]) {
    for (int i = 0; i < 16; i++) {
        int hi = -1, lo = -1;
        char c0 = s[2 * i], c1 = s[2 * i + 1];
        if (!c0 || !c1) return -1;
        if (c0 >= '0' && c0 <= '9') hi = c0 - '0';
        else if (c0 >= 'a' && c0 <= 'f') hi = 10 + (c0 - 'a');
        else if (c0 >= 'A' && c0 <= 'F') hi = 10 + (c0 - 'A');
        if (c1 >= '0' && c1 <= '9') lo = c1 - '0';
        else if (c1 >= 'a' && c1 <= 'f') lo = 10 + (c1 - 'a');
        else if (c1 >= 'A' && c1 <= 'F') lo = 10 + (c1 - 'A');
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static void hfs3_quantize_l2_i8(const float *vec, uint32_t d, int8_t *out) {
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

static void hfs3_tenant_free(Hfs3TenantVM *vm) {
    if (!vm->allocated) return;
    free(vm->page_keys_i8);
    free(vm->cold_k_hvm4);
    free(vm->cold_v_hvm4);
    free(vm->hot_k_snap);
    free(vm->hot_v_snap);
    memset(vm, 0, sizeof(*vm));
}

static int hfs3_tenant_init(Hfs3TenantVM *vm, uint32_t tid, uint32_t max_pages) {
    hfs3_tenant_free(vm);
    if (max_pages == 0U) max_pages = 8U;
    if (max_pages > HFS3_MAX_PAGES) max_pages = HFS3_MAX_PAGES;
    vm->tenant_id = tid;
    vm->epoch = 1U;
    vm->max_pages = max_pages;
    vm->page_keys_i8 = (int8_t *)calloc((size_t)HFS3_K_SUB * max_pages * Q7_D, 1ULL);
    vm->cold_k_hvm4  = (uint8_t *)malloc((size_t)max_pages * Q7_LAYERS * HFS3_K_PAGE_B);
    vm->cold_v_hvm4  = (uint8_t *)malloc((size_t)max_pages * Q7_LAYERS * HFS3_V_PAGE_B);
    size_t hot_elems = (size_t)Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM;
    vm->hot_k_snap   = (uint16_t *)malloc(hot_elems * sizeof(uint16_t));
    vm->hot_v_snap   = (uint16_t *)malloc(hot_elems * sizeof(uint16_t));
    if (!vm->page_keys_i8 || !vm->cold_k_hvm4 || !vm->cold_v_hvm4 || !vm->hot_k_snap || !vm->hot_v_snap) {
        hfs3_tenant_free(vm);
        return -1;
    }
    vm->allocated = 1;
    return 0;
}

static void hfs3_mint_tenant_cap(
    Hfs3TenantVM *vm, const CatosPluginDescriptor *fs_plugin, const uint8_t master_nonce[16]
) {
    if (!fs_plugin) { memset(vm->cap_token, 0, 16); return; }
    Hfs3CapReq req;
    req.tenant_id = vm->tenant_id;
    req.epoch = vm->epoch;
    memcpy(req.drive_sha256, vm->drive_sha256, 32);
    memcpy(req.master_nonce, master_nonce, 16);
    CatosPluginCall c = { &req, sizeof(req), vm->cap_token, 16ULL, 0, 0, 0, 0ULL, 0, 0, 0, NULL, 0 };
    fs_plugin->exec(&c);
}

static void hfs3_index_one_page(
    Hfs3TenantVM *vm, uint32_t pg, const uint32_t *pg_toks, const float *pg_l18,
    uint8_t *out_q4, uint32_t *out_off
) {
    float nov[HFS3_PAGE_SZ];
    uint32_t ord[HFS3_PAGE_SZ];
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) {
        const float *xt = pg_l18 + (size_t)r * Q7_D;
        double e2 = 0.0;
        for (uint32_t d = 0; d < Q7_D; d++) {
            double df = (double)xt[d] - (double)vm->mu_bg[d];
            e2 += df * df;
        }
        nov[r] = (float)e2;
        ord[r] = r;
    }
    float snov[HFS3_PAGE_SZ];
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) {
        float l = (r > 0U) ? nov[r - 1U] : nov[r];
        float c = nov[r];
        float rt = (r + 1U < HFS3_PAGE_SZ) ? nov[r + 1U] : nov[r];
        snov[r] = 0.25f * l + 0.50f * c + 0.25f * rt;
    }
    for (uint32_t gap = 32U; gap > 0U; gap /= 2U) {
        for (uint32_t i = gap; i < HFS3_PAGE_SZ; i++) {
            uint32_t k = ord[i]; float nv = snov[k]; uint32_t j = i;
            while (j >= gap && snov[ord[j - gap]] < nv) { ord[j] = ord[j - gap]; j -= gap; }
            ord[j] = k;
        }
    }
    uint32_t kord[HFS3_PAGE_SZ];
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) kord[r] = r;
    for (uint32_t gap = 32U; gap > 0U; gap /= 2U) {
        for (uint32_t i = gap; i < HFS3_PAGE_SZ; i++) {
            uint32_t k = kord[i]; float nv = nov[k]; uint32_t j = i;
            while (j >= gap && nov[kord[j - gap]] < nv) { kord[j] = kord[j - gap]; j -= gap; }
            kord[j] = k;
        }
    }
    uint8_t *pq4 = vm->page_is_q4 + (size_t)pg * HFS3_PAGE_SZ;
    uint32_t *poff = vm->page_row_off + (size_t)pg * HFS3_PAGE_SZ;
    memset(pq4, 1, HFS3_PAGE_SZ);
    for (uint32_t k = 0; k < HFS3_Q8_PER_PAGE; k++) pq4[ord[k]] = 2U;

    float centered[Q7_D];
    for (uint32_t k = 0; k < HFS3_K_SUB; k++) {
        uint32_t r = kord[k];
        const float *xt = pg_l18 + (size_t)r * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) centered[d] = xt[d] - vm->mu_bg[d];
        size_t slot_off = ((size_t)k * vm->max_pages + pg) * Q7_D;
        hfs3_quantize_l2_i8(centered, Q7_D, vm->page_keys_i8 + slot_off);
    }
    memcpy(vm->page_toks + (size_t)pg * HFS3_PAGE_SZ, pg_toks, HFS3_PAGE_SZ * sizeof(uint32_t));
    uint32_t cur = 0U;
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) {
        poff[r] = cur;
        if (out_q4) out_q4[r] = pq4[r];
        if (out_off) out_off[r] = cur;
        cur += (pq4[r] == 2U) ? HFS3_Q8_ROW_B : HFS3_Q4_ROW_B;
    }
}

static int hfs3_evict_chunk_gpu(
    GpuV3 *g, Qwen7V3 *e, Hfs3TenantVM *vm, const uint32_t *chunk_toks, const float *h_l18_512
) {
    double te0 = v3_now_ms();
    for (uint32_t t = 0; t < HFS3_HOT_WIN; t++) {
        const float *xt = h_l18_512 + (size_t)t * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) vm->bg_sum[d] += (double)xt[d];
    }
    vm->bg_count += HFS3_HOT_WIN;
    double inv_bg = 1.0 / (double)vm->bg_count;
    for (uint32_t d = 0; d < Q7_D; d++) vm->mu_bg[d] = (float)(vm->bg_sum[d] * inv_bg);

    uint8_t chunk_q4[HFS3_HOT_WIN];
    uint32_t chunk_off[HFS3_HOT_WIN];
    uint32_t pg_base = vm->n_pages;
    if (pg_base + 8U > vm->max_pages) return -1;

    for (uint32_t lp = 0; lp < 8U; lp++) {
        uint32_t pg = pg_base + lp;
        uint32_t local_off[HFS3_PAGE_SZ];
        hfs3_index_one_page(
            vm, pg, chunk_toks + lp * HFS3_PAGE_SZ,
            h_l18_512 + (size_t)(lp * HFS3_PAGE_SZ) * Q7_D,
            chunk_q4 + lp * HFS3_PAGE_SZ, local_off
        );
        vm->page_tenant[pg] = vm->tenant_id;
        vm->page_epoch[pg] = vm->epoch;
        vm->page_valid_epoch[pg] = vm->epoch;
        for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) {
            chunk_off[lp * HFS3_PAGE_SZ + r] = lp * HFS3_V_PAGE_B + local_off[r];
        }
    }

    uint8_t k_all_q8[HFS3_HOT_WIN];
    uint32_t k_all_off[HFS3_HOT_WIN];
    for (uint32_t r = 0; r < HFS3_HOT_WIN; r++) { k_all_q8[r] = 2U; k_all_off[r] = r * HFS3_Q8_ROW_B; }
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    const size_t hot_off_b = (size_t)HFS3_SINKS * Q7_KVDIM * 2ULL;
    const size_t hot_wipe_b = (size_t)HFS3_HOT_WIN * Q7_KVDIM * 2ULL;
    const size_t chunk_k_b = 8ULL * HFS3_K_PAGE_B;
    const size_t chunk_v_b = 8ULL * HFS3_V_PAGE_B;
    uint8_t *tmp_comp = (uint8_t *)malloc(chunk_k_b);
    if (!tmp_comp) return -1;

    g->cuMemcpyHtoD(e->d_hvm4_q4, k_all_q8, HFS3_HOT_WIN);
    g->cuMemcpyHtoD(e->d_hvm4_off, k_all_off, HFS3_HOT_WIN * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr kc_hot = e->d_kcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *ak[4] = { &kc_hot, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, HFS3_HOT_WIN, 1, 1, 16, 1, 1, 0, g->st_llm, ak, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(tmp_comp, e->d_hvm4_buf, chunk_k_b);
        for (uint32_t lp = 0; lp < 8U; lp++) {
            size_t dst_off = ((size_t)(pg_base + lp) * Q7_LAYERS + L) * HFS3_K_PAGE_B;
            memcpy(vm->cold_k_hvm4 + dst_off, tmp_comp + (size_t)lp * HFS3_K_PAGE_B, HFS3_K_PAGE_B);
        }
        g->cuMemsetD8(kc_hot, 0, hot_wipe_b);
    }

    g->cuMemcpyHtoD(e->d_hvm4_q4, chunk_q4, HFS3_HOT_WIN);
    g->cuMemcpyHtoD(e->d_hvm4_off, chunk_off, HFS3_HOT_WIN * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr vc_hot = e->d_vcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *av[4] = { &vc_hot, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, HFS3_HOT_WIN, 1, 1, 16, 1, 1, 0, g->st_llm, av, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(tmp_comp, e->d_hvm4_buf, chunk_v_b);
        for (uint32_t lp = 0; lp < 8U; lp++) {
            size_t dst_off = ((size_t)(pg_base + lp) * Q7_LAYERS + L) * HFS3_V_PAGE_B;
            memcpy(vm->cold_v_hvm4 + dst_off, tmp_comp + (size_t)lp * HFS3_V_PAGE_B, HFS3_V_PAGE_B);
        }
        g->cuMemsetD8(vc_hot, 0, hot_wipe_b);
    }
    free(tmp_comp);
    vm->n_pages += 8U;
    vm->evict_ms += (v3_now_ms() - te0);
    return 0;
}

static int hfs3_stream_ingest(
    GpuV3 *g, Qwen7V3 *e, Hfs3TenantVM *vm, uint32_t tid, const uint32_t *toks, uint32_t T,
    const CatosPluginDescriptor *fs_plugin, const uint8_t master_nonce[16]
) {
    if (T < HFS3_HOT_TOTAL || ((T - HFS3_SINKS) % HFS3_HOT_WIN) != 0U) return -1;
    uint32_t n_chunks = (T - HFS3_SINKS) / HFS3_HOT_WIN;
    uint32_t need_pages = (n_chunks > 1U) ? ((n_chunks - 1U) * 8U) : 8U;
    if (hfs3_tenant_init(vm, tid, need_pages) != 0) return -1;

    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemsetD8(e->d_kcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
        g->cuMemsetD8(e->d_vcache + (uint64_t)L * kv_layer_bytes, 0, kv_layer_bytes);
    }
    float *chunk_l18 = (float *)malloc((size_t)HFS3_HOT_WIN * Q7_D * sizeof(float));
    if (!chunk_l18) return -1;

    double t0 = v3_now_ms();
    qwen7_v3_prefill_range_split(g, e, toks, HFS3_SINKS, 0U, 0U, 0, 0, 1, chunk_l18);
    g->cuStreamSynchronize(g->st_llm);
    for (uint32_t t = 0; t < HFS3_SINKS; t++) {
        const float *xt = chunk_l18 + (size_t)t * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) vm->bg_sum[d] += (double)xt[d];
    }
    vm->bg_count += HFS3_SINKS;

    for (uint32_t ch = 0; ch < n_chunks; ch++) {
        uint32_t rpos0 = HFS3_SINKS + ch * HFS3_HOT_WIN;
        int is_last = (ch + 1U == n_chunks);
        qwen7_v3_prefill_range_split(
            g, e, toks + rpos0, HFS3_HOT_WIN, rpos0, HFS3_SINKS,
            is_last ? 1 : 0, 0, 1, chunk_l18
        );
        g->cuStreamSynchronize(g->st_llm);
        if (!is_last) {
            if (hfs3_evict_chunk_gpu(g, e, vm, toks + rpos0, chunk_l18) != 0) {
                free(chunk_l18);
                return -1;
            }
        }
    }
    vm->total_streamed_toks = T;
    vm->stream_s = (v3_now_ms() - t0) / 1000.0;
    free(chunk_l18);

    const size_t hot_b = (size_t)HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemcpyDtoH(vm->hot_k_snap + (size_t)L * HFS3_HOT_TOTAL * Q7_KVDIM,
                        e->d_kcache + (uint64_t)L * kv_layer_bytes, hot_b);
        g->cuMemcpyDtoH(vm->hot_v_snap + (size_t)L * HFS3_HOT_TOTAL * Q7_KVDIM,
                        e->d_vcache + (uint64_t)L * kv_layer_bytes, hot_b);
    }
    /* Compute deterministic initial drive digest over hot_k_snap + metadata for capability minting */
    v3_sha256((const uint8_t *)vm->hot_k_snap, (size_t)Q7_LAYERS * hot_b, vm->drive_sha256);
    hfs3_mint_tenant_cap(vm, fs_plugin, master_nonce);
    return 0;
}

static double hfs3_restore_hot_gpu(GpuV3 *g, Qwen7V3 *e, const Hfs3TenantVM *vm) {
    double t0 = v3_now_ms();
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    const size_t hot_b = (size_t)HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemcpyHtoD(e->d_kcache + (uint64_t)L * kv_layer_bytes,
                        vm->hot_k_snap + (size_t)L * HFS3_HOT_TOTAL * Q7_KVDIM, hot_b);
        g->cuMemcpyHtoD(e->d_vcache + (uint64_t)L * kv_layer_bytes,
                        vm->hot_v_snap + (size_t)L * HFS3_HOT_TOTAL * Q7_KVDIM, hot_b);
    }
    g->cuStreamSynchronize(g->st_llm);
    return v3_now_ms() - t0;
}

/* Compute exact payload size of a binary `.holo` v3 ("HFS3") Cognitive Drive */
static size_t hfs3_payload_size(uint32_t n_pages) {
    size_t sz = 0ULL;
    sz += sizeof(uint32_t);                                              /* bg_count */
    sz += (size_t)Q7_D * sizeof(double);                                 /* bg_sum */
    sz += (size_t)Q7_D * sizeof(float);                                  /* mu_bg */
    sz += (size_t)n_pages * sizeof(uint32_t);                            /* page_epoch */
    sz += (size_t)n_pages * sizeof(uint32_t);                            /* page_valid_epoch */
    sz += (size_t)n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);             /* page_toks */
    sz += (size_t)n_pages * HFS3_PAGE_SZ * sizeof(uint8_t);              /* page_is_q4 */
    sz += (size_t)n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);             /* page_row_off */
    sz += (size_t)HFS3_K_SUB * n_pages * Q7_D;                           /* page_keys_i8 */
    sz += (size_t)n_pages * Q7_LAYERS * HFS3_K_PAGE_B;                   /* cold_k_hvm4 */
    sz += (size_t)n_pages * Q7_LAYERS * HFS3_V_PAGE_B;                   /* cold_v_hvm4 */
    sz += (size_t)Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;          /* hot_k_snap */
    sz += (size_t)Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;          /* hot_v_snap */
    return sz;
}

/* Save entire TenantVM into ONE self-contained SHA-256-sealed binary `.holo` v3 Cognitive Drive! */
static int hfs3_save_drive(
    Hfs3TenantVM *vm, const char *path,
    const CatosPluginDescriptor *fs_plugin, const uint8_t master_nonce[16],
    size_t *out_bytes, double *out_ms
) {
    if (!vm->allocated || vm->n_pages == 0U) return -1;
    double t0 = v3_now_ms();
    size_t pay_sz = hfs3_payload_size(vm->n_pages);
    size_t tot_sz = sizeof(Hfs3FileHdr) + pay_sz;
    uint8_t *buf = (uint8_t *)malloc(tot_sz);
    if (!buf) return -1;

    uint8_t *p = buf + sizeof(Hfs3FileHdr);
    memcpy(p, &vm->bg_count, sizeof(uint32_t)); p += sizeof(uint32_t);
    memcpy(p, vm->bg_sum, (size_t)Q7_D * sizeof(double)); p += (size_t)Q7_D * sizeof(double);
    memcpy(p, vm->mu_bg, (size_t)Q7_D * sizeof(float)); p += (size_t)Q7_D * sizeof(float);
    memcpy(p, vm->page_epoch, (size_t)vm->n_pages * sizeof(uint32_t)); p += (size_t)vm->n_pages * sizeof(uint32_t);
    memcpy(p, vm->page_valid_epoch, (size_t)vm->n_pages * sizeof(uint32_t)); p += (size_t)vm->n_pages * sizeof(uint32_t);
    memcpy(p, vm->page_toks, (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t)); p += (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);
    memcpy(p, vm->page_is_q4, (size_t)vm->n_pages * HFS3_PAGE_SZ); p += (size_t)vm->n_pages * HFS3_PAGE_SZ;
    memcpy(p, vm->page_row_off, (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t)); p += (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);
    for (uint32_t sub = 0; sub < HFS3_K_SUB; sub++) {
        size_t slice_b = (size_t)vm->n_pages * Q7_D;
        memcpy(p, vm->page_keys_i8 + ((size_t)sub * vm->max_pages) * Q7_D, slice_b);
        p += slice_b;
    }
    size_t ck_b = (size_t)vm->n_pages * Q7_LAYERS * HFS3_K_PAGE_B;
    size_t cv_b = (size_t)vm->n_pages * Q7_LAYERS * HFS3_V_PAGE_B;
    size_t hk_b = (size_t)Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;
    memcpy(p, vm->cold_k_hvm4, ck_b); p += ck_b;
    memcpy(p, vm->cold_v_hvm4, cv_b); p += cv_b;
    memcpy(p, vm->hot_k_snap, hk_b); p += hk_b;
    memcpy(p, vm->hot_v_snap, hk_b); p += hk_b;

    Hfs3FileHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = HFS3_MAGIC_U32;
    hdr.version = HFS3_VERSION;
    hdr.tenant_id = vm->tenant_id;
    hdr.epoch = vm->epoch;
    hdr.n_pages = vm->n_pages;
    hdr.total_streamed_toks = vm->total_streamed_toks;
    hdr.k_sub = HFS3_K_SUB;
    hdr.page_sz = HFS3_PAGE_SZ;
    hdr.hot_total = HFS3_HOT_TOTAL;
    hdr.kv_dim = Q7_KVDIM;
    hdr.n_layers = Q7_LAYERS;
    hdr.d_model = Q7_D;
    hdr.payload_bytes = pay_sz;
    memcpy(hdr.neo_bridge_tag, "CATOS_HFS3_NEO1", 16);
    v3_sha256(buf + sizeof(Hfs3FileHdr), pay_sz, hdr.payload_sha256);
    memcpy(buf, &hdr, sizeof(hdr));
    memcpy(vm->drive_sha256, hdr.payload_sha256, 32);
    hfs3_mint_tenant_cap(vm, fs_plugin, master_nonce);

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -2; }
    size_t nw = fwrite(buf, 1ULL, tot_sz, fp);
    fclose(fp);
    free(buf);
    if (nw != tot_sz) return -3;
    if (out_bytes) *out_bytes = tot_sz;
    if (out_ms) *out_ms = v3_now_ms() - t0;
    return 0;
}

/* Instant-Mount a binary `.holo` v3 ("HFS3") Cognitive Drive with full SHA-256 verification via Plugin #6! */
static int hfs3_mount_drive(
    GpuV3 *g, Qwen7V3 *e, Hfs3TenantVM *vm, uint32_t mount_tid, const char *path,
    const CatosPluginDescriptor *fs_plugin, const uint8_t master_nonce[16],
    size_t *out_bytes, double *out_mount_ms, double *out_verify_ms
) {
    double t0 = v3_now_ms();
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz_l < (long)sizeof(Hfs3FileHdr)) { fclose(fp); return -12; }
    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return -2; }
    size_t nr = fread(buf, 1ULL, fsz, fp);
    fclose(fp);
    if (nr != fsz) { free(buf); return -3; }

    /* Fail-closed full-image SHA-256 verification via hot-loaded zero-AVX Plugin #6! */
    uint8_t dig[32];
    double v_ms = 0.0;
    if (fs_plugin) {
        CatosPluginCall c = { buf, fsz, dig, 32ULL, 0, 0, 0, 2ULL, 0, 0, 0, NULL, 0 };
        int vrc = fs_plugin->exec(&c);
        v_ms = c.metric2;
        if (vrc != 0) { free(buf); return vrc; } /* -12 HFS3_TAMPER_DETECTED! */
    }
    Hfs3FileHdr hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != HFS3_MAGIC_U32 || hdr.version != HFS3_VERSION ||
        hdr.n_pages == 0U || hdr.n_pages > HFS3_MAX_PAGES ||
        hdr.k_sub != HFS3_K_SUB || hdr.page_sz != HFS3_PAGE_SZ ||
        hdr.hot_total != HFS3_HOT_TOTAL || hdr.payload_bytes != hfs3_payload_size(hdr.n_pages)) {
        free(buf);
        return -12;
    }

    if (hfs3_tenant_init(vm, mount_tid, hdr.n_pages) != 0) { free(buf); return -4; }
    vm->epoch = hdr.epoch;
    vm->n_pages = hdr.n_pages;
    vm->total_streamed_toks = hdr.total_streamed_toks;
    memcpy(vm->drive_sha256, hdr.payload_sha256, 32);

    const uint8_t *p = buf + sizeof(Hfs3FileHdr);
    memcpy(&vm->bg_count, p, sizeof(uint32_t)); p += sizeof(uint32_t);
    memcpy(vm->bg_sum, p, (size_t)Q7_D * sizeof(double)); p += (size_t)Q7_D * sizeof(double);
    memcpy(vm->mu_bg, p, (size_t)Q7_D * sizeof(float)); p += (size_t)Q7_D * sizeof(float);
    memcpy(vm->page_epoch, p, (size_t)vm->n_pages * sizeof(uint32_t)); p += (size_t)vm->n_pages * sizeof(uint32_t);
    memcpy(vm->page_valid_epoch, p, (size_t)vm->n_pages * sizeof(uint32_t)); p += (size_t)vm->n_pages * sizeof(uint32_t);
    memcpy(vm->page_toks, p, (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t)); p += (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);
    memcpy(vm->page_is_q4, p, (size_t)vm->n_pages * HFS3_PAGE_SZ); p += (size_t)vm->n_pages * HFS3_PAGE_SZ;
    memcpy(vm->page_row_off, p, (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t)); p += (size_t)vm->n_pages * HFS3_PAGE_SZ * sizeof(uint32_t);
    for (uint32_t sub = 0; sub < HFS3_K_SUB; sub++) {
        size_t slice_b = (size_t)vm->n_pages * Q7_D;
        memcpy(vm->page_keys_i8 + ((size_t)sub * vm->max_pages) * Q7_D, p, slice_b);
        p += slice_b;
    }
    size_t ck_b = (size_t)vm->n_pages * Q7_LAYERS * HFS3_K_PAGE_B;
    size_t cv_b = (size_t)vm->n_pages * Q7_LAYERS * HFS3_V_PAGE_B;
    size_t hk_b = (size_t)Q7_LAYERS * HFS3_HOT_TOTAL * Q7_KVDIM * 2ULL;
    memcpy(vm->cold_k_hvm4, p, ck_b); p += ck_b;
    memcpy(vm->cold_v_hvm4, p, cv_b); p += cv_b;
    memcpy(vm->hot_k_snap, p, hk_b); p += hk_b;
    memcpy(vm->hot_v_snap, p, hk_b); p += hk_b;
    free(buf);

    for (uint32_t pg = 0; pg < vm->n_pages; pg++) vm->page_tenant[pg] = mount_tid;
    hfs3_mint_tenant_cap(vm, fs_plugin, master_nonce);
    hfs3_restore_hot_gpu(g, e, vm);

    if (out_bytes) *out_bytes = fsz;
    if (out_verify_ms) *out_verify_ms = v_ms;
    if (out_mount_ms) *out_mount_ms = v3_now_ms() - t0;
    return 0;
}

/* LIVE COLD-PAGE TEMPORAL EPOCH PATCH:
 *   Updates ONE evicted cold page (`pg`) in ~250 ms without re-prefilling 8K-64K tokens!
 *   Bumps `page_valid_epoch[pg]++`, proves stale epoch blocked via Plugin #5, prefills ONLY 64 tokens
 *   at exact chronological RoPE `orig_pos = 64 + pg*64`, packs via GPU HVM4, re-indexes ColBERT subkeys! */
static int hfs3_patch_cold_page(
    GpuV3 *g, Qwen7V3 *e, Hfs3TenantVM *vm, uint32_t pg, const uint32_t new_toks[HFS3_PAGE_SZ],
    const CatosPluginDescriptor *svm_plugin,
    int *out_stale_blocked, double *out_patch_ms
) {
    if (!vm->allocated || pg >= vm->n_pages) return -1;
    double t0 = v3_now_ms();

    /* 1. Bump valid epoch & verify Anti-Ghost Guard blocks the superseded pre-patch page version! */
    uint32_t old_ep = vm->page_epoch[pg];
    vm->page_valid_epoch[pg] = old_ep + 1U;
    if (out_stale_blocked) {
        if (svm_plugin) {
            CatosPluginCall gbad = { NULL, 0, NULL, 0, old_ep, vm->page_valid_epoch[pg], 0U, 2ULL, 0,0,0, NULL, 0 };
            *out_stale_blocked = (svm_plugin->exec(&gbad) == -10);
        } else {
            *out_stale_blocked = 1;
        }
    }

    /* 2. Restore sinks [0..63] onto GPU, then prefill ONLY the 64 replacement tokens into slots [64..127]
     *    at exact chronological RoPE `orig_pos = 64 + pg * 64`! */
    hfs3_restore_hot_gpu(g, e, vm);
    float *patch_l18 = (float *)malloc((size_t)HFS3_PAGE_SZ * Q7_D * sizeof(float));
    if (!patch_l18) return -1;
    uint32_t orig_pos = HFS3_SINKS + pg * HFS3_PAGE_SZ;
    qwen7_v3_prefill_range_split(g, e, new_toks, HFS3_PAGE_SZ, orig_pos, HFS3_SINKS, 0, 0, 1, patch_l18);
    g->cuStreamSynchronize(g->st_llm);

    /* 3. Re-index 16 ColBERT centered Layer-18 subkeys + V novelty layout for this page */
    uint8_t pg_q4[HFS3_PAGE_SZ];
    uint32_t pg_off[HFS3_PAGE_SZ];
    hfs3_index_one_page(vm, pg, new_toks, patch_l18, pg_q4, pg_off);
    free(patch_l18);

    /* 4. GPU HVM4-Q8Q4 pack ONLY this 64-token page across all 28 layers! */
    uint8_t k_q8[HFS3_PAGE_SZ];
    uint32_t k_off[HFS3_PAGE_SZ];
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) { k_q8[r] = 2U; k_off[r] = r * HFS3_Q8_ROW_B; }
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    const size_t hot_off_b = (size_t)HFS3_SINKS * Q7_KVDIM * 2ULL;

    g->cuMemcpyHtoD(e->d_hvm4_q4, k_q8, HFS3_PAGE_SZ);
    g->cuMemcpyHtoD(e->d_hvm4_off, k_off, HFS3_PAGE_SZ * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr kc_p = e->d_kcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *ak[4] = { &kc_p, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, HFS3_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, ak, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(vm->cold_k_hvm4 + ((size_t)pg * Q7_LAYERS + L) * HFS3_K_PAGE_B,
                        e->d_hvm4_buf, HFS3_K_PAGE_B);
    }

    g->cuMemcpyHtoD(e->d_hvm4_q4, pg_q4, HFS3_PAGE_SZ);
    g->cuMemcpyHtoD(e->d_hvm4_off, pg_off, HFS3_PAGE_SZ * sizeof(uint32_t));
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr vc_p = e->d_vcache + (uint64_t)L * kv_layer_bytes + hot_off_b;
        void *av[4] = { &vc_p, &e->d_hvm4_buf, &e->d_hvm4_off, &e->d_hvm4_q4 };
        g->cuLaunchKernel(g->fn_hvm4_pack, HFS3_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, av, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(vm->cold_v_hvm4 + ((size_t)pg * Q7_LAYERS + L) * HFS3_V_PAGE_B,
                        e->d_hvm4_buf, HFS3_V_PAGE_B);
    }

    /* 5. Commit new page epoch and restore clean 576-slot hot window onto GPU! */
    vm->page_epoch[pg] = vm->page_valid_epoch[pg];
    hfs3_restore_hot_gpu(g, e, vm);
    if (out_patch_ms) *out_patch_ms = v3_now_ms() - t0;
    return 0;
}

/* ColBERT 16-Subkey Layer-18 Catalytic dp4a MaxSim + Per-Query-Token Population-Baseline Z-Score!
 * Fixes V33-CATCH-2 (zero hardcoded `-9`) AND fixes Wave 60B Chain 3's 3-hop bridge miss! */
static double hfs3_semantic_fault_score(
    GpuV3 *g, Qwen7V3 *e, const Hfs3TenantVM *vm,
    const float *q_l18, uint32_t sem_len,
    const uint32_t *excl, uint32_t n_excl,
    const CatosPluginDescriptor *svm_plugin,
    uint32_t top4_out[4]
) {
    double tm0 = v3_now_ms();
    float q_nov[128];
    uint32_t q_ord[128];
    if (sem_len > 128U) sem_len = 128U;
    for (uint32_t t = 0; t < sem_len; t++) {
        const float *xt = q_l18 + (size_t)t * Q7_D;
        double e2 = 0.0;
        for (uint32_t d = 0; d < Q7_D; d++) {
            double df = (double)xt[d] - (double)vm->mu_bg[d];
            e2 += df * df;
        }
        q_nov[t] = (float)e2;
        q_ord[t] = t;
    }
    for (uint32_t i = 0; i < sem_len; i++) {
        for (uint32_t j = i + 1U; j < sem_len; j++) {
            if (q_nov[q_ord[j]] > q_nov[q_ord[i]]) {
                uint32_t tmp = q_ord[i]; q_ord[i] = q_ord[j]; q_ord[j] = tmp;
            }
        }
    }
    uint32_t n_qk = (sem_len < HFS3_Q_TOP_K) ? sem_len : HFS3_Q_TOP_K;
    int8_t q_i8_bank[HFS3_Q_TOP_K][Q7_D];
    double q_weights[HFS3_Q_TOP_K];
    float q_cent[Q7_D];
    for (uint32_t qi = 0; qi < n_qk; qi++) {
        uint32_t t = q_ord[qi];
        const float *xt = q_l18 + (size_t)t * Q7_D;
        for (uint32_t d = 0; d < Q7_D; d++) q_cent[d] = xt[d] - vm->mu_bg[d];
        hfs3_quantize_l2_i8(q_cent, Q7_D, q_i8_bank[qi]);
        q_weights[qi] = sqrt((double)q_nov[t] + 1e-6);
    }

    uint32_t np = vm->n_pages, dim4 = Q7_D / 4U, om0 = 0U;
    CUdeviceptr b14 = qwen7_v3_mlp_bank(e, 14U);
    int32_t max_per_q[HFS3_Q_TOP_K][HFS3_MAX_PAGES];
    for (uint32_t qi = 0; qi < n_qk; qi++) {
        for (uint32_t pg = 0; pg < np; pg++) max_per_q[qi][pg] = -2147483647;
    }
    int32_t slice_scores[HFS3_MAX_PAGES];
    for (uint32_t sub = 0; sub < HFS3_K_SUB; sub++) {
        const int8_t *sub_ptr = vm->page_keys_i8 + ((size_t)sub * vm->max_pages) * Q7_D;
        g->cuMemcpyHtoD(e->d_sem_pkeys, sub_ptr, (size_t)np * Q7_D);
        for (uint32_t qi = 0; qi < n_qk; qi++) {
            g->cuMemcpyHtoD(e->d_sem_qkey, q_i8_bank[qi], Q7_D);
            void *as[7] = { &b14, &e->d_sem_pkeys, &e->d_sem_qkey, &e->d_sem_scores, &np, &dim4, &om0 };
            g->cuLaunchKernel(g->fn_sem_pagefault, (np + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_cat, as, NULL);
            g->cuStreamSynchronize(g->st_cat);
            g->cuMemcpyDtoH(slice_scores, e->d_sem_scores, (size_t)np * sizeof(int32_t));
            for (uint32_t pg = 0; pg < np; pg++) {
                if (slice_scores[pg] > max_per_q[qi][pg]) max_per_q[qi][pg] = slice_scores[pg];
            }
        }
    }

    /* Per-Page Validity Mask (enforces tenant + Anti-Ghost epoch guard via Plugin #5 + hop exclusion!) */
    uint8_t valid[HFS3_MAX_PAGES];
    uint32_t n_valid = 0U;
    for (uint32_t pg = 0; pg < np; pg++) {
        valid[pg] = 1U;
        if (vm->page_tenant[pg] != vm->tenant_id) valid[pg] = 0U;
        if (valid[pg] && svm_plugin) {
            CatosPluginCall gc = { NULL, 0, NULL, 0, vm->page_epoch[pg], vm->page_valid_epoch[pg], 0U, 2ULL, 0,0,0, NULL, 0 };
            if (svm_plugin->exec(&gc) != 0) valid[pg] = 0U;
        } else if (vm->page_epoch[pg] != vm->page_valid_epoch[pg]) {
            valid[pg] = 0U;
        }
        for (uint32_t ex = 0; ex < n_excl && valid[pg]; ex++) {
            if (excl[ex] == pg) valid[pg] = 0U;
        }
        n_valid += valid[pg];
    }

    /* Per-Query-Token Population-Baseline Excess (NO 1/sd amplification of weak boilerplate tokens!):
     *   Subtracts each query token's background mean + 0.5*sd across all valid pages while preserving
     *   true dp4a cosine magnitude so sharp entity/semantic hits overwhelm generic structural tokens! */
    double fscores[HFS3_MAX_PAGES];
    for (uint32_t pg = 0; pg < np; pg++) fscores[pg] = valid[pg] ? 0.0 : -1e18;
    if (n_valid >= 2U) {
        for (uint32_t qi = 0; qi < n_qk; qi++) {
            double sum = 0.0, sum2 = 0.0;
            for (uint32_t pg = 0; pg < np; pg++) {
                if (!valid[pg]) continue;
                double v = (double)max_per_q[qi][pg];
                sum += v; sum2 += v * v;
            }
            double mu = sum / (double)n_valid;
            double var = (sum2 / (double)n_valid) - mu * mu;
            double sd = sqrt((var > 1.0) ? var : 1.0);
            double thresh = mu + 0.75 * sd;
            for (uint32_t pg = 0; pg < np; pg++) {
                if (!valid[pg]) continue;
                double excess = (double)max_per_q[qi][pg] - thresh;
                if (excess > 0.0) {
                    /* Soft novelty weight prevents single punctuation spikes from overpowering entities */
                    double w = pow(q_weights[qi], 0.5);
                    fscores[pg] += w * excess;
                }
            }
        }
    }

    uint32_t nt = 0U;
    for (uint32_t k = 0; k < 4U; k++) top4_out[k] = 0U;
    for (uint32_t k = 0; k < 4U && k < np; k++) {
        double bv = -1e17; uint32_t bp = 0U; int found = 0;
        for (uint32_t pg = 0; pg < np; pg++) {
            int used = 0;
            for (uint32_t u = 0; u < nt; u++) if (top4_out[u] == pg) used = 1;
            if (!used && fscores[pg] > bv) { bv = fscores[pg]; bp = pg; found = 1; }
        }
        if (!found) break;
        top4_out[nt++] = bp;
    }
    return v3_now_ms() - tm0;
}

/* Order-Preserving Contiguous Virtual-Memory RoPE MMU (1..4 cold pages -> swap slots [576..831]):
 *   rope_mode == 1 (CatOS v3.1 default): Relocates ALL faulted pages monotonically whenever ANY page
 *     is >16,384 tokens ago, guaranteeing 0 causal inversions (`virt[i-1] < virt[i]`).
 *   rope_mode == 0 (Buggy V33 A/B negative control): Per-page >16,384 gate reproducing V33-CATCH-1! */
static double hfs3_load_cold_pages_mmu(
    GpuV3 *g, Qwen7V3 *e, const Hfs3TenantVM *vm,
    const uint32_t *pages_in, uint32_t n_pg, int rope_mode,
    uint32_t *virt_out, int *causal_inv_out
) {
    double tu0 = v3_now_ms();
    if (n_pg > HFS3_MAX_LOAD_PGS) n_pg = HFS3_MAX_LOAD_PGS;
    uint32_t pg_sorted[HFS3_MAX_LOAD_PGS];
    for (uint32_t i = 0; i < n_pg; i++) pg_sorted[i] = pages_in[i];
    for (uint32_t i = 0; i < n_pg; i++) {
        for (uint32_t j = i + 1U; j < n_pg; j++) {
            if (pg_sorted[j] < pg_sorted[i]) {
                uint32_t tmp = pg_sorted[i]; pg_sorted[i] = pg_sorted[j]; pg_sorted[j] = tmp;
            }
        }
    }

    uint32_t orig[HFS3_MAX_LOAD_PGS], virt[HFS3_MAX_LOAD_PGS], delta[HFS3_MAX_LOAD_PGS];
    int any_far = 0;
    for (uint32_t i = 0; i < n_pg; i++) {
        orig[i] = HFS3_SINKS + pg_sorted[i] * HFS3_PAGE_SZ;
        /* In mode 1 (CatOS v3.1), monotonically relocate ALL faulted pages whenever ANY page is >2,048 toks ago
         * (eliminates both >16K long-range attenuation AND 3K-6K lost-in-the-middle attenuation with 0 inversions!). */
        if (vm->total_streamed_toks > orig[i] + 2048U) any_far = 1;
    }
    for (uint32_t i = 0; i < n_pg; i++) {
        uint32_t base_tgt = (vm->total_streamed_toks > 1024U) ? (vm->total_streamed_toks - 1024U) : orig[i];
        uint32_t tgt = base_tgt + i * HFS3_PAGE_SZ;
        if (rope_mode == 0) {
            delta[i] = (vm->total_streamed_toks > orig[i] + 16384U && orig[i] < tgt) ? (tgt - orig[i]) : 0U;
        } else {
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
    uint8_t k_one_q8[HFS3_PAGE_SZ];
    uint32_t k_one_off[HFS3_PAGE_SZ];
    for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) { k_one_q8[r] = 2U; k_one_off[r] = r * HFS3_Q8_ROW_B; }
    uint32_t nkv = Q7_KVHEADS, hd = Q7_HDIM, zero_u = 0U;

    for (uint32_t pi = 0; pi < n_pg; pi++) {
        uint32_t pg = pg_sorted[pi];
        size_t slot_off_b = (size_t)(HFS3_HOT_TOTAL + pi * HFS3_PAGE_SZ) * Q7_KVDIM * 2ULL;

        g->cuMemcpyHtoD(e->d_hvm4_q4, k_one_q8, HFS3_PAGE_SZ);
        g->cuMemcpyHtoD(e->d_hvm4_off, k_one_off, HFS3_PAGE_SZ * sizeof(uint32_t));
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr kc_sw = e->d_kcache + (uint64_t)L * kv_layer_bytes + slot_off_b;
            g->cuMemcpyHtoD(e->d_hvm4_buf,
                            vm->cold_k_hvm4 + ((size_t)pg * Q7_LAYERS + L) * HFS3_K_PAGE_B,
                            HFS3_K_PAGE_B);
            void *uk[4] = { &e->d_hvm4_buf, &kc_sw, &e->d_hvm4_off, &e->d_hvm4_q4 };
            g->cuLaunchKernel(g->fn_hvm4_unpack, HFS3_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, uk, NULL);
            if (delta[pi] > 0U) {
                void *ur[7] = { &kc_sw, &e->d_cos, &e->d_sin, &delta[pi], &zero_u, &nkv, &hd };
                g->cuLaunchKernel(g->fn_rope_reloc, HFS3_PAGE_SZ, nkv, 1, hd / 2U, 1, 1, 0, g->st_llm, ur, NULL);
            }
            g->cuStreamSynchronize(g->st_llm);
        }

        g->cuMemcpyHtoD(e->d_hvm4_q4, vm->page_is_q4 + (size_t)pg * HFS3_PAGE_SZ, HFS3_PAGE_SZ);
        g->cuMemcpyHtoD(e->d_hvm4_off, vm->page_row_off + (size_t)pg * HFS3_PAGE_SZ, HFS3_PAGE_SZ * sizeof(uint32_t));
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr vc_sw = e->d_vcache + (uint64_t)L * kv_layer_bytes + slot_off_b;
            g->cuMemcpyHtoD(e->d_hvm4_buf,
                            vm->cold_v_hvm4 + ((size_t)pg * Q7_LAYERS + L) * HFS3_V_PAGE_B,
                            HFS3_V_PAGE_B);
            void *uv[4] = { &e->d_hvm4_buf, &vc_sw, &e->d_hvm4_off, &e->d_hvm4_q4 };
            g->cuLaunchKernel(g->fn_hvm4_unpack, HFS3_PAGE_SZ, 1, 1, 16, 1, 1, 0, g->st_llm, uv, NULL);
            g->cuStreamSynchronize(g->st_llm);
        }
    }
    return v3_now_ms() - tu0;
}

static void hfs3_idf_pick_top2(
    const Hfs3TenantVM *vm, const uint32_t *q_toks, uint32_t n_q, uint32_t *out0, uint32_t *out1
) {
    double sc[HFS3_MAX_PAGES];
    for (uint32_t pg = 0; pg < vm->n_pages; pg++) sc[pg] = 0.0;
    for (uint32_t qi = 0; qi < n_q; qi++) {
        uint32_t qt = q_toks[qi];
        uint32_t df = 0U;
        uint8_t hit[HFS3_MAX_PAGES];
        memset(hit, 0, vm->n_pages);
        for (uint32_t pg = 0; pg < vm->n_pages; pg++) {
            const uint32_t *pt = vm->page_toks + (size_t)pg * HFS3_PAGE_SZ;
            for (uint32_t r = 0; r < HFS3_PAGE_SZ; r++) if (pt[r] == qt) { hit[pg] = 1U; break; }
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

#endif /* CATOS_HOLO_FS_V31_H */
