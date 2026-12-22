#ifndef CATOS_QWEN7_V3_CORE_H
#define CATOS_QWEN7_V3_CORE_H

/*
 * catos_qwen7_v3_core.h - CatOS v3.0 Modular Zero-SDK Qwen2.5-7B GPU Core Engine.
 *
 * Clean modular separation:
 *   - Loads all 4 zero-SDK PTX modules (v4 decode, v31 streaming GQA, v32 TC B=32 + causal cone,
 *     v33 GPU HVM4 pack/unpack + catalytic dp4a semantic page-fault matcher).
 *   - Supports split (rope_pos, kv_slot) batched Tensor-Core B=32 prefill up to 33,280 RoPE tokens
 *     inside a strictly bounded physical GPU KV cache (e.g. 1,024 slots = 56 MiB!).
 *   - Captures live Layer-18 residual hidden states (`d_x_l18`) during normal forward pass at zero
 *     extra matmul cost to power native zero-keyword semantic `.holo` page faults!
 *   - Provides real physical Beyond-VRAM capacity enforcement (`qwen7_v3_size_kv_hard_cap`) where
 *     allocating Full-8K/16K/32K KV or even one 112 MiB chunk physically fails with OOM (rc=2).
 *
 * Pure C11, zero CUDA SDK, zero AVX/BMI, pure 7-bit ASCII.
 */

#include <dlfcn.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "catos_plugin_abi.h"
#include "catos_ptx_qwen7_v4.h"
#include "catos_ptx_v31_longctx.h"
#include "catos_ptx_v32_tc_vm.h"
#include "catos_ptx_v33_v3os.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
typedef CUresult (*fn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*fn_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, int *, void **);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    CUstream, void **, void **
);

static double v3_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* FIPS 180-4 SHA-256 */
static const uint32_t V3_SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};
static inline uint32_t v3_ror32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
static void v3_sha_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|(uint32_t)b[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = v3_ror32(w[i-15],7)^v3_ror32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = v3_ror32(w[i-2],17)^v3_ror32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1=v3_ror32(e,6)^v3_ror32(e,11)^v3_ror32(e,25), ch=(e&f)^((~e)&g), t1=h+S1+ch+V3_SHA_K[i]+w[i];
        uint32_t S0=v3_ror32(a,2)^v3_ror32(a,13)^v3_ror32(a,22), maj=(a&bb)^(a&c)^(bb&c), t2=S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void v3_sha256(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64]; size_t bi = 0ULL;
    for (size_t i = 0; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64ULL) { v3_sha_blk(st, blk); bi = 0ULL; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80U;
    if (bi > 56ULL) { while (bi < 64ULL) blk[bi++] = 0U; v3_sha_blk(st, blk); bi = 0ULL; }
    while (bi < 56ULL) blk[bi++] = 0U;
    for (int j = 7; j >= 0; j--) blk[56 + (7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    v3_sha_blk(st, blk);
    for (int k = 0; k < 8; k++) {
        out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16);
        out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFU);
    }
}
static void v3_sha_hex(const uint8_t d[32], char hex[65]) {
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[2*i] = H[(d[i]>>4)&15]; hex[2*i+1] = H[d[i]&15]; }
    hex[64] = '\0';
}

#define Q7_LAYERS      28U
#define Q7_D           3584U
#define Q7_QHEADS      28U
#define Q7_KVHEADS     4U
#define Q7_GQA         7U
#define Q7_HDIM        128U
#define Q7_KVDIM       512U
#define Q7_DFF         18944U
#define Q7_VOCAB       152064U
#define Q7_ROPE_MAX    36864U /* Supports 32,768+ streamed tokens + Virtual-Memory RoPE MMU relocation! */
#define SC_ATTN_BYTES  117440512ULL /* 112.00 MiB single-chunk OOM proof */
#define FULL_8K_KV_B   469762048ULL /* 448.00 MiB Full-8K 28L BF16 KV */
#define FULL_32K_KV_B  1879048192ULL /* 1,792.00 MiB Full-32K 28L BF16 KV */

typedef struct {
    void *dl;
    fn_cuInit cuInit;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuDeviceGetAttribute cuDeviceGetAttribute;
    fn_cuCtxCreate_v2 cuCtxCreate;
    fn_cuStreamCreate cuStreamCreate;
    fn_cuStreamSynchronize cuStreamSynchronize;
    fn_cuStreamWaitEvent cuStreamWaitEvent;
    fn_cuEventCreate cuEventCreate;
    fn_cuEventRecord cuEventRecord;
    fn_cuMemAlloc_v2 cuMemAlloc;
    fn_cuMemFree_v2 cuMemFree;
    fn_cuMemGetInfo_v2 cuMemGetInfo;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
    fn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync;
    fn_cuMemsetD8_v2 cuMemsetD8;
    fn_cuModuleLoadDataEx cuModuleLoadDataEx;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuLaunchKernel cuLaunchKernel;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod_q7, mod_v31, mod_v32, mod_v33;
    CUstream st_llm, st_cat;
    CUevent ev_cat;
    CUfunction fn_embed, fn_rms, fn_q80, fn_bf16, fn_rope, fn_swiglu, fn_add;
    CUfunction fn_b_dot, fn_b_pm, fn_merkle;
    CUfunction fn_attn_stream, fn_h2o_stream, fn_kv_compact, fn_q80_b8, fn_rope_slot;
    CUfunction fn_q80_tc_b32, fn_causal_cone;
    CUfunction fn_hvm4_pack, fn_hvm4_unpack, fn_sem_pagefault, fn_rope_reloc;
    char dev_name[128];
    int sm_major, sm_minor;
    uint32_t hw_caps;
} GpuV3;

#define V3_LOAD_SYM(g, name, sym) do { \
    (g)->name = (fn_##sym)dlsym((g)->dl, #sym); \
    if (!(g)->name) { fprintf(stderr, "Missing CUDA symbol %s\n", #sym); return -1; } \
} while (0)

static int gpu_v3_init(GpuV3 *g) {
    memset(g, 0, sizeof(*g));
    g->dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g->dl) { fprintf(stderr, "dlopen(libcuda.so.1) failed\n"); return -1; }
    V3_LOAD_SYM(g, cuInit, cuInit);
    V3_LOAD_SYM(g, cuDeviceGet, cuDeviceGet);
    V3_LOAD_SYM(g, cuDeviceGetName, cuDeviceGetName);
    V3_LOAD_SYM(g, cuDeviceGetAttribute, cuDeviceGetAttribute);
    V3_LOAD_SYM(g, cuCtxCreate, cuCtxCreate_v2);
    V3_LOAD_SYM(g, cuStreamCreate, cuStreamCreate);
    V3_LOAD_SYM(g, cuStreamSynchronize, cuStreamSynchronize);
    V3_LOAD_SYM(g, cuStreamWaitEvent, cuStreamWaitEvent);
    V3_LOAD_SYM(g, cuEventCreate, cuEventCreate);
    V3_LOAD_SYM(g, cuEventRecord, cuEventRecord);
    V3_LOAD_SYM(g, cuMemAlloc, cuMemAlloc_v2);
    V3_LOAD_SYM(g, cuMemFree, cuMemFree_v2);
    V3_LOAD_SYM(g, cuMemGetInfo, cuMemGetInfo_v2);
    V3_LOAD_SYM(g, cuMemcpyHtoD, cuMemcpyHtoD_v2);
    V3_LOAD_SYM(g, cuMemcpyDtoH, cuMemcpyDtoH_v2);
    V3_LOAD_SYM(g, cuMemcpyDtoDAsync, cuMemcpyDtoDAsync_v2);
    V3_LOAD_SYM(g, cuMemsetD8, cuMemsetD8_v2);
    V3_LOAD_SYM(g, cuModuleLoadDataEx, cuModuleLoadDataEx);
    V3_LOAD_SYM(g, cuModuleGetFunction, cuModuleGetFunction);
    V3_LOAD_SYM(g, cuLaunchKernel, cuLaunchKernel);

    if (g->cuInit(0) != 0 || g->cuDeviceGet(&g->dev, 0) != 0) return -1;
    g->cuDeviceGetName(g->dev_name, (int)sizeof(g->dev_name), g->dev);
    g->cuDeviceGetAttribute(&g->sm_major, 75, g->dev);
    g->cuDeviceGetAttribute(&g->sm_minor, 76, g->dev);
    g->hw_caps = CATOS_CAP_CPU_X86_BASE;
    if (g->sm_major >= 5) g->hw_caps |= CATOS_CAP_GPU_SCALAR_PTX;
    if (g->sm_major > 6 || (g->sm_major == 6 && g->sm_minor >= 1)) g->hw_caps |= CATOS_CAP_GPU_DP4A;
    if (g->sm_major >= 8) g->hw_caps |= CATOS_CAP_GPU_FP16_TC;

    if (g->cuCtxCreate(&g->ctx, 0, g->dev) != 0) return -1;
    if (g->cuStreamCreate(&g->st_llm, 0) != 0 || g->cuStreamCreate(&g->st_cat, 0) != 0) return -1;
    g->cuEventCreate(&g->ev_cat, 2);

    char elog[8192];
    int opts[2] = { 5, 6 };
    void *vals[2] = { elog, (void *)(uintptr_t)sizeof(elog) };
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod_q7, PTX_CATOS_QWEN7_V4, 2, opts, vals) != 0) { fprintf(stderr, "mod_q7: %s\n", elog); return -1; }
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod_v31, PTX_CATOS_V31_LONGCTX, 2, opts, vals) != 0) { fprintf(stderr, "mod_v31: %s\n", elog); return -1; }
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod_v32, PTX_CATOS_V32_TC_VM, 2, opts, vals) != 0) { fprintf(stderr, "mod_v32: %s\n", elog); return -1; }
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod_v33, PTX_CATOS_V33_V3OS, 2, opts, vals) != 0) { fprintf(stderr, "mod_v33: %s\n", elog); return -1; }

    if (g->cuModuleGetFunction(&g->fn_embed, g->mod_q7, "qwen_embed_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rms, g->mod_q7, "qwen_rmsnorm_f32") != 0 ||
        g->cuModuleGetFunction(&g->fn_q80, g->mod_q7, "qwen_matvec_q80_v4") != 0 ||
        g->cuModuleGetFunction(&g->fn_bf16, g->mod_q7, "qwen_matvec_bf16_v4") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope, g->mod_q7, "qwen_rope_kv_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_swiglu, g->mod_q7, "qwen_swiglu") != 0 ||
        g->cuModuleGetFunction(&g->fn_add, g->mod_q7, "qwen_add_res") != 0 ||
        g->cuModuleGetFunction(&g->fn_b_dot, g->mod_q7, "cat_belief_linear_dot_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_b_pm, g->mod_q7, "cat_belief_pm_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_merkle, g->mod_q7, "merkle_hash_u64") != 0 ||
        g->cuModuleGetFunction(&g->fn_attn_stream, g->mod_v31, "qwen_gqa_attn_streaming_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_h2o_stream, g->mod_v31, "qwen_h2o_accum_streaming_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_kv_compact, g->mod_v31, "qwen_kv_compact_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_q80_b8, g->mod_v31, "qwen_matmul_q80_b8") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope_slot, g->mod_v31, "qwen_rope_kv_slot_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_q80_tc_b32, g->mod_v32, "qwen_matmul_q80_tc_b32") != 0 ||
        g->cuModuleGetFunction(&g->fn_causal_cone, g->mod_v32, "qwen_causal_cone_pm_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_hvm4_pack, g->mod_v33, "qwen_hvm4_pack_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_hvm4_unpack, g->mod_v33, "qwen_hvm4_unpack_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_sem_pagefault, g->mod_v33, "qwen_semantic_pagefault_pm_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope_reloc, g->mod_v33, "qwen_rope_relocate_k_bf16") != 0) {
        fprintf(stderr, "cuModuleGetFunction failed in gpu_v3_init\n");
        return -1;
    }
    return 0;
}

typedef struct {
    CUdeviceptr d_weights;
    uint64_t    weights_bytes;
    uint64_t    off_embed, off_lmhead, off_outnorm, off_layers, layer_stride, mlp_qs_rel;
    uint32_t    kv_max_seq;
    CUdeviceptr d_kcache, d_vcache, d_os_pinned_reserve, d_cos, d_sin;
    CUdeviceptr d_X32, d_Xn32, d_Q32, d_K32, d_V32, d_Att32, d_O32, d_Gate32, d_Up32, d_Down32;
    CUdeviceptr d_x_l18; /* Layer-18 semantic hidden-state tap (32 * 3584 * 4 B = 448 KB) */
    CUdeviceptr d_logits, d_ml, d_h2o, d_keep_idx, d_k_tmp, d_v_tmp;
    CUdeviceptr d_merkle, d_belief_st, d_cone_out;
    /* GPU HVM4 + Semantic Page Directory scratch (preallocated ONCE at boot -> 0 runtime cuMemAlloc!) */
    CUdeviceptr d_hvm4_buf, d_hvm4_off, d_hvm4_q4;
    CUdeviceptr d_sem_pkeys, d_sem_qkey, d_sem_scores;
    float      *h_logits, *h_logits_b, *h_x_l18;
    uint64_t   *h_merkle;
    size_t      vram_total, vram_free_after_load;
    int         oom_rc, oom_full8k_rc, oom_full32k_rc;
    size_t      oom_attempted_bytes;
    int         capture_l18;
    uint32_t    sem_layer; /* Default Layer 18 (configurable!) */
} Qwen7V3;

static uint64_t v3_read_u64_meta(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0ULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return (uint64_t)strtoull(p, NULL, 10);
}

static int qwen7_v3_load_base(GpuV3 *g, Qwen7V3 *e, const char *packed_bin, const char *meta_json) {
    memset(e, 0, sizeof(*e));
    e->sem_layer = 18U;
    FILE *mf = fopen(meta_json, "rb");
    if (!mf) { fprintf(stderr, "Cannot open %s\n", meta_json); return -1; }
    char mbuf[8192];
    size_t mn = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
    fclose(mf);
    mbuf[mn] = '\0';
    e->weights_bytes = v3_read_u64_meta(mbuf, "packed_bytes");
    e->off_embed     = v3_read_u64_meta(mbuf, "embed_tokens_bf16");
    e->off_lmhead    = v3_read_u64_meta(mbuf, "lm_head_bf16");
    e->off_outnorm   = v3_read_u64_meta(mbuf, "output_norm_f32");
    e->off_layers    = v3_read_u64_meta(mbuf, "layers_base");
    e->layer_stride  = v3_read_u64_meta(mbuf, "layer_stride");
    e->mlp_qs_rel    = v3_read_u64_meta(mbuf, "mlp_qs_rel_off");
    if (e->weights_bytes < 8000000000ULL || e->layer_stride == 0ULL) return -1;

    if (g->cuMemAlloc(&e->d_weights, (size_t)e->weights_bytes) != 0) {
        size_t fr = 0U, tot = 0U; g->cuMemGetInfo(&fr, &tot);
        fprintf(stderr, "cuMemAlloc d_weights failed (free=%.1f / %.1f MiB)\n",
                (double)fr / (1024.0 * 1024.0), (double)tot / (1024.0 * 1024.0));
        return -1;
    }
    FILE *wf = fopen(packed_bin, "rb");
    if (!wf) return -1;
    const size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    uint8_t *hbuf = (uint8_t *)malloc(CHUNK);
    uint64_t off = 0ULL;
    while (off < e->weights_bytes) {
        size_t want = (size_t)((e->weights_bytes - off < CHUNK) ? (e->weights_bytes - off) : CHUNK);
        if (fread(hbuf, 1, want, wf) != want) { free(hbuf); fclose(wf); return -1; }
        if (g->cuMemcpyHtoD(e->d_weights + off, hbuf, want) != 0) { free(hbuf); fclose(wf); return -1; }
        off += (uint64_t)want;
    }
    free(hbuf); fclose(wf);

    float *h_cos = (float *)malloc((size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    float *h_sin = (float *)malloc((size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    for (uint32_t p = 0; p < Q7_ROPE_MAX; p++) {
        for (uint32_t c = 0; c < 64U; c++) {
            double freq = 1.0 / pow(1000000.0, (double)(2U * c) / (double)Q7_HDIM);
            h_cos[(size_t)p * 64ULL + c] = (float)cos((double)p * freq);
            h_sin[(size_t)p * 64ULL + c] = (float)sin((double)p * freq);
        }
    }
    g->cuMemAlloc(&e->d_cos, (size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    g->cuMemAlloc(&e->d_sin, (size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    g->cuMemcpyHtoD(e->d_cos, h_cos, (size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    g->cuMemcpyHtoD(e->d_sin, h_sin, (size_t)Q7_ROPE_MAX * 64ULL * sizeof(float));
    free(h_cos); free(h_sin);

    g->cuMemAlloc(&e->d_X32,      32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Xn32,     32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Q32,      32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_K32,      32ULL * Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_V32,      32ULL * Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_Att32,    32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_O32,      32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Gate32,   32ULL * Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_Up32,     32ULL * Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_Down32,   32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_x_l18,    32ULL * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_logits,   Q7_VOCAB * 4ULL);
    g->cuMemAlloc(&e->d_ml,       Q7_QHEADS * 2ULL * 4ULL);
    g->cuMemAlloc(&e->d_h2o,      (size_t)Q7_LAYERS * 8192ULL * 4ULL);
    g->cuMemAlloc(&e->d_keep_idx, 8192ULL * 4ULL);
    g->cuMemAlloc(&e->d_k_tmp,    1024ULL * Q7_KVDIM * 2ULL);
    g->cuMemAlloc(&e->d_v_tmp,    1024ULL * Q7_KVDIM * 2ULL);
    g->cuMemAlloc(&e->d_merkle,   65536ULL * sizeof(uint64_t));
    g->cuMemAlloc(&e->d_belief_st, 1024ULL);
    g->cuMemAlloc(&e->d_cone_out,  8192ULL * 4ULL);

    /* Pre-allocated tiny GPU HVM4 + Semantic Directory scratch (~2.5 MiB total -> 0 runtime cuMemAlloc!) */
    g->cuMemAlloc(&e->d_hvm4_buf,   512ULL * 544ULL);   /* 278 KB: 1 chunk of 512 rows HVM4 Q8_0/Q4_0 compressed */
    g->cuMemAlloc(&e->d_hvm4_off,   512ULL * 4ULL);     /* 2 KB */
    g->cuMemAlloc(&e->d_hvm4_q4,    512ULL);            /* 512 B */
    g->cuMemAlloc(&e->d_sem_pkeys,  512ULL * Q7_D);     /* 1.83 MB: up to 512 cold pages = 32,768 toks! */
    g->cuMemAlloc(&e->d_sem_qkey,   (size_t)Q7_D);      /* 3.5 KB */
    g->cuMemAlloc(&e->d_sem_scores, 512ULL * 4ULL);     /* 2 KB */

    e->h_logits   = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_logits_b = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_x_l18    = (float *)malloc(32ULL * Q7_D * sizeof(float));
    e->h_merkle   = (uint64_t *)malloc(65536ULL * sizeof(uint64_t));
    return 0;
}

/*
 * Real physical Beyond-VRAM Capacity Cap:
 *   Allocates ONLY `hard_kv_slots` (e.g. 1,024 slots = 56.00 MiB!) of GPU KV cache, then pins the
 *   remaining VRAM into `d_os_pinned_reserve` (simulating multi-tenant OS / sibling VRAM occupancy up
 *   to ~99.4%) so that attempting to allocate 112 MiB, Full-8K (448 MiB), or Full-32K (1,792 MiB)
 *   ALL PHYSICALLY FAIL WITH CUDA_ERROR_OUT_OF_MEMORY (rc=2)!
 */
static int qwen7_v3_size_kv_hard_cap(GpuV3 *g, Qwen7V3 *e, uint32_t hard_kv_slots) {
    size_t half = (size_t)Q7_LAYERS * (size_t)hard_kv_slots * (size_t)Q7_KVDIM * 2ULL;
    if (g->cuMemAlloc(&e->d_kcache, half) != 0 || g->cuMemAlloc(&e->d_vcache, half) != 0) {
        fprintf(stderr, "Failed allocating %u-slot hard-capped KV cache\n", hard_kv_slots);
        return -1;
    }
    e->kv_max_seq = hard_kv_slots;

    /* Fill remaining VRAM cleanly leaving ~48-80 MiB headroom so even 112 MiB fails with OOM rc=2! */
    size_t fr = 0U, tot = 0U;
    g->cuMemGetInfo(&fr, &tot);
    const size_t TARGET_HEADROOM = 64ULL * 1024ULL * 1024ULL;
    if (fr > TARGET_HEADROOM + 32ULL * 1024ULL * 1024ULL) {
        size_t res = ((fr - TARGET_HEADROOM) / (16ULL * 1024ULL * 1024ULL)) * (16ULL * 1024ULL * 1024ULL);
        while (res >= 32ULL * 1024ULL * 1024ULL) {
            if (g->cuMemAlloc(&e->d_os_pinned_reserve, res) == 0) break;
            res -= 16ULL * 1024ULL * 1024ULL;
        }
    }
    g->cuMemGetInfo(&e->vram_free_after_load, &e->vram_total);

    /* Real hardware OOM probes: 112 MiB, Full-8K (448 MiB), and Full-32K (1,792 MiB) MUST fail with rc=2! */
    CUdeviceptr probe = 0ULL;
    e->oom_attempted_bytes = (size_t)SC_ATTN_BYTES;
    e->oom_rc = g->cuMemAlloc(&probe, (size_t)SC_ATTN_BYTES);
    if (e->oom_rc == 0 && probe) { g->cuMemFree(probe); probe = 0ULL; }
    e->oom_full8k_rc = g->cuMemAlloc(&probe, (size_t)FULL_8K_KV_B);
    if (e->oom_full8k_rc == 0 && probe) { g->cuMemFree(probe); probe = 0ULL; }
    e->oom_full32k_rc = g->cuMemAlloc(&probe, (size_t)FULL_32K_KV_B);
    if (e->oom_full32k_rc == 0 && probe) { g->cuMemFree(probe); probe = 0ULL; }
    return 0;
}

static CUdeviceptr qwen7_v3_mlp_bank(const Qwen7V3 *e, uint32_t L) {
    return e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride + e->mlp_qs_rel;
}

static uint64_t qwen7_v3_merkle(GpuV3 *g, Qwen7V3 *e) {
    uint64_t nw = e->weights_bytes / 8ULL;
    void *args[3] = { &e->d_weights, &nw, &e->d_merkle };
    g->cuLaunchKernel(g->fn_merkle, 256, 1, 1, 256, 1, 1, 0, g->st_llm, args, NULL);
    g->cuStreamSynchronize(g->st_llm);
    g->cuMemcpyDtoH(e->h_merkle, e->d_merkle, 65536ULL * sizeof(uint64_t));
    uint64_t acc = 0x517CC1B727220A95ULL;
    for (uint32_t i = 0; i < 65536U; i++) {
        acc ^= e->h_merkle[i]; acc *= 0x94D049BB133111EBULL; acc ^= (acc >> 31);
    }
    return acc;
}

static void qwen7_v3_layer14_sha(GpuV3 *g, Qwen7V3 *e, char hex[65]) {
    const size_t N = 16ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)malloc(N);
    g->cuMemcpyDtoH(buf, qwen7_v3_mlp_bank(e, 14U), N);
    uint8_t dig[32]; v3_sha256(buf, N, dig); v3_sha_hex(dig, hex);
    free(buf);
}

static uint32_t v3_argmax_f32(const float *v, uint32_t n) {
    uint32_t bi = 0U; float bv = v[0];
    for (uint32_t i = 1U; i < n; i++) { if (v[i] > bv) { bv = v[i]; bi = i; } }
    return bi;
}

static double v3_cosine_f32(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double xa = (double)a[i], xb = (double)b[i];
        dot += xa * xb; na += xa * xa; nb += xb * xb;
    }
    return dot / (sqrt(na * nb) + 1e-18);
}

static uint32_t v3_parse_csv_u32(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U; const char *p = s;
    while (*p && n < cap) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v; p = end;
    }
    return n;
}

static int qwen7_v3_kill2_check(GpuV3 *g, Qwen7V3 *e, uint64_t mk0) {
    uint32_t kwords[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    g->cuMemcpyHtoD(e->d_belief_st, kwords, sizeof(kwords));
    uint32_t bak16[16];
    CUdeviceptr b14 = qwen7_v3_mlp_bank(e, 14U);
    g->cuMemcpyDtoH(bak16, b14, sizeof(bak16));
    uint32_t nw = 16U, m1 = 1U;
    void *ap1[4] = { &b14, &e->d_belief_st, &nw, &m1 };
    g->cuLaunchKernel(g->fn_b_pm, 1, 1, 1, 256, 1, 1, 0, g->st_cat, ap1, NULL);
    g->cuStreamSynchronize(g->st_cat);
    int caught = (qwen7_v3_merkle(g, e) != mk0);
    g->cuMemcpyHtoD(b14, bak16, sizeof(bak16));
    return caught;
}

static void qwen7_v3_step_1tok(
    GpuV3 *g, Qwen7V3 *e, uint32_t tok, uint32_t rope_pos, uint32_t kv_slot, uint32_t seqlen_override,
    int want_logits, int track_h2o
) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    uint32_t seqlen = seqlen_override ? seqlen_override : (kv_slot + 1U);
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    void *a_em[4] = { &p_emb, &e->d_X32, &tok, &d };
    g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);

    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;

    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr lb = e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride;
        CUdeviceptr p_anorm = lb, p_fnorm = lb + Q7_D * 4ULL, p_qbias = lb + Q7_D * 8ULL;
        CUdeviceptr p_kbias = p_qbias + Q7_D * 4ULL, p_vbias = p_kbias + Q7_KVDIM * 4ULL;
        CUdeviceptr p_qqs = p_vbias + Q7_KVDIM * 4ULL;
        CUdeviceptr p_qsc = p_qqs + (uint64_t)Q7_D * Q7_D;
        CUdeviceptr p_kqs = p_qsc + ((uint64_t)Q7_D * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_ksc = p_kqs + (uint64_t)Q7_KVDIM * Q7_D;
        CUdeviceptr p_vqs = p_ksc + ((uint64_t)Q7_KVDIM * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_vsc = p_vqs + (uint64_t)Q7_KVDIM * Q7_D;
        CUdeviceptr p_oqs = p_vsc + ((uint64_t)Q7_KVDIM * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_osc = p_oqs + (uint64_t)Q7_D * Q7_D;
        CUdeviceptr p_gqs = lb + e->mlp_qs_rel;
        CUdeviceptr p_uqs = p_gqs + (uint64_t)Q7_DFF * Q7_D;
        CUdeviceptr p_dqs = p_uqs + (uint64_t)Q7_DFF * Q7_D;
        CUdeviceptr p_gsc = p_dqs + (uint64_t)Q7_D * Q7_DFF;
        CUdeviceptr p_usc = p_gsc + ((uint64_t)Q7_DFF * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_dsc = p_usc + ((uint64_t)Q7_DFF * Q7_D / 32ULL) * 2ULL;

        void *a_rn1[4] = { &e->d_X32, &p_anorm, &e->d_Xn32, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn1, NULL);
        void *a_q[7] = { &p_qqs, &p_qsc, &e->d_Xn32, &p_qbias, &e->d_Q32, &d, &d };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_q, NULL);
        void *a_k[7] = { &p_kqs, &p_ksc, &e->d_Xn32, &p_kbias, &e->d_K32, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_k, NULL);
        void *a_v[7] = { &p_vqs, &p_vsc, &e->d_Xn32, &p_vbias, &e->d_V32, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_v, NULL);

        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_bytes;
        void *a_rp[12] = {
            &e->d_Q32, &e->d_K32, &e->d_V32, &kc_L, &vc_L,
            &e->d_cos, &e->d_sin, &rope_pos, &kv_slot, &nq, &nkv, &hd
        };
        g->cuLaunchKernel(g->fn_rope_slot, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st_llm, a_rp, NULL);

        CUdeviceptr ml_ptr = track_h2o ? e->d_ml : 0ULL;
        void *a_at[10] = { &e->d_Q32, &kc_L, &vc_L, &e->d_Att32, &ml_ptr, &seqlen, &nkv, &gqa, &hd, &null_ptr };
        g->cuLaunchKernel(g->fn_attn_stream, nq, 1, 1, hd, 1, 1, 0, g->st_llm, a_at, NULL);
        if (track_h2o) {
            CUdeviceptr h2o_L = e->d_h2o + (uint64_t)L * 8192ULL * 4ULL;
            void *a_h2[8] = { &e->d_Q32, &kc_L, &e->d_ml, &h2o_L, &seqlen, &nkv, &gqa, &hd };
            g->cuLaunchKernel(g->fn_h2o_stream, (seqlen + 255U) / 256U, nq, 1, 256, 1, 1, 0, g->st_llm, a_h2, NULL);
        }

        void *a_o[7] = { &p_oqs, &p_osc, &e->d_Att32, &null_ptr, &e->d_O32, &d, &d };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_o, NULL);
        void *a_r1[3] = { &e->d_X32, &e->d_O32, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r1, NULL);

        void *a_rn2[4] = { &e->d_X32, &p_fnorm, &e->d_Xn32, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn2, NULL);
        void *a_g[7] = { &p_gqs, &p_gsc, &e->d_Xn32, &null_ptr, &e->d_Gate32, &dff, &d };
        g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_g, NULL);
        void *a_u[7] = { &p_uqs, &p_usc, &e->d_Xn32, &null_ptr, &e->d_Up32, &dff, &d };
        g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_u, NULL);
        void *a_sg[3] = { &e->d_Gate32, &e->d_Up32, &dff };
        g->cuLaunchKernel(g->fn_swiglu, (dff + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_sg, NULL);
        void *a_dn[7] = { &p_dqs, &p_dsc, &e->d_Gate32, &null_ptr, &e->d_Down32, &d, &dff };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_dn, NULL);
        void *a_r2[3] = { &e->d_X32, &e->d_Down32, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r2, NULL);

        if (e->capture_l18 && L == e->sem_layer) {
            g->cuMemcpyDtoDAsync(e->d_x_l18, e->d_X32, (size_t)d * 4ULL, g->st_llm);
        }
    }

    if (want_logits) {
        CUdeviceptr p_on = e->d_weights + e->off_outnorm;
        void *a_rnf[4] = { &e->d_X32, &p_on, &e->d_Xn32, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rnf, NULL);
        uint32_t voc = Q7_VOCAB;
        CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
        void *a_lm[5] = { &p_lm, &e->d_Xn32, &e->d_logits, &voc, &d };
        g->cuLaunchKernel(g->fn_bf16, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_lm, NULL);
    }
}

/* Split (rope_pos0, kv_slot0) Batched Tensor-Core B=32 / Scalar B=8 Prefill Chunk + L18 Semantic Tap! */
static void qwen7_v3_prefill_chunk(
    GpuV3 *g, Qwen7V3 *e, const uint32_t *toks, uint32_t B, uint32_t rope_pos0, uint32_t kv_slot0,
    int want_last_logits, int track_h2o, int use_tc
) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    for (uint32_t b = 0; b < B; b++) {
        CUdeviceptr x_b = e->d_X32 + (uint64_t)b * d * 4ULL;
        uint32_t tok = toks[b];
        void *a_em[4] = { &p_emb, &x_b, &tok, &d };
        g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);
    }

    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_bytes = (size_t)e->kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
    uint32_t dB = B * d, dffB = B * dff;
    CUfunction fn_mm = use_tc ? g->fn_q80_tc_b32 : g->fn_q80_b8;
    uint32_t div_m = use_tc ? 16U : 8U;
    uint32_t blk_t = use_tc ? 128U : 256U;

    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr lb = e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride;
        CUdeviceptr p_anorm = lb, p_fnorm = lb + Q7_D * 4ULL, p_qbias = lb + Q7_D * 8ULL;
        CUdeviceptr p_kbias = p_qbias + Q7_D * 4ULL, p_vbias = p_kbias + Q7_KVDIM * 4ULL;
        CUdeviceptr p_qqs = p_vbias + Q7_KVDIM * 4ULL;
        CUdeviceptr p_qsc = p_qqs + (uint64_t)Q7_D * Q7_D;
        CUdeviceptr p_kqs = p_qsc + ((uint64_t)Q7_D * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_ksc = p_kqs + (uint64_t)Q7_KVDIM * Q7_D;
        CUdeviceptr p_vqs = p_ksc + ((uint64_t)Q7_KVDIM * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_vsc = p_vqs + (uint64_t)Q7_KVDIM * Q7_D;
        CUdeviceptr p_oqs = p_vsc + ((uint64_t)Q7_KVDIM * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_osc = p_oqs + (uint64_t)Q7_D * Q7_D;
        CUdeviceptr p_gqs = lb + e->mlp_qs_rel;
        CUdeviceptr p_uqs = p_gqs + (uint64_t)Q7_DFF * Q7_D;
        CUdeviceptr p_dqs = p_uqs + (uint64_t)Q7_DFF * Q7_D;
        CUdeviceptr p_gsc = p_dqs + (uint64_t)Q7_D * Q7_DFF;
        CUdeviceptr p_usc = p_gsc + ((uint64_t)Q7_DFF * Q7_D / 32ULL) * 2ULL;
        CUdeviceptr p_dsc = p_usc + ((uint64_t)Q7_DFF * Q7_D / 32ULL) * 2ULL;

        for (uint32_t b = 0; b < B; b++) {
            CUdeviceptr x_b = e->d_X32 + (uint64_t)b * d * 4ULL;
            CUdeviceptr xn_b = e->d_Xn32 + (uint64_t)b * d * 4ULL;
            void *a_rn1[4] = { &x_b, &p_anorm, &xn_b, &d };
            g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn1, NULL);
        }
        void *a_q[7] = { &p_qqs, &p_qsc, &e->d_Xn32, &p_qbias, &e->d_Q32, &d, &d };
        g->cuLaunchKernel(fn_mm, d / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_q, NULL);
        void *a_k[7] = { &p_kqs, &p_ksc, &e->d_Xn32, &p_kbias, &e->d_K32, &kv, &d };
        g->cuLaunchKernel(fn_mm, kv / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_k, NULL);
        void *a_v[7] = { &p_vqs, &p_vsc, &e->d_Xn32, &p_vbias, &e->d_V32, &kv, &d };
        g->cuLaunchKernel(fn_mm, kv / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_v, NULL);

        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr h2o_L = e->d_h2o + (uint64_t)L * 8192ULL * 4ULL;
        for (uint32_t b = 0; b < B; b++) {
            uint32_t rpos = rope_pos0 + b, kslot = kv_slot0 + b, slen = kslot + 1U;
            CUdeviceptr q_b = e->d_Q32 + (uint64_t)b * d * 4ULL;
            CUdeviceptr k_b = e->d_K32 + (uint64_t)b * kv * 4ULL;
            CUdeviceptr v_b = e->d_V32 + (uint64_t)b * kv * 4ULL;
            CUdeviceptr at_b = e->d_Att32 + (uint64_t)b * d * 4ULL;
            void *a_rp[12] = { &q_b, &k_b, &v_b, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &rpos, &kslot, &nq, &nkv, &hd };
            g->cuLaunchKernel(g->fn_rope_slot, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st_llm, a_rp, NULL);
            int do_h2o = (track_h2o == 2) || (track_h2o == 1 && ((kslot & 15U) == 15U));
            CUdeviceptr ml_ptr = do_h2o ? e->d_ml : 0ULL;
            void *a_at[10] = { &q_b, &kc_L, &vc_L, &at_b, &ml_ptr, &slen, &nkv, &gqa, &hd, &null_ptr };
            g->cuLaunchKernel(g->fn_attn_stream, nq, 1, 1, hd, 1, 1, 0, g->st_llm, a_at, NULL);
            if (do_h2o) {
                void *a_h2[8] = { &q_b, &kc_L, &e->d_ml, &h2o_L, &slen, &nkv, &gqa, &hd };
                g->cuLaunchKernel(g->fn_h2o_stream, (slen + 255U) / 256U, nq, 1, 256, 1, 1, 0, g->st_llm, a_h2, NULL);
            }
        }

        void *a_o[7] = { &p_oqs, &p_osc, &e->d_Att32, &null_ptr, &e->d_O32, &d, &d };
        g->cuLaunchKernel(fn_mm, d / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_o, NULL);
        void *a_r1[3] = { &e->d_X32, &e->d_O32, &dB };
        g->cuLaunchKernel(g->fn_add, (dB + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r1, NULL);

        for (uint32_t b = 0; b < B; b++) {
            CUdeviceptr x_b = e->d_X32 + (uint64_t)b * d * 4ULL;
            CUdeviceptr xn_b = e->d_Xn32 + (uint64_t)b * d * 4ULL;
            void *a_rn2[4] = { &x_b, &p_fnorm, &xn_b, &d };
            g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn2, NULL);
        }
        void *a_g[7] = { &p_gqs, &p_gsc, &e->d_Xn32, &null_ptr, &e->d_Gate32, &dff, &d };
        g->cuLaunchKernel(fn_mm, dff / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_g, NULL);
        void *a_u[7] = { &p_uqs, &p_usc, &e->d_Xn32, &null_ptr, &e->d_Up32, &dff, &d };
        g->cuLaunchKernel(fn_mm, dff / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_u, NULL);
        void *a_sg[3] = { &e->d_Gate32, &e->d_Up32, &dffB };
        g->cuLaunchKernel(g->fn_swiglu, (dffB + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_sg, NULL);
        void *a_dn[7] = { &p_dqs, &p_dsc, &e->d_Gate32, &null_ptr, &e->d_Down32, &d, &dff };
        g->cuLaunchKernel(fn_mm, d / div_m, 1, 1, blk_t, 1, 1, 0, g->st_llm, a_dn, NULL);
        void *a_r2[3] = { &e->d_X32, &e->d_Down32, &dB };
        g->cuLaunchKernel(g->fn_add, (dB + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r2, NULL);

        if (e->capture_l18 && L == e->sem_layer) {
            g->cuMemcpyDtoDAsync(e->d_x_l18, e->d_X32, (size_t)B * d * 4ULL, g->st_llm);
        }
    }

    if (want_last_logits) {
        CUdeviceptr x_last = e->d_X32 + (uint64_t)(B - 1U) * d * 4ULL;
        CUdeviceptr p_on = e->d_weights + e->off_outnorm;
        void *a_rnf[4] = { &x_last, &p_on, &e->d_Xn32, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rnf, NULL);
        uint32_t voc = Q7_VOCAB;
        CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
        void *a_lm[5] = { &p_lm, &e->d_Xn32, &e->d_logits, &voc, &d };
        g->cuLaunchKernel(g->fn_bf16, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_lm, NULL);
    }
}

/* Split-slot range prefill that also optionally copies Layer-18 hidden states into `h_l18_out[n_toks * 3584]`! */
static void qwen7_v3_prefill_range_split(
    GpuV3 *g, Qwen7V3 *e, const uint32_t *toks, uint32_t n_toks,
    uint32_t rope_pos0, uint32_t kv_slot0, int want_last_logits, int track_h2o, int use_tc,
    float *h_l18_out
) {
    e->capture_l18 = (h_l18_out != NULL);
    uint32_t i = 0U;
    if (use_tc) {
        while (i + 32U <= n_toks) {
            int wl = (want_last_logits && (i + 32U == n_toks));
            qwen7_v3_prefill_chunk(g, e, toks + i, 32U, rope_pos0 + i, kv_slot0 + i, wl, track_h2o, 1);
            if (h_l18_out) {
                g->cuStreamSynchronize(g->st_llm);
                g->cuMemcpyDtoH(h_l18_out + (size_t)i * Q7_D, e->d_x_l18, 32ULL * Q7_D * sizeof(float));
            }
            i += 32U;
        }
    }
    while (i + 8U <= n_toks) {
        int wl = (want_last_logits && (i + 8U == n_toks));
        qwen7_v3_prefill_chunk(g, e, toks + i, 8U, rope_pos0 + i, kv_slot0 + i, wl, track_h2o, 0);
        if (h_l18_out) {
            g->cuStreamSynchronize(g->st_llm);
            g->cuMemcpyDtoH(h_l18_out + (size_t)i * Q7_D, e->d_x_l18, 8ULL * Q7_D * sizeof(float));
        }
        i += 8U;
    }
    while (i < n_toks) {
        int wl = (want_last_logits && (i + 1U == n_toks));
        qwen7_v3_step_1tok(g, e, toks[i], rope_pos0 + i, kv_slot0 + i, 0U, wl, track_h2o);
        if (h_l18_out) {
            g->cuStreamSynchronize(g->st_llm);
            g->cuMemcpyDtoH(h_l18_out + (size_t)i * Q7_D, e->d_x_l18, (size_t)Q7_D * sizeof(float));
        }
        i++;
    }
    e->capture_l18 = 0;
}

#endif /* CATOS_QWEN7_V3_CORE_H */
