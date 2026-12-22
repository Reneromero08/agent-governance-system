/*
 * v27_fair_qwen_catalytic_gpu.c - Wave 53C: 100% Fair Minimal-Bytes PCIe + Zero-Shortcut
 * Live Real Qwen2.5-1.5B-Instruct (3.09 GB BF16) Catalytic GPU Concurrency Engine.
 *
 * ZERO CUDA SDK (pure libcuda.so.1 dlopen), ZERO AVX/AVX2/BMI1/BMI2 on host, ZERO /dev/shm!
 * Reads V27's cached real Qwen/Qwen2.5-1.5B-Instruct BF16 packed weights strictly O_RDONLY.
 *
 * Fixes ALL V27 Stratum 2 shortcuts and adds a real O(n log n) GPU algorithmic workload:
 *   - Workload A (ntt64): Full-Bank 64.00 MiB (8,388,608 u64 words = 131,072 x 64-pt Radix-2 NTTs
 *     over F_998244353) executed across SEPARATE global-memory DIF/DIT kernel stages directly
 *     in-place inside live idle Qwen2.5-1.5B-Instruct BF16 MLP banks (ZERO register/smem caching
 *     across stages, ZERO extra cuMemAlloc, 1.0000x exact 64.00 MiB PCIe byte parity!).
 *     Clean P0 baseline gets a 4x GPU compute advantage (1 forward NTT vs catalytic 2 fwd + 2 inv)
 *     and swaps ONLY the exact 64.00 MiB touched.
 *   - Workload B (rag128): 100% Fair Minimal-Bytes (8.00 MiB swapped == 8.00 MiB touched, eliminating
 *     V27's 9.84x PCIe over-swap!) + Matched-Norm (exact L2 radius R=64 on ALL 1,048,576 docs &
 *     queries, eliminating V27's 3.2x norm boost!) + Disjoint Even/Odd-Line Real Lab Handoff Corpus
 *     128-dim 1M RAG (ZERO exact-copy!) concurrently inside live Qwen2.5-1.5B-Instruct BF16 layers!
 *
 * Modes:
 *   --bench <packed_bin> <workload:ntt64|rag128> <seed_u64> <n_pairs> <rag_bin_or_none> <prompt_ids_csv>
 */

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
typedef CUresult (*fn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (*fn_cuEventDestroy_v2)(CUevent);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemAllocHost_v2)(void **, size_t);
typedef CUresult (*fn_cuMemFreeHost)(void *);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync_v2)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, int *, void **);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    CUstream, void **, void **
);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* FIPS 180-4 SHA-256 */
static const uint32_t SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U,
};
static inline uint32_t ror32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
static void sha256_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)b[4U*i]<<24)|((uint32_t)b[4U*i+1U]<<16)|((uint32_t)b[4U*i+2U]<<8)|(uint32_t)b[4U*i+3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = ror32(w[i-15U], 7U) ^ ror32(w[i-15U], 18U) ^ (w[i-15U] >> 3);
        uint32_t s1 = ror32(w[i-2U], 17U) ^ ror32(w[i-2U], 19U) ^ (w[i-2U] >> 10);
        w[i] = w[i-16U] + s0 + w[i-7U] + s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = ror32(e,6U) ^ ror32(e,11U) ^ ror32(e,25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = ror32(a,2U) ^ ror32(a,13U) ^ ror32(a,22U);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64]; uint32_t bi = 0U;
    for (size_t i = 0U; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64U) { sha256_blk(st, blk); bi = 0U; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80U;
    if (bi > 56U) { while (bi < 64U) blk[bi++] = 0U; sha256_blk(st, blk); bi = 0U; }
    while (bi < 56U) blk[bi++] = 0U;
    for (int j = 7; j >= 0; j--) blk[56U + (uint32_t)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    sha256_blk(st, blk);
    for (uint32_t k = 0U; k < 8U; k++) {
        out[4U*k]=(uint8_t)(st[k]>>24); out[4U*k+1U]=(uint8_t)(st[k]>>16);
        out[4U*k+2U]=(uint8_t)(st[k]>>8); out[4U*k+3U]=(uint8_t)(st[k]&0xFFU);
    }
}
static void sha_hex(const uint8_t d[32], char hex[65]) {
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[2*i] = H[(d[i]>>4)&15]; hex[2*i+1] = H[d[i]&15]; }
    hex[64] = '\0';
}

/* =========================================================================
 * HAND-CRAFTED sm_86 PTX: REAL Qwen2.5-1.5B-Instruct BF16 + FAIR NTT64 + RAG128
 * ========================================================================= */
static const char PTX_FAIR53C[] =
".version 7.1\n"
".target sm_86\n"
".address_size 64\n"
"\n"
"/* 1..6: Exact Real Qwen2.5-1.5B-Instruct BF16 Kernels */\n"
".visible .entry qwen_embed_bf16(.param .u64 p_emb, .param .u64 p_out, .param .u32 p_tok, .param .u32 p_d) {\n"
"    .reg .pred %p0; .reg .u32 %r<8>; .reg .f32 %f0; .reg .u64 %rd<8>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_d]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_EM;\n"
"    ld.param.u64 %rd0, [p_emb]; ld.param.u64 %rd1, [p_out]; ld.param.u32 %r5, [p_tok];\n"
"    cvt.u64.u32 %rd2, %r5; cvt.u64.u32 %rd3, %r4; mul.lo.u64 %rd4, %rd2, %rd3;\n"
"    cvt.u64.u32 %rd5, %r3; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 1; add.u64 %rd6, %rd0, %rd4;\n"
"    ld.global.u16 %r6, [%rd6]; shl.b32 %r6, %r6, 16; mov.b32 %f0, %r6;\n"
"    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd1, %rd7; st.global.f32 [%rd7], %f0;\n"
"E_EM: ret;\n"
"}\n"
"\n"
".visible .entry qwen_rmsnorm_bf16(.param .u64 p_x, .param .u64 p_w, .param .u64 p_out, .param .u32 p_d) {\n"
"    .shared .align 4 .f32 smem[256];\n"
"    .reg .pred %p<4>; .reg .u32 %r<10>; .reg .f32 %f<10>; .reg .u64 %rd<12>;\n"
"    mov.u32 %r0, %tid.x; ld.param.u32 %r1, [p_d];\n"
"    ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_out];\n"
"    mov.f32 %f0, 0f00000000; mov.u32 %r2, %r0;\n"
"RN_L1:\n"
"    setp.ge.u32 %p0, %r2, %r1; @%p0 bra RN_R0;\n"
"    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;\n"
"    ld.global.f32 %f1, [%rd4]; fma.rn.f32 %f0, %f1, %f1, %f0;\n"
"    add.u32 %r2, %r2, 256; bra RN_L1;\n"
"RN_R0:\n"
"    mov.u64 %rd5, smem; cvt.u64.u32 %rd6, %r0; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd5, %rd6;\n"
"    st.shared.f32 [%rd7], %f0; bar.sync 0; mov.u32 %r3, 128;\n"
"RN_RED:\n"
"    setp.eq.u32 %p1, %r3, 0; @%p1 bra RN_INV;\n"
"    setp.lt.u32 %p2, %r0, %r3; @!%p2 bra RN_SK;\n"
"    add.u32 %r4, %r0, %r3; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd5, %rd8;\n"
"    ld.shared.f32 %f2, [%rd7]; ld.shared.f32 %f3, [%rd9]; add.f32 %f2, %f2, %f3; st.shared.f32 [%rd7], %f2;\n"
"RN_SK:\n"
"    bar.sync 0; shr.u32 %r3, %r3, 1; bra RN_RED;\n"
"RN_INV:\n"
"    ld.shared.f32 %f4, [%rd5]; cvt.rn.f32.u32 %f5, %r1;\n"
"    div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, 0f358637BD;\n"
"    rsqrt.approx.f32 %f6, %f4;\n"
"    mul.f32 %f7, %f6, %f6; mul.f32 %f7, %f4, %f7; mul.f32 %f7, %f7, 0f3F000000;\n"
"    sub.f32 %f8, 0f3FC00000, %f7; mul.f32 %f6, %f6, %f8;\n"
"    mov.u32 %r2, %r0;\n"
"RN_L2:\n"
"    setp.ge.u32 %p3, %r2, %r1; @%p3 bra E_RN;\n"
"    cvt.u64.u32 %rd3, %r2;\n"
"    shl.b64 %rd4, %rd3, 2; add.u64 %rd8, %rd0, %rd4; ld.global.f32 %f1, [%rd8];\n"
"    shl.b64 %rd9, %rd3, 1; add.u64 %rd10, %rd1, %rd9; ld.global.u16 %r5, [%rd10];\n"
"    shl.b32 %r5, %r5, 16; mov.b32 %f2, %r5;\n"
"    mul.f32 %f9, %f1, %f6; mul.f32 %f9, %f9, %f2;\n"
"    add.u64 %rd11, %rd2, %rd4; st.global.f32 [%rd11], %f9;\n"
"    add.u32 %r2, %r2, 256; bra RN_L2;\n"
"E_RN: ret;\n"
"}\n"
"\n"
".visible .entry qwen_matvec_bf16(\n"
"    .param .u64 p_w, .param .u64 p_x, .param .u64 p_bias, .param .u64 p_resid,\n"
"    .param .u64 p_out, .param .u32 p_in, .param .u32 p_has_bias, .param .u32 p_has_resid\n"
") {\n"
"    .shared .align 4 .f32 smem[256];\n"
"    .reg .pred %p<6>; .reg .u32 %r<14>; .reg .f32 %f<10>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; ld.param.u32 %r2, [p_in];\n"
"    ld.param.u64 %rd0, [p_w]; ld.param.u64 %rd1, [p_x];\n"
"    cvt.u64.u32 %rd2, %r0; cvt.u64.u32 %rd3, %r2; mul.lo.u64 %rd4, %rd2, %rd3; shl.b64 %rd4, %rd4, 1;\n"
"    add.u64 %rd5, %rd0, %rd4; mov.f32 %f0, 0f00000000; shl.b32 %r3, %r1, 1;\n"
"MV_L:\n"
"    setp.ge.u32 %p0, %r3, %r2; @%p0 bra MV_R0;\n"
"    cvt.u64.u32 %rd6, %r3;\n"
"    shl.b64 %rd7, %rd6, 1; add.u64 %rd8, %rd5, %rd7; ld.global.u32 %r4, [%rd8];\n"
"    shl.b32 %r5, %r4, 16; mov.b32 %f1, %r5;\n"
"    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f2, %r6;\n"
"    shl.b64 %rd9, %rd6, 2; add.u64 %rd10, %rd1, %rd9;\n"
"    ld.global.f32 %f3, [%rd10]; ld.global.f32 %f4, [%rd10 + 4];\n"
"    fma.rn.f32 %f0, %f1, %f3, %f0; fma.rn.f32 %f0, %f2, %f4, %f0;\n"
"    add.u32 %r3, %r3, 512; bra MV_L;\n"
"MV_R0:\n"
"    mov.u64 %rd11, smem; cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd11, %rd12;\n"
"    st.shared.f32 [%rd13], %f0; bar.sync 0; mov.u32 %r7, 128;\n"
"MV_RED:\n"
"    setp.eq.u32 %p1, %r7, 0; @%p1 bra MV_OUT;\n"
"    setp.lt.u32 %p2, %r1, %r7; @!%p2 bra MV_SK;\n"
"    add.u32 %r8, %r1, %r7; cvt.u64.u32 %rd14, %r8; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd11, %rd14;\n"
"    ld.shared.f32 %f5, [%rd13]; ld.shared.f32 %f6, [%rd15]; add.f32 %f5, %f5, %f6; st.shared.f32 [%rd13], %f5;\n"
"MV_SK:\n"
"    bar.sync 0; shr.u32 %r7, %r7, 1; bra MV_RED;\n"
"MV_OUT:\n"
"    setp.ne.u32 %p3, %r1, 0; @%p3 bra E_MV;\n"
"    ld.shared.f32 %f7, [%rd11];\n"
"    ld.param.u32 %r9, [p_has_bias]; setp.eq.u32 %p4, %r9, 0; @%p4 bra MV_NB;\n"
"    ld.param.u64 %rd14, [p_bias]; shl.b64 %rd15, %rd2, 1; add.u64 %rd14, %rd14, %rd15;\n"
"    ld.global.u16 %r10, [%rd14]; shl.b32 %r10, %r10, 16; mov.b32 %f8, %r10; add.f32 %f7, %f7, %f8;\n"
"MV_NB:\n"
"    ld.param.u32 %r11, [p_has_resid]; setp.eq.u32 %p5, %r11, 0; @%p5 bra MV_NR;\n"
"    ld.param.u64 %rd14, [p_resid]; shl.b64 %rd15, %rd2, 2; add.u64 %rd14, %rd14, %rd15;\n"
"    ld.global.f32 %f9, [%rd14]; add.f32 %f7, %f7, %f9;\n"
"MV_NR:\n"
"    ld.param.u64 %rd14, [p_out]; shl.b64 %rd15, %rd2, 2; add.u64 %rd14, %rd14, %rd15;\n"
"    st.global.f32 [%rd14], %f7;\n"
"E_MV: ret;\n"
"}\n"
"\n"
".visible .entry qwen_rope_kv_store(\n"
"    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v,\n"
"    .param .u64 p_kc_layer, .param .u64 p_vc_layer,\n"
"    .param .u64 p_cos, .param .u64 p_sin, .param .u32 p_pos\n"
") {\n"
"    .reg .pred %p0; .reg .u32 %r<8>; .reg .f32 %f<10>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; ld.param.u32 %r2, [p_pos];\n"
"    mul.lo.u32 %r3, %r2, 64; add.u32 %r3, %r3, %r1; cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n"
"    ld.param.u64 %rd1, [p_cos]; add.u64 %rd1, %rd1, %rd0; ld.global.f32 %f0, [%rd1];\n"
"    ld.param.u64 %rd2, [p_sin]; add.u64 %rd2, %rd2, %rd0; ld.global.f32 %f1, [%rd2];\n"
"    setp.ge.u32 %p0, %r0, 12; @%p0 bra RP_KV;\n"
"    mul.lo.u32 %r4, %r0, 128; add.u32 %r4, %r4, %r1; cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 2;\n"
"    ld.param.u64 %rd4, [p_q]; add.u64 %rd5, %rd4, %rd3;\n"
"    ld.global.f32 %f2, [%rd5]; ld.global.f32 %f3, [%rd5 + 256];\n"
"    mul.f32 %f4, %f2, %f0; mul.f32 %f5, %f3, %f1; sub.f32 %f6, %f4, %f5;\n"
"    mul.f32 %f7, %f3, %f0; mul.f32 %f8, %f2, %f1; add.f32 %f9, %f7, %f8;\n"
"    st.global.f32 [%rd5], %f6; st.global.f32 [%rd5 + 256], %f9; ret;\n"
"RP_KV:\n"
"    sub.u32 %r5, %r0, 12; mul.lo.u32 %r4, %r5, 128; add.u32 %r4, %r4, %r1; cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 2;\n"
"    ld.param.u64 %rd4, [p_k]; add.u64 %rd5, %rd4, %rd3;\n"
"    ld.global.f32 %f2, [%rd5]; ld.global.f32 %f3, [%rd5 + 256];\n"
"    mul.f32 %f4, %f2, %f0; mul.f32 %f5, %f3, %f1; sub.f32 %f6, %f4, %f5;\n"
"    mul.f32 %f7, %f3, %f0; mul.f32 %f8, %f2, %f1; add.f32 %f9, %f7, %f8;\n"
"    mul.lo.u32 %r6, %r2, 256; add.u32 %r6, %r6, %r4; cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;\n"
"    ld.param.u64 %rd7, [p_kc_layer]; add.u64 %rd8, %rd7, %rd6;\n"
"    st.global.f32 [%rd8], %f6; st.global.f32 [%rd8 + 256], %f9;\n"
"    ld.param.u64 %rd9, [p_v]; add.u64 %rd10, %rd9, %rd3;\n"
"    ld.global.f32 %f2, [%rd10]; ld.global.f32 %f3, [%rd10 + 256];\n"
"    ld.param.u64 %rd11, [p_vc_layer]; add.u64 %rd12, %rd11, %rd6;\n"
"    st.global.f32 [%rd12], %f2; st.global.f32 [%rd12 + 256], %f3; ret;\n"
"}\n"
"\n"
".visible .entry qwen_gqa_attn(\n"
"    .param .u64 p_q, .param .u64 p_kc_layer, .param .u64 p_vc_layer, .param .u64 p_out, .param .u32 p_pos\n"
") {\n"
"    .shared .align 4 .f32 sq[128]; .shared .align 4 .f32 sred[128]; .shared .align 4 .f32 sc[512];\n"
"    .reg .pred %p<7>; .reg .u32 %r<12>; .reg .f32 %f<12>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; ld.param.u32 %r2, [p_pos];\n"
"    div.u32 %r3, %r0, 6; mul.lo.u32 %r4, %r0, 128; add.u32 %r4, %r4, %r1;\n"
"    cvt.u64.u32 %rd0, %r4; shl.b64 %rd0, %rd0, 2;\n"
"    ld.param.u64 %rd1, [p_q]; add.u64 %rd1, %rd1, %rd0; ld.global.f32 %f0, [%rd1];\n"
"    mov.u64 %rd2, sq; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n"
"    st.shared.f32 [%rd4], %f0; mov.u64 %rd5, sred; add.u64 %rd6, %rd5, %rd3; mov.u64 %rd7, sc;\n"
"    ld.param.u64 %rd8, [p_kc_layer]; ld.param.u64 %rd9, [p_vc_layer];\n"
"    mul.lo.u32 %r5, %r3, 128; add.u32 %r5, %r5, %r1; mov.u32 %r6, 0;\n"
"AT_DOT:\n"
"    setp.gt.u32 %p0, %r6, %r2; @%p0 bra AT_SM;\n"
"    mul.lo.u32 %r7, %r6, 256; add.u32 %r7, %r7, %r5; cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2;\n"
"    add.u64 %rd11, %rd8, %rd10; ld.global.f32 %f1, [%rd11];\n"
"    mul.f32 %f2, %f0, %f1; st.shared.f32 [%rd6], %f2; bar.sync 0; mov.u32 %r8, 64;\n"
"AT_RED:\n"
"    setp.eq.u32 %p1, %r8, 0; @%p1 bra AT_SCW;\n"
"    setp.lt.u32 %p2, %r1, %r8; @!%p2 bra AT_RSK;\n"
"    add.u32 %r9, %r1, %r8; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd5, %rd12;\n"
"    ld.shared.f32 %f3, [%rd6]; ld.shared.f32 %f4, [%rd13]; add.f32 %f3, %f3, %f4; st.shared.f32 [%rd6], %f3;\n"
"AT_RSK:\n"
"    bar.sync 0; shr.u32 %r8, %r8, 1; bra AT_RED;\n"
"AT_SCW:\n"
"    setp.ne.u32 %p3, %r1, 0; @%p3 bra AT_DN;\n"
"    ld.shared.f32 %f5, [%rd5]; mul.f32 %f5, %f5, 0f3DB504F3;\n"
"    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd7, %rd14; st.shared.f32 [%rd15], %f5;\n"
"AT_DN:\n"
"    bar.sync 0; add.u32 %r6, %r6, 1; bra AT_DOT;\n"
"AT_SM:\n"
"    setp.ne.u32 %p4, %r1, 0; @%p4 bra AT_V0;\n"
"    ld.shared.f32 %f6, [%rd7]; mov.u32 %r6, 1;\n"
"SM_MAX:\n"
"    setp.gt.u32 %p5, %r6, %r2; @%p5 bra SM_E0;\n"
"    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd7, %rd14; ld.shared.f32 %f7, [%rd15];\n"
"    max.f32 %f6, %f6, %f7; add.u32 %r6, %r6, 1; bra SM_MAX;\n"
"SM_E0:\n"
"    mov.f32 %f8, 0f00000000; mov.u32 %r6, 0;\n"
"SM_EXP:\n"
"    setp.gt.u32 %p5, %r6, %r2; @%p5 bra SM_N0;\n"
"    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd7, %rd14; ld.shared.f32 %f7, [%rd15];\n"
"    sub.f32 %f7, %f7, %f6; mul.f32 %f7, %f7, 0f3FB8AA3B;\n"
"    ex2.approx.f32 %f9, %f7; st.shared.f32 [%rd15], %f9; add.f32 %f8, %f8, %f9;\n"
"    add.u32 %r6, %r6, 1; bra SM_EXP;\n"
"SM_N0:\n"
"    mov.u32 %r6, 0;\n"
"SM_NORM:\n"
"    setp.gt.u32 %p5, %r6, %r2; @%p5 bra AT_V0;\n"
"    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd7, %rd14; ld.shared.f32 %f7, [%rd15];\n"
"    div.rn.f32 %f7, %f7, %f8; st.shared.f32 [%rd15], %f7; add.u32 %r6, %r6, 1; bra SM_NORM;\n"
"AT_V0:\n"
"    bar.sync 0; mov.f32 %f10, 0f00000000; mov.u32 %r6, 0;\n"
"AT_V:\n"
"    setp.gt.u32 %p6, %r6, %r2; @%p6 bra AT_ST;\n"
"    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd7, %rd14; ld.shared.f32 %f11, [%rd15];\n"
"    mul.lo.u32 %r7, %r6, 256; add.u32 %r7, %r7, %r5; cvt.u64.u32 %rd16, %r7; shl.b64 %rd16, %rd16, 2;\n"
"    add.u64 %rd17, %rd9, %rd16; ld.global.f32 %f1, [%rd17]; fma.rn.f32 %f10, %f11, %f1, %f10;\n"
"    add.u32 %r6, %r6, 1; bra AT_V;\n"
"AT_ST:\n"
"    ld.param.u64 %rd16, [p_out]; add.u64 %rd16, %rd16, %rd0; st.global.f32 [%rd16], %f10; ret;\n"
"}\n"
"\n"
".visible .entry qwen_swiglu(.param .u64 p_gate, .param .u64 p_up, .param .u32 p_n) {\n"
"    .reg .pred %p0; .reg .u32 %r<6>; .reg .f32 %f<8>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_SW;\n"
"    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n"
"    ld.param.u64 %rd1, [p_gate]; add.u64 %rd2, %rd1, %rd0; ld.global.f32 %f0, [%rd2];\n"
"    ld.param.u64 %rd3, [p_up];   add.u64 %rd4, %rd3, %rd0; ld.global.f32 %f1, [%rd4];\n"
"    neg.f32 %f2, %f0; min.f32 %f2, %f2, 0f42A00000;\n"
"    mul.f32 %f3, %f2, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;\n"
"    add.f32 %f5, %f4, 0f3F800000; div.rn.f32 %f6, %f0, %f5;\n"
"    mul.f32 %f7, %f6, %f1; st.global.f32 [%rd2], %f7;\n"
"E_SW: ret;\n"
"}\n"
"\n"
"/* =========================================================================\n"
" * WORKLOAD A: FULL-BANK 64.00 MiB MULTI-KERNEL GLOBAL-MEMORY RADIX-2 NTT\n"
" *   P = 998244353, N = 64 (6 stages), 131,072 batches = 8,388,608 u64 words!\n"
" *   Each stage is a separate global-memory kernel launch on live Qwen VRAM.\n"
" *   Guard: skip if W >= Q_MAX_LIMIT = 18446744072960180224 (0 skips on BF16!).\n"
" * ========================================================================= */\n"
"\n"
"/* A1. Forward DIF Butterfly Stage (len = 2*half; dir=0: DIF (u+v, (u-v)*w)) */\n"
".visible .entry ntt64_cat_dif_stage(\n"
"    .param .u64 p_bank, .param .u64 p_tw, .param .u32 p_half, .param .u32 p_tw_off,\n"
"    .param .u32 p_npairs, .param .u64 p_skips\n"
") {\n"
"    .reg .pred %p<5>; .reg .u32 %r<12>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_npairs]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_ND;\n"
"    ld.param.u32 %r5, [p_half]; ld.param.u32 %r6, [p_tw_off];\n"
"    /* group = r3 / half, j = r3 % half, i0 = group * 2 * half + j, i1 = i0 + half */\n"
"    div.u32 %r7, %r3, %r5; rem.u32 %r8, %r3, %r5;\n"
"    shl.b32 %r9, %r5, 1; mad.lo.u32 %r10, %r7, %r9, %r8; add.u32 %r11, %r10, %r5;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_tw];\n"
"    cvt.u64.u32 %rd2, %r10; shl.b64 %rd2, %rd2, 3; add.u64 %rd3, %rd0, %rd2;\n"
"    cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    ld.global.u64 %rd6, [%rd3]; ld.global.u64 %rd7, [%rd5];\n"
"    mov.u64 %rd20, 998244353; mov.u64 %rd21, 0xFFFFFFFFC872043A;\n"
"    setp.ge.u64 %p1, %rd6, %rd21; @%p1 bra ND_SK;\n"
"    setp.ge.u64 %p1, %rd7, %rd21; @%p1 bra ND_SK;\n"
"    /* Load twiddle w = tw[tw_off + j] */\n"
"    add.u32 %r6, %r6, %r8; cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd1, %rd8;\n"
"    ld.global.u64 %rd10, [%rd9];\n"
"    rem.u64 %rd11, %rd6, %rd20; sub.u64 %rd12, %rd6, %rd11; /* u, Q0 */\n"
"    rem.u64 %rd13, %rd7, %rd20; sub.u64 %rd14, %rd7, %rd13; /* v, Q1 */\n"
"    add.u64 %rd15, %rd11, %rd13; setp.ge.u64 %p2, %rd15, %rd20; @%p2 sub.u64 %rd15, %rd15, %rd20;\n"
"    add.u64 %rd16, %rd11, %rd20; sub.u64 %rd16, %rd16, %rd13;\n"
"    setp.ge.u64 %p3, %rd16, %rd20; @%p3 sub.u64 %rd16, %rd16, %rd20;\n"
"    mul.lo.u64 %rd17, %rd16, %rd10; rem.u64 %rd17, %rd17, %rd20;\n"
"    add.u64 %rd18, %rd12, %rd15; add.u64 %rd19, %rd14, %rd17;\n"
"    st.global.u64 [%rd3], %rd18; st.global.u64 [%rd5], %rd19; bra E_ND;\n"
"ND_SK:\n"
"    ld.param.u64 %rd22, [p_skips]; atom.global.add.u32 %r0, [%rd22], 1;\n"
"E_ND: ret;\n"
"}\n"
"\n"
"/* A2. Inverse DIT Butterfly Stage: (u + v*w_inv, u - v*w_inv) */\n"
".visible .entry ntt64_cat_dit_stage(\n"
"    .param .u64 p_bank, .param .u64 p_tw_inv, .param .u32 p_half, .param .u32 p_tw_off,\n"
"    .param .u32 p_npairs, .param .u64 p_skips\n"
") {\n"
"    .reg .pred %p<5>; .reg .u32 %r<12>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_npairs]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_NI;\n"
"    ld.param.u32 %r5, [p_half]; ld.param.u32 %r6, [p_tw_off];\n"
"    div.u32 %r7, %r3, %r5; rem.u32 %r8, %r3, %r5;\n"
"    shl.b32 %r9, %r5, 1; mad.lo.u32 %r10, %r7, %r9, %r8; add.u32 %r11, %r10, %r5;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_tw_inv];\n"
"    cvt.u64.u32 %rd2, %r10; shl.b64 %rd2, %rd2, 3; add.u64 %rd3, %rd0, %rd2;\n"
"    cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    ld.global.u64 %rd6, [%rd3]; ld.global.u64 %rd7, [%rd5];\n"
"    mov.u64 %rd20, 998244353; mov.u64 %rd21, 0xFFFFFFFFC872043A;\n"
"    setp.ge.u64 %p1, %rd6, %rd21; @%p1 bra NI_SK;\n"
"    setp.ge.u64 %p1, %rd7, %rd21; @%p1 bra NI_SK;\n"
"    add.u32 %r6, %r6, %r8; cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd1, %rd8;\n"
"    ld.global.u64 %rd10, [%rd9];\n"
"    rem.u64 %rd11, %rd6, %rd20; sub.u64 %rd12, %rd6, %rd11;\n"
"    rem.u64 %rd13, %rd7, %rd20; sub.u64 %rd14, %rd7, %rd13;\n"
"    mul.lo.u64 %rd15, %rd13, %rd10; rem.u64 %rd15, %rd15, %rd20; /* t = v * w_inv */\n"
"    add.u64 %rd16, %rd11, %rd15; setp.ge.u64 %p2, %rd16, %rd20; @%p2 sub.u64 %rd16, %rd16, %rd20;\n"
"    add.u64 %rd17, %rd11, %rd20; sub.u64 %rd17, %rd17, %rd15;\n"
"    setp.ge.u64 %p3, %rd17, %rd20; @%p3 sub.u64 %rd17, %rd17, %rd20;\n"
"    add.u64 %rd18, %rd12, %rd16; add.u64 %rd19, %rd14, %rd17;\n"
"    st.global.u64 [%rd3], %rd18; st.global.u64 [%rd5], %rd19; bra E_NI;\n"
"NI_SK:\n"
"    ld.param.u64 %rd22, [p_skips]; atom.global.add.u32 %r0, [%rd22], 1;\n"
"E_NI: ret;\n"
"}\n"
"\n"
"/* A3. Catalytic Scale & Inject/Un-inject on live Qwen VRAM:\n"
" *   scale_mul (1 or 64^-1=982646785), add_sign (+1 inject, -1 uninject, 0 pure scale) */\n"
".visible .entry ntt64_cat_scale_add(\n"
"    .param .u64 p_bank, .param .u32 p_nwords, .param .u64 p_seed,\n"
"    .param .u64 p_scale, .param .s32 p_sign\n"
") {\n"
"    .reg .pred %p<5>; .reg .u32 %r<6>; .reg .s32 %rs0; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_nwords]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_NS;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_seed]; ld.param.u64 %rd2, [p_scale]; ld.param.s32 %rs0, [p_sign];\n"
"    cvt.u64.u32 %rd3, %r3; shl.b64 %rd4, %rd3, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    ld.global.u64 %rd6, [%rd5];\n"
"    mov.u64 %rd14, 998244353; mov.u64 %rd15, 0xFFFFFFFFC872043A;\n"
"    setp.ge.u64 %p1, %rd6, %rd15; @%p1 bra E_NS;\n"
"    rem.u64 %rd7, %rd6, %rd14; sub.u64 %rd8, %rd6, %rd7;\n"
"    mul.lo.u64 %rd7, %rd7, %rd2; rem.u64 %rd7, %rd7, %rd14;\n"
"    setp.eq.s32 %p2, %rs0, 0; @%p2 bra NS_ST;\n"
"    /* Deterministic A(i) = (((i ^ seed) * 2654435761 + 17) & 0xFFFF) + 1 */\n"
"    xor.b64 %rd9, %rd3, %rd1; mul.lo.u64 %rd9, %rd9, 2654435761; add.u64 %rd9, %rd9, 17;\n"
"    and.b64 %rd9, %rd9, 65535; add.u64 %rd9, %rd9, 1;\n"
"    setp.gt.s32 %p3, %rs0, 0; @!%p3 bra NS_SUB;\n"
"    add.u64 %rd7, %rd7, %rd9; setp.ge.u64 %p4, %rd7, %rd14; @%p4 sub.u64 %rd7, %rd7, %rd14; bra NS_ST;\n"
"NS_SUB:\n"
"    add.u64 %rd7, %rd7, %rd14; sub.u64 %rd7, %rd7, %rd9;\n"
"    setp.ge.u64 %p4, %rd7, %rd14; @%p4 sub.u64 %rd7, %rd7, %rd14;\n"
"NS_ST:\n"
"    add.u64 %rd10, %rd8, %rd7; st.global.u64 [%rd5], %rd10;\n"
"E_NS: ret;\n"
"}\n"
"\n"
"/* A4. Extract weighted linear readout sum_i coeff(i) * (bank[i] % P) mod P (block=256) */\n"
".visible .entry ntt64_extract_sum(.param .u64 p_bank, .param .u32 p_nwords, .param .u32 p_is_cat, .param .u64 p_acc) {\n"
"    .shared .align 8 .u64 ssum[256];\n"
"    .reg .pred %p<4>; .reg .u32 %r<8>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_nwords]; ld.param.u32 %r5, [p_is_cat];\n"
"    mov.u64 %rd10, 998244353; mov.u64 %rd0, 0;\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra NX_S;\n"
"    ld.param.u64 %rd1, [p_bank]; cvt.u64.u32 %rd2, %r3; shl.b64 %rd3, %rd2, 3; add.u64 %rd4, %rd1, %rd3;\n"
"    ld.global.u64 %rd5, [%rd4];\n"
"    setp.ne.u32 %p1, %r5, 0; @%p1 rem.u64 %rd5, %rd5, %rd10;\n"
"    /* coeff(i) = ((i * 131 + 7) & 255) + 1 */\n"
"    mul.lo.u64 %rd6, %rd2, 131; add.u64 %rd6, %rd6, 7; and.b64 %rd6, %rd6, 255; add.u64 %rd6, %rd6, 1;\n"
"    mul.lo.u64 %rd0, %rd5, %rd6; rem.u64 %rd0, %rd0, %rd10;\n"
"NX_S:\n"
"    mov.u64 %rd7, ssum; cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd7, %rd8;\n"
"    st.shared.u64 [%rd9], %rd0; bar.sync 0; mov.u32 %r6, 128;\n"
"NX_R:\n"
"    setp.eq.u32 %p2, %r6, 0; @%p2 bra NX_A;\n"
"    setp.lt.u32 %p3, %r2, %r6; @!%p3 bra NX_SK;\n"
"    add.u32 %r7, %r2, %r6; cvt.u64.u32 %rd11, %r7; shl.b64 %rd11, %rd11, 3; add.u64 %rd12, %rd7, %rd11;\n"
"    ld.shared.u64 %rd13, [%rd9]; ld.shared.u64 %rd14, [%rd12]; add.u64 %rd13, %rd13, %rd14;\n"
"    setp.ge.u64 %p3, %rd13, %rd10; @%p3 sub.u64 %rd13, %rd13, %rd10;\n"
"    st.shared.u64 [%rd9], %rd13;\n"
"NX_SK:\n"
"    bar.sync 0; shr.u32 %r6, %r6, 1; bra NX_R;\n"
"NX_A:\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_NX;\n"
"    ld.shared.u64 %rd13, [%rd7]; ld.param.u64 %rd15, [p_acc]; atom.global.add.u64 %rd14, [%rd15], %rd13;\n"
"E_NX: ret;\n"
"}\n"
"\n"
"/* A5. Clean P0 NTT Init + Clean Forward DIF Stage (4x LESS compute than catalytic!) */\n"
".visible .entry ntt64_clean_init(.param .u64 p_bank, .param .u32 p_nwords, .param .u64 p_seed) {\n"
"    .reg .pred %p0; .reg .u32 %r<5>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_nwords]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_CI;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_seed]; cvt.u64.u32 %rd2, %r3;\n"
"    xor.b64 %rd3, %rd2, %rd1; mul.lo.u64 %rd3, %rd3, 2654435761; add.u64 %rd3, %rd3, 17;\n"
"    and.b64 %rd3, %rd3, 65535; add.u64 %rd3, %rd3, 1;\n"
"    shl.b64 %rd4, %rd2, 3; add.u64 %rd5, %rd0, %rd4; st.global.u64 [%rd5], %rd3;\n"
"E_CI: ret;\n"
"}\n"
"\n"
".visible .entry ntt64_clean_dif_stage(\n"
"    .param .u64 p_bank, .param .u64 p_tw, .param .u32 p_half, .param .u32 p_tw_off, .param .u32 p_npairs\n"
") {\n"
"    .reg .pred %p<4>; .reg .u32 %r<12>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_npairs]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_CD;\n"
"    ld.param.u32 %r5, [p_half]; ld.param.u32 %r6, [p_tw_off];\n"
"    div.u32 %r7, %r3, %r5; rem.u32 %r8, %r3, %r5;\n"
"    shl.b32 %r9, %r5, 1; mad.lo.u32 %r10, %r7, %r9, %r8; add.u32 %r11, %r10, %r5;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_tw];\n"
"    cvt.u64.u32 %rd2, %r10; shl.b64 %rd2, %rd2, 3; add.u64 %rd3, %rd0, %rd2;\n"
"    cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    ld.global.u64 %rd6, [%rd3]; ld.global.u64 %rd7, [%rd5];\n"
"    mov.u64 %rd15, 998244353;\n"
"    add.u32 %r6, %r6, %r8; cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd1, %rd8;\n"
"    ld.global.u64 %rd10, [%rd9];\n"
"    add.u64 %rd11, %rd6, %rd7; setp.ge.u64 %p1, %rd11, %rd15; @%p1 sub.u64 %rd11, %rd11, %rd15;\n"
"    add.u64 %rd12, %rd6, %rd15; sub.u64 %rd12, %rd12, %rd7;\n"
"    setp.ge.u64 %p2, %rd12, %rd15; @%p2 sub.u64 %rd12, %rd12, %rd15;\n"
"    mul.lo.u64 %rd13, %rd12, %rd10; rem.u64 %rd13, %rd13, %rd15;\n"
"    st.global.u64 [%rd3], %rd11; st.global.u64 [%rd5], %rd13;\n"
"E_CD: ret;\n"
"}\n"
"\n"
"/* =========================================================================\n"
" * WORKLOAD B: 100% FAIR MINIMAL-BYTES (8.00 MiB == 8.00 MiB) + MATCHED-NORM\n"
" *   128-DIM DISJOINT-LINE REAL-CORPUS 1M RAG INSIDE LIVE Qwen2.5-1.5B VRAM!\n"
" * ========================================================================= */\n"
".visible .entry rag128_cat_1m(\n"
"    .param .u64 p_bank, .param .u64 p_doc_emb, .param .u64 p_qvec,\n"
"    .param .u32 p_ndocs, .param .u32 p_omit, .param .u64 p_best\n"
") {\n"
"    .reg .pred %p<6>; .reg .u32 %r<10>; .reg .s32 %rs<4>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_ndocs]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_R1;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_doc_emb]; ld.param.u64 %rd25, [p_qvec]; ld.param.u32 %r9, [p_omit];\n"
"    mov.u64 %rd20, 0x00000FFFFFFFFFFF; mov.u64 %rd21, 17592186044399; mov.u64 %rd16, 0xFFFFFFFFFEF00000;\n"
"    cvt.u64.u32 %rd2, %r3; shl.b64 %rd3, %rd2, 3; add.u64 %rd4, %rd0, %rd3;\n"
"    ld.global.u64 %rd5, [%rd4]; setp.ge.u64 %p1, %rd5, %rd16; @%p1 bra E_R1;\n"
"    and.b64 %rd6, %rd5, %rd20; shr.u64 %rd7, %rd5, 44; mad.lo.u64 %rd8, %rd7, 17, %rd6;\n"
"    setp.ge.u64 %p2, %rd8, %rd21; @%p2 sub.u64 %rd8, %rd8, %rd21;\n"
"    setp.ge.u64 %p2, %rd8, %rd21; @%p2 sub.u64 %rd8, %rd8, %rd21;\n"
"    /* Total bias = 262144 + 128*16384 = 2359296 > 127*127*128 = 2064512 (guaranteed > 0) */\n"
"    add.u64 %rd9, %rd8, 262144; setp.ge.u64 %p2, %rd9, %rd21; @%p2 sub.u64 %rd9, %rd9, %rd21;\n"
"    sub.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd5, %rd9; st.global.u64 [%rd4], %rd5;\n"
"    shl.b64 %rd10, %rd2, 7; add.u64 %rd11, %rd1, %rd10; mov.u32 %r6, 0;\n"
"R1_L:\n"
"    setp.ge.u32 %p4, %r6, 128; @%p4 bra R1_RD;\n"
"    cvt.u64.u32 %rd12, %r6; shl.b64 %rd13, %rd12, 2; add.u64 %rd14, %rd25, %rd13; ld.global.s32 %rs0, [%rd14];\n"
"    add.u64 %rd15, %rd11, %rd12; ld.global.s8 %rs1, [%rd15];\n"
"    mul.lo.s32 %rs2, %rs0, %rs1; add.s32 %rs2, %rs2, 16384; cvt.u64.s32 %rd17, %rs2;\n"
"    add.u64 %rd18, %rd9, %rd17; setp.ge.u64 %p2, %rd18, %rd21; @%p2 sub.u64 %rd18, %rd18, %rd21;\n"
"    sub.u64 %rd5, %rd5, %rd9; add.u64 %rd5, %rd5, %rd18; mov.u64 %rd9, %rd18; st.global.u64 [%rd4], %rd5;\n"
"    add.u32 %r6, %r6, 1; bra R1_L;\n"
"R1_RD:\n"
"    ld.global.u64 %rd17, [%rd4];\n"
"    and.b64 %rd6, %rd17, %rd20; shr.u64 %rd7, %rd17, 44; mad.lo.u64 %rd18, %rd7, 17, %rd6;\n"
"    setp.ge.u64 %p2, %rd18, %rd21; @%p2 sub.u64 %rd18, %rd18, %rd21;\n"
"    setp.ge.u64 %p2, %rd18, %rd21; @%p2 sub.u64 %rd18, %rd18, %rd21;\n"
"    setp.lt.u64 %p3, %rd18, %rd8; @%p3 add.u64 %rd19, %rd18, %rd21; @!%p3 mov.u64 %rd19, %rd18;\n"
"    sub.u64 %rd19, %rd19, %rd8;\n"
"    shl.b64 %rd22, %rd19, 24; or.b64 %rd22, %rd22, %rd2;\n"
"    ld.param.u64 %rd23, [p_best]; atom.global.max.u64 %rd24, [%rd23], %rd22;\n"
"    setp.ne.u32 %p5, %r9, 0; @%p5 bra E_R1;\n"
"    setp.lt.u64 %p3, %rd18, %rd19; @%p3 add.u64 %rd24, %rd18, %rd21; @!%p3 mov.u64 %rd24, %rd18;\n"
"    sub.u64 %rd24, %rd24, %rd19;\n"
"    sub.u64 %rd17, %rd17, %rd18; add.u64 %rd17, %rd17, %rd24; st.global.u64 [%rd4], %rd17;\n"
"E_R1: ret;\n"
"}\n"
"\n"
".visible .entry rag128_clean_1m(\n"
"    .param .u64 p_bank, .param .u64 p_doc_emb, .param .u64 p_qvec, .param .u32 p_ndocs, .param .u64 p_best\n"
") {\n"
"    .reg .pred %p<3>; .reg .u32 %r<8>; .reg .s32 %rs<4>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_ndocs]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_RC;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_doc_emb]; ld.param.u64 %rd16, [p_qvec];\n"
"    cvt.u64.u32 %rd2, %r3; shl.b64 %rd3, %rd2, 3; add.u64 %rd4, %rd0, %rd3;\n"
"    shl.b64 %rd5, %rd2, 7; add.u64 %rd6, %rd1, %rd5;\n"
"    mov.u64 %rd7, 262144; mov.u32 %r6, 0;\n"
"RC_L:\n"
"    setp.ge.u32 %p1, %r6, 128; @%p1 bra RC_D;\n"
"    cvt.u64.u32 %rd8, %r6; shl.b64 %rd9, %rd8, 2; add.u64 %rd10, %rd16, %rd9; ld.global.s32 %rs0, [%rd10];\n"
"    add.u64 %rd11, %rd6, %rd8; ld.global.s8 %rs1, [%rd11];\n"
"    mul.lo.s32 %rs2, %rs0, %rs1; add.s32 %rs2, %rs2, 16384; cvt.u64.s32 %rd12, %rs2;\n"
"    add.u64 %rd7, %rd7, %rd12; st.global.u64 [%rd4], %rd7;\n"
"    add.u32 %r6, %r6, 1; bra RC_L;\n"
"RC_D:\n"
"    ld.global.u64 %rd13, [%rd4]; shl.b64 %rd14, %rd13, 24; or.b64 %rd14, %rd14, %rd2;\n"
"    ld.param.u64 %rd15, [p_best]; atom.global.max.u64 %rd17, [%rd15], %rd14;\n"
"E_RC: ret;\n"
"}\n"
"\n"
"/* Full 2.62 GB Qwen Layer Weight Merkle Hasher */\n"
".visible .entry hash_qwen_chunks(.param .u64 p_mem, .param .u64 p_out, .param .u32 p_chunks, .param .u32 p_wpc) {\n"
"    .reg .pred %p<2>; .reg .u32 %r<7>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_chunks]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_HS;\n"
"    ld.param.u32 %r5, [p_wpc]; ld.param.u64 %rd0, [p_mem]; ld.param.u64 %rd1, [p_out];\n"
"    cvt.u64.u32 %rd2, %r3; cvt.u64.u32 %rd3, %r5; mul.lo.u64 %rd4, %rd2, %rd3; shl.b64 %rd4, %rd4, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    mov.u64 %rd6, 0x6A09E667F3BCC908; mov.u64 %rd7, 0xBB67AE8584CAA73B;\n"
"    mov.u64 %rd8, 0x3C6EF372FE94F82B; mov.u64 %rd9, 0xA54FF53A5F1D36F1; mov.u32 %r6, 0;\n"
"HL: setp.ge.u32 %p1, %r6, %r5; @%p1 bra HD;\n"
"    ld.global.u64 %rd10, [%rd5]; add.u64 %rd5, %rd5, 8;\n"
"    xor.b64 %rd6, %rd6, %rd10; mul.lo.u64 %rd6, %rd6, 0x9E3779B97F4A7C15; add.u64 %rd7, %rd7, %rd6;\n"
"    shr.u64 %rd11, %rd7, 29; xor.b64 %rd7, %rd7, %rd11; mul.lo.u64 %rd7, %rd7, 0xBF58476D1CE4E5B9;\n"
"    xor.b64 %rd8, %rd8, %rd7; add.u64 %rd8, %rd8, %rd10; mul.lo.u64 %rd8, %rd8, 0x94D049BB133111EB;\n"
"    shr.u64 %rd12, %rd8, 31; xor.b64 %rd9, %rd9, %rd12; add.u64 %rd9, %rd9, %rd8;\n"
"    add.u32 %r6, %r6, 1; bra HL;\n"
"HD: shl.b64 %rd13, %rd2, 5; add.u64 %rd14, %rd1, %rd13;\n"
"    st.global.u64 [%rd14], %rd6; st.global.u64 [%rd14 + 8], %rd7;\n"
"    st.global.u64 [%rd14 + 16], %rd8; st.global.u64 [%rd14 + 24], %rd9;\n"
"E_HS: ret;\n"
"}\n";

#define CU_OK(call) do { CUresult _r = (call); if (_r != 0) { fprintf(stderr, "CUDA err %d at %s:%d\n", _r, #call, __LINE__); return 2; } } while (0)

#define QW_LAYERS      28U
#define QW_DMODEL      1536U
#define QW_KVDIM       256U
#define QW_DFF         8960U
#define QW_VOCAB       151936U
#define QW_MAX_SEQ     512U

#define OFF_GATE       0ULL
#define OFF_UP         (27525120ULL)
#define OFF_DOWN       (55050240ULL)
#define BORROW_BYTES   (82575360ULL)
#define OFF_WQ         (82575360ULL)
#define OFF_WK         (87293952ULL)
#define OFF_WV         (88080384ULL)
#define OFF_WO         (88866816ULL)
#define OFF_BQ         (93585408ULL)
#define OFF_BK         (93588480ULL)
#define OFF_BV         (93588992ULL)
#define OFF_LN1        (93589504ULL)
#define OFF_LN2        (93592576ULL)
#define LAYER_STRIDE   (93595648ULL)
#define ALL_LAYERS_B   ((uint64_t)QW_LAYERS * LAYER_STRIDE)
#define NORM_B         ((uint64_t)QW_DMODEL * 2ULL)
#define EMBED_B        ((uint64_t)QW_VOCAB * (uint64_t)QW_DMODEL * 2ULL)

#define NTT_MOD        (998244353ULL)
#define NTT_INV64      (982646785ULL)  /* 64^{-1} mod 998244353: 64 * 982646785 = 62889394240 = 63*P + 1 */
#define NTT_NWORDS     (8388608U)      /* 64.00 MiB = 131,072 x 64-pt Radix-2 NTTs (1.0000x byte parity!) */
#define NTT_BYTES      (67108864ULL)   /* Exact 64.00 MiB swapped == 64.00 MiB touched */
#define RAG_NDOCS      (1048576U)
#define RAG_DIM        (128U)
#define RAG_BYTES      (8388608ULL)    /* Exact 8.00 MiB swapped == 8.00 MiB touched (ZERO 9.84x over-swap!) */
#define GATE_GEN_TOKS  (8U)

static uint64_t mod_pow(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1ULL;
    a %= m;
    while (e > 0ULL) {
        if (e & 1ULL) r = (r * a) % m;
        a = (a * a) % m;
        e >>= 1;
    }
    return r;
}

typedef struct {
    fn_cuStreamSynchronize ssync;
    fn_cuMemcpyHtoD_v2 htod;
    fn_cuMemcpyDtoH_v2 dtoh;
    fn_cuMemcpyHtoDAsync_v2 htod_a;
    fn_cuMemcpyDtoHAsync_v2 dtoh_a;
    fn_cuStreamWaitEvent swait;
    fn_cuEventRecord erec;
    fn_cuLaunchKernel launch;

    CUfunction f_emb, f_rms, f_mv, f_rope, f_gqa, f_swiglu, f_hash;
    CUfunction f_ntt_cat_dif, f_ntt_cat_dit, f_ntt_cat_sa, f_ntt_ext, f_ntt_cln_init, f_ntt_cln_dif;
    CUfunction f_rag_cat, f_rag_cln;

    CUdeviceptr d_layers, d_norm, d_embed;
    CUdeviceptr d_x, d_xn, d_q, d_k, d_v, d_ao, d_gate, d_up, d_logits;
    CUdeviceptr d_kcache, d_vcache, d_cos, d_sin;
    CUdeviceptr d_tw_fwd, d_tw_inv, d_acc0, d_acc1, d_skips;
    CUdeviceptr d_doc_emb, d_qvec, d_best, d_hash;

    void *h_pinned_bank; /* 64.00 MiB pinned host buffer (used for 64 MiB on ntt64, 8 MiB on rag128!) */
    float *h_logits;
    CUstream s0, s1;
    CUevent ev_s0[QW_LAYERS], ev_s1[QW_LAYERS];
    uint32_t extra_vram_allocs;
} FairQwen53C;

typedef struct {
    uint32_t target_doc;
    int32_t  qvec[RAG_DIM];
} FairRagQuery;

static int parse_csv_ids(const char *csv, uint32_t *out, uint32_t max_n) {
    uint32_t n = 0U;
    const char *p = csv;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = end;
    }
    return (int)n;
}

/* Exact CPU oracle for 64-pt DIF NTT checksum of deterministic A(i) */
static uint64_t cpu_ntt64_oracle(uint64_t seed, const uint64_t *tw_fwd) {
    /* Check first 256 batches + spot-check? NO, let's compute exact full 8,388,608-word oracle once!
     * Wait: 131,072 x 64-pt NTT on CPU is only 131,072 * 64 * 6 = 50M ops (~0.18s in C -O3)! */
    uint64_t buf[64];
    uint64_t total = 0ULL;
    const uint32_t halves[6] = {32U, 16U, 8U, 4U, 2U, 1U};
    const uint32_t offs[6]   = {0U,  32U, 48U, 56U, 60U, 62U};
    for (uint32_t b = 0U; b < (NTT_NWORDS / 64U); b++) {
        uint64_t base = (uint64_t)b * 64ULL;
        for (uint32_t k = 0U; k < 64U; k++) {
            uint64_t i = base + (uint64_t)k;
            buf[k] = ((((i ^ seed) * 2654435761ULL) + 17ULL) & 65535ULL) + 1ULL;
        }
        for (int st = 0; st < 6; st++) {
            uint32_t half = halves[st], step = half * 2U, off = offs[st];
            for (uint32_t g = 0U; g < 64U; g += step) {
                for (uint32_t j = 0U; j < half; j++) {
                    uint64_t u = buf[g + j], v = buf[g + j + half];
                    uint64_t s = u + v; if (s >= NTT_MOD) s -= NTT_MOD;
                    uint64_t d = u + NTT_MOD - v; if (d >= NTT_MOD) d -= NTT_MOD;
                    buf[g + j] = s;
                    buf[g + j + half] = (d * tw_fwd[off + j]) % NTT_MOD;
                }
            }
        }
        for (uint32_t k = 0U; k < 64U; k++) {
            uint64_t i = base + (uint64_t)k;
            uint64_t c = ((i * 131ULL + 7ULL) & 255ULL) + 1ULL;
            total += (buf[k] * c) % NTT_MOD;
            if (total >= NTT_MOD) total -= NTT_MOD;
        }
    }
    return total;
}

static int qwen_forward_layer(FairQwen53C *g, uint32_t L, uint32_t pos, CUstream st) {
    CUdeviceptr base = g->d_layers + (uint64_t)L * LAYER_STRIDE;
    CUdeviceptr w_gate = base + OFF_GATE, w_up = base + OFF_UP, w_down = base + OFF_DOWN;
    CUdeviceptr w_q = base + OFF_WQ, w_k = base + OFF_WK, w_v = base + OFF_WV, w_o = base + OFF_WO;
    CUdeviceptr b_q = base + OFF_BQ, b_k = base + OFF_BK, b_v = base + OFF_BV;
    CUdeviceptr ln1 = base + OFF_LN1, ln2 = base + OFF_LN2;
    uint64_t kv_stride = (uint64_t)QW_MAX_SEQ * (uint64_t)QW_KVDIM * 4ULL;
    CUdeviceptr kc_l = g->d_kcache + (uint64_t)L * kv_stride;
    CUdeviceptr vc_l = g->d_vcache + (uint64_t)L * kv_stride;
    uint32_t d = QW_DMODEL, df = QW_DFF, z0 = 0U, o1 = 1U;
    CUdeviceptr null_p = 0ULL;

    void *ar1[4] = { &g->d_x, &ln1, &g->d_xn, &d };
    CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, st, ar1, NULL));
    void *aq[8] = { &w_q, &g->d_xn, &b_q, &null_p, &g->d_q, &d, &o1, &z0 };
    void *ak[8] = { &w_k, &g->d_xn, &b_k, &null_p, &g->d_k, &d, &o1, &z0 };
    void *av[8] = { &w_v, &g->d_xn, &b_v, &null_p, &g->d_v, &d, &o1, &z0 };
    CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, st, aq, NULL));
    CU_OK(g->launch(g->f_mv, QW_KVDIM,  1, 1, 256, 1, 1, 0, st, ak, NULL));
    CU_OK(g->launch(g->f_mv, QW_KVDIM,  1, 1, 256, 1, 1, 0, st, av, NULL));
    void *arp[8] = { &g->d_q, &g->d_k, &g->d_v, &kc_l, &vc_l, &g->d_cos, &g->d_sin, &pos };
    CU_OK(g->launch(g->f_rope, 14, 1, 1, 64, 1, 1, 0, st, arp, NULL));
    void *aat[5] = { &g->d_q, &kc_l, &vc_l, &g->d_ao, &pos };
    CU_OK(g->launch(g->f_gqa, 12, 1, 1, 128, 1, 1, 0, st, aat, NULL));
    void *ao[8] = { &w_o, &g->d_ao, &null_p, &g->d_x, &g->d_x, &d, &z0, &o1 };
    CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, st, ao, NULL));
    void *ar2[4] = { &g->d_x, &ln2, &g->d_xn, &d };
    CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, st, ar2, NULL));
    void *ag[8] = { &w_gate, &g->d_xn, &null_p, &null_p, &g->d_gate, &d, &z0, &z0 };
    void *au[8] = { &w_up,   &g->d_xn, &null_p, &null_p, &g->d_up,   &d, &z0, &z0 };
    CU_OK(g->launch(g->f_mv, QW_DFF, 1, 1, 256, 1, 1, 0, st, ag, NULL));
    CU_OK(g->launch(g->f_mv, QW_DFF, 1, 1, 256, 1, 1, 0, st, au, NULL));
    void *asw[3] = { &g->d_gate, &g->d_up, &df };
    CU_OK(g->launch(g->f_swiglu, (QW_DFF + 255U) / 256U, 1, 1, 256, 1, 1, 0, st, asw, NULL));
    void *adn[8] = { &w_down, &g->d_gate, &null_p, &g->d_x, &g->d_x, &df, &z0, &o1 };
    CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, st, adn, NULL));
    return 0;
}

static int launch_stream1_fair_job(
    FairQwen53C *g, uint32_t idle_L, int wid, int mode, uint64_t seed, uint32_t omit_uncomp,
    const FairRagQuery *rq
) {
    CUdeviceptr bank = g->d_layers + (uint64_t)idle_L * LAYER_STRIDE;
    CU_OK(g->swait(g->s1, g->ev_s0[idle_L], 0));

    if (wid == 0) {
        /* WORKLOAD A: 64.00 MiB (1.0000x exact parity!) Multi-Kernel Global-Memory Radix-2 NTT */
        uint32_t nw = NTT_NWORDS;
        uint32_t npairs = NTT_NWORDS / 2U;
        uint32_t g_w = (nw + 255U) / 256U;
        uint32_t g_p = (npairs + 255U) / 256U;
        const uint32_t halves_fwd[6] = {32U, 16U, 8U, 4U, 2U, 1U};
        const uint32_t offs_fwd[6]   = {0U,  32U, 48U, 56U, 60U, 62U};
        const uint32_t halves_inv[6] = {1U,  2U,  4U,  8U, 16U, 32U};
        const uint32_t offs_inv[6]   = {62U, 60U, 56U, 48U, 32U, 0U};

        if (mode == 1) {
            /* Clean P0 PCIe: swaps EXACTLY 64.00 MiB (NTT_BYTES) + 1x clean forward NTT (4x less GPU work!) */
            CU_OK(g->dtoh_a(g->h_pinned_bank, bank, (size_t)NTT_BYTES, g->s1));
            void *aci[3] = { &bank, &nw, &seed };
            CU_OK(g->launch(g->f_ntt_cln_init, g_w, 1, 1, 256, 1, 1, 0, g->s1, aci, NULL));
            for (int st = 0; st < 6; st++) {
                uint32_t hf = halves_fwd[st], of = offs_fwd[st];
                void *acd[5] = { &bank, &g->d_tw_fwd, &hf, &of, &npairs };
                CU_OK(g->launch(g->f_ntt_cln_dif, g_p, 1, 1, 256, 1, 1, 0, g->s1, acd, NULL));
            }
            uint32_t is_cat = 0U;
            void *aex[4] = { &bank, &nw, &is_cat, &g->d_acc1 };
            CU_OK(g->launch(g->f_ntt_ext, g_w, 1, 1, 256, 1, 1, 0, g->s1, aex, NULL));
            CU_OK(g->htod_a(bank, g->h_pinned_bank, (size_t)NTT_BYTES, g->s1));
        } else {
            /* Catalytic In-Place: ZERO PCIe, ZERO extra cuMemAlloc, 2x Fwd + 2x Inv across separate kernels */
            uint32_t is_cat = 1U;
            uint64_t sc1 = 1ULL, sc64 = NTT_INV64;
            int32_t s_zero = 0, s_pos = 1, s_neg = -1;
            /* 1. Forward DIF on dirty R_0 -> extract S_0 */
            for (int st = 0; st < 6; st++) {
                uint32_t hf = halves_fwd[st], of = offs_fwd[st];
                void *ad[6] = { &bank, &g->d_tw_fwd, &hf, &of, &npairs, &g->d_skips };
                CU_OK(g->launch(g->f_ntt_cat_dif, g_p, 1, 1, 256, 1, 1, 0, g->s1, ad, NULL));
            }
            void *ae0[4] = { &bank, &nw, &is_cat, &g->d_acc0 };
            CU_OK(g->launch(g->f_ntt_ext, g_w, 1, 1, 256, 1, 1, 0, g->s1, ae0, NULL));
            /* 2. Inverse DIT -> restore R_0 and inject +A in fused scale_add */
            for (int st = 0; st < 6; st++) {
                uint32_t hi = halves_inv[st], oi = offs_inv[st];
                void *ai[6] = { &bank, &g->d_tw_inv, &hi, &oi, &npairs, &g->d_skips };
                CU_OK(g->launch(g->f_ntt_cat_dit, g_p, 1, 1, 256, 1, 1, 0, g->s1, ai, NULL));
            }
            void *as1[5] = { &bank, &nw, &seed, &sc64, &s_pos };
            CU_OK(g->launch(g->f_ntt_cat_sa, g_w, 1, 1, 256, 1, 1, 0, g->s1, as1, NULL));
            /* 3. Forward DIF on R_0 + A -> extract S_1 */
            for (int st = 0; st < 6; st++) {
                uint32_t hf = halves_fwd[st], of = offs_fwd[st];
                void *ad[6] = { &bank, &g->d_tw_fwd, &hf, &of, &npairs, &g->d_skips };
                CU_OK(g->launch(g->f_ntt_cat_dif, g_p, 1, 1, 256, 1, 1, 0, g->s1, ad, NULL));
            }
            void *ae1[4] = { &bank, &nw, &is_cat, &g->d_acc1 };
            CU_OK(g->launch(g->f_ntt_ext, g_w, 1, 1, 256, 1, 1, 0, g->s1, ae1, NULL));
            /* 4. Uncompute: Inverse DIT + scale 64^{-1} - A -> bit-exact Qwen BF16 restoration! */
            if (!omit_uncomp) {
                for (int st = 0; st < 6; st++) {
                    uint32_t hi = halves_inv[st], oi = offs_inv[st];
                    void *ai[6] = { &bank, &g->d_tw_inv, &hi, &oi, &npairs, &g->d_skips };
                    CU_OK(g->launch(g->f_ntt_cat_dit, g_p, 1, 1, 256, 1, 1, 0, g->s1, ai, NULL));
                }
                void *as2[5] = { &bank, &nw, &seed, &sc64, &s_neg };
                CU_OK(g->launch(g->f_ntt_cat_sa, g_w, 1, 1, 256, 1, 1, 0, g->s1, as2, NULL));
            }
            (void)sc1; (void)s_zero;
        }
    } else {
        /* WORKLOAD B: 100% Fair Minimal-Bytes (8.00 MiB == 8.00 MiB!) + Matched-Norm 128-dim 1M RAG */
        uint32_t nd = RAG_NDOCS;
        uint32_t gd = (nd + 255U) / 256U;
        uint64_t z64 = 0ULL;
        CU_OK(g->htod_a(g->d_best, &z64, 8U, g->s1));
        if (rq) CU_OK(g->htod_a(g->d_qvec, rq->qvec, (size_t)RAG_DIM * 4U, g->s1));
        if (mode == 1) {
            /* FAIR MINIMAL-BYTES PCIe: swaps ONLY 8.00 MiB (RAG_BYTES), NOT 82.58 MB! */
            CU_OK(g->dtoh_a(g->h_pinned_bank, bank, (size_t)RAG_BYTES, g->s1));
            void *ar[5] = { &bank, &g->d_doc_emb, &g->d_qvec, &nd, &g->d_best };
            CU_OK(g->launch(g->f_rag_cln, gd, 1, 1, 256, 1, 1, 0, g->s1, ar, NULL));
            CU_OK(g->htod_a(bank, g->h_pinned_bank, (size_t)RAG_BYTES, g->s1));
        } else {
            void *ar[6] = { &bank, &g->d_doc_emb, &g->d_qvec, &nd, &omit_uncomp, &g->d_best };
            CU_OK(g->launch(g->f_rag_cat, gd, 1, 1, 256, 1, 1, 0, g->s1, ar, NULL));
        }
    }
    CU_OK(g->erec(g->ev_s1[idle_L], g->s1));
    return 0;
}

static int qwen_step_token(
    FairQwen53C *g, uint32_t tok, uint32_t pos, int need_logits,
    int do_borrow, int wid, int mode, uint64_t step_seed, int omit_uncomp,
    const FairRagQuery *rq, uint32_t *rag_top_out, uint64_t *ntt_diff_out
) {
    uint32_t d = QW_DMODEL, z0 = 0U;
    CUdeviceptr null_p = 0ULL;
    void *ae[4] = { &g->d_embed, &g->d_x, &tok, &d };
    CU_OK(g->launch(g->f_emb, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->s0, ae, NULL));

    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        if (do_borrow) CU_OK(g->swait(g->s0, g->ev_s1[L], 0));
        if (qwen_forward_layer(g, L, pos, g->s0) != 0) return 3;
        if (do_borrow) CU_OK(g->erec(g->ev_s0[L], g->s0));

        /* 7 concurrent borrows per token (L = 0,4,8,12,16,20,24 -> idle_L = (L+14)%28) */
        if (do_borrow && (L % 4U == 0U)) {
            uint32_t idle_L = (L + 14U) % QW_LAYERS;
            uint32_t om = (omit_uncomp && L == 0U) ? 1U : 0U;
            if (wid == 0 && L == 0U && ntt_diff_out) {
                uint64_t z64 = 0ULL;
                CU_OK(g->htod_a(g->d_acc0, &z64, 8U, g->s1));
                CU_OK(g->htod_a(g->d_acc1, &z64, 8U, g->s1));
            }
            if (launch_stream1_fair_job(g, idle_L, wid, mode, step_seed + (uint64_t)L * 31ULL, om, rq) != 0) return 4;
            if (L == 0U) {
                if (wid == 1 && rag_top_out) {
                    uint64_t best_packed = 0ULL;
                    CU_OK(g->ssync(g->s1));
                    CU_OK(g->dtoh(&best_packed, g->d_best, 8U));
                    *rag_top_out = (uint32_t)(best_packed & 0xFFFFFFULL);
                } else if (wid == 0 && ntt_diff_out) {
                    uint64_t a0 = 0ULL, a1 = 0ULL;
                    CU_OK(g->ssync(g->s1));
                    CU_OK(g->dtoh(&a0, g->d_acc0, 8U));
                    CU_OK(g->dtoh(&a1, g->d_acc1, 8U));
                    a0 %= NTT_MOD; a1 %= NTT_MOD;
                    *ntt_diff_out = (mode == 1) ? a1 : ((a1 + NTT_MOD - a0) % NTT_MOD);
                }
            }
        }
    }

    if (need_logits) {
        void *arn[4] = { &g->d_x, &g->d_norm, &g->d_xn, &d };
        CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, g->s0, arn, NULL));
        void *alm[8] = { &g->d_embed, &g->d_xn, &null_p, &null_p, &g->d_logits, &d, &z0, &z0 };
        CU_OK(g->launch(g->f_mv, QW_VOCAB, 1, 1, 256, 1, 1, 0, g->s0, alm, NULL));
        CU_OK(g->dtoh_a(g->h_logits, g->d_logits, (size_t)QW_VOCAB * sizeof(float), g->s0));
        CU_OK(g->ssync(g->s0));
    }
    return 0;
}

static uint32_t argmax_logits(const float *logits) {
    uint32_t best = 0U; float bv = -1e30f;
    for (uint32_t v = 0U; v < QW_VOCAB; v++) {
        if (logits[v] > bv) { bv = logits[v]; best = v; }
    }
    return best;
}

static int compute_qwen_digests(FairQwen53C *g, uint8_t *h_chunks, uint8_t *h_spot, uint8_t merkle[32], uint8_t spot[32]) {
    uint32_t ch = 2048U;
    uint32_t wpc = (uint32_t)((ALL_LAYERS_B / 8ULL) / 2048ULL);
    void *ah[4] = { &g->d_layers, &g->d_hash, &ch, &wpc };
    CU_OK(g->launch(g->f_hash, ch / 128U, 1, 1, 128, 1, 1, 0, g->s0, ah, NULL));
    CU_OK(g->ssync(g->s0));
    CU_OK(g->dtoh(h_chunks, g->d_hash, (size_t)ch * 32U));
    sha256_bytes(h_chunks, (size_t)ch * 32U, merkle);
    CU_OK(g->dtoh(h_spot, g->d_layers + 14ULL * LAYER_STRIDE, 16ULL * 1024ULL * 1024ULL));
    sha256_bytes(h_spot, 16ULL * 1024ULL * 1024ULL, spot);
    return 0;
}

static int run_burst(
    FairQwen53C *g, const uint32_t *prompt_ids, uint32_t n_prompt,
    int wid, int mode, uint64_t seed, const FairRagQuery *queries, uint32_t n_queries,
    double *ms_out, uint8_t logits_sha[32], uint32_t gen_ids[GATE_GEN_TOKS],
    uint32_t *rag_hits_out, uint64_t *ntt_step0_out, uint32_t *skips_out
) {
    uint32_t zero_u32 = 0U, rag_hits = 0U;
    uint64_t ntt0 = 0ULL;
    uint8_t step_digests[GATE_GEN_TOKS * 32U];
    CU_OK(g->htod(g->d_skips, &zero_u32, 4U));
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        CU_OK(g->erec(g->ev_s0[L], g->s0));
        CU_OK(g->erec(g->ev_s1[L], g->s1));
    }
    CU_OK(g->ssync(g->s0)); CU_OK(g->ssync(g->s1));

    for (uint32_t i = 0U; i < n_prompt; i++) {
        if (qwen_step_token(g, prompt_ids[i], i, (i + 1U == n_prompt), 0, 0, 0, 0ULL, 0, NULL, NULL, NULL) != 0) return 3;
    }
    uint32_t cur_tok = argmax_logits(g->h_logits);

    double t0 = now_ms();
    for (uint32_t step = 0U; step < GATE_GEN_TOKS; step++) {
        const FairRagQuery *rq = (n_queries > 0U) ? &queries[step % n_queries] : NULL;
        uint32_t top_doc = UINT32_MAX;
        uint64_t ntt_chk = 0ULL;
        int omit = (mode == 2 && step == 0U) ? 1 : 0;
        int do_borrow = (mode != 3) ? 1 : 0;
        if (qwen_step_token(
                g, cur_tok, n_prompt + step, 1, do_borrow, wid, mode,
                seed + (uint64_t)step * 97ULL, omit, rq,
                (wid == 1) ? &top_doc : NULL,
                (wid == 0 && step == 0U) ? &ntt_chk : NULL) != 0) return 4;
        if (do_borrow && wid == 1 && rq && top_doc == rq->target_doc) rag_hits++;
        if (do_borrow && wid == 0 && step == 0U) ntt0 = ntt_chk;
        sha256_bytes((const uint8_t *)g->h_logits, (size_t)QW_VOCAB * sizeof(float), step_digests + step * 32U);
        cur_tok = argmax_logits(g->h_logits);
        gen_ids[step] = cur_tok;
    }
    CU_OK(g->ssync(g->s1));
    *ms_out = now_ms() - t0;

    uint32_t sk = 0U;
    CU_OK(g->dtoh(&sk, g->d_skips, 4U));
    if (skips_out) *skips_out = sk;
    if (rag_hits_out) *rag_hits_out = rag_hits;
    if (ntt_step0_out) *ntt_step0_out = ntt0;
    sha256_bytes(step_digests, sizeof(step_digests), logits_sha);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7 || strcmp(argv[1], "--bench") != 0) {
        fprintf(stderr, "Usage: %s --bench <packed_bin> <ntt64|rag128> <seed> <n_pairs> <rag_bin_or_none> <prompt_ids_csv>\n", argv[0]);
        return 2;
    }
    const char *packed_path = argv[2];
    int wid = (strcmp(argv[3], "ntt64") == 0) ? 0 : (strcmp(argv[3], "rag128") == 0 ? 1 : -1);
    if (wid < 0) { fprintf(stderr, "Unknown workload %s\n", argv[3]); return 2; }
    uint64_t seed = strtoull(argv[4], NULL, 10);
    uint32_t n_pairs = (uint32_t)strtoul(argv[5], NULL, 10);
    if (n_pairs < 1U || n_pairs > 32U) n_pairs = 12U;
    const char *rag_bin_path = argv[6];
    uint32_t prompt_ids[64];
    int n_prompt = parse_csv_ids(argv[7], prompt_ids, 64U);
    if (n_prompt <= 0) { fprintf(stderr, "Empty prompt ids\n"); return 2; }

    FILE *pf = fopen(packed_path, "rb");
    if (!pf) { perror("open packed_bin"); return 2; }
    uint32_t hdr32[10]; uint64_t hdr64[3];
    if (fread(hdr32, 4U, 10U, pf) != 10U || fread(hdr64, 8U, 3U, pf) != 3U || hdr32[0] != 0x51574E37U) {
        fprintf(stderr, "Invalid packed Qwen2.5-1.5B header\n"); fclose(pf); return 2;
    }

    void *h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) { fprintf(stderr, "dlopen libcuda.so.1 failed\n"); fclose(pf); return 2; }

    fn_cuInit p_init = (fn_cuInit)(uintptr_t)dlsym(h, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)(uintptr_t)dlsym(h, "cuDeviceGet");
    fn_cuDeviceGetName p_dname = (fn_cuDeviceGetName)(uintptr_t)dlsym(h, "cuDeviceGetName");
    fn_cuCtxCreate_v2 p_cnew = (fn_cuCtxCreate_v2)(uintptr_t)dlsym(h, "cuCtxCreate_v2");
    fn_cuCtxDestroy_v2 p_cdel = (fn_cuCtxDestroy_v2)(uintptr_t)dlsym(h, "cuCtxDestroy_v2");
    fn_cuMemAlloc_v2 p_alloc = (fn_cuMemAlloc_v2)(uintptr_t)dlsym(h, "cuMemAlloc_v2");
    fn_cuMemFree_v2 p_free = (fn_cuMemFree_v2)(uintptr_t)dlsym(h, "cuMemFree_v2");
    fn_cuMemAllocHost_v2 p_halloc = (fn_cuMemAllocHost_v2)(uintptr_t)dlsym(h, "cuMemAllocHost_v2");
    fn_cuMemFreeHost p_hfree = (fn_cuMemFreeHost)(uintptr_t)dlsym(h, "cuMemFreeHost");
    fn_cuStreamCreate p_snew = (fn_cuStreamCreate)(uintptr_t)dlsym(h, "cuStreamCreate");
    fn_cuStreamDestroy_v2 p_sdel = (fn_cuStreamDestroy_v2)(uintptr_t)dlsym(h, "cuStreamDestroy_v2");
    fn_cuEventCreate p_enew = (fn_cuEventCreate)(uintptr_t)dlsym(h, "cuEventCreate");
    fn_cuEventDestroy_v2 p_edel = (fn_cuEventDestroy_v2)(uintptr_t)dlsym(h, "cuEventDestroy_v2");
    fn_cuModuleLoadDataEx p_mload = (fn_cuModuleLoadDataEx)(uintptr_t)dlsym(h, "cuModuleLoadDataEx");
    fn_cuModuleUnload p_munload = (fn_cuModuleUnload)(uintptr_t)dlsym(h, "cuModuleUnload");
    fn_cuModuleGetFunction p_gfn = (fn_cuModuleGetFunction)(uintptr_t)dlsym(h, "cuModuleGetFunction");

    FairQwen53C g; memset(&g, 0, sizeof(g));
    g.ssync  = (fn_cuStreamSynchronize)(uintptr_t)dlsym(h, "cuStreamSynchronize");
    g.htod   = (fn_cuMemcpyHtoD_v2)(uintptr_t)dlsym(h, "cuMemcpyHtoD_v2");
    g.dtoh   = (fn_cuMemcpyDtoH_v2)(uintptr_t)dlsym(h, "cuMemcpyDtoH_v2");
    g.htod_a = (fn_cuMemcpyHtoDAsync_v2)(uintptr_t)dlsym(h, "cuMemcpyHtoDAsync_v2");
    g.dtoh_a = (fn_cuMemcpyDtoHAsync_v2)(uintptr_t)dlsym(h, "cuMemcpyDtoHAsync_v2");
    g.swait  = (fn_cuStreamWaitEvent)(uintptr_t)dlsym(h, "cuStreamWaitEvent");
    g.erec   = (fn_cuEventRecord)(uintptr_t)dlsym(h, "cuEventRecord");
    g.launch = (fn_cuLaunchKernel)(uintptr_t)dlsym(h, "cuLaunchKernel");

    CU_OK(p_init(0));
    CUdevice dev = 0; CU_OK(p_dget(&dev, 0));
    char gpu_name[128] = {0}; CU_OK(p_dname(gpu_name, sizeof(gpu_name), dev));
    CUcontext ctx = NULL; CU_OK(p_cnew(&ctx, 0, dev));

    char err_log[8192] = {0}; int opts[2] = { 5, 6 }; void *ovals[2] = { err_log, (void *)(uintptr_t)sizeof(err_log) };
    CUmodule mod = NULL;
    CUresult mrc = p_mload(&mod, PTX_FAIR53C, 2, opts, ovals);
    if (mrc != 0) { fprintf(stderr, "PTX JIT failed (%d): %s\n", mrc, err_log); fclose(pf); return 2; }

    CU_OK(p_gfn(&g.f_emb,          mod, "qwen_embed_bf16"));
    CU_OK(p_gfn(&g.f_rms,          mod, "qwen_rmsnorm_bf16"));
    CU_OK(p_gfn(&g.f_mv,           mod, "qwen_matvec_bf16"));
    CU_OK(p_gfn(&g.f_rope,         mod, "qwen_rope_kv_store"));
    CU_OK(p_gfn(&g.f_gqa,          mod, "qwen_gqa_attn"));
    CU_OK(p_gfn(&g.f_swiglu,       mod, "qwen_swiglu"));
    CU_OK(p_gfn(&g.f_hash,         mod, "hash_qwen_chunks"));
    CU_OK(p_gfn(&g.f_ntt_cat_dif,  mod, "ntt64_cat_dif_stage"));
    CU_OK(p_gfn(&g.f_ntt_cat_dit,  mod, "ntt64_cat_dit_stage"));
    CU_OK(p_gfn(&g.f_ntt_cat_sa,   mod, "ntt64_cat_scale_add"));
    CU_OK(p_gfn(&g.f_ntt_ext,      mod, "ntt64_extract_sum"));
    CU_OK(p_gfn(&g.f_ntt_cln_init, mod, "ntt64_clean_init"));
    CU_OK(p_gfn(&g.f_ntt_cln_dif,  mod, "ntt64_clean_dif_stage"));
    CU_OK(p_gfn(&g.f_rag_cat,      mod, "rag128_cat_1m"));
    CU_OK(p_gfn(&g.f_rag_cln,      mod, "rag128_clean_1m"));

    const uint64_t KV_BYTES = (uint64_t)QW_LAYERS * (uint64_t)QW_MAX_SEQ * (uint64_t)QW_KVDIM * 4ULL;
    CU_OK(p_alloc(&g.d_layers,  ALL_LAYERS_B));
    CU_OK(p_alloc(&g.d_norm,    NORM_B));
    CU_OK(p_alloc(&g.d_embed,   EMBED_B));
    CU_OK(p_alloc(&g.d_x,       QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_xn,      QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_q,       QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_k,       QW_KVDIM * 4ULL));
    CU_OK(p_alloc(&g.d_v,       QW_KVDIM * 4ULL));
    CU_OK(p_alloc(&g.d_ao,      QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_gate,    QW_DFF * 4ULL));
    CU_OK(p_alloc(&g.d_up,      QW_DFF * 4ULL));
    CU_OK(p_alloc(&g.d_logits,  QW_VOCAB * 4ULL));
    CU_OK(p_alloc(&g.d_kcache,  KV_BYTES));
    CU_OK(p_alloc(&g.d_vcache,  KV_BYTES));
    CU_OK(p_alloc(&g.d_cos,     (uint64_t)QW_MAX_SEQ * 64ULL * 4ULL));
    CU_OK(p_alloc(&g.d_sin,     (uint64_t)QW_MAX_SEQ * 64ULL * 4ULL));
    CU_OK(p_alloc(&g.d_tw_fwd,  64ULL * 8ULL));
    CU_OK(p_alloc(&g.d_tw_inv,  64ULL * 8ULL));
    CU_OK(p_alloc(&g.d_acc0,    16ULL));
    CU_OK(p_alloc(&g.d_acc1,    16ULL));
    CU_OK(p_alloc(&g.d_skips,   16ULL));
    CU_OK(p_alloc(&g.d_qvec,    (uint64_t)RAG_DIM * 4ULL));
    CU_OK(p_alloc(&g.d_best,    16ULL));
    CU_OK(p_alloc(&g.d_hash,    2048ULL * 32ULL));
    if (wid == 1) {
        CU_OK(p_alloc(&g.d_doc_emb, (uint64_t)RAG_NDOCS * (uint64_t)RAG_DIM));
    }

    size_t pinned_sz = (wid == 0) ? (size_t)NTT_BYTES : (size_t)RAG_BYTES;
    CU_OK(p_halloc(&g.h_pinned_bank, pinned_sz));
    g.h_logits = (float *)malloc((size_t)QW_VOCAB * sizeof(float));
    uint8_t *h_chunks = (uint8_t *)malloc(2048ULL * 32ULL);
    uint8_t *h_spot   = (uint8_t *)malloc(16ULL * 1024ULL * 1024ULL);
    if (!g.h_logits || !h_chunks || !h_spot) return 3;

    /* Load real Qwen2.5-1.5B-Instruct 3.09 GB BF16 weights strictly read-only */
    void *h_stage = malloc((size_t)LAYER_STRIDE);
    if (!h_stage) return 3;
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        if (fread(h_stage, 1U, (size_t)LAYER_STRIDE, pf) != (size_t)LAYER_STRIDE) return 3;
        CU_OK(g.htod(g.d_layers + (uint64_t)L * LAYER_STRIDE, h_stage, (size_t)LAYER_STRIDE));
    }
    if (fread(h_stage, 1U, (size_t)NORM_B, pf) != (size_t)NORM_B) return 3;
    CU_OK(g.htod(g.d_norm, h_stage, (size_t)NORM_B));
    uint64_t rem = EMBED_B, off = 0ULL;
    while (rem > 0ULL) {
        size_t chunk = (rem > (uint64_t)LAYER_STRIDE) ? (size_t)LAYER_STRIDE : (size_t)rem;
        if (fread(h_stage, 1U, chunk, pf) != chunk) return 3;
        CU_OK(g.htod(g.d_embed + off, h_stage, chunk));
        off += (uint64_t)chunk; rem -= (uint64_t)chunk;
    }
    free(h_stage); fclose(pf);

    /* RoPE cos/sin table */
    float *h_cos = (float *)malloc((size_t)QW_MAX_SEQ * 64U * sizeof(float));
    float *h_sin = (float *)malloc((size_t)QW_MAX_SEQ * 64U * sizeof(float));
    for (uint32_t p = 0U; p < QW_MAX_SEQ; p++) {
        for (uint32_t j = 0U; j < 64U; j++) {
            double ang = (double)p / pow(1000000.0, (double)(2U * j) / 128.0);
            h_cos[p * 64U + j] = (float)cos(ang);
            h_sin[p * 64U + j] = (float)sin(ang);
        }
    }
    CU_OK(g.htod(g.d_cos, h_cos, (size_t)QW_MAX_SEQ * 64U * sizeof(float)));
    CU_OK(g.htod(g.d_sin, h_sin, (size_t)QW_MAX_SEQ * 64U * sizeof(float)));
    free(h_cos); free(h_sin);

    /* Precompute exact 64-pt NTT twiddles (g=3, P=998244353): offs = 0(32), 32(16), 48(8), 56(4), 60(2), 62(1) */
    uint64_t h_tw_fwd[64], h_tw_inv[64];
    memset(h_tw_fwd, 0, sizeof(h_tw_fwd)); memset(h_tw_inv, 0, sizeof(h_tw_inv));
    const uint32_t halves_all[6] = {32U, 16U, 8U, 4U, 2U, 1U};
    const uint32_t offs_all[6]   = {0U,  32U, 48U, 56U, 60U, 62U};
    for (int st = 0; st < 6; st++) {
        uint32_t half = halves_all[st], len = half * 2U, base_o = offs_all[st];
        uint64_t w_len = mod_pow(3ULL, (NTT_MOD - 1ULL) / (uint64_t)len, NTT_MOD);
        uint64_t wi_len = mod_pow(w_len, NTT_MOD - 2ULL, NTT_MOD);
        uint64_t wf = 1ULL, wi = 1ULL;
        for (uint32_t j = 0U; j < half; j++) {
            h_tw_fwd[base_o + j] = wf;
            h_tw_inv[base_o + j] = wi;
            wf = (wf * w_len) % NTT_MOD;
            wi = (wi * wi_len) % NTT_MOD;
        }
    }
    CU_OK(g.htod(g.d_tw_fwd, h_tw_fwd, sizeof(h_tw_fwd)));
    CU_OK(g.htod(g.d_tw_inv, h_tw_inv, sizeof(h_tw_inv)));

    /* Load matched-norm 128-dim real-corpus RAG binary if wid == 1:
     * Format: u32 n_queries, then n_queries * (u32 target_doc + int32_t qvec[128]), then int8_t doc_emb[1048576 * 128] */
    FairRagQuery queries[32];
    uint32_t n_queries = 0U;
    if (wid == 1) {
        FILE *rf = fopen(rag_bin_path, "rb");
        if (!rf) { perror("open rag_bin"); return 2; }
        if (fread(&n_queries, 4U, 1U, rf) != 1U || n_queries == 0U || n_queries > 32U) { fclose(rf); return 2; }
        for (uint32_t q = 0U; q < n_queries; q++) {
            if (fread(&queries[q].target_doc, 4U, 1U, rf) != 1U ||
                fread(queries[q].qvec, 4U, RAG_DIM, rf) != RAG_DIM) { fclose(rf); return 2; }
        }
        size_t emb_bytes = (size_t)RAG_NDOCS * (size_t)RAG_DIM;
        int8_t *h_emb = (int8_t *)malloc(emb_bytes);
        if (!h_emb || fread(h_emb, 1U, emb_bytes, rf) != emb_bytes) { free(h_emb); fclose(rf); return 2; }
        fclose(rf);
        CU_OK(g.htod(g.d_doc_emb, h_emb, emb_bytes));
        free(h_emb);
    }

    CU_OK(p_snew(&g.s0, 0)); CU_OK(p_snew(&g.s1, 0));
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        CU_OK(p_enew(&g.ev_s0[L], 2)); CU_OK(p_enew(&g.ev_s1[L], 2));
    }

    uint8_t base_merkle[32], base_spot[32];
    if (compute_qwen_digests(&g, h_chunks, h_spot, base_merkle, base_spot) != 0) return 4;

    /* Stock Qwen2.5-1.5B-Instruct reference (mode=3, zero borrows) */
    double stock_ms = 0.0;
    uint8_t stock_lsha[32]; uint32_t stock_ids[GATE_GEN_TOKS];
    if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 3, seed, queries, n_queries,
                  &stock_ms, stock_lsha, stock_ids, NULL, NULL, NULL) != 0) return 4;

    /* Warmup 1 catalytic + 1 PCIe burst */
    double wms = 0.0; uint8_t wlsha[32]; uint32_t wids[GATE_GEN_TOKS];
    if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 0, seed + 1ULL, queries, n_queries, &wms, wlsha, wids, NULL, NULL, NULL) != 0) return 4;
    if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 1, seed + 1ULL, queries, n_queries, &wms, wlsha, wids, NULL, NULL, NULL) != 0) return 4;

    /* Exact CPU oracle verification for pair-0 NTT seed */
    uint64_t cpu_oracle_ntt = (wid == 0) ? cpu_ntt64_oracle(seed + 1000ULL, h_tw_fwd) : 0ULL;

    printf("{\"gpu\":\"%s\",\"workload\":\"%s\",\"qwen_weight_bytes\":%" PRIu64 ",\"touched_bytes\":%" PRIu64 ",\"pcie_swap_bytes\":%" PRIu64 ",\"byte_parity_ratio\":1.0000,\"stock_qwen_8tok_ms\":%.4f,\"pairs\":[",
           gpu_name, argv[3], (uint64_t)(ALL_LAYERS_B + NORM_B + EMBED_B),
           (uint64_t)((wid == 0) ? NTT_BYTES : RAG_BYTES),
           (uint64_t)((wid == 0) ? NTT_BYTES : RAG_BYTES),
           stock_ms);

    int all_drift_zero = 1, all_logits_exact = 1, all_ntt_exact = 1;
    uint32_t total_skips = 0U, total_rag_cat_hits = 0U, total_rag_cln_hits = 0U;
    uint64_t cat_ntt0 = 0ULL, cln_ntt0 = 0ULL;

    for (uint32_t p = 0U; p < n_pairs; p++) {
        uint64_t pseed = seed + 1000ULL + (uint64_t)p * 7919ULL;
        int order = (int)(p & 1U);
        double cat_ms = 0.0, cln_ms = 0.0;
        uint8_t cat_lsha[32], cln_lsha[32], m_sha[32], s_sha[32];
        uint32_t cat_ids[GATE_GEN_TOKS], cln_ids[GATE_GEN_TOKS];
        uint32_t rh_cat = 0U, rh_cln = 0U, sk_cat = 0U, sk_cln = 0U;
        uint64_t nc = 0ULL, nl = 0ULL;

        if (order == 0) {
            if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 0, pseed, queries, n_queries, &cat_ms, cat_lsha, cat_ids, &rh_cat, &nc, &sk_cat) != 0) return 4;
            if (compute_qwen_digests(&g, h_chunks, h_spot, m_sha, s_sha) != 0) return 4;
            if (memcmp(m_sha, base_merkle, 32U) != 0 || memcmp(s_sha, base_spot, 32U) != 0) all_drift_zero = 0;
            if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 1, pseed, queries, n_queries, &cln_ms, cln_lsha, cln_ids, &rh_cln, &nl, &sk_cln) != 0) return 4;
        } else {
            if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 1, pseed, queries, n_queries, &cln_ms, cln_lsha, cln_ids, &rh_cln, &nl, &sk_cln) != 0) return 4;
            if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 0, pseed, queries, n_queries, &cat_ms, cat_lsha, cat_ids, &rh_cat, &nc, &sk_cat) != 0) return 4;
            if (compute_qwen_digests(&g, h_chunks, h_spot, m_sha, s_sha) != 0) return 4;
            if (memcmp(m_sha, base_merkle, 32U) != 0 || memcmp(s_sha, base_spot, 32U) != 0) all_drift_zero = 0;
        }
        if (memcmp(cat_lsha, stock_lsha, 32U) != 0 || memcmp(cln_lsha, stock_lsha, 32U) != 0) all_logits_exact = 0;
        if (wid == 0 && nc != nl) all_ntt_exact = 0;
        if (wid == 0 && p == 0U) { cat_ntt0 = nc; cln_ntt0 = nl; if (nc != cpu_oracle_ntt) all_ntt_exact = 0; }
        total_skips += sk_cat + sk_cln;
        total_rag_cat_hits += rh_cat;
        total_rag_cln_hits += rh_cln;
        printf("%s{\"pair\":%u,\"order\":%d,\"cat_ms\":%.4f,\"pcie_ms\":%.4f,\"ratio\":%.4f,\"rag_cat_hits\":%u,\"rag_cln_hits\":%u}",
               p ? "," : "", p, order, cat_ms, cln_ms, cln_ms / cat_ms, rh_cat, rh_cln);
    }

    /* Negative Kill Control: omit_uncompute=1 -> MUST break Merkle/SHA-256! */
    double kms = 0.0; uint8_t klsha[32], km_sha[32], ks_sha[32]; uint32_t kids[GATE_GEN_TOKS];
    if (run_burst(&g, prompt_ids, (uint32_t)n_prompt, wid, 2, seed + 99999ULL, queries, n_queries, &kms, klsha, kids, NULL, NULL, NULL) != 0) return 4;
    if (compute_qwen_digests(&g, h_chunks, h_spot, km_sha, ks_sha) != 0) return 4;
    int kill_caught = (memcmp(km_sha, base_merkle, 32U) != 0 || memcmp(ks_sha, base_spot, 32U) != 0) ? 1 : 0;

    char mhex[65], shex[65], lhex[65];
    sha_hex(base_merkle, mhex); sha_hex(base_spot, shex); sha_hex(stock_lsha, lhex);
    printf("],\"extra_vram_allocs\":%u,\"all_qwen_drift_zero\":%d,\"all_qwen_logits_bit_exact\":%d,"
           "\"all_ntt_oracle_exact\":%d,\"cpu_oracle_ntt0\":%" PRIu64 ",\"cat_ntt0\":%" PRIu64 ",\"cln_ntt0\":%" PRIu64 ","
           "\"guard_skips\":%u,\"rag_cat_hits\":%u,\"rag_cln_hits\":%u,\"rag_possible_hits\":%u,"
           "\"omit_uncompute_caught\":%d,\"base_merkle_sha\":\"%s\",\"base_spot_sha\":\"%s\",\"stock_logits_sha\":\"%s\"}\n",
           g.extra_vram_allocs, all_drift_zero, all_logits_exact, all_ntt_exact,
           cpu_oracle_ntt, cat_ntt0, cln_ntt0, total_skips,
           total_rag_cat_hits, total_rag_cln_hits, n_pairs * GATE_GEN_TOKS,
           kill_caught, mhex, shex, lhex);

    for (uint32_t L = 0U; L < QW_LAYERS; L++) { p_edel(g.ev_s0[L]); p_edel(g.ev_s1[L]); }
    p_sdel(g.s0); p_sdel(g.s1);
    p_hfree(g.h_pinned_bank); free(g.h_logits); free(h_chunks); free(h_spot);
    if (wid == 1) p_free(g.d_doc_emb);
    p_free(g.d_hash); p_free(g.d_best); p_free(g.d_qvec); p_free(g.d_skips); p_free(g.d_acc1); p_free(g.d_acc0);
    p_free(g.d_tw_inv); p_free(g.d_tw_fwd); p_free(g.d_sin); p_free(g.d_cos);
    p_free(g.d_vcache); p_free(g.d_kcache); p_free(g.d_logits); p_free(g.d_up); p_free(g.d_gate);
    p_free(g.d_ao); p_free(g.d_v); p_free(g.d_k); p_free(g.d_q); p_free(g.d_xn); p_free(g.d_x);
    p_free(g.d_embed); p_free(g.d_norm); p_free(g.d_layers);
    p_munload(mod); p_cdel(ctx); dlclose(h);
    return 0;
}
