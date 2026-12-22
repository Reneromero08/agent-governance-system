/*
 * v29_fair_async_and_28layer_selfcat_qwen7b.c
 *
 * Wave 55A Working System #1:
 *   1. (--bench-async) Fair Dual-Pinned Pipelined Async PCIe Audit of V29's Z/2^32Z
 *      Self-Catalytic Long-Context Qwen2.5-7B Attention (1.750 GiB = 16 x 112.00 MiB,
 *      exact 1.000000x one-way footprint parity) across BOTH regimes:
 *        - Regime 1 (concurrent_decode): 8-tok Qwen-7B decode + 16-layer self-cat attn
 *          vs dual-pinned async-overlapped PCIe (identical cuEventRecord/cuStreamWaitEvent).
 *        - Regime 2 (standalone_prefill): 16-layer self-cat attn vs TRUE 2-STREAM
 *          DOUBLE-BUFFERED FULL-DUPLEX PIPELINED PCIe (st_dma + st_comp + h_pinned[0..1],
 *          overlapping bank k's clean kernel with bank k+1's D2H and bank k-1's H2D!).
 *   2. (--rollout-28layer) FIRST REAL ALL-28-LAYER Qwen/Qwen2.5-7B-Instruct LIVE
 *      SELF-CATALYTIC CAUSAL ATTENTION PREFILL + H2O KV EVICTION + AUTOREGRESSIVE DECODE:
 *        - Every single layer L = 0..27 borrows its opposite idle layer (L+14)%28's live
 *          MLP bank to materialize Layer L's causal attention matrix over Z/2^32Z,
 *          computes both Y_L = (D'@V_q - D@V_q) and H2O KV importance C_L = (C_1 - C_0),
 *          uncomputes Layer (L+14)%28 bit-exact, and feeds Y_L live into Layer L's W_o/MLP
 *          all the way through Layer 27 -> lm_head -> 16 live generated tokens!
 *        - Verified directly against Stock FP32 Qwen2.5-7B prefill + 16-tok decode, plus
 *          live 28-layer H2O top-50% vs bottom-50% KV eviction test, 9.115 GB Merkle root,
 *          Layer-14 CPU SHA-256, and omit_uncompute=1 tamper kill control.
 *
 * Pure C11 (-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Werror) + sm_86 PTX,
 * zero CUDA SDK (dlopen libcuda.so.1), zero AVX/BMI, zero /dev/shm, reads cached Qwen-7B O_RDONLY.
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
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);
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

/* Self-contained FIPS 180-4 SHA-256 */
static const uint32_t SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

static void sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)blk[4U * i] << 24) | ((uint32_t)blk[4U * i + 1U] << 16) |
               ((uint32_t)blk[4U * i + 2U] << 8) | (uint32_t)blk[4U * i + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = rotr32(w[i - 15U], 7U) ^ rotr32(w[i - 15U], 18U) ^ (w[i - 15U] >> 3);
        uint32_t s1 = rotr32(w[i - 2U], 17U) ^ rotr32(w[i - 2U], 19U) ^ (w[i - 2U] >> 10);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t pos = 0U;
    while (pos + 64U <= len) { sha256_compress(h, data + pos); pos += 64U; }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0U) memcpy(tail, data + pos, rem);
    tail[rem] = 0x80U;
    size_t total_blk = (rem < 56U) ? 64U : 128U;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) tail[total_blk - 1U - (size_t)i] = (uint8_t)((bitlen >> (8 * i)) & 0xFFU);
    sha256_compress(h, tail);
    if (total_blk == 128U) sha256_compress(h, tail + 64U);
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 7; j >= 0; j--) out[i * 8 + (7 - j)] = H[(h[i] >> (j * 4)) & 0xFU];
    }
    out[64] = '\0';
}

/* =========================================================================
 * PTX MODULE 1: Real Qwen2.5-7B-Instruct (Q8_0 + BF16) + 28-Layer Causal Self-Cat Kernels
 * ========================================================================= */
static const char PTX_QWEN7_AND_28L[] =
".version 7.1\n"
".target sm_86\n"
".address_size 64\n"
"\n"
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
".visible .entry qwen_rmsnorm_f32(.param .u64 p_x, .param .u64 p_w, .param .u64 p_out, .param .u32 p_d) {\n"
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
"    ld.shared.f32 %f4, [%rd5]; cvt.rn.f32.u32 %f5, %r1; div.rn.f32 %f4, %f4, %f5;\n"
"    add.f32 %f4, %f4, 0f358637BD; rsqrt.approx.f32 %f6, %f4; mov.u32 %r2, %r0;\n"
"RN_L2:\n"
"    setp.ge.u32 %p3, %r2, %r1; @%p3 bra RN_END;\n"
"    cvt.u64.u32 %rd3, %r2; shl.b64 %rd10, %rd3, 2;\n"
"    add.u64 %rd4, %rd0, %rd10; ld.global.f32 %f7, [%rd4];\n"
"    add.u64 %rd8, %rd1, %rd10; ld.global.f32 %f8, [%rd8];\n"
"    mul.f32 %f9, %f7, %f6; mul.f32 %f9, %f9, %f8;\n"
"    add.u64 %rd9, %rd2, %rd10; st.global.f32 [%rd9], %f9;\n"
"    add.u32 %r2, %r2, 256; bra RN_L2;\n"
"RN_END: ret;\n"
"}\n"
"\n"
".visible .entry qwen_matvec_q80(\n"
"    .param .u64 p_qs, .param .u64 p_sc, .param .u64 p_x, .param .u64 p_bias, .param .u64 p_out,\n"
"    .param .u32 p_M, .param .u32 p_K\n"
") {\n"
"    .reg .pred %p<4>; .reg .b16 %h0; .reg .s32 %rs0; .reg .u32 %r<16>; .reg .f32 %f<10>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; setp.ge.u32 %p0, %r5, %r6; @%p0 bra E_Q8;\n"
"    ld.param.u32 %r7, [p_K]; shr.u32 %r8, %r7, 5;\n"
"    ld.param.u64 %rd0, [p_qs]; ld.param.u64 %rd1, [p_sc]; ld.param.u64 %rd2, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4; add.u64 %rd6, %rd0, %rd5;\n"
"    cvt.u64.u32 %rd7, %r8; mul.lo.u64 %rd8, %rd3, %rd7; shl.b64 %rd8, %rd8, 1; add.u64 %rd9, %rd1, %rd8;\n"
"    mov.f32 %f0, 0f00000000; mov.u32 %r9, 0;\n"
"Q8_L:\n"
"    setp.ge.u32 %p1, %r9, %r8; @%p1 bra Q8_RED;\n"
"    shl.b32 %r10, %r9, 5; add.u32 %r10, %r10, %r2;\n"
"    cvt.u64.u32 %rd10, %r10; add.u64 %rd11, %rd6, %rd10; ld.global.s8 %rs0, [%rd11]; cvt.rn.f32.s32 %f1, %rs0;\n"
"    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 1; add.u64 %rd13, %rd9, %rd12;\n"
"    ld.global.b16 %h0, [%rd13]; cvt.f32.f16 %f2, %h0;\n"
"    shl.b64 %rd14, %rd10, 2; add.u64 %rd15, %rd2, %rd14; ld.global.f32 %f3, [%rd15];\n"
"    mul.f32 %f1, %f1, %f2; fma.rn.f32 %f0, %f1, %f3, %f0;\n"
"    add.u32 %r9, %r9, 1; bra Q8_L;\n"
"Q8_RED:\n"
"    shfl.sync.bfly.b32 %f4, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f4;\n"
"    shfl.sync.bfly.b32 %f4, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f4;\n"
"    shfl.sync.bfly.b32 %f4, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f4;\n"
"    shfl.sync.bfly.b32 %f4, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f4;\n"
"    shfl.sync.bfly.b32 %f4, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f4;\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_Q8;\n"
"    ld.param.u64 %rd16, [p_bias]; setp.eq.u64 %p3, %rd16, 0; @%p3 bra Q8_ST;\n"
"    shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17; ld.global.f32 %f5, [%rd16]; add.f32 %f0, %f0, %f5;\n"
"Q8_ST:\n"
"    ld.param.u64 %rd16, [p_out]; shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17; st.global.f32 [%rd16], %f0;\n"
"E_Q8: ret;\n"
"}\n"
"\n"
".visible .entry qwen_matvec_bf16(.param .u64 p_w, .param .u64 p_x, .param .u64 p_out, .param .u32 p_M, .param .u32 p_K) {\n"
"    .reg .pred %p<3>; .reg .u32 %r<16>; .reg .f32 %f<8>; .reg .u64 %rd<14>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; setp.ge.u32 %p0, %r5, %r6; @%p0 bra E_MV;\n"
"    ld.param.u32 %r7, [p_K]; ld.param.u64 %rd0, [p_w]; ld.param.u64 %rd1, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4;\n"
"    shl.b64 %rd5, %rd5, 1; add.u64 %rd6, %rd0, %rd5; mov.f32 %f0, 0f00000000; mov.u32 %r8, %r2;\n"
"MV_L:\n"
"    setp.ge.u32 %p1, %r8, %r7; @%p1 bra MV_RED;\n"
"    cvt.u64.u32 %rd7, %r8; shl.b64 %rd8, %rd7, 1; add.u64 %rd9, %rd6, %rd8;\n"
"    ld.global.u16 %r9, [%rd9]; shl.b32 %r9, %r9, 16; mov.b32 %f1, %r9;\n"
"    shl.b64 %rd10, %rd7, 2; add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f2, [%rd11];\n"
"    fma.rn.f32 %f0, %f1, %f2, %f0; add.u32 %r8, %r8, 32; bra MV_L;\n"
"MV_RED:\n"
"    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;\n"
"    shfl.sync.bfly.b32 %f3, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;\n"
"    shfl.sync.bfly.b32 %f3, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;\n"
"    shfl.sync.bfly.b32 %f3, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;\n"
"    shfl.sync.bfly.b32 %f3, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_MV;\n"
"    ld.param.u64 %rd12, [p_out]; shl.b64 %rd13, %rd3, 2; add.u64 %rd12, %rd12, %rd13; st.global.f32 [%rd12], %f0;\n"
"E_MV: ret;\n"
"}\n"
"\n"
".visible .entry qwen_rope_kv_bf16(\n"
"    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v,\n"
"    .param .u64 p_kcache, .param .u64 p_vcache,\n"
"    .param .u64 p_cos, .param .u64 p_sin,\n"
"    .param .u32 p_pos, .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_hdim\n"
") {\n"
"    .reg .pred %p<3>; .reg .u32 %r<16>; .reg .f32 %f<10>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; ld.param.u32 %r2, [p_hdim]; shr.u32 %r3, %r2, 1;\n"
"    setp.ge.u32 %p0, %r1, %r3; @%p0 bra E_RP;\n"
"    ld.param.u32 %r4, [p_nq]; ld.param.u32 %r5, [p_nkv]; ld.param.u32 %r6, [p_pos];\n"
"    mul.lo.u32 %r7, %r6, %r3; add.u32 %r7, %r7, %r1; cvt.u64.u32 %rd0, %r7; shl.b64 %rd0, %rd0, 2;\n"
"    ld.param.u64 %rd1, [p_cos]; add.u64 %rd1, %rd1, %rd0; ld.global.f32 %f0, [%rd1];\n"
"    ld.param.u64 %rd2, [p_sin]; add.u64 %rd2, %rd2, %rd0; ld.global.f32 %f1, [%rd2];\n"
"    setp.ge.u32 %p1, %r0, %r4; @%p1 bra RP_K;\n"
"    mul.lo.u32 %r8, %r0, %r2; add.u32 %r9, %r8, %r1; add.u32 %r10, %r9, %r3;\n"
"    ld.param.u64 %rd3, [p_q];\n"
"    cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4; ld.global.f32 %f2, [%rd4];\n"
"    cvt.u64.u32 %rd5, %r10; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5; ld.global.f32 %f3, [%rd5];\n"
"    mul.f32 %f4, %f2, %f0; mul.f32 %f5, %f3, %f1; sub.f32 %f6, %f4, %f5;\n"
"    mul.f32 %f4, %f3, %f0; mul.f32 %f5, %f2, %f1; add.f32 %f7, %f4, %f5;\n"
"    st.global.f32 [%rd4], %f6; st.global.f32 [%rd5], %f7; bra E_RP;\n"
"RP_K:\n"
"    sub.u32 %r11, %r0, %r4; setp.ge.u32 %p2, %r11, %r5; @%p2 bra E_RP;\n"
"    mul.lo.u32 %r8, %r11, %r2; add.u32 %r9, %r8, %r1; add.u32 %r10, %r9, %r3;\n"
"    ld.param.u64 %rd3, [p_k];\n"
"    cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2; add.u64 %rd6, %rd3, %rd4; ld.global.f32 %f2, [%rd6];\n"
"    cvt.u64.u32 %rd5, %r10; shl.b64 %rd5, %rd5, 2; add.u64 %rd7, %rd3, %rd5; ld.global.f32 %f3, [%rd7];\n"
"    mul.f32 %f4, %f2, %f0; mul.f32 %f5, %f3, %f1; sub.f32 %f6, %f4, %f5;\n"
"    mul.f32 %f4, %f3, %f0; mul.f32 %f5, %f2, %f1; add.f32 %f7, %f4, %f5;\n"
"    st.global.f32 [%rd6], %f6; st.global.f32 [%rd7], %f7;\n"
"    mul.lo.u32 %r12, %r5, %r2; mul.lo.u32 %r13, %r6, %r12;\n"
"    add.u32 %r14, %r13, %r9; add.u32 %r15, %r13, %r10;\n"
"    cvt.u64.u32 %rd8, %r14; shl.b64 %rd8, %rd8, 1; cvt.u64.u32 %rd9, %r15; shl.b64 %rd9, %rd9, 1;\n"
"    ld.param.u64 %rd10, [p_kcache];\n"
"    mov.b32 %r8, %f6; shr.u32 %r8, %r8, 16; add.u64 %rd11, %rd10, %rd8; st.global.u16 [%rd11], %r8;\n"
"    mov.b32 %r8, %f7; shr.u32 %r8, %r8, 16; add.u64 %rd11, %rd10, %rd9; st.global.u16 [%rd11], %r8;\n"
"    ld.param.u64 %rd12, [p_v]; add.u64 %rd13, %rd12, %rd4; ld.global.f32 %f8, [%rd13];\n"
"    add.u64 %rd14, %rd12, %rd5; ld.global.f32 %f9, [%rd14];\n"
"    ld.param.u64 %rd15, [p_vcache];\n"
"    mov.b32 %r8, %f8; shr.u32 %r8, %r8, 16; add.u64 %rd11, %rd15, %rd8; st.global.u16 [%rd11], %r8;\n"
"    mov.b32 %r8, %f9; shr.u32 %r8, %r8, 16; add.u64 %rd11, %rd15, %rd9; st.global.u16 [%rd11], %r8;\n"
"E_RP: ret;\n"
"}\n"
"\n"
"/* GQA Causal Attention with optional H2O KV keep-mask (p_mask==0 => attend all; else mask[pos]!=0) */\n"
".visible .entry qwen_gqa_attn_bf16(\n"
"    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache, .param .u64 p_out,\n"
"    .param .u32 p_seqlen, .param .u32 p_nkv, .param .u32 p_gqa, .param .u32 p_hdim, .param .u64 p_mask\n"
") {\n"
"    .shared .align 4 .f32 sq[128];\n"
"    .shared .align 4 .f32 sscores[1024];\n"
"    .shared .align 4 .f32 sred[128];\n"
"    .reg .pred %p<8>; .reg .u32 %r<20>; .reg .f32 %f<14>; .reg .u64 %rd<20>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n"
"    ld.param.u32 %r2, [p_seqlen]; ld.param.u32 %r3, [p_nkv]; ld.param.u32 %r4, [p_gqa]; ld.param.u32 %r5, [p_hdim];\n"
"    ld.param.u64 %rd18, [p_mask];\n"
"    div.u32 %r6, %r0, %r4; mul.lo.u32 %r7, %r3, %r5; mul.lo.u32 %r8, %r6, %r5;\n"
"    mul.lo.u32 %r9, %r0, %r5; add.u32 %r9, %r9, %r1;\n"
"    ld.param.u64 %rd0, [p_q]; cvt.u64.u32 %rd1, %r9; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    ld.global.f32 %f0, [%rd1];\n"
"    mov.u64 %rd2, sq; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n"
"    st.shared.f32 [%rd4], %f0; bar.sync 0;\n"
"    ld.param.u64 %rd5, [p_kcache]; mov.u64 %rd6, sscores; mov.u32 %r10, %r1;\n"
"AT_SC:\n"
"    setp.ge.u32 %p0, %r10, %r2; @%p0 bra AT_MX0;\n"
"    setp.eq.u64 %p6, %rd18, 0; @%p6 bra AT_UNM;\n"
"    cvt.u64.u32 %rd19, %r10; add.u64 %rd19, %rd18, %rd19; ld.global.u8 %r18, [%rd19];\n"
"    setp.ne.u32 %p7, %r18, 0; @%p7 bra AT_UNM;\n"
"    mov.f32 %f1, 0fC61C4000; /* -10000.0f evicted */\n"
"    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14; st.shared.f32 [%rd15], %f1;\n"
"    add.u32 %r10, %r10, 128; bra AT_SC;\n"
"AT_UNM:\n"
"    mul.lo.u32 %r11, %r10, %r7; add.u32 %r11, %r11, %r8;\n"
"    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 1; add.u64 %rd8, %rd5, %rd7;\n"
"    mov.f32 %f1, 0f00000000; mov.u32 %r12, 0;\n"
"AT_DOT:\n"
"    setp.ge.u32 %p1, %r12, %r5; @%p1 bra AT_DS;\n"
"    cvt.u64.u32 %rd9, %r12; shl.b64 %rd10, %rd9, 2; add.u64 %rd11, %rd2, %rd10; ld.shared.f32 %f2, [%rd11];\n"
"    shl.b64 %rd12, %rd9, 1; add.u64 %rd13, %rd8, %rd12; ld.global.u16 %r15, [%rd13]; shl.b32 %r15, %r15, 16; mov.b32 %f3, %r15;\n"
"    fma.rn.f32 %f1, %f2, %f3, %f1; add.u32 %r12, %r12, 1; bra AT_DOT;\n"
"AT_DS:\n"
"    mul.f32 %f1, %f1, 0f3DB504F3;\n"
"    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14; st.shared.f32 [%rd15], %f1;\n"
"    add.u32 %r10, %r10, 128; bra AT_SC;\n"
"AT_MX0:\n"
"    bar.sync 0; mov.f32 %f4, 0fFF7FFFFF; mov.u32 %r10, %r1;\n"
"AT_MXL:\n"
"    setp.ge.u32 %p2, %r10, %r2; @%p2 bra AT_MXR;\n"
"    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14;\n"
"    ld.shared.f32 %f5, [%rd15]; max.f32 %f4, %f4, %f5; add.u32 %r10, %r10, 128; bra AT_MXL;\n"
"AT_MXR:\n"
"    mov.u64 %rd16, sred; add.u64 %rd17, %rd16, %rd3; st.shared.f32 [%rd17], %f4; bar.sync 0; mov.u32 %r13, 64;\n"
"AT_MR:\n"
"    setp.eq.u32 %p3, %r13, 0; @%p3 bra AT_EX0;\n"
"    setp.lt.u32 %p4, %r1, %r13; @!%p4 bra AT_MRS;\n"
"    add.u32 %r14, %r1, %r13; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd16, %rd14;\n"
"    ld.shared.f32 %f5, [%rd17]; ld.shared.f32 %f6, [%rd15]; max.f32 %f5, %f5, %f6; st.shared.f32 [%rd17], %f5;\n"
"AT_MRS:\n"
"    bar.sync 0; shr.u32 %r13, %r13, 1; bra AT_MR;\n"
"AT_EX0:\n"
"    ld.shared.f32 %f7, [%rd16]; bar.sync 0; mov.f32 %f8, 0f00000000; mov.u32 %r10, %r1;\n"
"AT_EXL:\n"
"    setp.ge.u32 %p2, %r10, %r2; @%p2 bra AT_SMR;\n"
"    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14;\n"
"    ld.shared.f32 %f5, [%rd15]; sub.f32 %f5, %f5, %f7;\n"
"    mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5;\n"
"    st.shared.f32 [%rd15], %f5; add.f32 %f8, %f8, %f5; add.u32 %r10, %r10, 128; bra AT_EXL;\n"
"AT_SMR:\n"
"    st.shared.f32 [%rd17], %f8; bar.sync 0; mov.u32 %r13, 64;\n"
"AT_SR:\n"
"    setp.eq.u32 %p3, %r13, 0; @%p3 bra AT_VAL;\n"
"    setp.lt.u32 %p4, %r1, %r13; @!%p4 bra AT_SRS;\n"
"    add.u32 %r14, %r1, %r13; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd16, %rd14;\n"
"    ld.shared.f32 %f5, [%rd17]; ld.shared.f32 %f6, [%rd15]; add.f32 %f5, %f5, %f6; st.shared.f32 [%rd17], %f5;\n"
"AT_SRS:\n"
"    bar.sync 0; shr.u32 %r13, %r13, 1; bra AT_SR;\n"
"AT_VAL:\n"
"    ld.shared.f32 %f9, [%rd16]; rcp.rn.f32 %f10, %f9;\n"
"    ld.param.u64 %rd5, [p_vcache]; mov.f32 %f11, 0f00000000; mov.u32 %r10, 0;\n"
"AT_VL:\n"
"    setp.ge.u32 %p5, %r10, %r2; @%p5 bra AT_WR;\n"
"    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14; ld.shared.f32 %f12, [%rd15];\n"
"    mul.lo.u32 %r11, %r10, %r7; add.u32 %r11, %r11, %r8; add.u32 %r11, %r11, %r1;\n"
"    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 1; add.u64 %rd8, %rd5, %rd7;\n"
"    ld.global.u16 %r15, [%rd8]; shl.b32 %r15, %r15, 16; mov.b32 %f13, %r15;\n"
"    fma.rn.f32 %f11, %f12, %f13, %f11; add.u32 %r10, %r10, 1; bra AT_VL;\n"
"AT_WR:\n"
"    mul.f32 %f11, %f11, %f10;\n"
"    ld.param.u64 %rd0, [p_out]; cvt.u64.u32 %rd1, %r9; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    st.global.f32 [%rd1], %f11; ret;\n"
"}\n"
"\n"
".visible .entry qwen_swiglu(.param .u64 p_gate, .param .u64 p_up, .param .u32 p_n) {\n"
"    .reg .pred %p0; .reg .u32 %r<5>; .reg .f32 %f<6>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_SG;\n"
"    ld.param.u64 %rd0, [p_gate]; ld.param.u64 %rd1, [p_up]; cvt.u64.u32 %rd2, %r3; shl.b64 %rd2, %rd2, 2;\n"
"    add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;\n"
"    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4];\n"
"    neg.f32 %f2, %f0; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;\n"
"    add.f32 %f2, %f2, 0f3F800000; rcp.rn.f32 %f3, %f2; mul.f32 %f4, %f0, %f3; mul.f32 %f5, %f4, %f1;\n"
"    st.global.f32 [%rd3], %f5;\n"
"E_SG: ret;\n"
"}\n"
"\n"
".visible .entry qwen_add_res(.param .u64 p_dst, .param .u64 p_src, .param .u32 p_n) {\n"
"    .reg .pred %p0; .reg .u32 %r<5>; .reg .f32 %f<3>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_AR;\n"
"    ld.param.u64 %rd0, [p_dst]; ld.param.u64 %rd1, [p_src]; cvt.u64.u32 %rd2, %r3; shl.b64 %rd2, %rd2, 2;\n"
"    add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;\n"
"    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; add.f32 %f2, %f0, %f1; st.global.f32 [%rd3], %f2;\n"
"E_AR: ret;\n"
"}\n"
"\n"
"/* === ALL-28-LAYER LIVE CAUSAL SELF-CATALYTIC ATTENTION OVER Z/2^32Z (T <= 256) === */\n"
"/* Grid=(T, 28, 1), Block=128; Q[T, 28, 128] (token-major), K[T, 4, 128] (token-major) */\n"
".visible .entry causal_softmax_pm_z32(\n"
"    .param .u64 p_D, .param .u64 p_Q, .param .u64 p_K, .param .u32 p_T, .param .u32 p_mode\n"
") {\n"
"    .shared .align 4 .f32 sq[128];\n"
"    .shared .align 4 .f32 sc[256];\n"
"    .shared .align 4 .f32 sred[128];\n"
"    .reg .pred %p<7>; .reg .u32 %r<16>; .reg .f32 %f<12>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; /* i = query token 0..T-1 */\n"
"    mov.u32 %r1, %ctaid.y; /* h = head 0..27 */\n"
"    mov.u32 %r2, %tid.x;   /* tid = 0..127 */\n"
"    ld.param.u32 %r3, [p_T]; ld.param.u32 %r4, [p_mode];\n"
"    div.u32 %r5, %r1, 7;   /* kh = h / 7 */\n"
"    /* Load Q[i, h, tid] into sq[tid] (stride per token = 3584 floats) */\n"
"    mul.lo.u32 %r6, %r0, 3584; shl.b32 %r7, %r1, 7; add.u32 %r6, %r6, %r7; add.u32 %r6, %r6, %r2;\n"
"    ld.param.u64 %rd0, [p_Q]; cvt.u64.u32 %rd1, %r6; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    ld.global.f32 %f0, [%rd1];\n"
"    mov.u64 %rd2, sq; cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n"
"    st.shared.f32 [%rd4], %f0; bar.sync 0;\n"
"    ld.param.u64 %rd5, [p_K]; mov.u64 %rd6, sc; mov.u32 %r8, %r2;\n"
"CS_SC:\n"
"    setp.gt.u32 %p0, %r8, %r0; @%p0 bra CS_MX0;\n"
"    mul.lo.u32 %r9, %r8, 512; shl.b32 %r10, %r5, 7; add.u32 %r9, %r9, %r10;\n"
"    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd8, %rd5, %rd7;\n"
"    mov.f32 %f1, 0f00000000; mov.u32 %r11, 0;\n"
"CS_DOT:\n"
"    setp.ge.u32 %p1, %r11, 128; @%p1 bra CS_DS;\n"
"    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2;\n"
"    add.u64 %rd10, %rd2, %rd9; ld.shared.f32 %f2, [%rd10];\n"
"    add.u64 %rd11, %rd8, %rd9; ld.global.f32 %f3, [%rd11];\n"
"    fma.rn.f32 %f1, %f2, %f3, %f1; add.u32 %r11, %r11, 1; bra CS_DOT;\n"
"CS_DS:\n"
"    mul.f32 %f1, %f1, 0f3DB504F3;\n"
"    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd6, %rd12; st.shared.f32 [%rd13], %f1;\n"
"    add.u32 %r8, %r8, 128; bra CS_SC;\n"
"CS_MX0:\n"
"    bar.sync 0; mov.f32 %f4, 0fFF7FFFFF; mov.u32 %r8, %r2;\n"
"CS_MXL:\n"
"    setp.gt.u32 %p0, %r8, %r0; @%p0 bra CS_MXR;\n"
"    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd6, %rd12;\n"
"    ld.shared.f32 %f5, [%rd13]; max.f32 %f4, %f4, %f5; add.u32 %r8, %r8, 128; bra CS_MXL;\n"
"CS_MXR:\n"
"    mov.u64 %rd14, sred; add.u64 %rd15, %rd14, %rd3; st.shared.f32 [%rd15], %f4; bar.sync 0; mov.u32 %r12, 64;\n"
"CS_MR:\n"
"    setp.eq.u32 %p2, %r12, 0; @%p2 bra CS_EX0;\n"
"    setp.lt.u32 %p3, %r2, %r12; @!%p3 bra CS_MRS;\n"
"    add.u32 %r13, %r2, %r12; cvt.u64.u32 %rd12, %r13; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd14, %rd12;\n"
"    ld.shared.f32 %f5, [%rd15]; ld.shared.f32 %f6, [%rd13]; max.f32 %f5, %f5, %f6; st.shared.f32 [%rd15], %f5;\n"
"CS_MRS:\n"
"    bar.sync 0; shr.u32 %r12, %r12, 1; bra CS_MR;\n"
"CS_EX0:\n"
"    ld.shared.f32 %f7, [%rd14]; bar.sync 0; mov.f32 %f8, 0f00000000; mov.u32 %r8, %r2;\n"
"CS_EXL:\n"
"    setp.gt.u32 %p0, %r8, %r0; @%p0 bra CS_SMR;\n"
"    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd6, %rd12;\n"
"    ld.shared.f32 %f5, [%rd13]; sub.f32 %f5, %f5, %f7;\n"
"    mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5;\n"
"    st.shared.f32 [%rd13], %f5; add.f32 %f8, %f8, %f5; add.u32 %r8, %r8, 128; bra CS_EXL;\n"
"CS_SMR:\n"
"    st.shared.f32 [%rd15], %f8; bar.sync 0; mov.u32 %r12, 64;\n"
"CS_SR:\n"
"    setp.eq.u32 %p2, %r12, 0; @%p2 bra CS_WR0;\n"
"    setp.lt.u32 %p3, %r2, %r12; @!%p3 bra CS_SRS;\n"
"    add.u32 %r13, %r2, %r12; cvt.u64.u32 %rd12, %r13; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd14, %rd12;\n"
"    ld.shared.f32 %f5, [%rd15]; ld.shared.f32 %f6, [%rd13]; add.f32 %f5, %f5, %f6; st.shared.f32 [%rd15], %f5;\n"
"CS_SRS:\n"
"    bar.sync 0; shr.u32 %r12, %r12, 1; bra CS_SR;\n"
"CS_WR0:\n"
"    ld.shared.f32 %f9, [%rd14]; rcp.rn.f32 %f10, %f9; mul.f32 %f10, %f10, 0f49800000; /* 2^20 / Z */\n"
"    ld.param.u64 %rd0, [p_D];\n"
"    mul.lo.u32 %r14, %r1, %r3; add.u32 %r14, %r14, %r0; mul.lo.u32 %r14, %r14, %r3;\n"
"    mov.u32 %r8, %r2;\n"
"CS_WRL:\n"
"    setp.ge.u32 %p0, %r8, %r3; @%p0 bra E_CS;\n"
"    setp.gt.u32 %p4, %r8, %r0; @%p4 bra CS_UP;\n"
"    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd6, %rd12;\n"
"    ld.shared.f32 %f11, [%rd13]; mul.f32 %f11, %f11, %f10; cvt.rni.u32.f32 %r15, %f11;\n"
"    add.u32 %r9, %r14, %r8; cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd8, %rd0, %rd7;\n"
"    setp.eq.u32 %p5, %r4, 0; @%p5 bra CS_CLN;\n"
"    ld.global.u32 %r10, [%rd8];\n"
"    setp.eq.u32 %p6, %r4, 1; @%p6 bra CS_ADD;\n"
"    sub.u32 %r10, %r10, %r15; st.global.u32 [%rd8], %r10; bra CS_NX;\n"
"CS_ADD:\n"
"    add.u32 %r10, %r10, %r15; st.global.u32 [%rd8], %r10; bra CS_NX;\n"
"CS_UP:\n"
"    /* Upper triangle j > i: skip RMW in add/sub modes (1/2); zero only in clean mode (0)! */\n"
"    setp.ne.u32 %p5, %r4, 0; @%p5 bra CS_NX;\n"
"    mov.u32 %r15, 0;\n"
"    add.u32 %r9, %r14, %r8; cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd8, %rd0, %rd7;\n"
"CS_CLN:\n"
"    st.global.u32 [%rd8], %r15;\n"
"CS_NX:\n"
"    add.u32 %r8, %r8, 128; bra CS_WRL;\n"
"E_CS: ret;\n"
"}\n"
"\n"
"/* Causal D @ V_q mod 2^32: Grid=(T, 28, 1), Block=128; Vq[T, 4, 128] int16 -> Y[T, 28, 128] u32 */\n"
".visible .entry causal_dv_z32(.param .u64 p_D, .param .u64 p_Vq, .param .u64 p_Y, .param .u32 p_T) {\n"
"    .reg .pred %p0; .reg .s32 %rs0; .reg .u32 %r<12>; .reg .u64 %rd<10>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ctaid.y; mov.u32 %r2, %tid.x; ld.param.u32 %r3, [p_T];\n"
"    div.u32 %r4, %r1, 7;\n"
"    ld.param.u64 %rd0, [p_D]; ld.param.u64 %rd1, [p_Vq];\n"
"    mul.lo.u32 %r5, %r1, %r3; add.u32 %r5, %r5, %r0; mul.lo.u32 %r5, %r5, %r3;\n"
"    cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2; add.u64 %rd0, %rd0, %rd2;\n"
"    shl.b32 %r6, %r4, 7; add.u32 %r6, %r6, %r2; cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 1; add.u64 %rd1, %rd1, %rd3;\n"
"    mov.u32 %r7, 0; mov.u32 %r8, 0;\n"
"CDV_L:\n"
"    setp.ge.u32 %p0, %r8, %r3; @%p0 bra CDV_ST;\n"
"    cvt.u64.u32 %rd4, %r8; shl.b64 %rd5, %rd4, 2; add.u64 %rd5, %rd0, %rd5; ld.global.u32 %r9, [%rd5];\n"
"    mul.lo.u32 %r10, %r8, 512; cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd1, %rd6;\n"
"    ld.global.s16 %rs0, [%rd6]; mov.b32 %r11, %rs0;\n"
"    mad.lo.u32 %r7, %r9, %r11, %r7; add.u32 %r8, %r8, 1; bra CDV_L;\n"
"CDV_ST:\n"
"    mul.lo.u32 %r10, %r0, 3584; shl.b32 %r11, %r1, 7; add.u32 %r10, %r10, %r11; add.u32 %r10, %r10, %r2;\n"
"    ld.param.u64 %rd7, [p_Y]; cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;\n"
"    st.global.u32 [%rd7], %r7; ret;\n"
"}\n"
"\n"
"/* Causal H2O Column Sum mod 2^32: Grid=(1, 28, 1), Block=256 */\n"
".visible .entry causal_h2o_z32(.param .u64 p_D, .param .u64 p_C, .param .u32 p_T) {\n"
"    .reg .pred %p<2>; .reg .u32 %r<10>; .reg .u64 %rd<8>;\n"
"    mov.u32 %r0, %tid.x; mov.u32 %r1, %ctaid.y; ld.param.u32 %r2, [p_T];\n"
"    setp.ge.u32 %p0, %r0, %r2; @%p0 bra E_CH2O;\n"
"    ld.param.u64 %rd0, [p_D];\n"
"    mul.lo.u32 %r3, %r1, %r2; mul.lo.u32 %r3, %r3, %r2; add.u32 %r3, %r3, %r0;\n"
"    cvt.u64.u32 %rd1, %r3; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;\n"
"    cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2;\n"
"    mov.u32 %r4, 0; mov.u32 %r5, 0;\n"
"CH2O_L:\n"
"    setp.ge.u32 %p1, %r5, %r2; @%p1 bra CH2O_ST;\n"
"    ld.global.u32 %r6, [%rd0]; add.u32 %r4, %r4, %r6; add.u64 %rd0, %rd0, %rd2;\n"
"    add.u32 %r5, %r5, 1; bra CH2O_L;\n"
"CH2O_ST:\n"
"    ld.param.u64 %rd3, [p_C]; mul.lo.u32 %r7, %r1, %r2; add.u32 %r7, %r7, %r0;\n"
"    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 2; add.u64 %rd3, %rd3, %rd4; st.global.u32 [%rd3], %r4;\n"
"E_CH2O: ret;\n"
"}\n"
"\n"
"/* Dequantize (int32)(Y1 - Y0) * scale -> FP32 out[n] */\n"
".visible .entry dequant_y_z32(.param .u64 p_Y1, .param .u64 p_Y0, .param .u64 p_out, .param .f32 p_sc, .param .u32 p_n) {\n"
"    .reg .pred %p0; .reg .s32 %rs0; .reg .u32 %r<8>; .reg .f32 %f<3>; .reg .u64 %rd<8>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_DQ;\n"
"    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n"
"    ld.param.u64 %rd1, [p_Y1]; add.u64 %rd1, %rd1, %rd0; ld.global.u32 %r5, [%rd1];\n"
"    ld.param.u64 %rd2, [p_Y0]; add.u64 %rd2, %rd2, %rd0; ld.global.u32 %r6, [%rd2];\n"
"    sub.u32 %r7, %r5, %r6; mov.b32 %rs0, %r7; cvt.rn.f32.s32 %f0, %rs0;\n"
"    ld.param.f32 %f1, [p_sc]; mul.f32 %f2, %f0, %f1;\n"
"    ld.param.u64 %rd3, [p_out]; add.u64 %rd3, %rd3, %rd0; st.global.f32 [%rd3], %f2;\n"
"E_DQ: ret;\n"
"}\n"
"\n"
".visible .entry merkle_hash_u64(.param .u64 p_buf, .param .u64 p_nwords, .param .u64 p_out) {\n"
"    .reg .pred %p0; .reg .u32 %r<4>; .reg .u64 %rd<12>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u64 %rd0, [p_buf]; ld.param.u64 %rd1, [p_nwords];\n"
"    cvt.u64.u32 %rd2, %r3; mov.u64 %rd3, 0x9E3779B97F4A7C15; mul.lo.u64 %rd4, %rd2, 0xBF58476D1CE4E5B9; xor.b64 %rd3, %rd3, %rd4;\n"
"MK_L:\n"
"    setp.ge.u64 %p0, %rd2, %rd1; @%p0 bra MK_D;\n"
"    shl.b64 %rd5, %rd2, 3; add.u64 %rd6, %rd0, %rd5; ld.global.u64 %rd7, [%rd6];\n"
"    xor.b64 %rd3, %rd3, %rd7; mul.lo.u64 %rd3, %rd3, 0x94D049BB133111EB; shr.u64 %rd8, %rd3, 29; xor.b64 %rd3, %rd3, %rd8;\n"
"    add.u64 %rd2, %rd2, 65536; bra MK_L;\n"
"MK_D:\n"
"    ld.param.u64 %rd9, [p_out]; cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 3; add.u64 %rd11, %rd9, %rd10; st.global.u64 [%rd11], %rd3; ret;\n"
"}\n";

/* =========================================================================
 * PTX MODULE 2: V29 Exact 4K-Context Vectorized Z/2^32Z Self-Catalytic Attention Kernels
 * ========================================================================= */
static const char PTX_V29_4K_ATTN[] =
".version 7.1\n"
".target sm_86\n"
".address_size 64\n"
"\n"
".visible .entry selfcat_attn_ring_softmax_pass1(\n"
"    .param .u64 p_Q, .param .u64 p_K, .param .u64 p_row_max, .param .u64 p_row_invz\n"
") {\n"
"    .shared .align 16 .f32 sQ[4224];\n"
"    .shared .align 16 .f32 sK[4224];\n"
"    .reg .pred %p<4>; .reg .u32 %r<20>; .reg .f32 %f<42>; .reg .u64 %rd<24>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 4; and.b32 %r2, %r0, 15;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r6, %r3, 5;\n"
"    mov.u32 %r4, %ctaid.y; div.u32 %r5, %r4, 7;\n"
"    shl.b32 %r7, %r4, 8; add.u32 %r7, %r7, %r6;\n"
"    ld.param.u64 %rd0, [p_Q]; cvt.u64.u32 %rd1, %r7; shl.b64 %rd1, %rd1, 9; add.u64 %rd1, %rd0, %rd1;\n"
"    mov.u64 %rd2, sQ; mov.u32 %r8, 0;\n"
"P1_LQ:\n"
"    setp.ge.u32 %p0, %r8, 1024; @%p0 bra P1_LQ_D;\n"
"    add.u32 %r9, %r8, %r0; shr.u32 %r13, %r9, 5; and.b32 %r14, %r9, 31;\n"
"    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 4; add.u64 %rd4, %rd1, %rd3;\n"
"    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n"
"    mul.lo.u32 %r15, %r13, 33; add.u32 %r15, %r15, %r14;\n"
"    cvt.u64.u32 %rd5, %r15; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd2, %rd5;\n"
"    st.shared.v4.f32 [%rd5], {%f0, %f1, %f2, %f3}; add.u32 %r8, %r8, 256; bra P1_LQ;\n"
"P1_LQ_D:\n"
"    bar.sync 0;\n"
"    mul.lo.u32 %r13, %r1, 528; cvt.u64.u32 %rd6, %r13; add.u64 %rd6, %rd2, %rd6; add.u64 %rd18, %rd6, 8448;\n"
"    mov.u64 %rd7, sK;\n"
"    mul.lo.u32 %r14, %r2, 528; cvt.u64.u32 %rd8, %r14; add.u64 %rd8, %rd7, %rd8; add.u64 %rd19, %rd8, 8448;\n"
"    ld.param.u64 %rd9, [p_K]; cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 21; add.u64 %rd9, %rd9, %rd10;\n"
"    mov.f32 %f30, 0fF149F2CA; mov.f32 %f31, 0f00000000; mov.f32 %f32, 0fF149F2CA; mov.f32 %f33, 0f00000000;\n"
"    mov.u32 %r10, 0;\n"
"P1_JB:\n"
"    setp.ge.u32 %p1, %r10, 4096; @%p1 bra P1_RED;\n"
"    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 9; add.u64 %rd11, %rd9, %rd11; mov.u32 %r8, 0;\n"
"P1_LK:\n"
"    setp.ge.u32 %p0, %r8, 1024; @%p0 bra P1_LK_D;\n"
"    add.u32 %r9, %r8, %r0; shr.u32 %r13, %r9, 5; and.b32 %r14, %r9, 31;\n"
"    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 4; add.u64 %rd4, %rd11, %rd3;\n"
"    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n"
"    mul.lo.u32 %r15, %r13, 33; add.u32 %r15, %r15, %r14;\n"
"    cvt.u64.u32 %rd5, %r15; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd7, %rd5;\n"
"    st.shared.v4.f32 [%rd5], {%f0, %f1, %f2, %f3}; add.u32 %r8, %r8, 256; bra P1_LK;\n"
"P1_LK_D:\n"
"    bar.sync 0; mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.u32 %r11, 0;\n"
"P1_DOT:\n"
"    setp.ge.u32 %p2, %r11, 512; @%p2 bra P1_DOT_D;\n"
"    cvt.u64.u32 %rd12, %r11; add.u64 %rd13, %rd6, %rd12; add.u64 %rd20, %rd18, %rd12; add.u64 %rd14, %rd8, %rd12; add.u64 %rd21, %rd19, %rd12;\n"
"    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13]; ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd20];\n"
"    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [%rd14]; ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];\n"
"    fma.rn.f32 %f20, %f0, %f8, %f20; fma.rn.f32 %f21, %f0, %f12, %f21; fma.rn.f32 %f22, %f4, %f8, %f22; fma.rn.f32 %f23, %f4, %f12, %f23;\n"
"    fma.rn.f32 %f20, %f1, %f9, %f20; fma.rn.f32 %f21, %f1, %f13, %f21; fma.rn.f32 %f22, %f5, %f9, %f22; fma.rn.f32 %f23, %f5, %f13, %f23;\n"
"    fma.rn.f32 %f20, %f2, %f10, %f20; fma.rn.f32 %f21, %f2, %f14, %f21; fma.rn.f32 %f22, %f6, %f10, %f22; fma.rn.f32 %f23, %f6, %f14, %f23;\n"
"    fma.rn.f32 %f20, %f3, %f11, %f20; fma.rn.f32 %f21, %f3, %f15, %f21; fma.rn.f32 %f22, %f7, %f11, %f22; fma.rn.f32 %f23, %f7, %f15, %f23;\n"
"    add.u32 %r11, %r11, 16; bra P1_DOT;\n"
"P1_DOT_D:\n"
"    mul.f32 %f20, %f20, 0f3DB504F3; mul.f32 %f21, %f21, 0f3DB504F3; mul.f32 %f22, %f22, 0f3DB504F3; mul.f32 %f23, %f23, 0f3DB504F3;\n"
"    max.f32 %f24, %f20, %f21; max.f32 %f25, %f30, %f24;\n"
"    sub.f32 %f26, %f30, %f25; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f27, %f26;\n"
"    sub.f32 %f28, %f20, %f25; mul.f32 %f28, %f28, 0f3FB8AA3B; ex2.approx.f32 %f29, %f28;\n"
"    sub.f32 %f26, %f21, %f25; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f28, %f26;\n"
"    add.f32 %f29, %f29, %f28; fma.rn.f32 %f31, %f31, %f27, %f29; mov.f32 %f30, %f25;\n"
"    max.f32 %f24, %f22, %f23; max.f32 %f25, %f32, %f24;\n"
"    sub.f32 %f26, %f32, %f25; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f27, %f26;\n"
"    sub.f32 %f28, %f22, %f25; mul.f32 %f28, %f28, 0f3FB8AA3B; ex2.approx.f32 %f29, %f28;\n"
"    sub.f32 %f26, %f23, %f25; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f28, %f26;\n"
"    add.f32 %f29, %f29, %f28; fma.rn.f32 %f33, %f33, %f27, %f29; mov.f32 %f32, %f25;\n"
"    bar.sync 0; add.u32 %r10, %r10, 32; bra P1_JB;\n"
"P1_RED:\n"
"    mov.f32 %f34, %f30;\n"
"    shfl.sync.bfly.b32 %f35, %f34, 8, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f34, 4, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f34, 2, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f34, 1, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;\n"
"    sub.f32 %f26, %f30, %f34; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f27, %f26; mul.f32 %f36, %f31, %f27;\n"
"    shfl.sync.bfly.b32 %f35, %f36, 8, 0x1f, 0xffffffff; add.f32 %f36, %f36, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f36, 4, 0x1f, 0xffffffff; add.f32 %f36, %f36, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f36, 2, 0x1f, 0xffffffff; add.f32 %f36, %f36, %f35;\n"
"    shfl.sync.bfly.b32 %f35, %f36, 1, 0x1f, 0xffffffff; add.f32 %f36, %f36, %f35;\n"
"    mov.f32 %f37, %f32;\n"
"    shfl.sync.bfly.b32 %f38, %f37, 8, 0x1f, 0xffffffff; max.f32 %f37, %f37, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f37, 4, 0x1f, 0xffffffff; max.f32 %f37, %f37, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f37, 2, 0x1f, 0xffffffff; max.f32 %f37, %f37, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f37, 1, 0x1f, 0xffffffff; max.f32 %f37, %f37, %f38;\n"
"    sub.f32 %f26, %f32, %f37; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f27, %f26; mul.f32 %f39, %f33, %f27;\n"
"    shfl.sync.bfly.b32 %f38, %f39, 8, 0x1f, 0xffffffff; add.f32 %f39, %f39, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f39, 4, 0x1f, 0xffffffff; add.f32 %f39, %f39, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f39, 2, 0x1f, 0xffffffff; add.f32 %f39, %f39, %f38;\n"
"    shfl.sync.bfly.b32 %f38, %f39, 1, 0x1f, 0xffffffff; add.f32 %f39, %f39, %f38;\n"
"    setp.ne.u32 %p3, %r2, 0; @%p3 bra E_P1;\n"
"    add.u32 %r12, %r7, %r1; cvt.u64.u32 %rd15, %r12; shl.b64 %rd15, %rd15, 2;\n"
"    ld.param.u64 %rd16, [p_row_max]; add.u64 %rd16, %rd16, %rd15;\n"
"    ld.param.u64 %rd17, [p_row_invz]; add.u64 %rd17, %rd17, %rd15;\n"
"    st.global.f32 [%rd16], %f34; st.global.f32 [%rd16 + 64], %f37;\n"
"    rcp.rn.f32 %f40, %f36; rcp.rn.f32 %f41, %f39;\n"
"    st.global.f32 [%rd17], %f40; st.global.f32 [%rd17 + 64], %f41;\n"
"E_P1: ret;\n"
"}\n"
"\n"
".visible .entry selfcat_attn_ring_softmax_pm(\n"
"    .param .u64 p_D, .param .u64 p_Q, .param .u64 p_K,\n"
"    .param .u64 p_row_max, .param .u64 p_row_invz, .param .u32 p_mode\n"
") {\n"
"    .shared .align 16 .f32 sQ[4224];\n"
"    .shared .align 16 .f32 sK[4224];\n"
"    .reg .pred %p<6>; .reg .u32 %r<26>; .reg .f32 %f<36>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 4; and.b32 %r2, %r0, 15;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r6, %r3, 5; mov.u32 %r4, %ctaid.y; div.u32 %r5, %r4, 7;\n"
"    shl.b32 %r7, %r4, 8; add.u32 %r7, %r7, %r6; ld.param.u32 %r16, [p_mode];\n"
"    add.u32 %r12, %r7, %r1; cvt.u64.u32 %rd15, %r12; shl.b64 %rd15, %rd15, 2;\n"
"    ld.param.u64 %rd16, [p_row_max]; add.u64 %rd16, %rd16, %rd15;\n"
"    ld.param.u64 %rd17, [p_row_invz]; add.u64 %rd17, %rd17, %rd15;\n"
"    ld.global.f32 %f30, [%rd16]; ld.global.f32 %f32, [%rd16 + 64];\n"
"    ld.global.f32 %f31, [%rd17]; ld.global.f32 %f33, [%rd17 + 64];\n"
"    mul.f32 %f31, %f31, 0f49800000; mul.f32 %f33, %f33, 0f49800000;\n"
"    ld.param.u64 %rd0, [p_Q]; cvt.u64.u32 %rd1, %r7; shl.b64 %rd1, %rd1, 9; add.u64 %rd1, %rd0, %rd1;\n"
"    mov.u64 %rd2, sQ; mov.u32 %r8, 0;\n"
"P2_LQ:\n"
"    setp.ge.u32 %p0, %r8, 1024; @%p0 bra P2_LQ_D;\n"
"    add.u32 %r9, %r8, %r0; shr.u32 %r13, %r9, 5; and.b32 %r14, %r9, 31;\n"
"    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 4; add.u64 %rd4, %rd1, %rd3;\n"
"    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n"
"    mul.lo.u32 %r15, %r13, 33; add.u32 %r15, %r15, %r14;\n"
"    cvt.u64.u32 %rd5, %r15; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd2, %rd5;\n"
"    st.shared.v4.f32 [%rd5], {%f0, %f1, %f2, %f3}; add.u32 %r8, %r8, 256; bra P2_LQ;\n"
"P2_LQ_D:\n"
"    bar.sync 0;\n"
"    mul.lo.u32 %r13, %r1, 528; cvt.u64.u32 %rd6, %r13; add.u64 %rd6, %rd2, %rd6; add.u64 %rd18, %rd6, 8448;\n"
"    mov.u64 %rd7, sK; mul.lo.u32 %r14, %r2, 528; cvt.u64.u32 %rd8, %r14; add.u64 %rd8, %rd7, %rd8; add.u64 %rd19, %rd8, 8448;\n"
"    ld.param.u64 %rd9, [p_K]; cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 21; add.u64 %rd9, %rd9, %rd10;\n"
"    ld.param.u64 %rd22, [p_D]; cvt.u64.u32 %rd23, %r12; shl.b64 %rd23, %rd23, 14; add.u64 %rd22, %rd22, %rd23;\n"
"    cvt.u64.u32 %rd23, %r2; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23; add.u64 %rd24, %rd22, 262144;\n"
"    mov.u32 %r10, 0;\n"
"P2_JB:\n"
"    setp.ge.u32 %p1, %r10, 4096; @%p1 bra E_P2;\n"
"    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 9; add.u64 %rd11, %rd9, %rd11; mov.u32 %r8, 0;\n"
"P2_LK:\n"
"    setp.ge.u32 %p0, %r8, 1024; @%p0 bra P2_LK_D;\n"
"    add.u32 %r9, %r8, %r0; shr.u32 %r13, %r9, 5; and.b32 %r14, %r9, 31;\n"
"    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 4; add.u64 %rd4, %rd11, %rd3;\n"
"    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n"
"    mul.lo.u32 %r15, %r13, 33; add.u32 %r15, %r15, %r14;\n"
"    cvt.u64.u32 %rd5, %r15; shl.b64 %rd5, %rd5, 4; add.u64 %rd5, %rd7, %rd5;\n"
"    st.shared.v4.f32 [%rd5], {%f0, %f1, %f2, %f3}; add.u32 %r8, %r8, 256; bra P2_LK;\n"
"P2_LK_D:\n"
"    bar.sync 0; mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.u32 %r11, 0;\n"
"P2_DOT:\n"
"    setp.ge.u32 %p2, %r11, 512; @%p2 bra P2_DOT_D;\n"
"    cvt.u64.u32 %rd12, %r11; add.u64 %rd13, %rd6, %rd12; add.u64 %rd20, %rd18, %rd12; add.u64 %rd14, %rd8, %rd12; add.u64 %rd21, %rd19, %rd12;\n"
"    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13]; ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd20];\n"
"    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [%rd14]; ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];\n"
"    fma.rn.f32 %f20, %f0, %f8, %f20; fma.rn.f32 %f21, %f0, %f12, %f21; fma.rn.f32 %f22, %f4, %f8, %f22; fma.rn.f32 %f23, %f4, %f12, %f23;\n"
"    fma.rn.f32 %f20, %f1, %f9, %f20; fma.rn.f32 %f21, %f1, %f13, %f21; fma.rn.f32 %f22, %f5, %f9, %f22; fma.rn.f32 %f23, %f5, %f13, %f23;\n"
"    fma.rn.f32 %f20, %f2, %f10, %f20; fma.rn.f32 %f21, %f2, %f14, %f21; fma.rn.f32 %f22, %f6, %f10, %f22; fma.rn.f32 %f23, %f6, %f14, %f23;\n"
"    fma.rn.f32 %f20, %f3, %f11, %f20; fma.rn.f32 %f21, %f3, %f15, %f21; fma.rn.f32 %f22, %f7, %f11, %f22; fma.rn.f32 %f23, %f7, %f15, %f23;\n"
"    add.u32 %r11, %r11, 16; bra P2_DOT;\n"
"P2_DOT_D:\n"
"    mul.f32 %f20, %f20, 0f3DB504F3; mul.f32 %f21, %f21, 0f3DB504F3; mul.f32 %f22, %f22, 0f3DB504F3; mul.f32 %f23, %f23, 0f3DB504F3;\n"
"    sub.f32 %f24, %f20, %f30; mul.f32 %f24, %f24, 0f3FB8AA3B; ex2.approx.f32 %f25, %f24; mul.f32 %f25, %f25, %f31; cvt.rni.u32.f32 %r17, %f25;\n"
"    sub.f32 %f26, %f21, %f30; mul.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.f32 %f27, %f26; mul.f32 %f27, %f27, %f31; cvt.rni.u32.f32 %r18, %f27;\n"
"    sub.f32 %f28, %f22, %f32; mul.f32 %f28, %f28, 0f3FB8AA3B; ex2.approx.f32 %f29, %f28; mul.f32 %f29, %f29, %f33; cvt.rni.u32.f32 %r19, %f29;\n"
"    sub.f32 %f34, %f23, %f32; mul.f32 %f34, %f34, 0f3FB8AA3B; ex2.approx.f32 %f35, %f34; mul.f32 %f35, %f35, %f33; cvt.rni.u32.f32 %r20, %f35;\n"
"    cvt.u64.u32 %rd23, %r10; shl.b64 %rd23, %rd23, 2; add.u64 %rd25, %rd22, %rd23; add.u64 %rd23, %rd24, %rd23;\n"
"    setp.eq.u32 %p3, %r16, 0; @%p3 bra P2_CLEAN;\n"
"    ld.global.u32 %r21, [%rd25]; ld.global.u32 %r22, [%rd25 + 64]; ld.global.u32 %r23, [%rd23]; ld.global.u32 %r24, [%rd23 + 64];\n"
"    setp.eq.u32 %p4, %r16, 1; @%p4 bra P2_ADD;\n"
"    sub.u32 %r21, %r21, %r17; st.global.u32 [%rd25], %r21; sub.u32 %r22, %r22, %r18; st.global.u32 [%rd25 + 64], %r22;\n"
"    sub.u32 %r23, %r23, %r19; st.global.u32 [%rd23], %r23; sub.u32 %r24, %r24, %r20; st.global.u32 [%rd23 + 64], %r24; bra P2_NX;\n"
"P2_ADD:\n"
"    add.u32 %r21, %r21, %r17; st.global.u32 [%rd25], %r21; add.u32 %r22, %r22, %r18; st.global.u32 [%rd25 + 64], %r22;\n"
"    add.u32 %r23, %r23, %r19; st.global.u32 [%rd23], %r23; add.u32 %r24, %r24, %r20; st.global.u32 [%rd23 + 64], %r24; bra P2_NX;\n"
"P2_CLEAN:\n"
"    st.global.u32 [%rd25], %r17; st.global.u32 [%rd25 + 64], %r18; st.global.u32 [%rd23], %r19; st.global.u32 [%rd23 + 64], %r20;\n"
"P2_NX:\n"
"    bar.sync 0; add.u32 %r10, %r10, 32; bra P2_JB;\n"
"E_P2: ret;\n"
"}\n"
"\n"
".visible .entry selfcat_attn_ring_dv_tiled(.param .u64 p_D, .param .u64 p_Vq, .param .u64 p_Y) {\n"
"    .shared .align 4 .u32 sD[1088];\n"
"    .shared .align 16 .u32 sV[1024];\n"
"    .reg .pred %p<2>; .reg .u32 %r<44>; .reg .s32 %rs<6>; .reg .u64 %rd<22>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 4; and.b32 %r2, %r0, 15;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 6; mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 6;\n"
"    mov.u32 %r5, %ctaid.z; div.u32 %r6, %r5, 7;\n"
"    shl.b32 %r7, %r5, 8; add.u32 %r7, %r7, %r4; add.u32 %r7, %r7, %r1;\n"
"    ld.param.u64 %rd0, [p_D]; cvt.u64.u32 %rd1, %r7; shl.b64 %rd1, %rd1, 14; add.u64 %rd0, %rd0, %rd1;\n"
"    cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2; add.u64 %rd0, %rd0, %rd2;\n"
"    ld.param.u64 %rd3, [p_Vq]; shl.b32 %r8, %r6, 12; add.u32 %r8, %r8, %r1;\n"
"    cvt.u64.u32 %rd4, %r8; shl.b64 %rd4, %rd4, 8; add.u64 %rd3, %rd3, %rd4;\n"
"    add.u32 %r9, %r3, %r2; cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 1; add.u64 %rd3, %rd3, %rd5;\n"
"    mov.u64 %rd6, sD; mul.lo.u32 %r10, %r1, 17; cvt.u64.u32 %rd9, %r10; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd6, %rd9;\n"
"    add.u32 %r10, %r10, %r2; cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd6, %rd8;\n"
"    mov.u64 %rd10, sV; shl.b32 %r10, %r1, 6; add.u32 %r10, %r10, %r2;\n"
"    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n"
"    cvt.u64.u32 %rd12, %r2; shl.b64 %rd12, %rd12, 4; add.u64 %rd12, %rd10, %rd12;\n"
"    mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0; mov.u32 %r14, 0;\n"
"    mov.u32 %r15, 0; mov.u32 %r16, 0; mov.u32 %r17, 0; mov.u32 %r18, 0;\n"
"    mov.u32 %r19, 0; mov.u32 %r20, 0; mov.u32 %r21, 0; mov.u32 %r22, 0;\n"
"    mov.u32 %r23, 0; mov.u32 %r24, 0; mov.u32 %r25, 0; mov.u32 %r26, 0; mov.u32 %r27, 0;\n"
"DV_JB:\n"
"    setp.ge.u32 %p0, %r27, 4096; @%p0 bra DV_ST;\n"
"    cvt.u64.u32 %rd13, %r27; shl.b64 %rd14, %rd13, 2; add.u64 %rd14, %rd0, %rd14;\n"
"    ld.global.u32 %r28, [%rd14]; st.shared.u32 [%rd8], %r28;\n"
"    ld.global.u32 %r29, [%rd14 + 262144]; st.shared.u32 [%rd8 + 1088], %r29;\n"
"    ld.global.u32 %r30, [%rd14 + 524288]; st.shared.u32 [%rd8 + 2176], %r30;\n"
"    ld.global.u32 %r31, [%rd14 + 786432]; st.shared.u32 [%rd8 + 3264], %r31;\n"
"    shl.b64 %rd15, %rd13, 8; add.u64 %rd15, %rd3, %rd15;\n"
"    ld.global.s16 %rs0, [%rd15]; mov.b32 %r28, %rs0; st.shared.u32 [%rd11], %r28;\n"
"    ld.global.s16 %rs1, [%rd15 + 32]; mov.b32 %r29, %rs1; st.shared.u32 [%rd11 + 64], %r29;\n"
"    ld.global.s16 %rs2, [%rd15 + 64]; mov.b32 %r30, %rs2; st.shared.u32 [%rd11 + 128], %r30;\n"
"    ld.global.s16 %rs3, [%rd15 + 96]; mov.b32 %r31, %rs3; st.shared.u32 [%rd11 + 192], %r31;\n"
"    bar.sync 0; mov.u32 %r32, 0;\n"
"DV_K:\n"
"    setp.ge.u32 %p1, %r32, 16; @%p1 bra DV_K_D;\n"
"    cvt.u64.u32 %rd16, %r32; shl.b64 %rd17, %rd16, 2; add.u64 %rd18, %rd9, %rd17;\n"
"    shl.b64 %rd17, %rd16, 8; add.u64 %rd19, %rd12, %rd17;\n"
"    ld.shared.v4.u32 {%r33, %r34, %r35, %r36}, [%rd19];\n"
"    ld.shared.u32 %r37, [%rd18]; ld.shared.u32 %r38, [%rd18 + 1088]; ld.shared.u32 %r39, [%rd18 + 2176]; ld.shared.u32 %r40, [%rd18 + 3264];\n"
"    mad.lo.u32 %r11, %r37, %r33, %r11; mad.lo.u32 %r12, %r37, %r34, %r12; mad.lo.u32 %r13, %r37, %r35, %r13; mad.lo.u32 %r14, %r37, %r36, %r14;\n"
"    mad.lo.u32 %r15, %r38, %r33, %r15; mad.lo.u32 %r16, %r38, %r34, %r16; mad.lo.u32 %r17, %r38, %r35, %r17; mad.lo.u32 %r18, %r38, %r36, %r18;\n"
"    mad.lo.u32 %r19, %r39, %r33, %r19; mad.lo.u32 %r20, %r39, %r34, %r20; mad.lo.u32 %r21, %r39, %r35, %r21; mad.lo.u32 %r22, %r39, %r36, %r22;\n"
"    mad.lo.u32 %r23, %r40, %r33, %r23; mad.lo.u32 %r24, %r40, %r34, %r24; mad.lo.u32 %r25, %r40, %r35, %r25; mad.lo.u32 %r26, %r40, %r36, %r26;\n"
"    ld.shared.v4.u32 {%r33, %r34, %r35, %r36}, [%rd19 + 256];\n"
"    ld.shared.u32 %r37, [%rd18 + 4]; ld.shared.u32 %r38, [%rd18 + 1092]; ld.shared.u32 %r39, [%rd18 + 2180]; ld.shared.u32 %r40, [%rd18 + 3268];\n"
"    mad.lo.u32 %r11, %r37, %r33, %r11; mad.lo.u32 %r12, %r37, %r34, %r12; mad.lo.u32 %r13, %r37, %r35, %r13; mad.lo.u32 %r14, %r37, %r36, %r14;\n"
"    mad.lo.u32 %r15, %r38, %r33, %r15; mad.lo.u32 %r16, %r38, %r34, %r16; mad.lo.u32 %r17, %r38, %r35, %r17; mad.lo.u32 %r18, %r38, %r36, %r18;\n"
"    mad.lo.u32 %r19, %r39, %r33, %r19; mad.lo.u32 %r20, %r39, %r34, %r20; mad.lo.u32 %r21, %r39, %r35, %r21; mad.lo.u32 %r22, %r39, %r36, %r22;\n"
"    mad.lo.u32 %r23, %r40, %r33, %r23; mad.lo.u32 %r24, %r40, %r34, %r24; mad.lo.u32 %r25, %r40, %r35, %r25; mad.lo.u32 %r26, %r40, %r36, %r26;\n"
"    add.u32 %r32, %r32, 2; bra DV_K;\n"
"DV_K_D:\n"
"    bar.sync 0; add.u32 %r27, %r27, 16; bra DV_JB;\n"
"DV_ST:\n"
"    ld.param.u64 %rd20, [p_Y]; cvt.u64.u32 %rd21, %r7; shl.b64 %rd21, %rd21, 9; add.u64 %rd20, %rd20, %rd21;\n"
"    shl.b32 %r41, %r2, 2; add.u32 %r41, %r3, %r41; cvt.u64.u32 %rd21, %r41; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;\n"
"    st.global.v4.u32 [%rd20], {%r11, %r12, %r13, %r14}; st.global.v4.u32 [%rd20 + 8192], {%r15, %r16, %r17, %r18};\n"
"    st.global.v4.u32 [%rd20 + 16384], {%r19, %r20, %r21, %r22}; st.global.v4.u32 [%rd20 + 24576], {%r23, %r24, %r25, %r26};\n"
"    ret;\n"
"}\n"
"\n"
".visible .entry selfcat_attn_ring_h2o_colsum(.param .u64 p_D, .param .u64 p_C) {\n"
"    .reg .pred %p0; .reg .u32 %r<8>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 8; mov.u32 %r1, %tid.x; add.u32 %r2, %r0, %r1; mov.u32 %r3, %ctaid.y;\n"
"    ld.param.u64 %rd0, [p_D]; cvt.u64.u32 %rd1, %r3; shl.b64 %rd1, %rd1, 22; add.u64 %rd0, %rd0, %rd1;\n"
"    cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2; add.u64 %rd0, %rd0, %rd2; mov.u32 %r4, 0; mov.u32 %r5, 0;\n"
"H2O_L:\n"
"    setp.ge.u32 %p0, %r5, 256; @%p0 bra H2O_D;\n"
"    ld.global.u32 %r6, [%rd0]; add.u32 %r4, %r4, %r6; add.u64 %rd0, %rd0, 16384; add.u32 %r5, %r5, 1; bra H2O_L;\n"
"H2O_D:\n"
"    ld.param.u64 %rd3, [p_C]; cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 14; add.u64 %rd3, %rd3, %rd4;\n"
"    add.u64 %rd3, %rd3, %rd2; st.global.u32 [%rd3], %r4; ret;\n"
"}\n";

#define Q7_VOCAB   152064U
#define Q7_D       3584U
#define Q7_LAYERS  28U
#define Q7_QHEADS  28U
#define Q7_KVHEADS 4U
#define Q7_GQA     7U
#define Q7_HDIM    128U
#define Q7_KVDIM   512U
#define Q7_DFF     18944U
#define Q7_MAX_SEQ 16384U
#define Q7_MLP_BANK_BYTES (3ULL * Q7_DFF * Q7_D)
#define SC_QCHUNK  256U
#define SC_KCTX    4096U
#define SC_ATTN_BYTES ((uint64_t)Q7_QHEADS * SC_QCHUNK * SC_KCTX * 4ULL) /* 117,440,512 B = 112.00 MiB */

typedef struct {
    void *dl;
    fn_cuInit cuInit;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuCtxCreate_v2 cuCtxCreate;
    fn_cuCtxDestroy_v2 cuCtxDestroy;
    fn_cuStreamCreate cuStreamCreate;
    fn_cuStreamDestroy_v2 cuStreamDestroy;
    fn_cuStreamSynchronize cuStreamSynchronize;
    fn_cuStreamWaitEvent cuStreamWaitEvent;
    fn_cuEventCreate cuEventCreate;
    fn_cuEventDestroy_v2 cuEventDestroy;
    fn_cuEventRecord cuEventRecord;
    fn_cuMemAlloc_v2 cuMemAlloc;
    fn_cuMemFree_v2 cuMemFree;
    fn_cuMemGetInfo_v2 cuMemGetInfo;
    fn_cuMemAllocHost_v2 cuMemAllocHost;
    fn_cuMemFreeHost cuMemFreeHost;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
    fn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync;
    fn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync;
    fn_cuModuleLoadDataEx cuModuleLoadDataEx;
    fn_cuModuleUnload cuModuleUnload;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuLaunchKernel cuLaunchKernel;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod1, mod2;
    CUstream st_llm, st_cat, st_d2h, st_h2d;
    CUevent ev_llm[Q7_LAYERS], ev_cat[Q7_LAYERS];
    CUevent ev_d2h[2], ev_comp[2], ev_h2d[2];
    CUfunction fn_embed, fn_rms, fn_q80, fn_bf16, fn_rope, fn_attn, fn_swiglu, fn_add;
    CUfunction fn_c_soft, fn_c_dv, fn_c_h2o, fn_dq, fn_merkle;
    CUfunction fn_sc_p1, fn_sc_pm, fn_sc_dv, fn_sc_h2o;
    char dev_name[128];
} GpuCtx;

#define LOAD_SYM(g, name, sym) do { \
    (g)->name = (fn_##sym)dlsym((g)->dl, #sym); \
    if (!(g)->name) { fprintf(stderr, "Missing CUDA symbol %s\n", #sym); return -1; } \
} while (0)

static int gpu_init(GpuCtx *g) {
    memset(g, 0, sizeof(*g));
    g->dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g->dl) return -1;
    LOAD_SYM(g, cuInit, cuInit); LOAD_SYM(g, cuDeviceGet, cuDeviceGet); LOAD_SYM(g, cuDeviceGetName, cuDeviceGetName);
    LOAD_SYM(g, cuCtxCreate, cuCtxCreate_v2); LOAD_SYM(g, cuCtxDestroy, cuCtxDestroy_v2);
    LOAD_SYM(g, cuStreamCreate, cuStreamCreate); LOAD_SYM(g, cuStreamDestroy, cuStreamDestroy_v2);
    LOAD_SYM(g, cuStreamSynchronize, cuStreamSynchronize); LOAD_SYM(g, cuStreamWaitEvent, cuStreamWaitEvent);
    LOAD_SYM(g, cuEventCreate, cuEventCreate); LOAD_SYM(g, cuEventDestroy, cuEventDestroy_v2);
    LOAD_SYM(g, cuEventRecord, cuEventRecord);
    LOAD_SYM(g, cuMemAlloc, cuMemAlloc_v2); LOAD_SYM(g, cuMemFree, cuMemFree_v2); LOAD_SYM(g, cuMemGetInfo, cuMemGetInfo_v2);
    LOAD_SYM(g, cuMemAllocHost, cuMemAllocHost_v2); LOAD_SYM(g, cuMemFreeHost, cuMemFreeHost);
    LOAD_SYM(g, cuMemcpyHtoD, cuMemcpyHtoD_v2); LOAD_SYM(g, cuMemcpyDtoH, cuMemcpyDtoH_v2);
    LOAD_SYM(g, cuMemcpyHtoDAsync, cuMemcpyHtoDAsync_v2); LOAD_SYM(g, cuMemcpyDtoHAsync, cuMemcpyDtoHAsync_v2);
    LOAD_SYM(g, cuModuleLoadDataEx, cuModuleLoadDataEx); LOAD_SYM(g, cuModuleUnload, cuModuleUnload);
    LOAD_SYM(g, cuModuleGetFunction, cuModuleGetFunction); LOAD_SYM(g, cuLaunchKernel, cuLaunchKernel);

    if (g->cuInit(0) != 0 || g->cuDeviceGet(&g->dev, 0) != 0) return -1;
    g->cuDeviceGetName(g->dev_name, (int)sizeof(g->dev_name), g->dev);
    if (g->cuCtxCreate(&g->ctx, 0, g->dev) != 0) return -1;
    if (g->cuStreamCreate(&g->st_llm, 1) != 0 || g->cuStreamCreate(&g->st_cat, 1) != 0 ||
        g->cuStreamCreate(&g->st_d2h, 1) != 0 || g->cuStreamCreate(&g->st_h2d, 1) != 0) return -1;
    for (uint32_t i = 0; i < Q7_LAYERS; i++) { g->cuEventCreate(&g->ev_llm[i], 2); g->cuEventCreate(&g->ev_cat[i], 2); }
    for (int s = 0; s < 2; s++) { g->cuEventCreate(&g->ev_d2h[s], 2); g->cuEventCreate(&g->ev_comp[s], 2); g->cuEventCreate(&g->ev_h2d[s], 2); }

    char elog[8192];
    int opts[2] = { 5, 6 };
    void *vals[2] = { elog, (void *)(uintptr_t)sizeof(elog) };
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod1, PTX_QWEN7_AND_28L, 2, opts, vals) != 0) { fprintf(stderr, "PTX1 err:\n%s\n", elog); return -1; }
    memset(elog, 0, sizeof(elog));
    if (g->cuModuleLoadDataEx(&g->mod2, PTX_V29_4K_ATTN, 2, opts, vals) != 0) { fprintf(stderr, "PTX2 err:\n%s\n", elog); return -1; }

    if (g->cuModuleGetFunction(&g->fn_embed, g->mod1, "qwen_embed_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rms, g->mod1, "qwen_rmsnorm_f32") != 0 ||
        g->cuModuleGetFunction(&g->fn_q80, g->mod1, "qwen_matvec_q80") != 0 ||
        g->cuModuleGetFunction(&g->fn_bf16, g->mod1, "qwen_matvec_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope, g->mod1, "qwen_rope_kv_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_attn, g->mod1, "qwen_gqa_attn_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_swiglu, g->mod1, "qwen_swiglu") != 0 ||
        g->cuModuleGetFunction(&g->fn_add, g->mod1, "qwen_add_res") != 0 ||
        g->cuModuleGetFunction(&g->fn_c_soft, g->mod1, "causal_softmax_pm_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_c_dv, g->mod1, "causal_dv_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_c_h2o, g->mod1, "causal_h2o_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_dq, g->mod1, "dequant_y_z32") != 0 ||
        g->cuModuleGetFunction(&g->fn_merkle, g->mod1, "merkle_hash_u64") != 0 ||
        g->cuModuleGetFunction(&g->fn_sc_p1, g->mod2, "selfcat_attn_ring_softmax_pass1") != 0 ||
        g->cuModuleGetFunction(&g->fn_sc_pm, g->mod2, "selfcat_attn_ring_softmax_pm") != 0 ||
        g->cuModuleGetFunction(&g->fn_sc_dv, g->mod2, "selfcat_attn_ring_dv_tiled") != 0 ||
        g->cuModuleGetFunction(&g->fn_sc_h2o, g->mod2, "selfcat_attn_ring_h2o_colsum") != 0) {
        fprintf(stderr, "cuModuleGetFunction failed\n");
        return -1;
    }
    return 0;
}

typedef struct {
    CUdeviceptr d_weights;
    uint64_t    weights_bytes, off_embed, off_lmhead, off_outnorm, off_layers, layer_stride, mlp_qs_rel;
    CUdeviceptr d_kcache, d_vcache, d_cos, d_sin;
    CUdeviceptr d_x, d_xn, d_q, d_k, d_v, d_att, d_o, d_gate, d_up, d_down, d_logits, d_merkle;
    /* 4K self-cat tensors (~23.4 MiB; ZERO attention matrix!) */
    CUdeviceptr d_sc_Q, d_sc_K, d_sc_Vq, d_sc_rmax, d_sc_rinvz, d_sc_Y0, d_sc_Y1, d_sc_C0, d_sc_C1;
    /* 28-layer causal prefill tensors (T <= 256: ~11 MiB total; ZERO attention matrix!) */
    CUdeviceptr d_X256, d_Q256, d_K256, d_Vq256, d_Att256, d_mask;
    float      *h_logits_a, *h_logits_b;
    uint64_t   *h_merkle;
    size_t      vram_total, vram_free_after_load, oom_attempted_bytes;
    int         oom_rc, oom_chunks_succeeded;
} Qwen7Engine;

static uint64_t read_u64_meta(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0ULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return (uint64_t)strtoull(p, NULL, 10);
}

static int qwen7_load(GpuCtx *g, Qwen7Engine *e, const char *packed_bin, const char *meta_json) {
    memset(e, 0, sizeof(*e));
    FILE *mf = fopen(meta_json, "rb");
    if (!mf) return -1;
    char mbuf[8192];
    size_t mr = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
    mbuf[mr] = '\0';
    fclose(mf);

    e->weights_bytes = read_u64_meta(mbuf, "packed_bytes");
    e->off_embed = read_u64_meta(mbuf, "embed_tokens_bf16");
    e->off_lmhead = read_u64_meta(mbuf, "lm_head_bf16");
    e->off_outnorm = read_u64_meta(mbuf, "output_norm_f32");
    e->off_layers = read_u64_meta(mbuf, "layers_base");
    e->layer_stride = read_u64_meta(mbuf, "layer_stride");
    e->mlp_qs_rel = read_u64_meta(mbuf, "mlp_qs_rel_off");
    if (e->weights_bytes == 0ULL) return -1;

    if (g->cuMemAlloc(&e->d_weights, (size_t)e->weights_bytes) != 0) return -1;
    FILE *bf = fopen(packed_bin, "rb");
    if (!bf) return -1;
    const size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    uint8_t *tmp = (uint8_t *)malloc(CHUNK);
    uint64_t done = 0ULL;
    while (done < e->weights_bytes) {
        size_t want = (size_t)((e->weights_bytes - done < CHUNK) ? (e->weights_bytes - done) : CHUNK);
        if (fread(tmp, 1, want, bf) != want) { free(tmp); fclose(bf); return -1; }
        if (g->cuMemcpyHtoD(e->d_weights + done, tmp, want) != 0) { free(tmp); fclose(bf); return -1; }
        done += want;
    }
    free(tmp); fclose(bf);

    size_t kv_bytes = (size_t)Q7_LAYERS * (size_t)Q7_MAX_SEQ * (size_t)Q7_KVDIM * 2ULL;
    if (g->cuMemAlloc(&e->d_kcache, kv_bytes) != 0 || g->cuMemAlloc(&e->d_vcache, kv_bytes) != 0) return -1;

    const uint32_t HALF = Q7_HDIM / 2U;
    float *h_cos = (float *)malloc((size_t)1024U * HALF * sizeof(float));
    float *h_sin = (float *)malloc((size_t)1024U * HALF * sizeof(float));
    for (uint32_t pos = 0; pos < 1024U; pos++) {
        for (uint32_t i = 0; i < HALF; i++) {
            double freq = 1.0 / pow(1000000.0, (double)(2U * i) / (double)Q7_HDIM);
            double ang = (double)pos * freq;
            h_cos[pos * HALF + i] = (float)cos(ang);
            h_sin[pos * HALF + i] = (float)sin(ang);
        }
    }
    g->cuMemAlloc(&e->d_cos, (size_t)1024U * HALF * sizeof(float));
    g->cuMemAlloc(&e->d_sin, (size_t)1024U * HALF * sizeof(float));
    g->cuMemcpyHtoD(e->d_cos, h_cos, (size_t)1024U * HALF * sizeof(float));
    g->cuMemcpyHtoD(e->d_sin, h_sin, (size_t)1024U * HALF * sizeof(float));
    free(h_cos); free(h_sin);

    g->cuMemAlloc(&e->d_x, Q7_D * 4ULL); g->cuMemAlloc(&e->d_xn, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_q, Q7_D * 4ULL); g->cuMemAlloc(&e->d_k, Q7_KVDIM * 4ULL); g->cuMemAlloc(&e->d_v, Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_att, Q7_D * 4ULL); g->cuMemAlloc(&e->d_o, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_gate, Q7_DFF * 4ULL); g->cuMemAlloc(&e->d_up, Q7_DFF * 4ULL); g->cuMemAlloc(&e->d_down, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_logits, Q7_VOCAB * 4ULL); g->cuMemAlloc(&e->d_merkle, 65536ULL * sizeof(uint64_t));

    g->cuMemAlloc(&e->d_sc_Q,     (size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM * 4ULL);
    g->cuMemAlloc(&e->d_sc_K,     (size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * 4ULL);
    g->cuMemAlloc(&e->d_sc_Vq,    (size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * 2ULL);
    g->cuMemAlloc(&e->d_sc_rmax,  (size_t)Q7_QHEADS * SC_QCHUNK * 4ULL);
    g->cuMemAlloc(&e->d_sc_rinvz, (size_t)Q7_QHEADS * SC_QCHUNK * 4ULL);
    g->cuMemAlloc(&e->d_sc_Y0,    (size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM * 4ULL);
    g->cuMemAlloc(&e->d_sc_Y1,    (size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM * 4ULL);
    g->cuMemAlloc(&e->d_sc_C0,    (size_t)Q7_QHEADS * SC_KCTX * 4ULL);
    g->cuMemAlloc(&e->d_sc_C1,    (size_t)Q7_QHEADS * SC_KCTX * 4ULL);

    g->cuMemAlloc(&e->d_X256,     (size_t)SC_QCHUNK * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Q256,     (size_t)SC_QCHUNK * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_K256,     (size_t)SC_QCHUNK * Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_Vq256,    (size_t)SC_QCHUNK * Q7_KVDIM * 2ULL);
    g->cuMemAlloc(&e->d_Att256,   (size_t)SC_QCHUNK * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_mask,     (size_t)Q7_LAYERS * 1024ULL);

    e->h_logits_a = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_logits_b = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_merkle = (uint64_t *)malloc(65536ULL * sizeof(uint64_t));

    g->cuMemGetInfo(&e->vram_free_after_load, &e->vram_total);
    e->oom_attempted_bytes = (size_t)(16ULL * SC_ATTN_BYTES); /* 1.750 GiB */
    CUdeviceptr oom_probe = 0ULL;
    e->oom_rc = g->cuMemAlloc(&oom_probe, e->oom_attempted_bytes);
    if (e->oom_rc == 0 && oom_probe != 0ULL) g->cuMemFree(oom_probe);
    /* Also probe chunked 16 x 112 MiB allocations to record exact chunk capacity before OOM */
    CUdeviceptr chunk_ptrs[16] = {0};
    e->oom_chunks_succeeded = 0;
    for (int c = 0; c < 16; c++) {
        if (g->cuMemAlloc(&chunk_ptrs[c], (size_t)SC_ATTN_BYTES) == 0) e->oom_chunks_succeeded++;
        else break;
    }
    for (int c = 0; c < e->oom_chunks_succeeded; c++) g->cuMemFree(chunk_ptrs[c]);
    return 0;
}

static CUdeviceptr qwen7_mlp_bank(const Qwen7Engine *e, uint32_t L) {
    return e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride + e->mlp_qs_rel;
}

static uint64_t qwen7_merkle(GpuCtx *g, Qwen7Engine *e) {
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

static void qwen7_layer14_sha(GpuCtx *g, Qwen7Engine *e, char hex[65]) {
    const size_t N = 16ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)malloc(N);
    g->cuMemcpyDtoH(buf, qwen7_mlp_bank(e, 14U), N);
    sha256_hex(buf, N, hex);
    free(buf);
}

static uint32_t parse_csv_u32(const char *s, uint32_t *out, uint32_t cap) {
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

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t bi = 0U; float bv = v[0];
    for (uint32_t i = 1U; i < n; i++) { if (v[i] > bv) { bv = v[i]; bi = i; } }
    return bi;
}

static void prepare_4k_qkv(GpuCtx *g, Qwen7Engine *e, const uint32_t *seed_toks, uint32_t n_seed) {
    uint32_t d = Q7_D, kv = Q7_KVDIM;
    CUdeviceptr lb = e->d_weights + e->off_layers;
    CUdeviceptr p_anorm = lb;
    CUdeviceptr p_qbias = lb + Q7_D * 8ULL;
    CUdeviceptr p_kbias = p_qbias + Q7_D * 4ULL;
    CUdeviceptr p_vbias = p_kbias + Q7_KVDIM * 4ULL;
    CUdeviceptr p_qqs = p_vbias + Q7_KVDIM * 4ULL;
    CUdeviceptr p_qsc = p_qqs + (uint64_t)Q7_D * Q7_D;
    CUdeviceptr p_kqs = p_qsc + ((uint64_t)Q7_D * Q7_D / 32ULL) * 2ULL;
    CUdeviceptr p_ksc = p_kqs + (uint64_t)Q7_KVDIM * Q7_D;
    CUdeviceptr p_vqs = p_ksc + ((uint64_t)Q7_KVDIM * Q7_D / 32ULL) * 2ULL;
    CUdeviceptr p_vsc = p_vqs + (uint64_t)Q7_KVDIM * Q7_D;
    CUdeviceptr p_emb = e->d_weights + e->off_embed;

    float *q256 = (float *)malloc((size_t)SC_QCHUNK * Q7_D * sizeof(float));
    float *k256 = (float *)malloc((size_t)SC_QCHUNK * Q7_KVDIM * sizeof(float));
    float *v256 = (float *)malloc((size_t)SC_QCHUNK * Q7_KVDIM * sizeof(float));
    for (uint32_t i = 0; i < SC_QCHUNK; i++) {
        uint32_t tok = (n_seed > 0U) ? ((seed_toks[i % n_seed] + (i / n_seed) * 131U) % (Q7_VOCAB - 1024U)) : (1000U + i * 37U);
        void *a_em[4] = { &p_emb, &e->d_x, &tok, &d };
        g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);
        void *a_rn[4] = { &e->d_x, &p_anorm, &e->d_xn, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn, NULL);
        void *a_q[7] = { &p_qqs, &p_qsc, &e->d_xn, &p_qbias, &e->d_q, &d, &d };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_q, NULL);
        void *a_k[7] = { &p_kqs, &p_ksc, &e->d_xn, &p_kbias, &e->d_k, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_k, NULL);
        void *a_v[7] = { &p_vqs, &p_vsc, &e->d_xn, &p_vbias, &e->d_v, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_v, NULL);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(q256 + (size_t)i * Q7_D, e->d_q, Q7_D * sizeof(float));
        g->cuMemcpyDtoH(k256 + (size_t)i * Q7_KVDIM, e->d_k, Q7_KVDIM * sizeof(float));
        g->cuMemcpyDtoH(v256 + (size_t)i * Q7_KVDIM, e->d_v, Q7_KVDIM * sizeof(float));
    }
    float *hQ = (float *)malloc((size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM * sizeof(float));
    float *hK = (float *)malloc((size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * sizeof(float));
    int16_t *hVq = (int16_t *)malloc((size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * sizeof(int16_t));
    double freqs[64];
    for (uint32_t c = 0; c < 64U; c++) freqs[c] = 1.0 / pow(1000000.0, (double)(2U * c) / 128.0);
    for (uint32_t i = 0; i < SC_QCHUNK; i++) {
        uint32_t pos = SC_KCTX + i;
        for (uint32_t h = 0; h < Q7_QHEADS; h++) {
            const float *src = q256 + (size_t)i * Q7_D + (size_t)h * Q7_HDIM;
            float *dst = hQ + ((size_t)h * SC_QCHUNK + i) * Q7_HDIM;
            for (uint32_t c = 0; c < 64U; c++) {
                float cs = (float)cos((double)pos * freqs[c]), sn = (float)sin((double)pos * freqs[c]);
                dst[c] = src[c] * cs - src[c + 64U] * sn; dst[c + 64U] = src[c + 64U] * cs + src[c] * sn;
            }
        }
    }
    float vmax = 1e-6f;
    for (size_t idx = 0; idx < (size_t)SC_QCHUNK * Q7_KVDIM; idx++) { if (fabsf(v256[idx]) > vmax) vmax = fabsf(v256[idx]); }
    float vsc = vmax / 1024.0f;
    for (uint32_t j = 0; j < SC_KCTX; j++) {
        uint32_t si = j & 255U;
        for (uint32_t kh = 0; kh < Q7_KVHEADS; kh++) {
            const float *ks = k256 + (size_t)si * Q7_KVDIM + (size_t)kh * Q7_HDIM;
            const float *vs = v256 + (size_t)si * Q7_KVDIM + (size_t)kh * Q7_HDIM;
            float *kd = hK + ((size_t)kh * SC_KCTX + j) * Q7_HDIM;
            int16_t *vd = hVq + ((size_t)kh * SC_KCTX + j) * Q7_HDIM;
            for (uint32_t c = 0; c < 64U; c++) {
                float cs = (float)cos((double)j * freqs[c]), sn = (float)sin((double)j * freqs[c]);
                kd[c] = ks[c] * cs - ks[c + 64U] * sn; kd[c + 64U] = ks[c + 64U] * cs + ks[c] * sn;
            }
            for (uint32_t c = 0; c < Q7_HDIM; c++) {
                int32_t qi = (int32_t)lrintf(vs[c] / vsc);
                if (qi > 1024) qi = 1024;
                if (qi < -1024) qi = -1024;
                vd[c] = (int16_t)qi;
            }
        }
    }
    g->cuMemcpyHtoD(e->d_sc_Q, hQ, (size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM * 4ULL);
    g->cuMemcpyHtoD(e->d_sc_K, hK, (size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * 4ULL);
    g->cuMemcpyHtoD(e->d_sc_Vq, hVq, (size_t)Q7_KVHEADS * SC_KCTX * Q7_HDIM * 2ULL);
    free(q256); free(k256); free(v256); free(hQ); free(hK); free(hVq);
}

static void launch_4k_selfcat(GpuCtx *g, Qwen7Engine *e, CUdeviceptr bank, int omit_uncomp, CUstream st) {
    void *a_dv0[3] = { &bank, &e->d_sc_Vq, &e->d_sc_Y0 };
    g->cuLaunchKernel(g->fn_sc_dv, 2, 4, Q7_QHEADS, 256, 1, 1, 0, st, a_dv0, NULL);
    void *a_h0[2]  = { &bank, &e->d_sc_C0 };
    g->cuLaunchKernel(g->fn_sc_h2o, 16, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_h0, NULL);
    void *a_p1[4] = { &e->d_sc_Q, &e->d_sc_K, &e->d_sc_rmax, &e->d_sc_rinvz };
    g->cuLaunchKernel(g->fn_sc_p1, 8, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_p1, NULL);
    uint32_t m_add = 1U;
    void *a_pm1[6] = { &bank, &e->d_sc_Q, &e->d_sc_K, &e->d_sc_rmax, &e->d_sc_rinvz, &m_add };
    g->cuLaunchKernel(g->fn_sc_pm, 8, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_pm1, NULL);
    void *a_dv1[3] = { &bank, &e->d_sc_Vq, &e->d_sc_Y1 };
    g->cuLaunchKernel(g->fn_sc_dv, 2, 4, Q7_QHEADS, 256, 1, 1, 0, st, a_dv1, NULL);
    void *a_h1[2]  = { &bank, &e->d_sc_C1 };
    g->cuLaunchKernel(g->fn_sc_h2o, 16, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_h1, NULL);
    if (!omit_uncomp) {
        uint32_t m_sub = 2U;
        void *a_pm2[6] = { &bank, &e->d_sc_Q, &e->d_sc_K, &e->d_sc_rmax, &e->d_sc_rinvz, &m_sub };
        g->cuLaunchKernel(g->fn_sc_pm, 8, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_pm2, NULL);
    }
}

static void launch_4k_clean(GpuCtx *g, Qwen7Engine *e, CUdeviceptr bank, CUstream st) {
    void *a_p1[4] = { &e->d_sc_Q, &e->d_sc_K, &e->d_sc_rmax, &e->d_sc_rinvz };
    g->cuLaunchKernel(g->fn_sc_p1, 8, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_p1, NULL);
    uint32_t m_cln = 0U;
    void *a_pm0[6] = { &bank, &e->d_sc_Q, &e->d_sc_K, &e->d_sc_rmax, &e->d_sc_rinvz, &m_cln };
    g->cuLaunchKernel(g->fn_sc_pm, 8, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_pm0, NULL);
    void *a_dv[3] = { &bank, &e->d_sc_Vq, &e->d_sc_Y1 };
    g->cuLaunchKernel(g->fn_sc_dv, 2, 4, Q7_QHEADS, 256, 1, 1, 0, st, a_dv, NULL);
    void *a_h[2]  = { &bank, &e->d_sc_C1 };
    g->cuLaunchKernel(g->fn_sc_h2o, 16, Q7_QHEADS, 1, 256, 1, 1, 0, st, a_h, NULL);
}

typedef struct {
    int   arm; /* 0=none, 1=cat_4k, 2=pcie_async_4k */
    void *h_pinned[2];
} AsyncHook;

static void qwen7_forward_token(
    GpuCtx *g, Qwen7Engine *e, uint32_t tok, uint32_t pos,
    AsyncHook *hk, int want_logits, int use_h2o_mask
) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    uint32_t seqlen = pos + 1U;
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    void *a_em[4] = { &p_emb, &e->d_x, &tok, &d };
    g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);

    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_bytes = (size_t)Q7_MAX_SEQ * (size_t)Q7_KVDIM * 2ULL;

    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        if (hk && hk->arm != 0) g->cuStreamWaitEvent(g->st_llm, g->ev_cat[L], 0);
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

        void *a_rn1[4] = { &e->d_x, &p_anorm, &e->d_xn, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn1, NULL);
        void *a_q[7] = { &p_qqs, &p_qsc, &e->d_xn, &p_qbias, &e->d_q, &d, &d };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_q, NULL);
        void *a_k[7] = { &p_kqs, &p_ksc, &e->d_xn, &p_kbias, &e->d_k, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_k, NULL);
        void *a_v[7] = { &p_vqs, &p_vsc, &e->d_xn, &p_vbias, &e->d_v, &kv, &d };
        g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_v, NULL);

        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr m_L = use_h2o_mask ? (e->d_mask + (uint64_t)L * 1024ULL) : 0ULL;
        void *a_rp[11] = { &e->d_q, &e->d_k, &e->d_v, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &pos, &nq, &nkv, &hd };
        g->cuLaunchKernel(g->fn_rope, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st_llm, a_rp, NULL);
        void *a_at[9] = { &e->d_q, &kc_L, &vc_L, &e->d_att, &seqlen, &nkv, &gqa, &hd, &m_L };
        g->cuLaunchKernel(g->fn_attn, nq, 1, 1, hd, 1, 1, 0, g->st_llm, a_at, NULL);

        void *a_o[7] = { &p_oqs, &p_osc, &e->d_att, &null_ptr, &e->d_o, &d, &d };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_o, NULL);
        void *a_r1[3] = { &e->d_x, &e->d_o, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r1, NULL);

        void *a_rn2[4] = { &e->d_x, &p_fnorm, &e->d_xn, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn2, NULL);
        void *a_g[7] = { &p_gqs, &p_gsc, &e->d_xn, &null_ptr, &e->d_gate, &dff, &d };
        g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_g, NULL);
        void *a_u[7] = { &p_uqs, &p_usc, &e->d_xn, &null_ptr, &e->d_up, &dff, &d };
        g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_u, NULL);
        void *a_sg[3] = { &e->d_gate, &e->d_up, &dff };
        g->cuLaunchKernel(g->fn_swiglu, (dff + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_sg, NULL);
        void *a_dn[7] = { &p_dqs, &p_dsc, &e->d_gate, &null_ptr, &e->d_down, &d, &dff };
        g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_dn, NULL);
        void *a_r2[3] = { &e->d_x, &e->d_down, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r2, NULL);

        g->cuEventRecord(g->ev_llm[L], g->st_llm);

        if (hk && hk->arm != 0 && (L == 0U || L == 14U)) {
            uint32_t idle_L = (L == 0U) ? 14U : 0U;
            int slot = (L == 0U) ? 0 : 1;
            CUdeviceptr bk = qwen7_mlp_bank(e, idle_L);
            g->cuStreamWaitEvent(g->st_cat, g->ev_llm[idle_L], 0);
            if (hk->arm == 1) {
                launch_4k_selfcat(g, e, bk, 0, g->st_cat);
            } else {
                void *hp = hk->h_pinned[slot];
                g->cuMemcpyDtoHAsync(hp, bk, (size_t)SC_ATTN_BYTES, g->st_cat);
                launch_4k_clean(g, e, bk, g->st_cat);
                g->cuMemcpyHtoDAsync(bk, hp, (size_t)SC_ATTN_BYTES, g->st_cat);
            }
            g->cuEventRecord(g->ev_cat[idle_L], g->st_cat);
        }
    }

    if (want_logits) {
        CUdeviceptr p_on = e->d_weights + e->off_outnorm;
        void *a_rnf[4] = { &e->d_x, &p_on, &e->d_xn, &d };
        g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rnf, NULL);
        uint32_t voc = Q7_VOCAB;
        CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
        void *a_lm[5] = { &p_lm, &e->d_xn, &e->d_logits, &voc, &d };
        g->cuLaunchKernel(g->fn_bf16, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_lm, NULL);
    }
}

static void sync_prime(GpuCtx *g) {
    g->cuStreamSynchronize(g->st_llm);
    g->cuStreamSynchronize(g->st_cat);
    g->cuStreamSynchronize(g->st_d2h);
    g->cuStreamSynchronize(g->st_h2d);
    for (uint32_t i = 0; i < Q7_LAYERS; i++) {
        g->cuEventRecord(g->ev_llm[i], g->st_llm);
        g->cuEventRecord(g->ev_cat[i], g->st_cat);
    }
    for (int s = 0; s < 2; s++) {
        g->cuEventRecord(g->ev_d2h[s], g->st_d2h);
        g->cuEventRecord(g->ev_comp[s], g->st_cat);
        g->cuEventRecord(g->ev_h2d[s], g->st_h2d);
    }
    g->cuStreamSynchronize(g->st_llm);
    g->cuStreamSynchronize(g->st_cat);
    g->cuStreamSynchronize(g->st_d2h);
    g->cuStreamSynchronize(g->st_h2d);
}

/* =========================================================================
 * MODE 1: --bench-async (Fair Async Dual-Pinned & 2-Stream Pipelined PCIe Audit of V29!)
 * ========================================================================= */
static int run_bench_async(GpuCtx *g, Qwen7Engine *e, uint32_t n_pairs, const char *prompt_csv) {
    uint32_t prompt[256];
    uint32_t np = parse_csv_u32(prompt_csv, prompt, 256);
    prepare_4k_qkv(g, e, prompt, np);

    void *h_pinned[2] = { NULL, NULL };
    if (g->cuMemAllocHost(&h_pinned[0], (size_t)SC_ATTN_BYTES) != 0 ||
        g->cuMemAllocHost(&h_pinned[1], (size_t)SC_ATTN_BYTES) != 0) return 1;

    /* Warm P0 clocks + pinned PCIe + 8 deterministic burst tokens */
    g->cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(e, 14U), (size_t)SC_ATTN_BYTES);
    g->cuMemcpyHtoD(qwen7_mlp_bank(e, 14U), h_pinned[0], (size_t)SC_ATTN_BYTES);
    g->cuMemcpyDtoH(h_pinned[1], qwen7_mlp_bank(e, 0U), (size_t)SC_ATTN_BYTES);
    g->cuMemcpyHtoD(qwen7_mlp_bank(e, 0U), h_pinned[1], (size_t)SC_ATTN_BYTES);

    for (uint32_t i = 0; i < np; i++) qwen7_forward_token(g, e, prompt[i], i, NULL, (i + 1U == np), 0);
    g->cuStreamSynchronize(g->st_llm);
    g->cuMemcpyDtoH(e->h_logits_a, e->d_logits, Q7_VOCAB * 4ULL);
    uint32_t burst_toks[8];
    burst_toks[0] = argmax_f32(e->h_logits_a, Q7_VOCAB);
    for (uint32_t t = 1; t < 8U; t++) {
        qwen7_forward_token(g, e, burst_toks[t - 1], np + t - 1U, NULL, 1, 0);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_a, e->d_logits, Q7_VOCAB * 4ULL);
        burst_toks[t] = argmax_f32(e->h_logits_a, Q7_VOCAB);
    }

    /* Standalone rooflines: stock 8-tok LLM, separate D2H / H2D / full-duplex disjoint PCIe, and true 16-distinct-bank clean compute */
    sync_prime(g);
    double t0 = now_ms();
    for (uint32_t t = 0; t < 8U; t++) qwen7_forward_token(g, e, burst_toks[t], np + t, NULL, (t == 7U), 0);
    g->cuStreamSynchronize(g->st_llm);
    double stock_llm_ms = now_ms() - t0;

    /* Pure D2H-only (16 distinct banks -> h_pinned[k&1]) */
    t0 = now_ms();
    for (uint32_t k = 0; k < 16U; k++) {
        g->cuMemcpyDtoHAsync(h_pinned[k & 1U], qwen7_mlp_bank(e, k), (size_t)SC_ATTN_BYTES, g->st_d2h);
    }
    g->cuStreamSynchronize(g->st_d2h);
    double pure_d2h_ms = now_ms() - t0;
    double pcie_d2h_gbps = (16.0 * (double)SC_ATTN_BYTES / 1e9) / (pure_d2h_ms / 1000.0);

    /* Pure H2D-only (save bank 14, copy 16x to bank 14, restore bank 14) */
    g->cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(e, 14U), (size_t)SC_ATTN_BYTES);
    t0 = now_ms();
    for (uint32_t k = 0; k < 16U; k++) {
        g->cuMemcpyHtoDAsync(qwen7_mlp_bank(e, 14U), h_pinned[0], (size_t)SC_ATTN_BYTES, g->st_h2d);
    }
    g->cuStreamSynchronize(g->st_h2d);
    double pure_h2d_ms = now_ms() - t0;
    double pcie_h2d_gbps = (16.0 * (double)SC_ATTN_BYTES / 1e9) / (pure_h2d_ms / 1000.0);

    /* True full-duplex concurrent D2H(banks 0..15 -> h_pinned[0]) + H2D(h_pinned[1] -> bank 16, disjoint banks & buffers!) */
    g->cuMemcpyDtoH(h_pinned[1], qwen7_mlp_bank(e, 16U), (size_t)SC_ATTN_BYTES);
    sync_prime(g);
    t0 = now_ms();
    for (uint32_t k = 0; k < 16U; k++) {
        g->cuMemcpyDtoHAsync(h_pinned[0], qwen7_mlp_bank(e, k), (size_t)SC_ATTN_BYTES, g->st_d2h);
        g->cuMemcpyHtoDAsync(qwen7_mlp_bank(e, 16U), h_pinned[1], (size_t)SC_ATTN_BYTES, g->st_h2d);
    }
    g->cuStreamSynchronize(g->st_d2h);
    g->cuStreamSynchronize(g->st_h2d);
    double pure_pcie_fd_ms = now_ms() - t0;
    double pcie_fd_gbps = (32.0 * (double)SC_ATTN_BYTES / 1e9) / (pure_pcie_fd_ms / 1000.0);
    g->cuMemcpyHtoD(qwen7_mlp_bank(e, 16U), h_pinned[1], (size_t)SC_ATTN_BYTES);

    /* True 16-distinct-bank clean attention roofline (backup all 16 banks to host outside timer, time clean on 0..15, restore!) */
    uint8_t *h_bak16 = (uint8_t *)malloc((size_t)(16ULL * SC_ATTN_BYTES));
    if (!h_bak16) return 1;
    for (uint32_t k = 0; k < 16U; k++) {
        g->cuMemcpyDtoH(h_bak16 + (size_t)k * (size_t)SC_ATTN_BYTES, qwen7_mlp_bank(e, k), (size_t)SC_ATTN_BYTES);
    }
    sync_prime(g);
    t0 = now_ms();
    for (uint32_t k = 0; k < 16U; k++) launch_4k_clean(g, e, qwen7_mlp_bank(e, k), g->st_cat);
    g->cuStreamSynchronize(g->st_cat);
    double clean_only_ms = now_ms() - t0;
    for (uint32_t k = 0; k < 16U; k++) {
        g->cuMemcpyHtoD(qwen7_mlp_bank(e, k), h_bak16 + (size_t)k * (size_t)SC_ATTN_BYTES, (size_t)SC_ATTN_BYTES);
    }
    free(h_bak16);

    /* Warm up BOTH Regime 1 & Regime 2 pipelines once before recording timed pairs (eliminates cold-start Pair 0!) */
    {
        AsyncHook hk1 = { 1, { h_pinned[0], h_pinned[1] } };
        AsyncHook hk2 = { 2, { h_pinned[0], h_pinned[1] } };
        sync_prime(g);
        for (uint32_t t = 0; t < 8U; t++) qwen7_forward_token(g, e, burst_toks[t], np + t, &hk1, (t == 7U), 0);
        sync_prime(g);
        for (uint32_t t = 0; t < 8U; t++) qwen7_forward_token(g, e, burst_toks[t], np + t, &hk2, (t == 7U), 0);
        sync_prime(g);
    }

    uint64_t mk0 = qwen7_merkle(g, e);
    char sha0[65]; qwen7_layer14_sha(g, e, sha0);

    const size_t n_Y = (size_t)Q7_QHEADS * SC_QCHUNK * Q7_HDIM;
    const size_t n_C = (size_t)Q7_QHEADS * SC_KCTX;
    uint32_t *hY0 = (uint32_t *)malloc(n_Y * 4ULL), *hY1 = (uint32_t *)malloc(n_Y * 4ULL), *hYc = (uint32_t *)malloc(n_Y * 4ULL);
    uint32_t *hC0 = (uint32_t *)malloc(n_C * 4ULL), *hC1 = (uint32_t *)malloc(n_C * 4ULL), *hCc = (uint32_t *)malloc(n_C * 4ULL);

    double vram_used_mib = (double)(e->vram_total - e->vram_free_after_load) / (1024.0 * 1024.0);
    double vram_tot_mib = (double)e->vram_total / (1024.0 * 1024.0);

    printf("{\"mode\":\"bench_async\",\"gpu\":\"%s\",\"vram_total_mib\":%.1f,\"vram_used_mib\":%.1f,"
           "\"vram_occupancy_pct\":%.2f,\"oom_attempted_bytes\":%zu,\"oom_rc\":%d,\"oom_proved\":%s,\"oom_chunks_succeeded_of_16\":%d,"
           "\"chunk_bytes\":%" PRIu64 ",\"total_16layer_bytes\":%" PRIu64 ",\"touched_vs_swapped_ratio\":1.0,"
           "\"stock_llm_8tok_ms\":%.3f,\"standalone_clean_16banks_ms\":%.3f,"
           "\"pure_d2h_16layers_ms\":%.3f,\"pcie_d2h_gbps\":%.2f,"
           "\"pure_h2d_16layers_ms\":%.3f,\"pcie_h2d_gbps\":%.2f,"
           "\"pure_fullduplex_16layers_ms\":%.3f,\"pcie_fullduplex_gbps\":%.2f,",
           g->dev_name, vram_tot_mib, vram_used_mib, 100.0 * vram_used_mib / vram_tot_mib,
           e->oom_attempted_bytes, e->oom_rc, (e->oom_rc == 2) ? "true" : "false", e->oom_chunks_succeeded,
           (uint64_t)SC_ATTN_BYTES, (uint64_t)(16ULL * SC_ATTN_BYTES),
           stock_llm_ms, clean_only_ms, pure_d2h_ms, pcie_d2h_gbps, pure_h2d_ms, pcie_h2d_gbps, pure_pcie_fd_ms, pcie_fd_gbps);

    uint32_t total_mk_err = 0U, total_sha_err = 0U, total_logit_err = 0U, total_par_err = 0U;

    /* === REGIME 1: Concurrent 8-tok Qwen-7B Decode + 16-Layer Self-Cat Attn vs Fair Async PCIe === */
    printf("\"regime1_concurrent_decode_pairs\":[");
    for (uint32_t pair = 0; pair < n_pairs; pair++) {
        int cat_first = ((pair & 1U) == 0U);
        double cat_ms = 0.0, pcie_ms = 0.0;
        for (int ord = 0; ord < 2; ord++) {
            int is_cat = cat_first ? (ord == 0) : (ord == 1);
            AsyncHook hk = { is_cat ? 1 : 2, { h_pinned[0], h_pinned[1] } };
            sync_prime(g);
            double ts = now_ms();
            for (uint32_t t = 0; t < 8U; t++) qwen7_forward_token(g, e, burst_toks[t], np + t, &hk, (t == 7U), 0);
            g->cuStreamSynchronize(g->st_llm);
            g->cuStreamSynchronize(g->st_cat);
            double dt = now_ms() - ts;
            if (is_cat) {
                cat_ms = dt;
                g->cuMemcpyDtoH(e->h_logits_a, e->d_logits, Q7_VOCAB * 4ULL);
                g->cuMemcpyDtoH(hY0, e->d_sc_Y0, n_Y * 4ULL); g->cuMemcpyDtoH(hY1, e->d_sc_Y1, n_Y * 4ULL);
                g->cuMemcpyDtoH(hC0, e->d_sc_C0, n_C * 4ULL); g->cuMemcpyDtoH(hC1, e->d_sc_C1, n_C * 4ULL);
            } else {
                pcie_ms = dt;
                g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
                g->cuMemcpyDtoH(hYc, e->d_sc_Y1, n_Y * 4ULL); g->cuMemcpyDtoH(hCc, e->d_sc_C1, n_C * 4ULL);
            }
        }
        int lg_ok = (memcmp(e->h_logits_a, e->h_logits_b, Q7_VOCAB * 4ULL) == 0);
        uint32_t pe = 0U;
        for (size_t i = 0; i < n_Y; i++) if ((hY1[i] - hY0[i]) != hYc[i]) pe++;
        for (size_t i = 0; i < n_C; i++) if ((hC1[i] - hC0[i]) != hCc[i]) pe++;
        uint64_t mkp = qwen7_merkle(g, e);
        char shap[65]; qwen7_layer14_sha(g, e, shap);
        int mk_ok = (mkp == mk0), sh_ok = (strcmp(shap, sha0) == 0);
        if (!lg_ok) total_logit_err++;
        if (!mk_ok) total_mk_err++;
        if (!sh_ok) total_sha_err++;
        total_par_err += pe;
        printf("%s{\"pair\":%u,\"order\":\"%s\",\"cat_ms\":%.3f,\"pcie_async_ms\":%.3f,\"logits_exact\":%s,\"parity_err\":%u,\"merkle_ok\":%s}",
               pair ? "," : "", pair, cat_first ? "AB" : "BA", cat_ms, pcie_ms,
               lg_ok ? "true" : "false", pe, mk_ok ? "true" : "false");
    }

    /* === REGIME 2: Standalone 16-Layer 1.750 GiB Prefill vs TRUE 2-STREAM PIPELINED ASYNC PCIe === */
    printf("],\"regime2_standalone_prefill_pipelined_pairs\":[");
    for (uint32_t pair = 0; pair < n_pairs; pair++) {
        int cat_first = ((pair & 1U) == 0U);
        double cat_ms = 0.0, pcie_ms = 0.0;
        for (int ord = 0; ord < 2; ord++) {
            int is_cat = cat_first ? (ord == 0) : (ord == 1);
            sync_prime(g);
            double ts = now_ms();
            if (is_cat) {
                for (uint32_t k = 0; k < 16U; k++) {
                    launch_4k_selfcat(g, e, qwen7_mlp_bank(e, k), 0, g->st_cat);
                }
                g->cuStreamSynchronize(g->st_cat);
            } else {
                /* TRUE 3-STREAM FULL-DUPLEX DOUBLE-BUFFERED PIPELINED PCIe (st_d2h + st_cat + st_h2d + h_pinned[0..1]):
                 * Overlaps D2H(k+1) on st_d2h, clean_attn(k) on st_cat, AND H2D(k-1) on st_h2d concurrently!
                 * Per-slot events (ev_h2d[s], ev_d2h[s], ev_comp[s]) prove zero data races on h_pinned[s] or bank k! */
                for (uint32_t k = 0; k < 16U; k++) {
                    int s = (int)(k & 1U);
                    CUdeviceptr bk = qwen7_mlp_bank(e, k);
                    if (k >= 2U) g->cuStreamWaitEvent(g->st_d2h, g->ev_h2d[s], 0);
                    g->cuMemcpyDtoHAsync(h_pinned[s], bk, (size_t)SC_ATTN_BYTES, g->st_d2h);
                    g->cuEventRecord(g->ev_d2h[s], g->st_d2h);

                    g->cuStreamWaitEvent(g->st_cat, g->ev_d2h[s], 0);
                    launch_4k_clean(g, e, bk, g->st_cat);
                    g->cuEventRecord(g->ev_comp[s], g->st_cat);

                    g->cuStreamWaitEvent(g->st_h2d, g->ev_comp[s], 0);
                    g->cuMemcpyHtoDAsync(bk, h_pinned[s], (size_t)SC_ATTN_BYTES, g->st_h2d);
                    g->cuEventRecord(g->ev_h2d[s], g->st_h2d);
                }
                g->cuStreamSynchronize(g->st_d2h);
                g->cuStreamSynchronize(g->st_cat);
                g->cuStreamSynchronize(g->st_h2d);
            }
            double dt = now_ms() - ts;
            if (is_cat) {
                cat_ms = dt;
                g->cuMemcpyDtoH(hY0, e->d_sc_Y0, n_Y * 4ULL); g->cuMemcpyDtoH(hY1, e->d_sc_Y1, n_Y * 4ULL);
                g->cuMemcpyDtoH(hC0, e->d_sc_C0, n_C * 4ULL); g->cuMemcpyDtoH(hC1, e->d_sc_C1, n_C * 4ULL);
            } else {
                pcie_ms = dt;
                g->cuMemcpyDtoH(hYc, e->d_sc_Y1, n_Y * 4ULL); g->cuMemcpyDtoH(hCc, e->d_sc_C1, n_C * 4ULL);
            }
        }
        uint32_t pe = 0U;
        for (size_t i = 0; i < n_Y; i++) if ((hY1[i] - hY0[i]) != hYc[i]) pe++;
        for (size_t i = 0; i < n_C; i++) if ((hC1[i] - hC0[i]) != hCc[i]) pe++;
        uint64_t mkp = qwen7_merkle(g, e);
        char shap[65]; qwen7_layer14_sha(g, e, shap);
        int mk_ok = (mkp == mk0), sh_ok = (strcmp(shap, sha0) == 0);
        if (!mk_ok) total_mk_err++;
        if (!sh_ok) total_sha_err++;
        total_par_err += pe;
        printf("%s{\"pair\":%u,\"order\":\"%s\",\"cat_ms\":%.3f,\"pcie_pipelined_ms\":%.3f,\"parity_err\":%u,\"merkle_ok\":%s}",
               pair ? "," : "", pair, cat_first ? "AB" : "BA", cat_ms, pcie_ms, pe, mk_ok ? "true" : "false");
    }

    /* Kill-2 omit-uncompute tamper check */
    g->cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(e, 14U), (size_t)SC_ATTN_BYTES);
    launch_4k_selfcat(g, e, qwen7_mlp_bank(e, 14U), 1, g->st_cat);
    g->cuStreamSynchronize(g->st_cat);
    uint64_t mk_tamp = qwen7_merkle(g, e);
    int kill_caught = (mk_tamp != mk0);
    g->cuMemcpyHtoD(qwen7_mlp_bank(e, 14U), h_pinned[0], (size_t)SC_ATTN_BYTES);

    g->cuMemFreeHost(h_pinned[0]); g->cuMemFreeHost(h_pinned[1]);
    free(hY0); free(hY1); free(hYc); free(hC0); free(hC1); free(hCc);

    printf("],\"merkle_mismatches\":%u,\"sha_mismatches\":%u,\"logit_mismatches\":%u,\"parity_errors\":%u,"
           "\"kill_omit_uncompute_caught\":%s,\"merkle_pre\":\"%016" PRIx64 "\",\"layer14_sha256\":\"%s\"}\n",
           total_mk_err, total_sha_err, total_logit_err, total_par_err,
           kill_caught ? "true" : "false", mk0, sha0);
    return (total_mk_err == 0U && total_sha_err == 0U && total_logit_err == 0U && total_par_err == 0U && kill_caught) ? 0 : 1;
}

/* =========================================================================
 * MODE 2: --rollout-28layer (REAL ALL-28-LAYER SELF-CATALYTIC CAUSAL PREFILL + H2O EVICTION + DECODE!)
 * ========================================================================= */
static int run_rollout_28layer(GpuCtx *g, Qwen7Engine *e, const char *prompt_csv, uint32_t n_gen) {
    uint32_t prompt[256];
    uint32_t T = parse_csv_u32(prompt_csv, prompt, 256);
    if (T < 8U || T > 256U || n_gen == 0U || n_gen > 24U) return 2;

    uint64_t mk0 = qwen7_merkle(g, e);
    char sha0[65], sha1[65];
    qwen7_layer14_sha(g, e, sha0);

    /* 1. STOCK FP32 REFERENCE PREFILL + 16-TOKEN AUTOREGRESSIVE DECODE */
    double t_stock0 = now_ms();
    for (uint32_t i = 0; i < T; i++) qwen7_forward_token(g, e, prompt[i], i, NULL, (i + 1U == T), 0);
    g->cuStreamSynchronize(g->st_llm);
    double stock_prefill_ms = now_ms() - t_stock0;
    g->cuMemcpyDtoH(e->h_logits_a, e->d_logits, Q7_VOCAB * 4ULL);
    uint32_t stock_gen[24];
    stock_gen[0] = argmax_f32(e->h_logits_a, Q7_VOCAB);
    for (uint32_t k = 1; k < n_gen; k++) {
        qwen7_forward_token(g, e, stock_gen[k - 1], T + k - 1U, NULL, 1, 0);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
        stock_gen[k] = argmax_f32(e->h_logits_b, Q7_VOCAB);
    }

    /* 2. REAL ALL-28-LAYER SELF-CATALYTIC CAUSAL ATTENTION PREFILL (ZERO EXTRA ATTENTION-MATRIX VRAM!)
     *    At EVERY Layer L = 0..27: borrows live opposite Layer idle_L = (L + 14) % 28's MLP bank
     *    to materialize Layer L's causal [28, T, T] attention matrix over Z/2^32Z, computes Y_L and
     *    real H2O KV importance C_L, restores Layer (L+14)%28 bit-exact, and feeds Y_L live to Layer L+1! */
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, hd = Q7_HDIM;
    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_bytes = (size_t)Q7_MAX_SEQ * (size_t)Q7_KVDIM * 2ULL;

    float *h_V256 = (float *)malloc((size_t)T * Q7_KVDIM * sizeof(float));
    int16_t *h_Vq256 = (int16_t *)malloc((size_t)T * Q7_KVDIM * sizeof(int16_t));
    uint32_t *h_C0 = (uint32_t *)malloc((size_t)Q7_QHEADS * T * sizeof(uint32_t));
    uint32_t *h_C1 = (uint32_t *)malloc((size_t)Q7_QHEADS * T * sizeof(uint32_t));
    double *h2o_layer_scores = (double *)calloc((size_t)Q7_LAYERS * T, sizeof(double));

    double t_sc0 = now_ms();
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    for (uint32_t i = 0; i < T; i++) {
        CUdeviceptr x_i = e->d_X256 + (uint64_t)i * Q7_D * 4ULL;
        void *a_em[4] = { &p_emb, &x_i, &prompt[i], &d };
        g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);
    }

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
        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_bytes;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_bytes;

        /* 2a. Project Q, K, V for all T tokens + NeoX RoPE + populate live BF16 KV cache */
        for (uint32_t i = 0; i < T; i++) {
            CUdeviceptr x_i = e->d_X256 + (uint64_t)i * Q7_D * 4ULL;
            CUdeviceptr q_i = e->d_Q256 + (uint64_t)i * Q7_D * 4ULL;
            CUdeviceptr k_i = e->d_K256 + (uint64_t)i * Q7_KVDIM * 4ULL;
            void *a_rn1[4] = { &x_i, &p_anorm, &e->d_xn, &d };
            g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn1, NULL);
            void *a_q[7] = { &p_qqs, &p_qsc, &e->d_xn, &p_qbias, &q_i, &d, &d };
            g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_q, NULL);
            void *a_k[7] = { &p_kqs, &p_ksc, &e->d_xn, &p_kbias, &k_i, &kv, &d };
            g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_k, NULL);
            void *a_v[7] = { &p_vqs, &p_vsc, &e->d_xn, &p_vbias, &e->d_v, &kv, &d };
            g->cuLaunchKernel(g->fn_q80, (kv + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_v, NULL);
            void *a_rp[11] = { &q_i, &k_i, &e->d_v, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &i, &nq, &nkv, &hd };
            g->cuLaunchKernel(g->fn_rope, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st_llm, a_rp, NULL);
            g->cuStreamSynchronize(g->st_llm);
            g->cuMemcpyDtoH(h_V256 + (size_t)i * Q7_KVDIM, e->d_v, Q7_KVDIM * sizeof(float));
        }

        /* Quantize Layer L V -> int16 in [-1024, 1024] (guarantees |sum p_q * V_q| <= 2^30 < 2^31!) */
        float vmax = 1e-6f;
        for (size_t idx = 0; idx < (size_t)T * Q7_KVDIM; idx++) { if (fabsf(h_V256[idx]) > vmax) vmax = fabsf(h_V256[idx]); }
        float v_scale = vmax / 1024.0f;
        for (size_t idx = 0; idx < (size_t)T * Q7_KVDIM; idx++) {
            int32_t qi = (int32_t)lrintf(h_V256[idx] / v_scale);
            if (qi > 1024) qi = 1024;
            if (qi < -1024) qi = -1024;
            h_Vq256[idx] = (int16_t)qi;
        }
        g->cuMemcpyHtoD(e->d_Vq256, h_Vq256, (size_t)T * Q7_KVDIM * 2ULL);

        /* 2b. SELF-CATALYTIC CAUSAL ATTENTION INSIDE LIVE OPPOSITE LAYER idle_L = (L + 14) % 28! */
        uint32_t idle_L = (L + 14U) % Q7_LAYERS;
        CUdeviceptr bank = qwen7_mlp_bank(e, idle_L);
        void *ad0[4] = { &bank, &e->d_Vq256, &e->d_sc_Y0, &T };
        g->cuLaunchKernel(g->fn_c_dv, T, Q7_QHEADS, 1, 128, 1, 1, 0, g->st_llm, ad0, NULL);
        void *ah0[3] = { &bank, &e->d_sc_C0, &T };
        g->cuLaunchKernel(g->fn_c_h2o, 1, Q7_QHEADS, 1, 256, 1, 1, 0, g->st_llm, ah0, NULL);

        uint32_t m_add = 1U;
        void *as1[5] = { &bank, &e->d_Q256, &e->d_K256, &T, &m_add };
        g->cuLaunchKernel(g->fn_c_soft, T, Q7_QHEADS, 1, 128, 1, 1, 0, g->st_llm, as1, NULL);

        void *ad1[4] = { &bank, &e->d_Vq256, &e->d_sc_Y1, &T };
        g->cuLaunchKernel(g->fn_c_dv, T, Q7_QHEADS, 1, 128, 1, 1, 0, g->st_llm, ad1, NULL);
        void *ah1[3] = { &bank, &e->d_sc_C1, &T };
        g->cuLaunchKernel(g->fn_c_h2o, 1, Q7_QHEADS, 1, 256, 1, 1, 0, g->st_llm, ah1, NULL);

        /* Exact bit-for-bit uncompute of idle Layer (L+14)%28! */
        uint32_t m_sub = 2U;
        void *as2[5] = { &bank, &e->d_Q256, &e->d_K256, &T, &m_sub };
        g->cuLaunchKernel(g->fn_c_soft, T, Q7_QHEADS, 1, 128, 1, 1, 0, g->st_llm, as2, NULL);

        /* Dequantize exact Layer L attention output Y_L = (Y1 - Y0) * (v_scale / 2^20) */
        float dq_sc = v_scale / 1048576.0f;
        uint32_t n_att = T * Q7_D;
        void *adq[5] = { &e->d_sc_Y1, &e->d_sc_Y0, &e->d_Att256, &dq_sc, &n_att };
        g->cuLaunchKernel(g->fn_dq, (n_att + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, adq, NULL);

        /* Extract Layer L self-catalytic H2O KV importance scores C_L[j] = sum_h (C1 - C0) / 2^20 */
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(h_C0, e->d_sc_C0, (size_t)Q7_QHEADS * T * 4ULL);
        g->cuMemcpyDtoH(h_C1, e->d_sc_C1, (size_t)Q7_QHEADS * T * 4ULL);
        for (uint32_t h = 0; h < Q7_QHEADS; h++) {
            for (uint32_t j = 0; j < T; j++) {
                h2o_layer_scores[(size_t)L * T + j] += (double)(h_C1[h * T + j] - h_C0[h * T + j]) / 1048576.0;
            }
        }

        /* 2c. Feed self-catalytic attention output live through Layer L W_o + SwiGLU MLP -> Layer L+1! */
        for (uint32_t i = 0; i < T; i++) {
            CUdeviceptr x_i = e->d_X256 + (uint64_t)i * Q7_D * 4ULL;
            CUdeviceptr att_i = e->d_Att256 + (uint64_t)i * Q7_D * 4ULL;
            void *a_o[7] = { &p_oqs, &p_osc, &att_i, &null_ptr, &e->d_o, &d, &d };
            g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_o, NULL);
            void *a_r1[3] = { &x_i, &e->d_o, &d };
            g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r1, NULL);
            void *a_rn2[4] = { &x_i, &p_fnorm, &e->d_xn, &d };
            g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rn2, NULL);
            void *a_g[7] = { &p_gqs, &p_gsc, &e->d_xn, &null_ptr, &e->d_gate, &dff, &d };
            g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_g, NULL);
            void *a_u[7] = { &p_uqs, &p_usc, &e->d_xn, &null_ptr, &e->d_up, &dff, &d };
            g->cuLaunchKernel(g->fn_q80, (dff + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_u, NULL);
            void *a_sg[3] = { &e->d_gate, &e->d_up, &dff };
            g->cuLaunchKernel(g->fn_swiglu, (dff + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_sg, NULL);
            void *a_dn[7] = { &p_dqs, &p_dsc, &e->d_gate, &null_ptr, &e->d_down, &d, &dff };
            g->cuLaunchKernel(g->fn_q80, (d + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_dn, NULL);
            void *a_r2[3] = { &x_i, &e->d_down, &d };
            g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_r2, NULL);
        }
    }

    /* Final output_norm + lm_head on token T-1 after ALL 28 live self-catalytic layers! */
    CUdeviceptr x_last = e->d_X256 + (uint64_t)(T - 1U) * Q7_D * 4ULL;
    CUdeviceptr p_on = e->d_weights + e->off_outnorm;
    void *a_rnf[4] = { &x_last, &p_on, &e->d_xn, &d };
    g->cuLaunchKernel(g->fn_rms, 1, 1, 1, 256, 1, 1, 0, g->st_llm, a_rnf, NULL);
    uint32_t voc = Q7_VOCAB;
    CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
    void *a_lm[5] = { &p_lm, &e->d_xn, &e->d_logits, &voc, &d };
    g->cuLaunchKernel(g->fn_bf16, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st_llm, a_lm, NULL);
    g->cuStreamSynchronize(g->st_llm);
    double selfcat_28l_prefill_ms = now_ms() - t_sc0;

    g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);

    /* Compute 152,064-vocab logit cosine similarity & max abs err after 28 stacked self-cat layers! */
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
    for (uint32_t v = 0; v < Q7_VOCAB; v++) {
        double a = (double)e->h_logits_a[v], b = (double)e->h_logits_b[v];
        dot += a * b; na += a * a; nb += b * b;
        double df = fabs(a - b);
        if (df > max_diff) max_diff = df;
    }
    double logit_cos = dot / (sqrt(na * nb) + 1e-18);

    /* Autoregressively generate n_gen live tokens from the 28-layer self-catalytic KV cache! */
    uint32_t selfcat_gen[24];
    selfcat_gen[0] = argmax_f32(e->h_logits_b, Q7_VOCAB);
    for (uint32_t k = 1; k < n_gen; k++) {
        qwen7_forward_token(g, e, selfcat_gen[k - 1], T + k - 1U, NULL, 1, 0);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
        selfcat_gen[k] = argmax_f32(e->h_logits_b, Q7_VOCAB);
    }

    uint32_t exact_tok_matches = 0U;
    for (uint32_t k = 0; k < n_gen; k++) if (stock_gen[k] == selfcat_gen[k]) exact_tok_matches++;

    /* 3. STATIC PREFILL-TIME 28-LAYER H2O KV-CACHE EVICTION CHECK (exact 50.0% KV budget = T/2 tokens!)
     *    Compares three equal-50%-budget arms: h2o_top50 (recent_w=28 + top-C_L), h2o_recency50 (sliding window
     *    last T/2 tokens), and h2o_bot50 (recent_w=28 + bottom-C_L negative control). */
    uint8_t *h_mask_top = (uint8_t *)calloc((size_t)Q7_LAYERS * 1024ULL, 1);
    uint8_t *h_mask_rec = (uint8_t *)calloc((size_t)Q7_LAYERS * 1024ULL, 1);
    uint8_t *h_mask_bot = (uint8_t *)calloc((size_t)Q7_LAYERS * 1024ULL, 1);
    uint32_t keep_total = T / 2U;
    uint32_t recent_w = (keep_total > 32U) ? 28U : (keep_total / 2U);
    uint32_t prefix_n = T - recent_w;
    uint32_t keep_h2o = keep_total - recent_w;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        uint32_t ord[256];
        for (uint32_t j = 0; j < prefix_n; j++) ord[j] = j;
        /* Deterministic insertion sort descending by self-catalytic H2O score C_L (tie-break by lower index) */
        for (uint32_t i = 1; i < prefix_n; i++) {
            uint32_t key = ord[i];
            double ks = h2o_layer_scores[(size_t)L * T + key];
            int j = (int)i - 1;
            while (j >= 0 && h2o_layer_scores[(size_t)L * T + ord[j]] < ks) { ord[j + 1] = ord[j]; j--; }
            ord[j + 1] = key;
        }
        for (uint32_t r = 0; r < keep_h2o; r++) h_mask_top[(size_t)L * 1024ULL + ord[r]] = 1U;
        for (uint32_t r = prefix_n - keep_h2o; r < prefix_n; r++) h_mask_bot[(size_t)L * 1024ULL + ord[r]] = 1U;
        for (uint32_t j = T - keep_total; j < T; j++) h_mask_rec[(size_t)L * 1024ULL + j] = 1U;
        for (uint32_t j = prefix_n; j < T + n_gen + 2U; j++) {
            h_mask_top[(size_t)L * 1024ULL + j] = 1U;
            h_mask_bot[(size_t)L * 1024ULL + j] = 1U;
        }
        for (uint32_t j = T; j < T + n_gen + 2U; j++) h_mask_rec[(size_t)L * 1024ULL + j] = 1U;
    }
    uint32_t h2o_top_gen[24], h2o_rec_gen[24], h2o_bot_gen[24];
    double h2o_top_cos = 0.0, h2o_rec_cos = 0.0, h2o_bot_cos = 0.0;
    uint8_t *masks[3] = { h_mask_top, h_mask_rec, h_mask_bot };
    uint32_t *gens[3] = { h2o_top_gen, h2o_rec_gen, h2o_bot_gen };
    double *coss[3] = { &h2o_top_cos, &h2o_rec_cos, &h2o_bot_cos };
    for (int m = 0; m < 3; m++) {
        g->cuMemcpyHtoD(e->d_mask, masks[m], (size_t)Q7_LAYERS * 1024ULL);
        qwen7_forward_token(g, e, prompt[T - 1U], T - 1U, NULL, 1, 1);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
        double dt_m = 0.0, nb_m = 0.0;
        for (uint32_t v = 0; v < Q7_VOCAB; v++) {
            double a = (double)e->h_logits_a[v], b = (double)e->h_logits_b[v];
            dt_m += a * b; nb_m += b * b;
        }
        *(coss[m]) = dt_m / (sqrt(na * nb_m) + 1e-18);
        gens[m][0] = argmax_f32(e->h_logits_b, Q7_VOCAB);
        for (uint32_t k = 1; k < n_gen; k++) {
            qwen7_forward_token(g, e, gens[m][k - 1], T + k - 1U, NULL, 1, 1);
            g->cuStreamSynchronize(g->st_llm);
            g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
            gens[m][k] = argmax_f32(e->h_logits_b, Q7_VOCAB);
        }
    }

    uint64_t mk1 = qwen7_merkle(g, e);
    qwen7_layer14_sha(g, e, sha1);
    int weights_exact = (mk0 == mk1 && strcmp(sha0, sha1) == 0);

    /* Kill-2 omit-uncompute tamper check on causal_softmax_pm_z32 */
    size_t c_bytes = (size_t)Q7_QHEADS * T * T * 4ULL;
    uint8_t *h_bak = (uint8_t *)malloc(c_bytes);
    CUdeviceptr b14 = qwen7_mlp_bank(e, 14U);
    g->cuMemcpyDtoH(h_bak, b14, c_bytes);
    uint32_t m_add = 1U;
    void *as_k[5] = { &b14, &e->d_Q256, &e->d_K256, &T, &m_add };
    g->cuLaunchKernel(g->fn_c_soft, T, Q7_QHEADS, 1, 128, 1, 1, 0, g->st_llm, as_k, NULL);
    g->cuStreamSynchronize(g->st_llm);
    uint64_t mk_tamp = qwen7_merkle(g, e);
    int kill_caught = (mk_tamp != mk0);
    g->cuMemcpyHtoD(b14, h_bak, c_bytes);
    free(h_bak);

    printf("{\"mode\":\"rollout_28layer\",\"gpu\":\"%s\",\"prompt_toks\":%u,\"layers_selfcat\":28,"
           "\"h2o_budget_kept_toks\":%u,\"h2o_recent_window\":%u,\"h2o_prefix_kept\":%u,"
           "\"stock_prefill_ms\":%.2f,\"selfcat_28l_prefill_ms\":%.2f,"
           "\"logit_152k_cos_sim\":%.8f,\"logit_max_abs_diff\":%.5f,"
           "\"gen_exact_matches\":%u,\"n_gen\":%u,"
           "\"h2o_top50_logit_cos\":%.6f,\"h2o_recency50_logit_cos\":%.6f,\"h2o_bot50_logit_cos\":%.6f,"
           "\"qwen_9gb_weights_bit_exact\":%s,\"kill_omit_uncompute_caught\":%s,"
           "\"merkle_pre\":\"%016" PRIx64 "\",\"merkle_post\":\"%016" PRIx64 "\",\"layer14_sha256\":\"%s\","
           "\"stock_gen\":[",
           g->dev_name, T, keep_total, recent_w, keep_h2o,
           stock_prefill_ms, selfcat_28l_prefill_ms,
           logit_cos, max_diff, exact_tok_matches, n_gen,
           h2o_top_cos, h2o_rec_cos, h2o_bot_cos,
           weights_exact ? "true" : "false", kill_caught ? "true" : "false", mk0, mk1, sha0);
    for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", stock_gen[k]);
    printf("],\"selfcat_28l_gen\":[");
    for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", selfcat_gen[k]);
    printf("],\"h2o_top50_gen\":[");
    for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", h2o_top_gen[k]);
    printf("],\"h2o_recency50_gen\":[");
    for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", h2o_rec_gen[k]);
    printf("],\"h2o_bot50_gen\":[");
    for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", h2o_bot_gen[k]);
    printf("]}\n");

    free(h_V256); free(h_Vq256); free(h_C0); free(h_C1); free(h2o_layer_scores);
    free(h_mask_top); free(h_mask_rec); free(h_mask_bot);
    return (weights_exact && kill_caught && logit_cos > 0.999) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage:\n  %s --bench-async <packed.bin> <meta.json> <n_pairs> <prompt_csv>\n  %s --rollout-28layer <packed.bin> <meta.json> <prompt_csv> <n_gen>\n", argv[0], argv[0]);
        return 2;
    }
    GpuCtx g;
    if (gpu_init(&g) != 0) return 1;
    Qwen7Engine e;
    if (qwen7_load(&g, &e, argv[2], argv[3]) != 0) return 1;
    if (strcmp(argv[1], "--bench-async") == 0 && argc >= 6) {
        return run_bench_async(&g, &e, (uint32_t)atoi(argv[4]), argv[5]);
    } else if (strcmp(argv[1], "--rollout-28layer") == 0 && argc >= 6) {
        return run_rollout_28layer(&g, &e, argv[4], (uint32_t)atoi(argv[5]));
    }
    return 2;
}
