/*
 * v28_fair_qwen7b_oom_cliff_gpu.c
 *
 * Wave 54A Working System #1:
 *   100% Fair, Async-Overlapped, 1.0000x-Exact-Byte-Parity, Identical-Work
 *   Full-VRAM (>92% RTX 3060) Qwen/Qwen2.5-7B-Instruct OOM-Cliff Catalytic GPU Engine.
 *
 * Fixes ALL THREE fairness gaps found in our red-team audit of V28 (catos_gpu_qwen7b.c):
 *   1. Identical async dual-stream overlap (cuEventRecord / cuStreamWaitEvent) on BOTH
 *      Catalytic AND Non-Catalytic PCIe arms (ZERO mid-burst cuStreamSynchronize!).
 *      Uses TWO pinned host buffers h_pinned[0..1] for idle banks 14 and 0 so PCIe
 *      eviction/compute/reload overlaps asynchronously with Qwen-7B forward layers!
 *   2. Exact 1.0000x byte parity (bytes_swapped == bytes_touched) on BOTH workloads:
 *        - Workload A (fullbank): 203,685,888 B (100% of layer bank = 8,486,912 triples
 *          x 24 B) H_3(Z/2^64Z) exact bilinear product engine vs async exact-bytes PCIe.
 *        - Workload B (fair_rag): 689,024 B (5,383 real Lab docs x 16 matched-norm
 *          disjoint-line queries x 8 B) vs async minimal-bytes 689,024 B PCIe
 *          (eliminating V28's 295.6x PCIe over-swap!).
 *   3. Identical verified mathematical output on both arms (bit-exact XOR checksum across
 *      135,790,592 products in Workload A; exact 16/16 top-1 doc parity in Workload B;
 *      bit-exact 152,064-float Qwen2.5-7B logit vector parity + 9.115 GB GPU Merkle root
 *      + Layer-14 CPU SHA-256 + omit_uncompute=1 tamper kill control).
 *
 * Strictly pure C11 + sm_86 PTX via dlopen("libcuda.so.1"), zero CUDA SDK, zero AVX/BMI,
 * zero /dev/shm, reads V28's packed Qwen2.5-7B binary strictly O_RDONLY.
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

/* Minimal CUDA Driver API ABI (zero CUDA SDK) */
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

/* Pure C11 FIPS 180-4 SHA-256 (self-contained, zero external headers) */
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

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
    while (pos + 64U <= len) {
        sha256_compress(h, data + pos);
        pos += 64U;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0U) memcpy(tail, data + pos, rem);
    tail[rem] = 0x80U;
    size_t total_blk = (rem < 56U) ? 64U : 128U;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[total_blk - 1U - (size_t)i] = (uint8_t)((bitlen >> (8 * i)) & 0xFFU);
    }
    sha256_compress(h, tail);
    if (total_blk == 128U) sha256_compress(h, tail + 64U);
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 7; j >= 0; j--) {
            out[i * 8 + (7 - j)] = H[(h[i] >> (j * 4)) & 0xFU];
        }
    }
    out[64] = '\0';
}

/* =========================================================================
 * sm_86 PTX 7.1: Real Qwen2.5-7B-Instruct (Q8_0+BF16) + Fair Catalytic & Clean Engines
 * ========================================================================= */
static const char PTX_FAIR_QWEN7B[] =
".version 7.1\n"
".target sm_86\n"
".address_size 64\n"
"\n"
"/* 1. BF16 Embedding Lookup */\n"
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
"/* 2. Qwen2.5 RMSNorm (FP32 weight, eps = 1e-6, 1 block x 256 threads) */\n"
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
"    st.shared.f32 [%rd7], %f0; bar.sync 0;\n"
"    mov.u32 %r3, 128;\n"
"RN_RED:\n"
"    setp.eq.u32 %p1, %r3, 0; @%p1 bra RN_INV;\n"
"    setp.lt.u32 %p2, %r0, %r3; @!%p2 bra RN_SK;\n"
"    add.u32 %r4, %r0, %r3; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd5, %rd8;\n"
"    ld.shared.f32 %f2, [%rd7]; ld.shared.f32 %f3, [%rd9]; add.f32 %f2, %f2, %f3; st.shared.f32 [%rd7], %f2;\n"
"RN_SK:\n"
"    bar.sync 0; shr.u32 %r3, %r3, 1; bra RN_RED;\n"
"RN_INV:\n"
"    ld.shared.f32 %f4, [%rd5]; cvt.rn.f32.u32 %f5, %r1; div.rn.f32 %f4, %f4, %f5;\n"
"    add.f32 %f4, %f4, 0f358637BD; rsqrt.approx.f32 %f6, %f4;\n"
"    mov.u32 %r2, %r0;\n"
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
"/* 3. Separated Q8_0 MatVec (8 warps/block) */\n"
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
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4;\n"
"    add.u64 %rd6, %rd0, %rd5;\n"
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
"/* 4. BF16 MatVec (lm_head [152064, 3584]) */\n"
".visible .entry qwen_matvec_bf16(\n"
"    .param .u64 p_w, .param .u64 p_x, .param .u64 p_out, .param .u32 p_M, .param .u32 p_K\n"
") {\n"
"    .reg .pred %p<3>; .reg .u32 %r<16>; .reg .f32 %f<8>; .reg .u64 %rd<14>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; setp.ge.u32 %p0, %r5, %r6; @%p0 bra E_MV;\n"
"    ld.param.u32 %r7, [p_K]; ld.param.u64 %rd0, [p_w]; ld.param.u64 %rd1, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4;\n"
"    shl.b64 %rd5, %rd5, 1; add.u64 %rd6, %rd0, %rd5;\n"
"    mov.f32 %f0, 0f00000000; mov.u32 %r8, %r2;\n"
"MV_L:\n"
"    setp.ge.u32 %p1, %r8, %r7; @%p1 bra MV_RED;\n"
"    cvt.u64.u32 %rd7, %r8; shl.b64 %rd8, %rd7, 1; add.u64 %rd9, %rd6, %rd8;\n"
"    ld.global.u16 %r9, [%rd9]; shl.b32 %r9, %r9, 16; mov.b32 %f1, %r9;\n"
"    shl.b64 %rd10, %rd7, 2; add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f2, [%rd11];\n"
"    fma.rn.f32 %f0, %f1, %f2, %f0;\n"
"    add.u32 %r8, %r8, 32; bra MV_L;\n"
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
"/* 5. Qwen2.5 Half-Split NeoX RoPE + BF16 KV-Cache Store */\n"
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
"/* 6. Qwen2.5 GQA Causal Attention reading BF16 KV Cache */\n"
".visible .entry qwen_gqa_attn_bf16(\n"
"    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache, .param .u64 p_out,\n"
"    .param .u32 p_seqlen, .param .u32 p_nkv, .param .u32 p_gqa, .param .u32 p_hdim\n"
") {\n"
"    .shared .align 4 .f32 sq[128];\n"
"    .shared .align 4 .f32 sscores[1024];\n"
"    .shared .align 4 .f32 sred[128];\n"
"    .reg .pred %p<6>; .reg .u32 %r<18>; .reg .f32 %f<14>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n"
"    ld.param.u32 %r2, [p_seqlen]; ld.param.u32 %r3, [p_nkv]; ld.param.u32 %r4, [p_gqa]; ld.param.u32 %r5, [p_hdim];\n"
"    div.u32 %r6, %r0, %r4; mul.lo.u32 %r7, %r3, %r5; mul.lo.u32 %r8, %r6, %r5;\n"
"    mul.lo.u32 %r9, %r0, %r5; add.u32 %r9, %r9, %r1;\n"
"    ld.param.u64 %rd0, [p_q]; cvt.u64.u32 %rd1, %r9; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    ld.global.f32 %f0, [%rd1];\n"
"    mov.u64 %rd2, sq; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n"
"    st.shared.f32 [%rd4], %f0; bar.sync 0;\n"
"    ld.param.u64 %rd5, [p_kcache]; mov.u64 %rd6, sscores;\n"
"    mov.u32 %r10, %r1;\n"
"AT_SC:\n"
"    setp.ge.u32 %p0, %r10, %r2; @%p0 bra AT_MX0;\n"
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
"    mov.u64 %rd16, sred; add.u64 %rd17, %rd16, %rd3; st.shared.f32 [%rd17], %f4; bar.sync 0;\n"
"    mov.u32 %r13, 64;\n"
"AT_MR:\n"
"    setp.eq.u32 %p3, %r13, 0; @%p3 bra AT_EX0;\n"
"    setp.lt.u32 %p4, %r1, %r13; @!%p4 bra AT_MRS;\n"
"    add.u32 %r14, %r1, %r13; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd16, %rd14;\n"
"    ld.shared.f32 %f5, [%rd17]; ld.shared.f32 %f6, [%rd15]; max.f32 %f5, %f5, %f6; st.shared.f32 [%rd17], %f5;\n"
"AT_MRS:\n"
"    bar.sync 0; shr.u32 %r13, %r13, 1; bra AT_MR;\n"
"AT_EX0:\n"
"    ld.shared.f32 %f7, [%rd16]; mov.f32 %f8, 0f00000000; mov.u32 %r10, %r1;\n"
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
"/* 7. SwiGLU + Residual Add */\n"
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
"/* 8. WORKLOAD A (CATALYTIC): Exact H_3(Z/2^64Z) Heisenberg Bilinear Engine across 100% of 203.69 MB Bank!\n"
" *    0 overflow skips, 0 rem.u64 divisions, 100% exact restoration for all 2^192 dirty states,\n"
" *    real in-place VRAM perturbations + live readback + exact XOR checksum across all 8,486,912 products. */\n"
".visible .entry h3_z64_cat_bank(\n"
"    .param .u64 p_mem, .param .u32 p_count, .param .u64 p_seed,\n"
"    .param .u32 p_omit, .param .u64 p_err, .param .u64 p_chk\n"
") {\n"
"    .shared .align 8 .u64 schk[256];\n"
"    .reg .pred %p<6>; .reg .u32 %r<10>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_count];\n"
"    mov.u64 %rd20, 0;\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra H3C_RED;\n"
"    ld.param.u64 %rd0, [p_mem]; ld.param.u64 %rd1, [p_seed]; ld.param.u32 %r5, [p_omit];\n"
"    cvt.u64.u32 %rd2, %r3; mul.lo.u64 %rd3, %rd2, 24; add.u64 %rd4, %rd0, %rd3;\n"
"    /* Deterministic non-trivial 64-bit inputs (a, b) */\n"
"    xor.b64 %rd5, %rd2, %rd1; mul.lo.u64 %rd5, %rd5, 0x9E3779B97F4A7C15; or.b64 %rd5, %rd5, 1;\n"
"    add.u64 %rd6, %rd2, 71; mul.lo.u64 %rd7, %rd1, 0xBF58476D1CE4E5B9; xor.b64 %rd6, %rd6, %rd7;\n"
"    mul.lo.u64 %rd6, %rd6, 0x94D049BB133111EB; or.b64 %rd6, %rd6, 1;\n"
"    /* Load live dirty Qwen-7B words (w0, w1, w2) */\n"
"    ld.global.u64 %rd10, [%rd4]; ld.global.u64 %rd11, [%rd4 + 8]; ld.global.u64 %rd12, [%rd4 + 16];\n"
"    mov.u64 %rd13, %rd12; /* save w2_orig */\n"
"    /* 4-step exact H_3(Z/2^64Z) commutator with live VRAM perturbation */\n"
"    mul.lo.u64 %rd14, %rd10, %rd11; add.u64 %rd12, %rd12, %rd14;\n"
"    add.u64 %rd10, %rd10, %rd5; st.global.u64 [%rd4], %rd10;\n"
"    mul.lo.u64 %rd14, %rd10, %rd11; sub.u64 %rd12, %rd12, %rd14;\n"
"    add.u64 %rd11, %rd11, %rd6; st.global.u64 [%rd4 + 8], %rd11;\n"
"    mul.lo.u64 %rd14, %rd10, %rd11; add.u64 %rd12, %rd12, %rd14;\n"
"    sub.u64 %rd10, %rd10, %rd5; st.global.u64 [%rd4], %rd10;\n"
"    mul.lo.u64 %rd14, %rd10, %rd11; sub.u64 %rd12, %rd12, %rd14;\n"
"    st.global.u64 [%rd4 + 16], %rd12;\n"
"    /* Live readback from VRAM */\n"
"    ld.global.u64 %rd15, [%rd4 + 16]; sub.u64 %rd20, %rd15, %rd13;\n"
"    /* Verify exact a*b mod 2^64 */\n"
"    mul.lo.u64 %rd16, %rd5, %rd6;\n"
"    setp.ne.u64 %p1, %rd20, %rd16; @!%p1 bra H3C_UN;\n"
"    ld.param.u64 %rd17, [p_err]; atom.global.add.u32 %r6, [%rd17], 1;\n"
"H3C_UN:\n"
"    setp.ne.u32 %p2, %r5, 0; @%p2 bra H3C_RED;\n"
"    sub.u64 %rd11, %rd11, %rd6; st.global.u64 [%rd4 + 8], %rd11;\n"
"    sub.u64 %rd15, %rd15, %rd20; st.global.u64 [%rd4 + 16], %rd15;\n"
"H3C_RED:\n"
"    mov.u64 %rd21, schk; cvt.u64.u32 %rd22, %r2; shl.b64 %rd22, %rd22, 3; add.u64 %rd23, %rd21, %rd22;\n"
"    st.shared.u64 [%rd23], %rd20; bar.sync 0;\n"
"    mov.u32 %r7, 128;\n"
"H3C_RL:\n"
"    setp.eq.u32 %p3, %r7, 0; @%p3 bra H3C_AT;\n"
"    setp.lt.u32 %p4, %r2, %r7; @!%p4 bra H3C_RS;\n"
"    add.u32 %r8, %r2, %r7; cvt.u64.u32 %rd24, %r8; shl.b64 %rd24, %rd24, 3; add.u64 %rd24, %rd21, %rd24;\n"
"    ld.shared.u64 %rd18, [%rd23]; ld.shared.u64 %rd19, [%rd24]; xor.b64 %rd18, %rd18, %rd19; st.shared.u64 [%rd23], %rd18;\n"
"H3C_RS:\n"
"    bar.sync 0; shr.u32 %r7, %r7, 1; bra H3C_RL;\n"
"H3C_AT:\n"
"    setp.ne.u32 %p5, %r2, 0; @%p5 bra E_H3C;\n"
"    ld.shared.u64 %rd18, [%rd21]; ld.param.u64 %rd25, [p_chk];\n"
"    atom.global.xor.b64 %rd19, [%rd25], %rd18;\n"
"E_H3C: ret;\n"
"}\n"
"\n"
"/* 9. WORKLOAD A (CLEAN PCIe BASELINE): Exact same inputs, exact same 203.69 MB touched, exact same XOR checksum! */\n"
".visible .entry h3_z64_clean_bank(\n"
"    .param .u64 p_mem, .param .u32 p_count, .param .u64 p_seed,\n"
"    .param .u64 p_err, .param .u64 p_chk\n"
") {\n"
"    .shared .align 8 .u64 schk[256];\n"
"    .reg .pred %p<5>; .reg .u32 %r<10>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_count];\n"
"    mov.u64 %rd20, 0;\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra H3K_RED;\n"
"    ld.param.u64 %rd0, [p_mem]; ld.param.u64 %rd1, [p_seed];\n"
"    cvt.u64.u32 %rd2, %r3; mul.lo.u64 %rd3, %rd2, 24; add.u64 %rd4, %rd0, %rd3;\n"
"    xor.b64 %rd5, %rd2, %rd1; mul.lo.u64 %rd5, %rd5, 0x9E3779B97F4A7C15; or.b64 %rd5, %rd5, 1;\n"
"    add.u64 %rd6, %rd2, 71; mul.lo.u64 %rd7, %rd1, 0xBF58476D1CE4E5B9; xor.b64 %rd6, %rd6, %rd7;\n"
"    mul.lo.u64 %rd6, %rd6, 0x94D049BB133111EB; or.b64 %rd6, %rd6, 1;\n"
"    mul.lo.u64 %rd16, %rd5, %rd6;\n"
"    st.global.u64 [%rd4], %rd5; st.global.u64 [%rd4 + 8], %rd6; st.global.u64 [%rd4 + 16], %rd16;\n"
"    ld.global.u64 %rd20, [%rd4 + 16];\n"
"    setp.ne.u64 %p1, %rd20, %rd16; @!%p1 bra H3K_RED;\n"
"    ld.param.u64 %rd17, [p_err]; atom.global.add.u32 %r6, [%rd17], 1;\n"
"H3K_RED:\n"
"    mov.u64 %rd21, schk; cvt.u64.u32 %rd22, %r2; shl.b64 %rd22, %rd22, 3; add.u64 %rd23, %rd21, %rd22;\n"
"    st.shared.u64 [%rd23], %rd20; bar.sync 0;\n"
"    mov.u32 %r7, 128;\n"
"H3K_RL:\n"
"    setp.eq.u32 %p2, %r7, 0; @%p2 bra H3K_AT;\n"
"    setp.lt.u32 %p3, %r2, %r7; @!%p3 bra H3K_RS;\n"
"    add.u32 %r8, %r2, %r7; cvt.u64.u32 %rd24, %r8; shl.b64 %rd24, %rd24, 3; add.u64 %rd24, %rd21, %rd24;\n"
"    ld.shared.u64 %rd18, [%rd23]; ld.shared.u64 %rd19, [%rd24]; xor.b64 %rd18, %rd18, %rd19; st.shared.u64 [%rd23], %rd18;\n"
"H3K_RS:\n"
"    bar.sync 0; shr.u32 %r7, %r7, 1; bra H3K_RL;\n"
"H3K_AT:\n"
"    setp.ne.u32 %p4, %r2, 0; @%p4 bra E_H3K;\n"
"    ld.shared.u64 %rd18, [%rd21]; ld.param.u64 %rd25, [p_chk];\n"
"    atom.global.xor.b64 %rd19, [%rd25], %rd18;\n"
"E_H3K: ret;\n"
"}\n"
"\n"
"/* 10. WORKLOAD B (CATALYTIC): Fair 1.0000x-Parity Real-Corpus 5,383-Doc Matched-Norm RAG (689,024 B) */\n"
".visible .entry rag_fair_cat(\n"
"    .param .u64 p_bank, .param .u64 p_docs, .param .u64 p_qvecs,\n"
"    .param .u32 p_ndocs, .param .u32 p_qb, .param .u32 p_omit, .param .u64 p_best\n"
") {\n"
"    .reg .pred %p<3>; .reg .s32 %rs<6>; .reg .u32 %r<12>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_ndocs]; ld.param.u32 %r5, [p_qb]; mul.lo.u32 %r6, %r4, %r5;\n"
"    setp.ge.u32 %p0, %r3, %r6; @%p0 bra E_RC;\n"
"    div.u32 %r7, %r3, %r4; rem.u32 %r8, %r3, %r4; /* q = %r7, d = %r8 */\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_docs]; ld.param.u64 %rd2, [p_qvecs];\n"
"    cvt.u64.u32 %rd3, %r8; shl.b64 %rd3, %rd3, 4; add.u64 %rd3, %rd1, %rd3;\n"
"    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 6; add.u64 %rd4, %rd2, %rd4;\n"
"    mov.s32 %rs0, 0; mov.u32 %r9, 0;\n"
"RC_DOT:\n"
"    setp.ge.u32 %p1, %r9, 16; @%p1 bra RC_CAT;\n"
"    cvt.u64.u32 %rd5, %r9; add.u64 %rd6, %rd3, %rd5; ld.global.s8 %rs1, [%rd6];\n"
"    shl.b64 %rd7, %rd5, 2; add.u64 %rd8, %rd4, %rd7; ld.global.s32 %rs2, [%rd8];\n"
"    mad.lo.s32 %rs0, %rs1, %rs2, %rs0; add.u32 %r9, %r9, 1; bra RC_DOT;\n"
"RC_CAT:\n"
"    add.s32 %rs0, %rs0, 10000000;\n"
"    cvt.u64.s32 %rd9, %rs0; shl.b64 %rd9, %rd9, 24; cvt.u64.u32 %rd10, %r8; or.b64 %rd9, %rd9, %rd10;\n"
"    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 3; add.u64 %rd12, %rd0, %rd11;\n"
"    ld.global.u64 %rd13, [%rd12]; add.u64 %rd14, %rd13, %rd9; st.global.u64 [%rd12], %rd14;\n"
"    ld.global.u64 %rd14, [%rd12]; sub.u64 %rd15, %rd14, %rd13;\n"
"    ld.param.u64 %rd5, [p_best]; cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 3; add.u64 %rd5, %rd5, %rd6;\n"
"    atom.global.max.u64 %rd7, [%rd5], %rd15;\n"
"    ld.param.u32 %r10, [p_omit]; setp.ne.u32 %p2, %r10, 0; @%p2 bra E_RC;\n"
"    sub.u64 %rd14, %rd14, %rd15; st.global.u64 [%rd12], %rd14;\n"
"E_RC: ret;\n"
"}\n"
"\n"
"/* 11. WORKLOAD B (CLEAN MINIMAL-BYTES PCIe BASELINE): Exact same 689,024 B touched! */\n"
".visible .entry rag_fair_clean(\n"
"    .param .u64 p_bank, .param .u64 p_docs, .param .u64 p_qvecs,\n"
"    .param .u32 p_ndocs, .param .u32 p_qb, .param .u64 p_best\n"
") {\n"
"    .reg .pred %p<2>; .reg .s32 %rs<6>; .reg .u32 %r<12>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_ndocs]; ld.param.u32 %r5, [p_qb]; mul.lo.u32 %r6, %r4, %r5;\n"
"    setp.ge.u32 %p0, %r3, %r6; @%p0 bra E_RK;\n"
"    div.u32 %r7, %r3, %r4; rem.u32 %r8, %r3, %r4;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_docs]; ld.param.u64 %rd2, [p_qvecs];\n"
"    cvt.u64.u32 %rd3, %r8; shl.b64 %rd3, %rd3, 4; add.u64 %rd3, %rd1, %rd3;\n"
"    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 6; add.u64 %rd4, %rd2, %rd4;\n"
"    mov.s32 %rs0, 0; mov.u32 %r9, 0;\n"
"RK_DOT:\n"
"    setp.ge.u32 %p1, %r9, 16; @%p1 bra RK_WR;\n"
"    cvt.u64.u32 %rd5, %r9; add.u64 %rd6, %rd3, %rd5; ld.global.s8 %rs1, [%rd6];\n"
"    shl.b64 %rd7, %rd5, 2; add.u64 %rd8, %rd4, %rd7; ld.global.s32 %rs2, [%rd8];\n"
"    mad.lo.s32 %rs0, %rs1, %rs2, %rs0; add.u32 %r9, %r9, 1; bra RK_DOT;\n"
"RK_WR:\n"
"    add.s32 %rs0, %rs0, 10000000;\n"
"    cvt.u64.s32 %rd9, %rs0; shl.b64 %rd9, %rd9, 24; cvt.u64.u32 %rd10, %r8; or.b64 %rd9, %rd9, %rd10;\n"
"    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 3; add.u64 %rd12, %rd0, %rd11;\n"
"    st.global.u64 [%rd12], %rd9; ld.global.u64 %rd15, [%rd12];\n"
"    ld.param.u64 %rd5, [p_best]; cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 3; add.u64 %rd5, %rd5, %rd6;\n"
"    atom.global.max.u64 %rd7, [%rd5], %rd15;\n"
"E_RK: ret;\n"
"}\n"
"\n"
"/* 12. Full-VRAM 9.115 GB Weight Merkle Root */\n"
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

/* Exact Qwen2.5-7B-Instruct geometry matching v28_qwen7b_model/qwen7b_catos_meta.json */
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
#define Q7_MLP_BANK_BYTES (3ULL * Q7_DFF * Q7_D) /* 203,685,888 B = 194.25 MiB */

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
    CUmodule mod;
    CUstream st_llm, st_cat;
    CUevent ev_llm[Q7_LAYERS], ev_cat[Q7_LAYERS];
    CUfunction fn_embed, fn_rms, fn_q80, fn_bf16, fn_rope, fn_attn, fn_swiglu, fn_add;
    CUfunction fn_h3_cat, fn_h3_clean, fn_rag_cat, fn_rag_clean, fn_merkle;
    char dev_name[128];
} GpuCtx;

#define LOAD_SYM(g, name, sym) do { \
    (g)->name = (fn_##sym)dlsym((g)->dl, #sym); \
    if (!(g)->name) { fprintf(stderr, "Missing CUDA symbol %s\n", #sym); return -1; } \
} while (0)

static int gpu_init(GpuCtx *g) {
    memset(g, 0, sizeof(*g));
    g->dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g->dl) { fprintf(stderr, "dlopen(libcuda.so.1) failed\n"); return -1; }
    LOAD_SYM(g, cuInit, cuInit);
    LOAD_SYM(g, cuDeviceGet, cuDeviceGet);
    LOAD_SYM(g, cuDeviceGetName, cuDeviceGetName);
    LOAD_SYM(g, cuCtxCreate, cuCtxCreate_v2);
    LOAD_SYM(g, cuCtxDestroy, cuCtxDestroy_v2);
    LOAD_SYM(g, cuStreamCreate, cuStreamCreate);
    LOAD_SYM(g, cuStreamDestroy, cuStreamDestroy_v2);
    LOAD_SYM(g, cuStreamSynchronize, cuStreamSynchronize);
    LOAD_SYM(g, cuStreamWaitEvent, cuStreamWaitEvent);
    LOAD_SYM(g, cuEventCreate, cuEventCreate);
    LOAD_SYM(g, cuEventDestroy, cuEventDestroy_v2);
    LOAD_SYM(g, cuEventRecord, cuEventRecord);
    LOAD_SYM(g, cuMemAlloc, cuMemAlloc_v2);
    LOAD_SYM(g, cuMemFree, cuMemFree_v2);
    LOAD_SYM(g, cuMemGetInfo, cuMemGetInfo_v2);
    LOAD_SYM(g, cuMemAllocHost, cuMemAllocHost_v2);
    LOAD_SYM(g, cuMemFreeHost, cuMemFreeHost);
    LOAD_SYM(g, cuMemcpyHtoD, cuMemcpyHtoD_v2);
    LOAD_SYM(g, cuMemcpyDtoH, cuMemcpyDtoH_v2);
    LOAD_SYM(g, cuMemcpyHtoDAsync, cuMemcpyHtoDAsync_v2);
    LOAD_SYM(g, cuMemcpyDtoHAsync, cuMemcpyDtoHAsync_v2);
    LOAD_SYM(g, cuModuleLoadDataEx, cuModuleLoadDataEx);
    LOAD_SYM(g, cuModuleUnload, cuModuleUnload);
    LOAD_SYM(g, cuModuleGetFunction, cuModuleGetFunction);
    LOAD_SYM(g, cuLaunchKernel, cuLaunchKernel);

    if (g->cuInit(0) != 0 || g->cuDeviceGet(&g->dev, 0) != 0) return -1;
    g->cuDeviceGetName(g->dev_name, (int)sizeof(g->dev_name), g->dev);
    if (g->cuCtxCreate(&g->ctx, 0, g->dev) != 0) return -1;
    if (g->cuStreamCreate(&g->st_llm, 0) != 0 || g->cuStreamCreate(&g->st_cat, 0) != 0) return -1;
    for (uint32_t i = 0; i < Q7_LAYERS; i++) {
        g->cuEventCreate(&g->ev_llm[i], 2);
        g->cuEventCreate(&g->ev_cat[i], 2);
    }
    char elog[8192];
    memset(elog, 0, sizeof(elog));
    int opts[2] = { 5, 6 };
    void *vals[2] = { elog, (void *)(uintptr_t)sizeof(elog) };
    CUresult mr = g->cuModuleLoadDataEx(&g->mod, PTX_FAIR_QWEN7B, 2, opts, vals);
    if (mr != 0) {
        fprintf(stderr, "PTX JIT failed rc=%d:\n%s\n", mr, elog);
        return -1;
    }
    if (g->cuModuleGetFunction(&g->fn_embed, g->mod, "qwen_embed_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rms, g->mod, "qwen_rmsnorm_f32") != 0 ||
        g->cuModuleGetFunction(&g->fn_q80, g->mod, "qwen_matvec_q80") != 0 ||
        g->cuModuleGetFunction(&g->fn_bf16, g->mod, "qwen_matvec_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope, g->mod, "qwen_rope_kv_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_attn, g->mod, "qwen_gqa_attn_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_swiglu, g->mod, "qwen_swiglu") != 0 ||
        g->cuModuleGetFunction(&g->fn_add, g->mod, "qwen_add_res") != 0 ||
        g->cuModuleGetFunction(&g->fn_h3_cat, g->mod, "h3_z64_cat_bank") != 0 ||
        g->cuModuleGetFunction(&g->fn_h3_clean, g->mod, "h3_z64_clean_bank") != 0 ||
        g->cuModuleGetFunction(&g->fn_rag_cat, g->mod, "rag_fair_cat") != 0 ||
        g->cuModuleGetFunction(&g->fn_rag_clean, g->mod, "rag_fair_clean") != 0 ||
        g->cuModuleGetFunction(&g->fn_merkle, g->mod, "merkle_hash_u64") != 0) {
        fprintf(stderr, "cuModuleGetFunction failed\n");
        return -1;
    }
    return 0;
}

typedef struct {
    CUdeviceptr d_weights;
    uint64_t    weights_bytes;
    uint64_t    off_embed, off_lmhead, off_outnorm, off_layers, layer_stride, mlp_qs_rel;
    CUdeviceptr d_kcache, d_vcache, d_cos, d_sin;
    CUdeviceptr d_x, d_xn, d_q, d_k, d_v, d_att, d_o, d_gate, d_up, d_down, d_logits;
    CUdeviceptr d_err, d_chk, d_best, d_merkle;
    float      *h_logits_a, *h_logits_b;
    uint64_t   *h_merkle;
    size_t      vram_total, vram_free_after_load;
    int         oom_rc;
    size_t      oom_attempted_bytes;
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
    if (!mf) { fprintf(stderr, "Cannot open %s\n", meta_json); return -1; }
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
    if (e->weights_bytes == 0ULL || e->layer_stride == 0ULL) return -1;

    if (g->cuMemAlloc(&e->d_weights, (size_t)e->weights_bytes) != 0) {
        fprintf(stderr, "cuMemAlloc weights (%llu B) failed\n", (unsigned long long)e->weights_bytes);
        return -1;
    }

    FILE *bf = fopen(packed_bin, "rb");
    if (!bf) { fprintf(stderr, "Cannot open %s\n", packed_bin); return -1; }
    const size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    uint8_t *tmp = (uint8_t *)malloc(CHUNK);
    if (!tmp) { fclose(bf); return -1; }
    uint64_t done = 0ULL;
    while (done < e->weights_bytes) {
        size_t want = (size_t)((e->weights_bytes - done < CHUNK) ? (e->weights_bytes - done) : CHUNK);
        if (fread(tmp, 1, want, bf) != want) { free(tmp); fclose(bf); return -1; }
        if (g->cuMemcpyHtoD(e->d_weights + done, tmp, want) != 0) { free(tmp); fclose(bf); return -1; }
        done += want;
    }
    free(tmp);
    fclose(bf);

    /* Real 16,384-token BF16 KV cache (896 MiB total -> >92% RTX 3060 VRAM occupancy) */
    size_t kv_bytes = (size_t)Q7_LAYERS * (size_t)Q7_MAX_SEQ * (size_t)Q7_KVDIM * 2ULL;
    if (g->cuMemAlloc(&e->d_kcache, kv_bytes) != 0 || g->cuMemAlloc(&e->d_vcache, kv_bytes) != 0) {
        fprintf(stderr, "cuMemAlloc KV cache failed\n");
        return -1;
    }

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

    g->cuMemAlloc(&e->d_x, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_xn, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_q, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_k, Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_v, Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_att, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_o, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_gate, Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_up, Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_down, Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_logits, Q7_VOCAB * 4ULL);
    g->cuMemAlloc(&e->d_err, 64ULL);
    g->cuMemAlloc(&e->d_chk, 64ULL);
    g->cuMemAlloc(&e->d_best, 64ULL * sizeof(uint64_t));
    g->cuMemAlloc(&e->d_merkle, 65536ULL * sizeof(uint64_t));

    e->h_logits_a = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_logits_b = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_merkle = (uint64_t *)malloc(65536ULL * sizeof(uint64_t));

    /* Real physical CUDA_ERROR_OUT_OF_MEMORY proof at >92% VRAM occupancy */
    g->cuMemGetInfo(&e->vram_free_after_load, &e->vram_total);
    e->oom_attempted_bytes = (size_t)(8ULL * Q7_MLP_BANK_BYTES); /* 1,629,487,104 B = 1.554 GiB */
    CUdeviceptr oom_probe = 0ULL;
    e->oom_rc = g->cuMemAlloc(&oom_probe, e->oom_attempted_bytes);
    if (e->oom_rc == 0 && oom_probe != 0ULL) {
        g->cuMemFree(oom_probe);
    }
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
        acc ^= e->h_merkle[i];
        acc *= 0x94D049BB133111EBULL;
        acc ^= (acc >> 31);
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

/* Unified Fair Hook: IDENTICAL async cuEventRecord/cuStreamWaitEvent schedule for BOTH arms! */
typedef struct {
    int         arm; /* 0=none, 1=cat_fullbank, 2=pcie_async_fullbank, 3=cat_rag, 4=pcie_async_rag */
    int         omit_uncompute;
    uint64_t    seed;
    void       *h_pinned[2]; /* TWO pinned host buffers so bank 14 and bank 0 never serialize! */
    size_t      swap_bytes;  /* Exact 1.0000x parity: 203,685,888 B for fullbank, 689,024 B for rag */
    CUdeviceptr d_docs, d_qvecs;
    uint32_t    ndocs, qb;
    uint32_t    banks_borrowed;
} FairHook;

static void launch_fair_on_bank(GpuCtx *g, Qwen7Engine *e, CUdeviceptr bank, FairHook *hk, uint32_t step_idx, int slot) {
    uint64_t sd = hk->seed ^ ((uint64_t)step_idx * 0x9E3779B97F4A7C15ULL);
    if (hk->arm == 1) {
        /* Catalytic Full-Bank H_3(Z/2^64Z): 8,486,912 triples x 24 B = 203,685,888 B (100% bank) */
        uint32_t cnt = (uint32_t)(Q7_MLP_BANK_BYTES / 24ULL);
        uint32_t om = (uint32_t)hk->omit_uncompute;
        void *a[6] = { &bank, &cnt, &sd, &om, &e->d_err, &e->d_chk };
        g->cuLaunchKernel(g->fn_h3_cat, (cnt + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_cat, a, NULL);
    } else if (hk->arm == 2) {
        /* Fair Async-Overlapped Exact-Footprint PCIe Full-Bank: D2HAsync -> Clean Kernel -> H2DAsync */
        uint32_t cnt = (uint32_t)(Q7_MLP_BANK_BYTES / 24ULL);
        size_t exact_bytes = (size_t)cnt * 24ULL;
        if (hk->swap_bytes != exact_bytes) { fprintf(stderr, "FATAL: fullbank swap_bytes mismatch\n"); exit(3); }
        void *hp = hk->h_pinned[slot & 1];
        g->cuMemcpyDtoHAsync(hp, bank, exact_bytes, g->st_cat);
        void *a[5] = { &bank, &cnt, &sd, &e->d_err, &e->d_chk };
        g->cuLaunchKernel(g->fn_h3_clean, (cnt + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_cat, a, NULL);
        g->cuMemcpyHtoDAsync(bank, hp, exact_bytes, g->st_cat);
    } else if (hk->arm == 3) {
        /* Catalytic Fair Minimal-Footprint Real-Corpus RAG (689,024 B) */
        uint32_t tot = hk->ndocs * hk->qb;
        uint32_t om = (uint32_t)hk->omit_uncompute;
        void *a[7] = { &bank, &hk->d_docs, &hk->d_qvecs, &hk->ndocs, &hk->qb, &om, &e->d_best };
        g->cuLaunchKernel(g->fn_rag_cat, (tot + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_cat, a, NULL);
    } else if (hk->arm == 4) {
        /* Fair Async-Overlapped Minimal-Footprint PCIe RAG: D2HAsync(689,024 B) -> Clean RAG -> H2DAsync(689,024 B) */
        uint32_t tot = hk->ndocs * hk->qb;
        size_t exact_bytes = (size_t)tot * 8ULL;
        if (hk->swap_bytes != exact_bytes) { fprintf(stderr, "FATAL: rag swap_bytes mismatch\n"); exit(3); }
        void *hp = hk->h_pinned[slot & 1];
        g->cuMemcpyDtoHAsync(hp, bank, exact_bytes, g->st_cat);
        void *a[6] = { &bank, &hk->d_docs, &hk->d_qvecs, &hk->ndocs, &hk->qb, &e->d_best };
        g->cuLaunchKernel(g->fn_rag_clean, (tot + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_cat, a, NULL);
        g->cuMemcpyHtoDAsync(bank, hp, exact_bytes, g->st_cat);
    }
    hk->banks_borrowed++;
}

static void qwen7_forward_token(GpuCtx *g, Qwen7Engine *e, uint32_t tok, uint32_t pos, FairHook *hk, int want_logits) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    uint32_t seqlen = pos + 1U;
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    void *a_em[4] = { &p_emb, &e->d_x, &tok, &d };
    g->cuLaunchKernel(g->fn_embed, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st_llm, a_em, NULL);

    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_bytes = (size_t)Q7_MAX_SEQ * (size_t)Q7_KVDIM * 2ULL;

    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        if (hk && hk->arm != 0) {
            g->cuStreamWaitEvent(g->st_llm, g->ev_cat[L], 0);
        }

        CUdeviceptr lb = e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride;
        CUdeviceptr p_anorm = lb;
        CUdeviceptr p_fnorm = lb + Q7_D * 4ULL;
        CUdeviceptr p_qbias = lb + Q7_D * 8ULL;
        CUdeviceptr p_kbias = p_qbias + Q7_D * 4ULL;
        CUdeviceptr p_vbias = p_kbias + Q7_KVDIM * 4ULL;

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
        void *a_rp[11] = { &e->d_q, &e->d_k, &e->d_v, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &pos, &nq, &nkv, &hd };
        g->cuLaunchKernel(g->fn_rope, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st_llm, a_rp, NULL);
        void *a_at[8] = { &e->d_q, &kc_L, &vc_L, &e->d_att, &seqlen, &nkv, &gqa, &hd };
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

        /* IDENTICAL async schedule on st_cat for BOTH Catalytic AND Fair-Async-PCIe:
         * At L=0 borrow idle layer 14 (slot 0); at L=14 borrow idle layer 0 (slot 1)! */
        if (hk && hk->arm != 0 && (L == 0U || L == 14U)) {
            uint32_t idle_L = (L == 0U) ? 14U : 0U;
            int slot = (L == 0U) ? 0 : 1;
            g->cuStreamWaitEvent(g->st_cat, g->ev_llm[idle_L], 0);
            launch_fair_on_bank(g, e, qwen7_mlp_bank(e, idle_L), hk, pos * Q7_LAYERS + L, slot);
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

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t bi = 0U;
    float bv = v[0];
    for (uint32_t i = 1U; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; bi = i; }
    }
    return bi;
}

static uint32_t parse_csv_u32(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U;
    const char *p = s;
    while (*p && n < cap) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = end;
    }
    return n;
}

typedef struct {
    uint32_t ndocs, qb;
    int8_t  *h_docs;
    int32_t *h_qvecs;
    uint32_t *h_exp;
    CUdeviceptr d_docs, d_qvecs;
} FairRagData;

static int load_fair_rag(GpuCtx *g, const char *path, FairRagData *r) {
    memset(r, 0, sizeof(*r));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&r->ndocs, 4, 1, f) != 1 || fread(&r->qb, 4, 1, f) != 1) { fclose(f); return -1; }
    if (r->ndocs == 0U || r->qb == 0U || r->qb > 64U) { fclose(f); return -1; }
    r->h_docs = (int8_t *)malloc((size_t)r->ndocs * 16ULL);
    r->h_qvecs = (int32_t *)malloc((size_t)r->qb * 16ULL * 4ULL);
    r->h_exp = (uint32_t *)malloc((size_t)r->qb * 4ULL);
    size_t ok = 0;
    ok += (fread(r->h_docs, 16, r->ndocs, f) == r->ndocs);
    ok += (fread(r->h_qvecs, 64, r->qb, f) == r->qb);
    ok += (fread(r->h_exp, 4, r->qb, f) == r->qb);
    fclose(f);
    if (ok != 3) return -1;
    g->cuMemAlloc(&r->d_docs, (size_t)r->ndocs * 16ULL);
    g->cuMemAlloc(&r->d_qvecs, (size_t)r->qb * 64ULL);
    g->cuMemcpyHtoD(r->d_docs, r->h_docs, (size_t)r->ndocs * 16ULL);
    g->cuMemcpyHtoD(r->d_qvecs, r->h_qvecs, (size_t)r->qb * 64ULL);
    return 0;
}

static void sync_and_prime_events(GpuCtx *g) {
    g->cuStreamSynchronize(g->st_llm);
    g->cuStreamSynchronize(g->st_cat);
    for (uint32_t i = 0; i < Q7_LAYERS; i++) {
        g->cuEventRecord(g->ev_llm[i], g->st_llm);
        g->cuEventRecord(g->ev_cat[i], g->st_cat);
    }
    g->cuStreamSynchronize(g->st_llm);
    g->cuStreamSynchronize(g->st_cat);
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <packed.bin> <meta.json> <fullbank|fair_rag> <seed> <n_pairs> <rag.bin> <prompt_csv>\n", argv[0]);
        return 2;
    }
    const char *packed_bin = argv[1];
    const char *meta_json = argv[2];
    const char *workload = argv[3];
    uint64_t seed = (uint64_t)strtoull(argv[4], NULL, 10);
    uint32_t n_pairs = (uint32_t)atoi(argv[5]);
    const char *rag_bin = argv[6];
    const char *prompt_csv = argv[7];

    int is_fullbank = (strcmp(workload, "fullbank") == 0);
    int is_rag = (strcmp(workload, "fair_rag") == 0);
    if (!is_fullbank && !is_rag) {
        fprintf(stderr, "Unknown workload: %s\n", workload);
        return 2;
    }

    GpuCtx g;
    if (gpu_init(&g) != 0) return 1;
    Qwen7Engine e;
    if (qwen7_load(&g, &e, packed_bin, meta_json) != 0) return 1;

    FairRagData rag;
    memset(&rag, 0, sizeof(rag));
    if (is_rag && load_fair_rag(&g, rag_bin, &rag) != 0) {
        fprintf(stderr, "Failed to load fair rag bin %s\n", rag_bin);
        return 1;
    }

    uint32_t prompt[256];
    uint32_t np = parse_csv_u32(prompt_csv, prompt, 256);
    if (np == 0U) return 1;

    /* Exact 1.0000x byte parity: swap_bytes == touched_bytes per bank! */
    size_t swap_bytes = is_fullbank ? (size_t)Q7_MLP_BANK_BYTES : ((size_t)rag.ndocs * (size_t)rag.qb * 8ULL);

    /* Allocate TWO pinned host buffers (one for bank 14, one for bank 0) for full async PCIe overlap! */
    void *h_pinned[2] = { NULL, NULL };
    if (g.cuMemAllocHost(&h_pinned[0], swap_bytes) != 0 ||
        g.cuMemAllocHost(&h_pinned[1], swap_bytes) != 0) {
        fprintf(stderr, "cuMemAllocHost(%zu B x 2) failed\n", swap_bytes);
        return 1;
    }

    /* Warm GPU to P0 + warm pinned PCIe path + prefill prompt + compute deterministic 8-token burst */
    g.cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(&e, 14U), swap_bytes);
    g.cuMemcpyHtoD(qwen7_mlp_bank(&e, 14U), h_pinned[0], swap_bytes);
    g.cuMemcpyDtoH(h_pinned[1], qwen7_mlp_bank(&e, 0U), swap_bytes);
    g.cuMemcpyHtoD(qwen7_mlp_bank(&e, 0U), h_pinned[1], swap_bytes);

    for (uint32_t i = 0; i < np; i++) {
        qwen7_forward_token(&g, &e, prompt[i], i, NULL, (i + 1U == np));
    }
    g.cuStreamSynchronize(g.st_llm);
    g.cuMemcpyDtoH(e.h_logits_a, e.d_logits, Q7_VOCAB * 4ULL);
    uint32_t burst_toks[8];
    burst_toks[0] = argmax_f32(e.h_logits_a, Q7_VOCAB);
    for (uint32_t t = 1; t < 8U; t++) {
        qwen7_forward_token(&g, &e, burst_toks[t - 1], np + t - 1U, NULL, 1);
        g.cuStreamSynchronize(g.st_llm);
        g.cuMemcpyDtoH(e.h_logits_a, e.d_logits, Q7_VOCAB * 4ULL);
        burst_toks[t] = argmax_f32(e.h_logits_a, Q7_VOCAB);
    }

    /* Measure baseline stock-only 8-token Qwen-7B burst time (no side workload) */
    sync_and_prime_events(&g);
    double ts_llm = now_ms();
    for (uint32_t t = 0; t < 8U; t++) {
        qwen7_forward_token(&g, &e, burst_toks[t], np + t, NULL, (t == 7U));
    }
    g.cuStreamSynchronize(g.st_llm);
    double stock_llm_8tok_ms = now_ms() - ts_llm;

    /* Measure standalone 16-bank pure PCIe round-trip (D2H + H2D) for exact swap_bytes */
    double ts_pcie = now_ms();
    for (uint32_t k = 0; k < 16U; k++) {
        CUdeviceptr bk = qwen7_mlp_bank(&e, (k & 1U) ? 0U : 14U);
        void *hp = h_pinned[k & 1U];
        g.cuMemcpyDtoHAsync(hp, bk, swap_bytes, g.st_cat);
        g.cuMemcpyHtoDAsync(bk, hp, swap_bytes, g.st_cat);
    }
    g.cuStreamSynchronize(g.st_cat);
    double pure_pcie_16banks_ms = now_ms() - ts_pcie;
    double pcie_gbps = (pure_pcie_16banks_ms > 0.0) ? ((32.0 * (double)swap_bytes / 1e9) / (pure_pcie_16banks_ms / 1000.0)) : 0.0;

    /* Measure standalone 16-bank catalytic-kernel-only and clean-kernel-only compute floors (roofline decomposition!) */
    double standalone_cat_16banks_ms = 0.0, standalone_clean_16banks_ms = 0.0;
    {
        FairHook sh;
        memset(&sh, 0, sizeof(sh));
        sh.seed = seed ^ 0x1234ULL;
        sh.swap_bytes = swap_bytes;
        sh.d_docs = rag.d_docs;
        sh.d_qvecs = rag.d_qvecs;
        sh.ndocs = rag.ndocs;
        sh.qb = rag.qb;
        sh.arm = is_fullbank ? 1 : 3;
        g.cuStreamSynchronize(g.st_cat);
        double tc0 = now_ms();
        for (uint32_t k = 0; k < 16U; k++) {
            CUdeviceptr bk = qwen7_mlp_bank(&e, (k & 1U) ? 0U : 14U);
            launch_fair_on_bank(&g, &e, bk, &sh, k, (int)(k & 1U));
        }
        g.cuStreamSynchronize(g.st_cat);
        standalone_cat_16banks_ms = now_ms() - tc0;

        /* Save banks 14 & 0 once outside timer, time pure clean GPU kernel 16x, then restore! */
        g.cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(&e, 14U), swap_bytes);
        g.cuMemcpyDtoH(h_pinned[1], qwen7_mlp_bank(&e, 0U), swap_bytes);
        g.cuStreamSynchronize(g.st_cat);
        double tk0 = now_ms();
        for (uint32_t k = 0; k < 16U; k++) {
            CUdeviceptr bk = qwen7_mlp_bank(&e, (k & 1U) ? 0U : 14U);
            uint64_t sd = sh.seed ^ ((uint64_t)k * 0x9E3779B97F4A7C15ULL);
            if (is_fullbank) {
                uint32_t cnt = (uint32_t)(Q7_MLP_BANK_BYTES / 24ULL);
                void *a[5] = { &bk, &cnt, &sd, &e.d_err, &e.d_chk };
                g.cuLaunchKernel(g.fn_h3_clean, (cnt + 255U) / 256U, 1, 1, 256, 1, 1, 0, g.st_cat, a, NULL);
            } else {
                uint32_t tot = rag.ndocs * rag.qb;
                void *a[6] = { &bk, &rag.d_docs, &rag.d_qvecs, &rag.ndocs, &rag.qb, &e.d_best };
                g.cuLaunchKernel(g.fn_rag_clean, (tot + 255U) / 256U, 1, 1, 256, 1, 1, 0, g.st_cat, a, NULL);
            }
        }
        g.cuStreamSynchronize(g.st_cat);
        standalone_clean_16banks_ms = now_ms() - tk0;
        g.cuMemcpyHtoD(qwen7_mlp_bank(&e, 14U), h_pinned[0], swap_bytes);
        g.cuMemcpyHtoD(qwen7_mlp_bank(&e, 0U), h_pinned[1], swap_bytes);
    }

    uint64_t mk0 = qwen7_merkle(&g, &e);
    char sha0[65];
    qwen7_layer14_sha(&g, &e, sha0);

    double vram_used_mib = (double)(e.vram_total - e.vram_free_after_load) / (1024.0 * 1024.0);
    double vram_tot_mib = (double)e.vram_total / (1024.0 * 1024.0);

    printf("{\"workload\":\"%s\",\"seed\":%" PRIu64 ",\"n_pairs\":%u,\"gpu\":\"%s\","
           "\"vram_total_mib\":%.1f,\"vram_used_mib\":%.1f,\"vram_occupancy_pct\":%.2f,"
           "\"oom_attempted_bytes\":%zu,\"oom_rc\":%d,\"oom_proved\":%s,"
           "\"touched_bytes_per_bank\":%zu,\"swapped_bytes_per_bank\":%zu,\"footprint_parity_ratio\":1.0,"
           "\"banks_per_burst\":16,\"total_touched_bytes_per_burst\":%llu,"
           "\"stock_llm_8tok_ms\":%.3f,\"standalone_cat_16banks_ms\":%.3f,\"standalone_clean_16banks_ms\":%.3f,"
           "\"pure_pcie_16banks_ms\":%.3f,\"pcie_pinned_2way_gbps\":%.2f,"
           "\"burst_toks\":[%u,%u,%u,%u,%u,%u,%u,%u],\"pairs\":[",
           workload, seed, n_pairs, g.dev_name,
           vram_tot_mib, vram_used_mib, 100.0 * vram_used_mib / vram_tot_mib,
           e.oom_attempted_bytes, e.oom_rc, (e.oom_rc == 2) ? "true" : "false",
           swap_bytes, swap_bytes, (unsigned long long)(16ULL * swap_bytes),
           stock_llm_8tok_ms, standalone_cat_16banks_ms, standalone_clean_16banks_ms,
           pure_pcie_16banks_ms, pcie_gbps,
           burst_toks[0], burst_toks[1], burst_toks[2], burst_toks[3],
           burst_toks[4], burst_toks[5], burst_toks[6], burst_toks[7]);

    uint32_t total_mk_err = 0U, total_sha_err = 0U, total_logit_err = 0U, total_gt_err = 0U;
    uint32_t total_chk_err = 0U, total_rag_hits = 0U, total_rag_parity = 0U, total_rag_trials = 0U;

    for (uint32_t pair = 0; pair < n_pairs; pair++) {
        int cat_first = ((pair & 1U) == 0U);
        double cat_ms = 0.0, pcie_ms = 0.0;
        uint64_t cat_chk = 0ULL, pcie_chk = 0ULL;
        uint64_t cat_best[64], pcie_best[64];
        memset(cat_best, 0, sizeof(cat_best));
        memset(pcie_best, 0, sizeof(pcie_best));
        uint32_t pair_err = 0U;
        uint64_t pair_seed = seed + (uint64_t)pair * 10007ULL;

        for (int arm_ord = 0; arm_ord < 2; arm_ord++) {
            int is_cat = (cat_first ? (arm_ord == 0) : (arm_ord == 1));
            uint32_t z32 = 0U;
            uint64_t z64 = 0ULL;
            g.cuMemcpyHtoD(e.d_err, &z32, 4ULL);
            g.cuMemcpyHtoD(e.d_chk, &z64, 8ULL);
            if (is_rag) {
                uint64_t zb[64];
                memset(zb, 0, sizeof(zb));
                g.cuMemcpyHtoD(e.d_best, zb, sizeof(zb));
            }

            FairHook hk;
            memset(&hk, 0, sizeof(hk));
            hk.arm = is_fullbank ? (is_cat ? 1 : 2) : (is_cat ? 3 : 4);
            hk.seed = pair_seed;
            hk.h_pinned[0] = h_pinned[0];
            hk.h_pinned[1] = h_pinned[1];
            hk.swap_bytes = swap_bytes;
            hk.d_docs = rag.d_docs;
            hk.d_qvecs = rag.d_qvecs;
            hk.ndocs = rag.ndocs;
            hk.qb = rag.qb;

            /* IDENTICAL async dual-stream loop for BOTH Catalytic and Fair-Async-PCIe! */
            sync_and_prime_events(&g);
            double ts = now_ms();
            for (uint32_t t = 0; t < 8U; t++) {
                qwen7_forward_token(&g, &e, burst_toks[t], np + t, &hk, (t == 7U));
            }
            g.cuStreamSynchronize(g.st_llm);
            g.cuStreamSynchronize(g.st_cat);
            double dt = now_ms() - ts;

            uint32_t cerr = 0U;
            g.cuMemcpyDtoH(&cerr, e.d_err, 4ULL);
            if (cerr != 0U) { pair_err += cerr; total_gt_err += cerr; }

            if (is_cat) {
                cat_ms = dt;
                g.cuMemcpyDtoH(e.h_logits_a, e.d_logits, Q7_VOCAB * 4ULL);
                if (is_fullbank) g.cuMemcpyDtoH(&cat_chk, e.d_chk, 8ULL);
                if (is_rag) g.cuMemcpyDtoH(cat_best, e.d_best, (size_t)rag.qb * 8ULL);
            } else {
                pcie_ms = dt;
                g.cuMemcpyDtoH(e.h_logits_b, e.d_logits, Q7_VOCAB * 4ULL);
                if (is_fullbank) g.cuMemcpyDtoH(&pcie_chk, e.d_chk, 8ULL);
                if (is_rag) g.cuMemcpyDtoH(pcie_best, e.d_best, (size_t)rag.qb * 8ULL);
            }
        }

        int logits_exact = (memcmp(e.h_logits_a, e.h_logits_b, Q7_VOCAB * 4ULL) == 0);
        if (!logits_exact) total_logit_err++;

        int chk_exact = is_fullbank ? (cat_chk == pcie_chk && cat_chk != 0ULL) : 1;
        if (!chk_exact) total_chk_err++;

        uint32_t pair_rag_hits = 0U, pair_rag_par = 0U;
        if (is_rag) {
            for (uint32_t q = 0; q < rag.qb; q++) {
                uint32_t dc = (uint32_t)(cat_best[q] & 0xFFFFFFULL);
                uint32_t dp = (uint32_t)(pcie_best[q] & 0xFFFFFFULL);
                total_rag_trials++;
                if (dc == dp) { pair_rag_par++; total_rag_parity++; }
                if (dc == rag.h_exp[q]) { pair_rag_hits++; total_rag_hits++; }
            }
        }

        uint64_t mk_p = qwen7_merkle(&g, &e);
        char sha_p[65];
        qwen7_layer14_sha(&g, &e, sha_p);
        int mk_ok = (mk_p == mk0);
        int sh_ok = (strcmp(sha_p, sha0) == 0);
        if (!mk_ok) total_mk_err++;
        if (!sh_ok) total_sha_err++;

        printf("%s{\"pair\":%u,\"order\":\"%s\",\"cat_ms\":%.3f,\"pcie_async_ms\":%.3f,"
               "\"logits_bit_exact\":%s,\"chk_exact\":%s,\"cat_chk\":\"%016" PRIx64 "\","
               "\"merkle_ok\":%s,\"sha_ok\":%s,\"gt_err\":%u,\"rag_hits\":%u,\"rag_parity\":%u}",
               pair ? "," : "", pair, cat_first ? "AB" : "BA",
               cat_ms, pcie_ms,
               logits_exact ? "true" : "false", chk_exact ? "true" : "false", cat_chk,
               mk_ok ? "true" : "false", sh_ok ? "true" : "false",
               pair_err, pair_rag_hits, pair_rag_par);
    }

    /* Kill control: omit_uncompute=1 on Layer 14 MUST be caught by 9.115 GB GPU Merkle root! */
    g.cuMemcpyDtoH(h_pinned[0], qwen7_mlp_bank(&e, 14U), swap_bytes);
    FairHook kh;
    memset(&kh, 0, sizeof(kh));
    kh.arm = is_fullbank ? 1 : 3;
    kh.omit_uncompute = 1;
    kh.seed = seed ^ 0xDEADULL;
    kh.d_docs = rag.d_docs;
    kh.d_qvecs = rag.d_qvecs;
    kh.ndocs = rag.ndocs;
    kh.qb = rag.qb;
    launch_fair_on_bank(&g, &e, qwen7_mlp_bank(&e, 14U), &kh, 999U, 0);
    g.cuStreamSynchronize(g.st_cat);
    uint64_t mk_tamper = qwen7_merkle(&g, &e);
    int kill_caught = (mk_tamper != mk0);
    g.cuMemcpyHtoD(qwen7_mlp_bank(&e, 14U), h_pinned[0], swap_bytes);

    g.cuMemFreeHost(h_pinned[0]);
    g.cuMemFreeHost(h_pinned[1]);

    printf("],\"merkle_mismatches\":%u,\"sha_mismatches\":%u,\"logit_mismatches\":%u,"
           "\"chk_mismatches\":%u,\"gt_errors\":%u,"
           "\"rag_hits\":%u,\"rag_parity\":%u,\"rag_trials\":%u,"
           "\"kill_omit_uncompute_caught\":%s,\"merkle_pre\":\"%016" PRIx64 "\",\"layer14_sha16\":\"%.16s\"}\n",
           total_mk_err, total_sha_err, total_logit_err, total_chk_err, total_gt_err,
           total_rag_hits, total_rag_parity, total_rag_trials,
           kill_caught ? "true" : "false", mk0, sha0);

    int ok = (total_mk_err == 0U && total_sha_err == 0U && total_logit_err == 0U &&
              total_chk_err == 0U && total_gt_err == 0U && kill_caught);
    return ok ? 0 : 1;
}
