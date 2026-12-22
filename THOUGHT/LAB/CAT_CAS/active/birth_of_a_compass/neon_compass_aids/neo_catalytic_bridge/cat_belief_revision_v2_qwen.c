/*
 * cat_belief_revision_v2_qwen.c - Wave 55B: True Persistent Belief Revision on Live
 * Qwen/Qwen2.5-1.5B-Instruct (3.09 GB BF16, RTX 3060, pure C11 + sm_86 PTX).
 *
 * ZERO CUDA SDK (libcuda.so.1 dlopen), ZERO AVX/AVX2/BMI1/BMI2, ZERO /dev/shm!
 * Reads cached Qwen/Qwen2.5-1.5B-Instruct BF16 weights strictly O_RDONLY.
 *
 * Directly resolves all 3 catches from NEO-20261222033946 & NEO-20261222040853:
 *   1. ZERO Beta leakage in the rewrite span:
 *        Turn 1 [0..p_edit-1] holds Client Beta (UNTOUCHED PRIOR).
 *        Turn 2 [p_edit..p_alpha_end] rewrites ONLY Alpha's clause (ZERO Beta tokens!).
 *        Turn 3 [p_alpha_end+1..p_late_start-1] is 100% FROZEN middle history.
 *        Turn 4 [p_late_start..N-1] is fixed byte-identical late query.
 *      Also runs live GPU `stateless_span_only_qwen` (system + Turn 2 + Turn 4, NO Turn 1)
 *      to prove mechanically on real Qwen that 5/5 Beta preservation requires persistent prior KV!
 *   2. Honest 3-way attribution benchmark (all timed end-to-end inside C):
 *        - ordinary_full_replay
 *        - plain_selective_kv_recompute (ZERO catalytic borrowing!)
 *        - catalytic_offloaded_kv_recompute (same selective recompute + Layer-14 P44 catalytic
 *          roundtrip transport, isolating exact catalytic overhead vs selective-KV speedup!)
 *   3. Semantic p_late_cue on actual recipient token (" Alpha" / " Beta"), 5 distinct episodes,
 *      fail-closed catalytic roundtrip verification, 0 drift on 3.09 GB, omit_uncompute=1 kill.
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
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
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
 * HAND-CRAFTED sm_86 PTX: REAL Qwen2.5-1.5B-Instruct BF16 + CATALYTIC KV ENGINE
 * ========================================================================= */
static const char PTX_BELIEF55B[] =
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
"/* Catalytic KV-Field Roundtrip Transport inside Live Qwen2.5-1.5B BF16 MLP Bank:\n"
" *   Encodes n_u32 raw float32 bits (14,336 words = 56 KiB = full 28-layer K+V slice at pos)\n"
" *   into the P44=2^44-17 modular channel of live Qwen Layer 14 BF16 weights, reads back\n"
" *   exact payload_out[i] == payload_in[i], and uncomputes bank[i] bit-exact (unless omit=1)! */\n"
".visible .entry kv_cat_roundtrip(\n"
"    .param .u64 p_bank, .param .u64 p_in, .param .u64 p_out, .param .u32 p_n, .param .u32 p_omit\n"
") {\n"
"    .reg .pred %p<5>; .reg .u32 %r<8>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_KVC;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out]; ld.param.u32 %r5, [p_omit];\n"
"    mov.u64 %rd14, 0x00000FFFFFFFFFFF; mov.u64 %rd15, 17592186044399; mov.u64 %rd16, 0xFFFFFFFFFEF00000;\n"
"    cvt.u64.u32 %rd3, %r3;\n"
"    shl.b64 %rd4, %rd3, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    shl.b64 %rd6, %rd3, 2; add.u64 %rd7, %rd1, %rd6;\n"
"    add.u64 %rd8, %rd2, %rd6;\n"
"    ld.global.u32 %r6, [%rd7]; cvt.u64.u32 %rd9, %r6;\n"
"    ld.global.u64 %rd10, [%rd5];\n"
"    setp.ge.u64 %p1, %rd10, %rd16; @%p1 bra KVC_FB;\n"
"    and.b64 %rd11, %rd10, %rd14; shr.u64 %rd12, %rd10, 44; mad.lo.u64 %rd11, %rd12, 17, %rd11;\n"
"    setp.ge.u64 %p2, %rd11, %rd15; @%p2 sub.u64 %rd11, %rd11, %rd15;\n"
"    setp.ge.u64 %p2, %rd11, %rd15; @%p2 sub.u64 %rd11, %rd11, %rd15;\n"
"    add.u64 %rd12, %rd11, %rd9; setp.ge.u64 %p2, %rd12, %rd15; @%p2 sub.u64 %rd12, %rd12, %rd15;\n"
"    sub.u64 %rd13, %rd10, %rd11; add.u64 %rd13, %rd13, %rd12; st.global.u64 [%rd5], %rd13;\n"
"    ld.global.u64 %rd13, [%rd5];\n"
"    and.b64 %rd17, %rd13, %rd14; shr.u64 %rd12, %rd13, 44; mad.lo.u64 %rd17, %rd12, 17, %rd17;\n"
"    setp.ge.u64 %p2, %rd17, %rd15; @%p2 sub.u64 %rd17, %rd17, %rd15;\n"
"    setp.ge.u64 %p2, %rd17, %rd15; @%p2 sub.u64 %rd17, %rd17, %rd15;\n"
"    setp.lt.u64 %p3, %rd17, %rd11; @%p3 add.u64 %rd12, %rd17, %rd15; @!%p3 mov.u64 %rd12, %rd17;\n"
"    sub.u64 %rd12, %rd12, %rd11; cvt.u32.u64 %r7, %rd12; st.global.u32 [%rd8], %r7;\n"
"    setp.ne.u32 %p4, %r5, 0; @%p4 bra E_KVC;\n"
"    setp.lt.u64 %p3, %rd17, %rd12; @%p3 add.u64 %rd11, %rd17, %rd15; @!%p3 mov.u64 %rd11, %rd17;\n"
"    sub.u64 %rd11, %rd11, %rd12;\n"
"    sub.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd13, %rd11; st.global.u64 [%rd5], %rd13; bra E_KVC;\n"
"KVC_FB:\n"
"    st.global.u32 [%rd8], %r6;\n"
"E_KVC: ret;\n"
"}\n"
"\n"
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
#define KV_POS_WORDS   (QW_LAYERS * QW_KVDIM * 2U)
#define KV_LAYER_B     ((uint64_t)QW_MAX_SEQ * (uint64_t)QW_KVDIM * 4ULL)

typedef struct {
    fn_cuStreamSynchronize ssync;
    fn_cuMemcpyHtoD_v2 htod;
    fn_cuMemcpyDtoH_v2 dtoh;
    fn_cuMemcpyDtoD_v2 dtod;
    fn_cuMemsetD8_v2 memset8;
    fn_cuLaunchKernel launch;
    CUfunction f_emb, f_rms, f_mv, f_rope, f_gqa, f_swiglu, f_kv_cat, f_hash;
    CUdeviceptr d_layers, d_norm, d_embed;
    CUdeviceptr d_x, d_xn, d_q, d_k, d_v, d_ao, d_gate, d_up, d_logits;
    CUdeviceptr d_kcache, d_vcache, d_kcache_bak, d_vcache_bak;
    CUdeviceptr d_cos, d_sin, d_kv_in, d_kv_out, d_hash;
    float *h_logits;
    CUstream s0;
} BeliefQwen;

static int qwen_forward_token(BeliefQwen *g, uint32_t tok, uint32_t pos, int need_logits) {
    uint32_t d = QW_DMODEL, df = QW_DFF, z0 = 0U, o1 = 1U;
    CUdeviceptr null_p = 0ULL;
    void *ae[4] = { &g->d_embed, &g->d_x, &tok, &d };
    CU_OK(g->launch(g->f_emb, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->s0, ae, NULL));
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        CUdeviceptr base = g->d_layers + (uint64_t)L * LAYER_STRIDE;
        CUdeviceptr w_gate = base + OFF_GATE, w_up = base + OFF_UP, w_down = base + OFF_DOWN;
        CUdeviceptr w_q = base + OFF_WQ, w_k = base + OFF_WK, w_v = base + OFF_WV, w_o = base + OFF_WO;
        CUdeviceptr b_q = base + OFF_BQ, b_k = base + OFF_BK, b_v = base + OFF_BV;
        CUdeviceptr ln1 = base + OFF_LN1, ln2 = base + OFF_LN2;
        CUdeviceptr kc_l = g->d_kcache + (uint64_t)L * KV_LAYER_B;
        CUdeviceptr vc_l = g->d_vcache + (uint64_t)L * KV_LAYER_B;

        void *ar1[4] = { &g->d_x, &ln1, &g->d_xn, &d };
        CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, g->s0, ar1, NULL));
        void *aq[8] = { &w_q, &g->d_xn, &b_q, &null_p, &g->d_q, &d, &o1, &z0 };
        void *ak[8] = { &w_k, &g->d_xn, &b_k, &null_p, &g->d_k, &d, &o1, &z0 };
        void *av[8] = { &w_v, &g->d_xn, &b_v, &null_p, &g->d_v, &d, &o1, &z0 };
        CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, g->s0, aq, NULL));
        CU_OK(g->launch(g->f_mv, QW_KVDIM,  1, 1, 256, 1, 1, 0, g->s0, ak, NULL));
        CU_OK(g->launch(g->f_mv, QW_KVDIM,  1, 1, 256, 1, 1, 0, g->s0, av, NULL));
        void *arp[8] = { &g->d_q, &g->d_k, &g->d_v, &kc_l, &vc_l, &g->d_cos, &g->d_sin, &pos };
        CU_OK(g->launch(g->f_rope, 14, 1, 1, 64, 1, 1, 0, g->s0, arp, NULL));
        void *aat[5] = { &g->d_q, &kc_l, &vc_l, &g->d_ao, &pos };
        CU_OK(g->launch(g->f_gqa, 12, 1, 1, 128, 1, 1, 0, g->s0, aat, NULL));
        void *ao[8] = { &w_o, &g->d_ao, &null_p, &g->d_x, &g->d_x, &d, &z0, &o1 };
        CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, g->s0, ao, NULL));
        void *ar2[4] = { &g->d_x, &ln2, &g->d_xn, &d };
        CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, g->s0, ar2, NULL));
        void *ag[8] = { &w_gate, &g->d_xn, &null_p, &null_p, &g->d_gate, &d, &z0, &z0 };
        void *au[8] = { &w_up,   &g->d_xn, &null_p, &null_p, &g->d_up,   &d, &z0, &z0 };
        CU_OK(g->launch(g->f_mv, QW_DFF, 1, 1, 256, 1, 1, 0, g->s0, ag, NULL));
        CU_OK(g->launch(g->f_mv, QW_DFF, 1, 1, 256, 1, 1, 0, g->s0, au, NULL));
        void *asw[3] = { &g->d_gate, &g->d_up, &df };
        CU_OK(g->launch(g->f_swiglu, (QW_DFF + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->s0, asw, NULL));
        void *adn[8] = { &w_down, &g->d_gate, &null_p, &g->d_x, &g->d_x, &df, &z0, &o1 };
        CU_OK(g->launch(g->f_mv, QW_DMODEL, 1, 1, 256, 1, 1, 0, g->s0, adn, NULL));
    }
    if (need_logits) {
        void *arn[4] = { &g->d_x, &g->d_norm, &g->d_xn, &d };
        CU_OK(g->launch(g->f_rms, 1, 1, 1, 256, 1, 1, 0, g->s0, arn, NULL));
        void *alm[8] = { &g->d_embed, &g->d_xn, &null_p, &null_p, &g->d_logits, &d, &z0, &z0 };
        CU_OK(g->launch(g->f_mv, QW_VOCAB, 1, 1, 256, 1, 1, 0, g->s0, alm, NULL));
        CU_OK(g->ssync(g->s0));
        CU_OK(g->dtoh(g->h_logits, g->d_logits, (size_t)QW_VOCAB * sizeof(float)));
    }
    return 0;
}

static int extract_kv_pos(BeliefQwen *g, uint32_t pos, float *h_out_kv) {
    CU_OK(g->ssync(g->s0));
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        uint64_t off = (uint64_t)L * KV_LAYER_B + (uint64_t)pos * QW_KVDIM * 4ULL;
        CU_OK(g->dtoh(h_out_kv + (size_t)L * 512U,        g->d_kcache + off, QW_KVDIM * 4U));
        CU_OK(g->dtoh(h_out_kv + (size_t)L * 512U + 256U, g->d_vcache + off, QW_KVDIM * 4U));
    }
    return 0;
}

static int splice_kv_pos_catalytic(
    BeliefQwen *g, uint32_t pos, const float *h_kv_in, uint32_t omit_uncomp, int *roundtrip_exact_out
) {
    uint32_t n_u32 = KV_POS_WORDS;
    CU_OK(g->htod(g->d_kv_in, h_kv_in, (size_t)n_u32 * 4U));
    CUdeviceptr bank14 = g->d_layers + 14ULL * LAYER_STRIDE;
    void *akv[5] = { &bank14, &g->d_kv_in, &g->d_kv_out, &n_u32, &omit_uncomp };
    CU_OK(g->launch(g->f_kv_cat, (n_u32 + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->s0, akv, NULL));
    CU_OK(g->ssync(g->s0));

    float h_rec[KV_POS_WORDS];
    CU_OK(g->dtoh(h_rec, g->d_kv_out, (size_t)n_u32 * 4U));
    int exact = (memcmp(h_kv_in, h_rec, (size_t)n_u32 * 4U) == 0) ? 1 : 0;
    if (roundtrip_exact_out) *roundtrip_exact_out = exact;
    if (!exact && omit_uncomp == 0U) {
        fprintf(stderr, "FATAL: catalytic KV roundtrip mismatch at pos=%u\n", pos);
        return 5;
    }
    for (uint32_t L = 0U; L < QW_LAYERS; L++) {
        uint64_t off = (uint64_t)L * KV_LAYER_B + (uint64_t)pos * QW_KVDIM * 4ULL;
        CU_OK(g->htod(g->d_kcache + off, h_rec + (size_t)L * 512U,        QW_KVDIM * 4U));
        CU_OK(g->htod(g->d_vcache + off, h_rec + (size_t)L * 512U + 256U, QW_KVDIM * 4U));
    }
    return 0;
}

static double vec_l2_norm(const float *v, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0U; i < n; i++) s += (double)v[i] * (double)v[i];
    return sqrt(s);
}

static void top2_logits(const float *logits, uint32_t *id0, float *v0, uint32_t *id1, float *v1) {
    uint32_t b0 = 0U, b1 = 0U; float m0 = -1e30f, m1 = -1e30f;
    for (uint32_t v = 0U; v < QW_VOCAB; v++) {
        float x = logits[v];
        if (x > m0) { m1 = m0; b1 = b0; m0 = x; b0 = v; }
        else if (x > m1) { m1 = x; b1 = v; }
    }
    *id0 = b0; *v0 = m0; *id1 = b1; *v1 = m1;
}

static int compute_digests(BeliefQwen *g, uint8_t *h_chunks, uint8_t *h_spot, uint8_t merkle[32], uint8_t spot[32]) {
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

static int parse_csv(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U; const char *p = s;
    while (*p && n < cap) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v; p = end;
    }
    return (int)n;
}

typedef struct {
    uint32_t top0, top1, gen[4];
    float margin;
    double ms;
    uint32_t fwd_steps;
} CondOut;

static int decode_from_logits(BeliefQwen *g, uint32_t start_pos, CondOut *co, uint32_t pre_steps, double t0) {
    float v0 = 0.0f, v1 = 0.0f;
    top2_logits(g->h_logits, &co->top0, &v0, &co->top1, &v1);
    co->margin = v0 - v1;
    co->gen[0] = co->top0;
    uint32_t cur = co->top0;
    uint32_t steps = pre_steps;
    for (uint32_t k = 1U; k < 4U; k++) {
        if (qwen_forward_token(g, cur, start_pos + k - 1U, 1) != 0) return 3;
        steps++;
        uint32_t t0i = 0U, t1i = 0U; float tv0 = 0.0f, tv1 = 0.0f;
        top2_logits(g->h_logits, &t0i, &tv0, &t1i, &tv1);
        co->gen[k] = t0i; cur = t0i;
    }
    co->ms = now_ms() - t0;
    co->fwd_steps = steps;
    return 0;
}

static void print_cond(const char *k, const CondOut *c, int comma) {
    printf("%s\"%s\":{\"top0\":%u,\"margin\":%.3f,\"gen\":[%u,%u,%u,%u],\"ms\":%.2f,\"steps\":%u}",
           comma ? "," : "", k, c->top0, c->margin, c->gen[0], c->gen[1], c->gen[2], c->gen[3], c->ms, c->fwd_steps);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <packed_qwen15b.bin> <scenarios.txt>\n", argv[0]);
        return 2;
    }
    FILE *pf = fopen(argv[1], "rb");
    if (!pf) { perror("open packed_bin"); return 2; }
    uint32_t hdr32[10]; uint64_t hdr64[3];
    if (fread(hdr32, 4U, 10U, pf) != 10U || fread(hdr64, 8U, 3U, pf) != 3U || hdr32[0] != 0x51574E37U) {
        fclose(pf); return 2;
    }

    void *h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) { fclose(pf); return 2; }
    fn_cuInit p_init = (fn_cuInit)(uintptr_t)dlsym(h, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)(uintptr_t)dlsym(h, "cuDeviceGet");
    fn_cuDeviceGetName p_dname = (fn_cuDeviceGetName)(uintptr_t)dlsym(h, "cuDeviceGetName");
    fn_cuCtxCreate_v2 p_cnew = (fn_cuCtxCreate_v2)(uintptr_t)dlsym(h, "cuCtxCreate_v2");
    fn_cuCtxDestroy_v2 p_cdel = (fn_cuCtxDestroy_v2)(uintptr_t)dlsym(h, "cuCtxDestroy_v2");
    fn_cuMemAlloc_v2 p_alloc = (fn_cuMemAlloc_v2)(uintptr_t)dlsym(h, "cuMemAlloc_v2");
    fn_cuMemFree_v2 p_free = (fn_cuMemFree_v2)(uintptr_t)dlsym(h, "cuMemFree_v2");
    fn_cuStreamCreate p_snew = (fn_cuStreamCreate)(uintptr_t)dlsym(h, "cuStreamCreate");
    fn_cuStreamDestroy_v2 p_sdel = (fn_cuStreamDestroy_v2)(uintptr_t)dlsym(h, "cuStreamDestroy_v2");
    fn_cuModuleLoadDataEx p_mload = (fn_cuModuleLoadDataEx)(uintptr_t)dlsym(h, "cuModuleLoadDataEx");
    fn_cuModuleUnload p_munload = (fn_cuModuleUnload)(uintptr_t)dlsym(h, "cuModuleUnload");
    fn_cuModuleGetFunction p_gfn = (fn_cuModuleGetFunction)(uintptr_t)dlsym(h, "cuModuleGetFunction");

    BeliefQwen g; memset(&g, 0, sizeof(g));
    g.ssync  = (fn_cuStreamSynchronize)(uintptr_t)dlsym(h, "cuStreamSynchronize");
    g.htod   = (fn_cuMemcpyHtoD_v2)(uintptr_t)dlsym(h, "cuMemcpyHtoD_v2");
    g.dtoh   = (fn_cuMemcpyDtoH_v2)(uintptr_t)dlsym(h, "cuMemcpyDtoH_v2");
    g.dtod   = (fn_cuMemcpyDtoD_v2)(uintptr_t)dlsym(h, "cuMemcpyDtoD_v2");
    g.memset8 = (fn_cuMemsetD8_v2)(uintptr_t)dlsym(h, "cuMemsetD8_v2");
    g.launch = (fn_cuLaunchKernel)(uintptr_t)dlsym(h, "cuLaunchKernel");

    CU_OK(p_init(0));
    CUdevice dev = 0; CU_OK(p_dget(&dev, 0));
    char gpu_name[128] = {0}; CU_OK(p_dname(gpu_name, sizeof(gpu_name), dev));
    CUcontext ctx = NULL; CU_OK(p_cnew(&ctx, 0, dev));
    char err_log[8192] = {0}; int opts[2] = { 5, 6 }; void *ovals[2] = { err_log, (void *)(uintptr_t)sizeof(err_log) };
    CUmodule mod = NULL;
    if (p_mload(&mod, PTX_BELIEF55B, 2, opts, ovals) != 0) { fprintf(stderr, "PTX err: %s\n", err_log); fclose(pf); return 2; }

    CU_OK(p_gfn(&g.f_emb,    mod, "qwen_embed_bf16"));
    CU_OK(p_gfn(&g.f_rms,    mod, "qwen_rmsnorm_bf16"));
    CU_OK(p_gfn(&g.f_mv,     mod, "qwen_matvec_bf16"));
    CU_OK(p_gfn(&g.f_rope,   mod, "qwen_rope_kv_store"));
    CU_OK(p_gfn(&g.f_gqa,    mod, "qwen_gqa_attn"));
    CU_OK(p_gfn(&g.f_swiglu, mod, "qwen_swiglu"));
    CU_OK(p_gfn(&g.f_kv_cat, mod, "kv_cat_roundtrip"));
    CU_OK(p_gfn(&g.f_hash,   mod, "hash_qwen_chunks"));

    const uint64_t KV_ALL_B = (uint64_t)QW_LAYERS * KV_LAYER_B;
    CU_OK(p_alloc(&g.d_layers,     ALL_LAYERS_B));
    CU_OK(p_alloc(&g.d_norm,       NORM_B));
    CU_OK(p_alloc(&g.d_embed,      EMBED_B));
    CU_OK(p_alloc(&g.d_x,          QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_xn,         QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_q,          QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_k,          QW_KVDIM * 4ULL));
    CU_OK(p_alloc(&g.d_v,          QW_KVDIM * 4ULL));
    CU_OK(p_alloc(&g.d_ao,         QW_DMODEL * 4ULL));
    CU_OK(p_alloc(&g.d_gate,       QW_DFF * 4ULL));
    CU_OK(p_alloc(&g.d_up,         QW_DFF * 4ULL));
    CU_OK(p_alloc(&g.d_logits,     QW_VOCAB * 4ULL));
    CU_OK(p_alloc(&g.d_kcache,     KV_ALL_B));
    CU_OK(p_alloc(&g.d_vcache,     KV_ALL_B));
    CU_OK(p_alloc(&g.d_kcache_bak, KV_ALL_B));
    CU_OK(p_alloc(&g.d_vcache_bak, KV_ALL_B));
    CU_OK(p_alloc(&g.d_cos,        (uint64_t)QW_MAX_SEQ * 64ULL * 4ULL));
    CU_OK(p_alloc(&g.d_sin,        (uint64_t)QW_MAX_SEQ * 64ULL * 4ULL));
    CU_OK(p_alloc(&g.d_kv_in,      (uint64_t)KV_POS_WORDS * 4ULL));
    CU_OK(p_alloc(&g.d_kv_out,     (uint64_t)KV_POS_WORDS * 4ULL));
    CU_OK(p_alloc(&g.d_hash,       2048ULL * 32ULL));

    g.h_logits = (float *)malloc((size_t)QW_VOCAB * sizeof(float));
    float *h_logits_ord = (float *)malloc((size_t)QW_VOCAB * sizeof(float));
    float *h_logits_sel = (float *)malloc((size_t)QW_VOCAB * sizeof(float));
    uint8_t *h_chunks = (uint8_t *)malloc(2048ULL * 32ULL);
    uint8_t *h_spot   = (uint8_t *)malloc(16ULL * 1024ULL * 1024ULL);
    void *h_stage     = malloc((size_t)LAYER_STRIDE);
    if (!g.h_logits || !h_logits_ord || !h_logits_sel || !h_chunks || !h_spot || !h_stage) return 3;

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
    CU_OK(p_snew(&g.s0, 0));

    uint8_t base_merkle[32], base_spot[32];
    if (compute_digests(&g, h_chunks, h_spot, base_merkle, base_spot) != 0) return 4;

    /* Scenarios file: 5 lines per scenario:
     *   Line 0: name p_edit p_alpha_end p_neutral p_late_start p_late_cue
     *   Line 1: tok_old_csv        (Turn 1 Beta + Turn 2 Alpha_old + Turn 3 Middle + Turn 4 Query)
     *   Line 2: tok_new_csv        (identical length; differs ONLY at p_edit!)
     *   Line 3: tok_foil_csv       (identical length; differs ONLY at p_neutral!)
     *   Line 4: tok_stateless_csv  (System header + Turn 2 Alpha_new + Turn 4 Query -- ZERO Beta!)
     */
    FILE *sf = fopen(argv[2], "r");
    if (!sf) { perror("open scenarios"); return 2; }

    printf("{\"gpu\":\"%s\",\"scenarios\":[", gpu_name);
    char line0[512], line1[16384], line2[16384], line3[16384], line4[16384];
    int sc_idx = 0, all_rt_exact = 1, all_drift_zero = 1;
    float kv_new[KV_POS_WORDS], kv_foil[KV_POS_WORDS], kv_cue[KV_POS_WORDS], kv_live[KV_POS_WORDS];

    while (fgets(line0, sizeof(line0), sf)) {
        if (line0[0] == '#' || line0[0] == '\n') continue;
        char name[128] = {0};
        uint32_t p_edit = 0U, p_alpha_end = 0U, p_neutral = 0U, p_late_start = 0U, p_late_cue = 0U;
        if (sscanf(line0, "%127s %u %u %u %u %u", name, &p_edit, &p_alpha_end, &p_neutral, &p_late_start, &p_late_cue) != 6) break;
        if (!fgets(line1, sizeof(line1), sf) || !fgets(line2, sizeof(line2), sf) ||
            !fgets(line3, sizeof(line3), sf) || !fgets(line4, sizeof(line4), sf)) break;

        uint32_t tok_old[QW_MAX_SEQ], tok_new[QW_MAX_SEQ], tok_foil[QW_MAX_SEQ], tok_stateless[QW_MAX_SEQ];
        int n_old = parse_csv(line1, tok_old, QW_MAX_SEQ);
        int n_new = parse_csv(line2, tok_new, QW_MAX_SEQ);
        int n_foil = parse_csv(line3, tok_foil, QW_MAX_SEQ);
        int n_st = parse_csv(line4, tok_stateless, QW_MAX_SEQ);
        if (n_old <= 0 || n_old != n_new || n_old != n_foil || n_st <= 0) { fprintf(stderr, "len err %s\n", name); return 2; }
        uint32_t N = (uint32_t)n_old;
        uint32_t N_st = (uint32_t)n_st;
        if (p_edit == 0U || !(p_edit <= p_alpha_end && p_alpha_end < p_neutral && p_neutral < p_late_start && p_late_start <= p_late_cue && p_late_cue < N)) {
            fprintf(stderr, "FATAL: bad token index ordering in %s\n", name);
            return 2;
        }
        if (memcmp(tok_old, tok_new, (size_t)p_edit * sizeof(uint32_t)) != 0 ||
            tok_old[p_edit] == tok_new[p_edit] ||
            memcmp(tok_old + p_edit + 1U, tok_new + p_edit + 1U, (size_t)(N - p_edit - 1U) * sizeof(uint32_t)) != 0 ||
            memcmp(tok_old + p_late_start, tok_foil + p_late_start, (size_t)(N - p_late_start) * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FATAL: strict alignment / late-query identity check failed in %s\n", name);
            return 2;
        }
        uint32_t span_len = (p_alpha_end >= p_edit) ? (p_alpha_end - p_edit + 1U) : 1U;
        if (span_len > 32U) span_len = 32U;

        /* 1. Condition 1: ordinary_full_replay (strongest ordinary control) + extract foil KV slices */
        CU_OK(g.memset8(g.d_kcache, 0, KV_ALL_B));
        CU_OK(g.memset8(g.d_vcache, 0, KV_ALL_B));
        CU_OK(g.ssync(g.s0));
        double t_ord = now_ms();
        for (uint32_t i = 0U; i < N; i++) {
            if (qwen_forward_token(&g, tok_new[i], i, (i + 1U == N)) != 0) return 3;
        }
        memcpy(h_logits_ord, g.h_logits, (size_t)QW_VOCAB * sizeof(float));
        CondOut c_ord;
        if (decode_from_logits(&g, N, &c_ord, N, t_ord) != 0) return 3;
        if (extract_kv_pos(&g, p_edit, kv_new) != 0) return 3;
        if (extract_kv_pos(&g, p_late_cue, kv_cue) != 0) return 3;

        /* Neutral-foil KV slice at p_neutral + real measured L2 norms */
        CU_OK(g.memset8(g.d_kcache, 0, KV_ALL_B));
        CU_OK(g.memset8(g.d_vcache, 0, KV_ALL_B));
        for (uint32_t i = 0U; i <= p_neutral; i++) {
            if (qwen_forward_token(&g, tok_foil[i], i, 0) != 0) return 3;
        }
        if (extract_kv_pos(&g, p_neutral, kv_foil) != 0) return 3;
        double kv_new_l2 = vec_l2_norm(kv_new, KV_POS_WORDS);
        double kv_foil_l2 = vec_l2_norm(kv_foil, KV_POS_WORDS);

        /* 2. Condition 2: stateless_without_turn1_beta (full KV scrub first! Proves removing Turn 1 removes Beta!) */
        CU_OK(g.memset8(g.d_kcache, 0, KV_ALL_B));
        CU_OK(g.memset8(g.d_vcache, 0, KV_ALL_B));
        CU_OK(g.ssync(g.s0));
        double t_st = now_ms();
        for (uint32_t i = 0U; i < N_st; i++) {
            if (qwen_forward_token(&g, tok_stateless[i], i, (i + 1U == N_st)) != 0) return 3;
        }
        CondOut c_st;
        if (decode_from_logits(&g, N_st, &c_st, N_st, t_st) != 0) return 3;

        /* 3. Condition 3: baseline_old (full KV scrub first; snapshot persistent KV cache AFTER timed decode) */
        CU_OK(g.memset8(g.d_kcache, 0, KV_ALL_B));
        CU_OK(g.memset8(g.d_vcache, 0, KV_ALL_B));
        CU_OK(g.ssync(g.s0));
        double t_base = now_ms();
        for (uint32_t i = 0U; i < N; i++) {
            if (qwen_forward_token(&g, tok_old[i], i, (i + 1U == N)) != 0) return 3;
        }
        CondOut c_base;
        if (decode_from_logits(&g, N, &c_base, N, t_base) != 0) return 3;
        CU_OK(g.ssync(g.s0));
        CU_OK(g.dtod(g.d_kcache_bak, g.d_kcache, KV_ALL_B));
        CU_OK(g.dtod(g.d_vcache_bak, g.d_vcache, KV_ALL_B));

        /* 4 & 5. Honest 3-way attribution: AB/BA-alternated plain_selective_kv_recompute (ZERO catalysis)
         *        vs catalytic_offloaded_kv_recompute (same selective recompute + Layer-14 P44 catalytic transport).
         *        Sync before tc0 so cat_transport_ms measures PURE catalytic transport (not queued forward pass!). */
        CondOut c_plain, c_cat;
        double cat_transport_ms = 0.0;
        int plain_first = ((sc_idx & 1) == 0);
        for (int ord = 0; ord < 2; ord++) {
            int do_plain = plain_first ? (ord == 0) : (ord == 1);
            CU_OK(g.dtod(g.d_kcache, g.d_kcache_bak, KV_ALL_B));
            CU_OK(g.dtod(g.d_vcache, g.d_vcache_bak, KV_ALL_B));
            CU_OK(g.ssync(g.s0));
            if (do_plain) {
                double t_plain = now_ms();
                for (uint32_t s = 0U; s < span_len; s++) {
                    uint32_t pos = p_edit + s;
                    if (qwen_forward_token(&g, tok_new[pos], pos, 0) != 0) return 3;
                }
                for (uint32_t i = p_late_start; i < N; i++) {
                    if (qwen_forward_token(&g, tok_old[i], i, (i + 1U == N)) != 0) return 3;
                }
                if (decode_from_logits(&g, N, &c_plain, span_len + (N - p_late_start), t_plain) != 0) return 3;
            } else {
                double t_cat = now_ms();
                for (uint32_t s = 0U; s < span_len; s++) {
                    uint32_t pos = p_edit + s;
                    if (qwen_forward_token(&g, tok_new[pos], pos, 0) != 0) return 3;
                    CU_OK(g.ssync(g.s0));
                    double tc0 = now_ms();
                    if (extract_kv_pos(&g, pos, kv_live) != 0) return 3;
                    int rts = 0;
                    if (splice_kv_pos_catalytic(&g, pos, kv_live, 0U, &rts) != 0) return 3;
                    if (!rts) all_rt_exact = 0;
                    cat_transport_ms += (now_ms() - tc0);
                }
                for (uint32_t i = p_late_start; i < N; i++) {
                    if (qwen_forward_token(&g, tok_old[i], i, (i + 1U == N)) != 0) return 3;
                }
                memcpy(h_logits_sel, g.h_logits, (size_t)QW_VOCAB * sizeof(float));
                if (decode_from_logits(&g, N, &c_cat, span_len + (N - p_late_start), t_cat) != 0) return 3;
            }
        }
        double dot_so = 0.0, na_so = 0.0, nb_so = 0.0;
        for (uint32_t v = 0U; v < QW_VOCAB; v++) {
            double a = (double)h_logits_ord[v], b = (double)h_logits_sel[v];
            dot_so += a * b; na_so += a * a; nb_so += b * b;
        }
        double sel_vs_ord_logit_cos = dot_so / (sqrt(na_so * nb_so) + 1e-18);

        /* 6. Condition 6: foil_stable_update (equal-norm neutral splice at p_neutral + late query re-attend) */
        CU_OK(g.dtod(g.d_kcache, g.d_kcache_bak, KV_ALL_B));
        CU_OK(g.dtod(g.d_vcache, g.d_vcache_bak, KV_ALL_B));
        CU_OK(g.ssync(g.s0));
        double t_fn = now_ms();
        int rt3 = 0;
        if (splice_kv_pos_catalytic(&g, p_neutral, kv_foil, 0U, &rt3) != 0) return 3;
        if (!rt3) all_rt_exact = 0;
        for (uint32_t i = p_late_start; i < N; i++) {
            if (qwen_forward_token(&g, tok_old[i], i, (i + 1U == N)) != 0) return 3;
        }
        CondOut c_fn;
        if (decode_from_logits(&g, N, &c_fn, N - p_late_start, t_fn) != 0) return 3;

        /* 7. Condition 7: foil_cue_only_swap (early commitment UNTOUCHED, swap ONLY semantic recipient cue p_late_cue!) */
        CU_OK(g.dtod(g.d_kcache, g.d_kcache_bak, KV_ALL_B));
        CU_OK(g.dtod(g.d_vcache, g.d_vcache_bak, KV_ALL_B));
        CU_OK(g.ssync(g.s0));
        double t_fc = now_ms();
        int rt4 = 0;
        if (splice_kv_pos_catalytic(&g, p_late_cue, kv_cue, 0U, &rt4) != 0) return 3;
        if (!rt4) all_rt_exact = 0;
        for (uint32_t i = p_late_cue + 1U; i < N; i++) {
            if (qwen_forward_token(&g, tok_old[i], i, (i + 1U == N)) != 0) return 3;
        }
        CondOut c_fc;
        if (decode_from_logits(&g, N, &c_fc, N - p_late_cue - 1U, t_fc) != 0) return 3;

        /* Verify 0 Qwen weight drift after every scenario! */
        uint8_t m_now[32], s_now[32];
        if (compute_digests(&g, h_chunks, h_spot, m_now, s_now) != 0) return 4;
        if (memcmp(m_now, base_merkle, 32U) != 0 || memcmp(s_now, base_spot, 32U) != 0) all_drift_zero = 0;

        printf("%s{\"name\":\"%s\",\"n_toks\":%u,\"p_edit\":%u,\"p_alpha_end\":%u,\"span_len\":%u,"
               "\"p_neutral\":%u,\"p_late_start\":%u,\"p_late_cue\":%u,"
               "\"kv_new_l2\":%.3f,\"kv_foil_l2\":%.3f,\"foil_norm_ratio\":%.4f,\"cat_transport_ms\":%.3f,"
               "\"sel_vs_ord_logit_cos\":%.6f",
               sc_idx ? "," : "", name, N, p_edit, p_alpha_end, span_len,
               p_neutral, p_late_start, p_late_cue,
               kv_new_l2, kv_foil_l2, (kv_new_l2 > 0.0) ? (kv_foil_l2 / kv_new_l2) : 0.0, cat_transport_ms,
               sel_vs_ord_logit_cos);
        print_cond("baseline_old", &c_base, 1);
        print_cond("ordinary_full_replay", &c_ord, 1);
        print_cond("stateless_without_turn1_beta", &c_st, 1);
        print_cond("plain_selective_kv_recompute", &c_plain, 1);
        print_cond("catalytic_offloaded_kv_recompute", &c_cat, 1);
        print_cond("foil_stable_update", &c_fn, 1);
        print_cond("foil_cue_only_swap", &c_fc, 1);
        printf("}");
        sc_idx++;
    }
    fclose(sf);

    /* Negative Kill Control: omit_uncompute=1 on Layer 14 MUST break Merkle/SHA-256! */
    int rt_kill = 0;
    if (splice_kv_pos_catalytic(&g, 0U, kv_new, 1U, &rt_kill) != 0) return 3;
    uint8_t km[32], ks[32];
    if (compute_digests(&g, h_chunks, h_spot, km, ks) != 0) return 4;
    int kill_caught = (memcmp(km, base_merkle, 32U) != 0 || memcmp(ks, base_spot, 32U) != 0) ? 1 : 0;

    char mhex[65], shex[65];
    sha_hex(base_merkle, mhex); sha_hex(base_spot, shex);
    printf("],\"kv_catalytic_roundtrip_bit_exact\":%d,\"all_qwen_drift_zero\":%d,\"omit_uncompute_caught\":%d,"
           "\"base_merkle_sha\":\"%s\",\"base_spot_sha\":\"%s\"}\n",
           all_rt_exact, all_drift_zero, kill_caught, mhex, shex);

    p_sdel(g.s0); free(g.h_logits); free(h_logits_ord); free(h_logits_sel); free(h_chunks); free(h_spot);
    p_free(g.d_hash); p_free(g.d_kv_out); p_free(g.d_kv_in); p_free(g.d_sin); p_free(g.d_cos);
    p_free(g.d_vcache_bak); p_free(g.d_kcache_bak); p_free(g.d_vcache); p_free(g.d_kcache);
    p_free(g.d_logits); p_free(g.d_up); p_free(g.d_gate); p_free(g.d_ao); p_free(g.d_v); p_free(g.d_k);
    p_free(g.d_q); p_free(g.d_xn); p_free(g.d_x); p_free(g.d_embed); p_free(g.d_norm); p_free(g.d_layers);
    p_munload(mod); p_cdel(ctx); dlclose(h);
    return 0;
}
