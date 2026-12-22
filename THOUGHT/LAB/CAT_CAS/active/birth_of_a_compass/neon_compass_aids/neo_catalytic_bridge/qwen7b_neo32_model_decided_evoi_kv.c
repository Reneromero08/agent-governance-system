/*
 * qwen7b_committed_resident_evoi_kv.c - Wave 57A: True Committed-State Resident Qwen2.5-7B
 * Active-Probing (Dual-Pending EVOI + Abstention) & Causal Catalytic KV Runtime.
 *
 * ZERO CUDA SDK (libcuda.so.1 dlopen), ZERO AVX/AVX2/BMI1/BMI2, ZERO /dev/shm!
 * Closes ALL NEO audit catches (NEO-20261222071939, 072501, 082701):
 *   1. True committed resident KV state (v0 -> v1): COMMIT_EDIT mutates live d_kcache/d_vcache
 *      in-place (NO backup restore!) and advances state_ver + kv_prefix_digest. Subsequent
 *      QUERY_LIVE calls (Alpha, Beta, Joint) read directly off committed v1 with zero re-edits!
 *   2. Explicit RESTORE_V0 command times backup restore separately from model compute.
 *   3. Causal Layer-14 P44 catalytic carrier (kv_cat_roundtrip_q7) writes recovered 56 KiB BF16
 *      KV slices back into d_kcache/d_vcache, plus explicit corrupt_carrier=1 negative control!
 *   4. Both plain_sel and cat_sel branches are fully executed and scored on Alpha, Beta & Joint.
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
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|b[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ror32(w[i-15],7)^ror32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = ror32(w[i-2],17)^ror32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = h+S1+ch+SHA_K[i]+w[i];
        uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22);
        uint32_t maj = (a&bb)^(a&c)^(bb&c);
        uint32_t t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64];
    size_t nfull = len / 64U;
    for (size_t i = 0; i < nfull; i++) sha256_blk(st, data + i * 64U);
    size_t rem = len - nfull * 64U;
    memcpy(blk, data + nfull * 64U, rem);
    blk[rem++] = 0x80U;
    if (rem > 56U) { memset(blk + rem, 0, 64U - rem); sha256_blk(st, blk); rem = 0U; }
    memset(blk + rem, 0, 56U - rem);
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) blk[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha256_blk(st, blk);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) out[i * 8 + j] = hx[(st[i] >> (28 - 4 * j)) & 0xFU];
    out[64] = '\0';
}

/* Pure PTX 7.5 (sm_86) verified live Qwen2.5-7B kernels + shared-memory tiled B=8 Q8_0 GEMM */
static const char PTX_WAVE57A[] =
".version 7.5\n"
".target sm_86\n"
".address_size 64\n\n"
".visible .entry qwen_embed_bf16(.param .u64 p_emb, .param .u64 p_out, .param .u32 p_tok, .param .u32 p_d) {\n"
"    .reg .pred %p0; .reg .u32 %r<8>; .reg .f32 %f0; .reg .u64 %rd<8>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_d]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_EM;\n"
"    ld.param.u32 %r5, [p_tok]; mul.lo.u32 %r6, %r5, %r4; add.u32 %r6, %r6, %r3;\n"
"    ld.param.u64 %rd0, [p_emb]; cvt.u64.u32 %rd1, %r6; shl.b64 %rd1, %rd1, 1; add.u64 %rd2, %rd0, %rd1;\n"
"    ld.global.u16 %r7, [%rd2]; shl.b32 %r7, %r7, 16; mov.b32 %f0, %r7;\n"
"    ld.param.u64 %rd3, [p_out]; cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd3, %rd4;\n"
"    st.global.f32 [%rd5], %f0;\n"
"E_EM: ret;\n"
"}\n\n"
".visible .entry qwen_rmsnorm_batch_f32(.param .u64 p_x, .param .u64 p_w, .param .u64 p_out, .param .u32 p_d) {\n"
"    .shared .align 4 .f32 smem[256];\n"
"    .reg .pred %p<4>; .reg .u32 %r<8>; .reg .f32 %f<10>; .reg .u64 %rd<12>;\n"
"    mov.u32 %r0, %tid.x; mov.u32 %r5, %ctaid.x; ld.param.u32 %r1, [p_d];\n"
"    mul.lo.u32 %r6, %r5, %r1; cvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 2;\n"
"    ld.param.u64 %rd0, [p_x]; add.u64 %rd0, %rd0, %rd11;\n"
"    ld.param.u64 %rd1, [p_w];\n"
"    ld.param.u64 %rd2, [p_out]; add.u64 %rd2, %rd2, %rd11;\n"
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
"    ld.shared.f32 %f4, [%rd5]; bar.sync 0; cvt.rn.f32.u32 %f5, %r1; div.rn.f32 %f4, %f4, %f5;\n"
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
"}\n\n"
".visible .entry qwen_matvec_q80_v4(\n"
"    .param .u64 p_qs, .param .u64 p_sc, .param .u64 p_x, .param .u64 p_bias, .param .u64 p_out,\n"
"    .param .u32 p_M, .param .u32 p_K\n"
") {\n"
"    .reg .pred %p<4>; .reg .b16 %h0; .reg .s32 %rs<6>; .reg .u32 %r<16>; .reg .f32 %f<16>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; setp.ge.u32 %p0, %r5, %r6; @%p0 bra E_Q8V;\n"
"    ld.param.u32 %r7, [p_K]; shr.u32 %r8, %r7, 5;\n"
"    ld.param.u64 %rd0, [p_qs]; ld.param.u64 %rd1, [p_sc]; ld.param.u64 %rd2, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4; add.u64 %rd6, %rd0, %rd5;\n"
"    cvt.u64.u32 %rd7, %r8; mul.lo.u64 %rd8, %rd3, %rd7; shl.b64 %rd8, %rd8, 1; add.u64 %rd9, %rd1, %rd8;\n"
"    shl.b32 %r11, %r2, 2; shr.u32 %r12, %r2, 3;\n"
"    mov.f32 %f0, 0f00000000; mov.u32 %r9, 0;\n"
"Q8V_L:\n"
"    setp.ge.u32 %p1, %r9, %r8; @%p1 bra Q8V_RED;\n"
"    shl.b32 %r10, %r9, 5; add.u32 %r10, %r10, %r11;\n"
"    cvt.u64.u32 %rd10, %r10;\n"
"    add.u64 %rd11, %rd6, %rd10; ld.global.s32 %rs4, [%rd11];\n"
"    bfe.s32 %rs0, %rs4, 0,  8; cvt.rn.f32.s32 %f1, %rs0;\n"
"    bfe.s32 %rs1, %rs4, 8,  8; cvt.rn.f32.s32 %f2, %rs1;\n"
"    bfe.s32 %rs2, %rs4, 16, 8; cvt.rn.f32.s32 %f3, %rs2;\n"
"    bfe.s32 %rs3, %rs4, 24, 8; cvt.rn.f32.s32 %f4, %rs3;\n"
"    shl.b64 %rd14, %rd10, 2; add.u64 %rd15, %rd2, %rd14;\n"
"    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd15];\n"
"    mul.f32 %f9, %f1, %f5; fma.rn.f32 %f9, %f2, %f6, %f9; fma.rn.f32 %f9, %f3, %f7, %f9; fma.rn.f32 %f9, %f4, %f8, %f9;\n"
"    add.u32 %r14, %r9, %r12; cvt.u64.u32 %rd12, %r14; shl.b64 %rd12, %rd12, 1; add.u64 %rd13, %rd9, %rd12;\n"
"    ld.global.b16 %h0, [%rd13]; cvt.f32.f16 %f10, %h0;\n"
"    fma.rn.f32 %f0, %f9, %f10, %f0;\n"
"    add.u32 %r9, %r9, 4; bra Q8V_L;\n"
"Q8V_RED:\n"
"    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f11;\n"
"    shfl.sync.bfly.b32 %f11, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f11;\n"
"    shfl.sync.bfly.b32 %f11, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f11;\n"
"    shfl.sync.bfly.b32 %f11, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f11;\n"
"    shfl.sync.bfly.b32 %f11, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f11;\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_Q8V;\n"
"    ld.param.u64 %rd16, [p_bias]; setp.eq.u64 %p3, %rd16, 0; @%p3 bra Q8V_ST;\n"
"    shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17; ld.global.f32 %f12, [%rd16]; add.f32 %f0, %f0, %f12;\n"
"Q8V_ST:\n"
"    ld.param.u64 %rd16, [p_out]; shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17; st.global.f32 [%rd16], %f0;\n"
"E_Q8V: ret;\n"
"}\n\n"
"/* Shared-Memory-Tiled B=8 Q8_0 GEMM (M multiple of 8, K multiple of 128) */\n"
".visible .entry qwen_gemm_q80_b8(\n"
"    .param .u64 p_qs, .param .u64 p_sc, .param .u64 p_x, .param .u64 p_bias, .param .u64 p_out,\n"
"    .param .u32 p_M, .param .u32 p_K\n"
") {\n"
"    .shared .align 16 .f32 sx[1024];\n"
"    .reg .pred %p<4>; .reg .b16 %h0; .reg .s32 %rs<6>; .reg .u32 %r<16>; .reg .f32 %f<26>; .reg .u64 %rd<26>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; ld.param.u32 %r7, [p_K]; shr.u32 %r8, %r7, 5;\n"
"    ld.param.u64 %rd0, [p_qs]; ld.param.u64 %rd1, [p_sc]; ld.param.u64 %rd2, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4; add.u64 %rd6, %rd0, %rd5;\n"
"    cvt.u64.u32 %rd7, %r8; mul.lo.u64 %rd8, %rd3, %rd7; shl.b64 %rd8, %rd8, 1; add.u64 %rd9, %rd1, %rd8;\n"
"    shl.b64 %rd18, %rd4, 2;\n"
"    cvt.u64.u32 %rd21, %r1; mul.lo.u64 %rd21, %rd21, %rd18; add.u64 %rd22, %rd2, %rd21;\n"
"    mov.u64 %rd23, sx;\n"
"    cvt.u64.u32 %rd24, %r0; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd23, %rd24;\n"
"    cvt.u64.u32 %rd25, %r2; shl.b64 %rd25, %rd25, 4; add.u64 %rd25, %rd23, %rd25;\n"
"    shl.b32 %r11, %r2, 2; shr.u32 %r12, %r2, 3;\n"
"    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;\n"
"    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;\n"
"    mov.u32 %r9, 0;\n"
"Q8B_L:\n"
"    setp.ge.u32 %p1, %r9, %r8; @%p1 bra Q8B_RED;\n"
"    shl.b32 %r10, %r9, 5; add.u32 %r10, %r10, %r11;\n"
"    cvt.u64.u32 %rd10, %r10;\n"
"    shl.b64 %rd14, %rd10, 2; add.u64 %rd15, %rd22, %rd14;\n"
"    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd15]; st.shared.v4.f32 [%rd24], {%f5,%f6,%f7,%f8}; bar.sync 0;\n"
"    add.u64 %rd11, %rd6, %rd10; ld.global.s32 %rs4, [%rd11];\n"
"    add.u32 %r14, %r9, %r12; cvt.u64.u32 %rd12, %r14; shl.b64 %rd12, %rd12, 1; add.u64 %rd13, %rd9, %rd12;\n"
"    ld.global.b16 %h0, [%rd13]; cvt.f32.f16 %f10, %h0;\n"
"    bfe.s32 %rs0, %rs4, 0,  8; cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f1, %f1, %f10;\n"
"    bfe.s32 %rs1, %rs4, 8,  8; cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f10;\n"
"    bfe.s32 %rs2, %rs4, 16, 8; cvt.rn.f32.s32 %f3, %rs2; mul.f32 %f3, %f3, %f10;\n"
"    bfe.s32 %rs3, %rs4, 24, 8; cvt.rn.f32.s32 %f4, %rs3; mul.f32 %f4, %f4, %f10;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25];        fma.rn.f32 %f16,%f1,%f5,%f16; fma.rn.f32 %f16,%f2,%f6,%f16; fma.rn.f32 %f16,%f3,%f7,%f16; fma.rn.f32 %f16,%f4,%f8,%f16;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 512];  fma.rn.f32 %f17,%f1,%f5,%f17; fma.rn.f32 %f17,%f2,%f6,%f17; fma.rn.f32 %f17,%f3,%f7,%f17; fma.rn.f32 %f17,%f4,%f8,%f17;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 1024]; fma.rn.f32 %f18,%f1,%f5,%f18; fma.rn.f32 %f18,%f2,%f6,%f18; fma.rn.f32 %f18,%f3,%f7,%f18; fma.rn.f32 %f18,%f4,%f8,%f18;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 1536]; fma.rn.f32 %f19,%f1,%f5,%f19; fma.rn.f32 %f19,%f2,%f6,%f19; fma.rn.f32 %f19,%f3,%f7,%f19; fma.rn.f32 %f19,%f4,%f8,%f19;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 2048]; fma.rn.f32 %f20,%f1,%f5,%f20; fma.rn.f32 %f20,%f2,%f6,%f20; fma.rn.f32 %f20,%f3,%f7,%f20; fma.rn.f32 %f20,%f4,%f8,%f20;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 2560]; fma.rn.f32 %f21,%f1,%f5,%f21; fma.rn.f32 %f21,%f2,%f6,%f21; fma.rn.f32 %f21,%f3,%f7,%f21; fma.rn.f32 %f21,%f4,%f8,%f21;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 3072]; fma.rn.f32 %f22,%f1,%f5,%f22; fma.rn.f32 %f22,%f2,%f6,%f22; fma.rn.f32 %f22,%f3,%f7,%f22; fma.rn.f32 %f22,%f4,%f8,%f22;\n"
"    ld.shared.v4.f32 {%f5,%f6,%f7,%f8}, [%rd25 + 3584]; fma.rn.f32 %f23,%f1,%f5,%f23; fma.rn.f32 %f23,%f2,%f6,%f23; fma.rn.f32 %f23,%f3,%f7,%f23; fma.rn.f32 %f23,%f4,%f8,%f23;\n"
"    bar.sync 0; add.u32 %r9, %r9, 4; bra Q8B_L;\n"
"Q8B_RED:\n"
"    shfl.sync.bfly.b32 %f11,%f16,16,0x1f,0xffffffff; add.f32 %f16,%f16,%f11; shfl.sync.bfly.b32 %f11,%f16,8,0x1f,0xffffffff; add.f32 %f16,%f16,%f11; shfl.sync.bfly.b32 %f11,%f16,4,0x1f,0xffffffff; add.f32 %f16,%f16,%f11; shfl.sync.bfly.b32 %f11,%f16,2,0x1f,0xffffffff; add.f32 %f16,%f16,%f11; shfl.sync.bfly.b32 %f11,%f16,1,0x1f,0xffffffff; add.f32 %f16,%f16,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f17,16,0x1f,0xffffffff; add.f32 %f17,%f17,%f11; shfl.sync.bfly.b32 %f11,%f17,8,0x1f,0xffffffff; add.f32 %f17,%f17,%f11; shfl.sync.bfly.b32 %f11,%f17,4,0x1f,0xffffffff; add.f32 %f17,%f17,%f11; shfl.sync.bfly.b32 %f11,%f17,2,0x1f,0xffffffff; add.f32 %f17,%f17,%f11; shfl.sync.bfly.b32 %f11,%f17,1,0x1f,0xffffffff; add.f32 %f17,%f17,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f18,16,0x1f,0xffffffff; add.f32 %f18,%f18,%f11; shfl.sync.bfly.b32 %f11,%f18,8,0x1f,0xffffffff; add.f32 %f18,%f18,%f11; shfl.sync.bfly.b32 %f11,%f18,4,0x1f,0xffffffff; add.f32 %f18,%f18,%f11; shfl.sync.bfly.b32 %f11,%f18,2,0x1f,0xffffffff; add.f32 %f18,%f18,%f11; shfl.sync.bfly.b32 %f11,%f18,1,0x1f,0xffffffff; add.f32 %f18,%f18,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f19,16,0x1f,0xffffffff; add.f32 %f19,%f19,%f11; shfl.sync.bfly.b32 %f11,%f19,8,0x1f,0xffffffff; add.f32 %f19,%f19,%f11; shfl.sync.bfly.b32 %f11,%f19,4,0x1f,0xffffffff; add.f32 %f19,%f19,%f11; shfl.sync.bfly.b32 %f11,%f19,2,0x1f,0xffffffff; add.f32 %f19,%f19,%f11; shfl.sync.bfly.b32 %f11,%f19,1,0x1f,0xffffffff; add.f32 %f19,%f19,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f20,16,0x1f,0xffffffff; add.f32 %f20,%f20,%f11; shfl.sync.bfly.b32 %f11,%f20,8,0x1f,0xffffffff; add.f32 %f20,%f20,%f11; shfl.sync.bfly.b32 %f11,%f20,4,0x1f,0xffffffff; add.f32 %f20,%f20,%f11; shfl.sync.bfly.b32 %f11,%f20,2,0x1f,0xffffffff; add.f32 %f20,%f20,%f11; shfl.sync.bfly.b32 %f11,%f20,1,0x1f,0xffffffff; add.f32 %f20,%f20,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f21,16,0x1f,0xffffffff; add.f32 %f21,%f21,%f11; shfl.sync.bfly.b32 %f11,%f21,8,0x1f,0xffffffff; add.f32 %f21,%f21,%f11; shfl.sync.bfly.b32 %f11,%f21,4,0x1f,0xffffffff; add.f32 %f21,%f21,%f11; shfl.sync.bfly.b32 %f11,%f21,2,0x1f,0xffffffff; add.f32 %f21,%f21,%f11; shfl.sync.bfly.b32 %f11,%f21,1,0x1f,0xffffffff; add.f32 %f21,%f21,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f22,16,0x1f,0xffffffff; add.f32 %f22,%f22,%f11; shfl.sync.bfly.b32 %f11,%f22,8,0x1f,0xffffffff; add.f32 %f22,%f22,%f11; shfl.sync.bfly.b32 %f11,%f22,4,0x1f,0xffffffff; add.f32 %f22,%f22,%f11; shfl.sync.bfly.b32 %f11,%f22,2,0x1f,0xffffffff; add.f32 %f22,%f22,%f11; shfl.sync.bfly.b32 %f11,%f22,1,0x1f,0xffffffff; add.f32 %f22,%f22,%f11;\n"
"    shfl.sync.bfly.b32 %f11,%f23,16,0x1f,0xffffffff; add.f32 %f23,%f23,%f11; shfl.sync.bfly.b32 %f11,%f23,8,0x1f,0xffffffff; add.f32 %f23,%f23,%f11; shfl.sync.bfly.b32 %f11,%f23,4,0x1f,0xffffffff; add.f32 %f23,%f23,%f11; shfl.sync.bfly.b32 %f11,%f23,2,0x1f,0xffffffff; add.f32 %f23,%f23,%f11; shfl.sync.bfly.b32 %f11,%f23,1,0x1f,0xffffffff; add.f32 %f23,%f23,%f11;\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_Q8B;\n"
"    ld.param.u64 %rd16, [p_bias]; setp.eq.u64 %p3, %rd16, 0; @%p3 bra Q8B_ST;\n"
"    shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17; ld.global.f32 %f12, [%rd16];\n"
"    add.f32 %f16,%f16,%f12; add.f32 %f17,%f17,%f12; add.f32 %f18,%f18,%f12; add.f32 %f19,%f19,%f12;\n"
"    add.f32 %f20,%f20,%f12; add.f32 %f21,%f21,%f12; add.f32 %f22,%f22,%f12; add.f32 %f23,%f23,%f12;\n"
"Q8B_ST:\n"
"    cvt.u64.u32 %rd19, %r6; shl.b64 %rd19, %rd19, 2;\n"
"    ld.param.u64 %rd16, [p_out]; shl.b64 %rd17, %rd3, 2; add.u64 %rd16, %rd16, %rd17;\n"
"    st.global.f32 [%rd16], %f16; add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f17;\n"
"    add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f18; add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f19;\n"
"    add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f20; add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f21;\n"
"    add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f22; add.u64 %rd16,%rd16,%rd19; st.global.f32 [%rd16], %f23;\n"
"E_Q8B: ret;\n"
"}\n\n"
".visible .entry qwen_matvec_bf16_v4(\n"
"    .param .u64 p_w, .param .u64 p_x, .param .u64 p_out, .param .u32 p_M, .param .u32 p_K\n"
") {\n"
"    .reg .pred %p<3>; .reg .u32 %r<16>; .reg .f32 %f<12>; .reg .u64 %rd<14>;\n"
"    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n"
"    mov.u32 %r3, %ctaid.x; shl.b32 %r4, %r3, 3; add.u32 %r5, %r4, %r1;\n"
"    ld.param.u32 %r6, [p_M]; setp.ge.u32 %p0, %r5, %r6; @%p0 bra E_MV4;\n"
"    ld.param.u32 %r7, [p_K]; ld.param.u64 %rd0, [p_w]; ld.param.u64 %rd1, [p_x];\n"
"    cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7; mul.lo.u64 %rd5, %rd3, %rd4;\n"
"    shl.b64 %rd5, %rd5, 1; add.u64 %rd6, %rd0, %rd5;\n"
"    mov.f32 %f0, 0f00000000; shl.b32 %r8, %r2, 2;\n"
"MV4_L:\n"
"    setp.ge.u32 %p1, %r8, %r7; @%p1 bra MV4_RED;\n"
"    cvt.u64.u32 %rd7, %r8; shl.b64 %rd8, %rd7, 1; add.u64 %rd9, %rd6, %rd8;\n"
"    ld.global.v2.u32 {%r9, %r10}, [%rd9];\n"
"    shl.b32 %r11, %r9, 16;  and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f1, %r11; mov.b32 %f2, %r12;\n"
"    shl.b32 %r13, %r10, 16; and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f3, %r13; mov.b32 %f4, %r14;\n"
"    shl.b64 %rd10, %rd7, 2; add.u64 %rd11, %rd1, %rd10;\n"
"    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11];\n"
"    fma.rn.f32 %f0, %f1, %f5, %f0; fma.rn.f32 %f0, %f2, %f6, %f0;\n"
"    fma.rn.f32 %f0, %f3, %f7, %f0; fma.rn.f32 %f0, %f4, %f8, %f0;\n"
"    add.u32 %r8, %r8, 128; bra MV4_L;\n"
"MV4_RED:\n"
"    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;\n"
"    shfl.sync.bfly.b32 %f9, %f0, 8,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;\n"
"    shfl.sync.bfly.b32 %f9, %f0, 4,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;\n"
"    shfl.sync.bfly.b32 %f9, %f0, 2,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;\n"
"    shfl.sync.bfly.b32 %f9, %f0, 1,  0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;\n"
"    setp.ne.u32 %p2, %r2, 0; @%p2 bra E_MV4;\n"
"    ld.param.u64 %rd12, [p_out]; shl.b64 %rd13, %rd3, 2; add.u64 %rd12, %rd12, %rd13; st.global.f32 [%rd12], %f0;\n"
"E_MV4: ret;\n"
"}\n\n"
".visible .entry qwen_rope_kv_bf16(\n"
"    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v,\n"
"    .param .u64 p_kcache, .param .u64 p_vcache,\n"
"    .param .u64 p_cos, .param .u64 p_sin,\n"
"    .param .u32 p_rope_pos, .param .u32 p_kv_slot, .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_hdim\n"
") {\n"
"    .reg .pred %p<3>; .reg .u32 %r<18>; .reg .f32 %f<10>; .reg .u64 %rd<16>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; ld.param.u32 %r2, [p_hdim]; shr.u32 %r3, %r2, 1;\n"
"    setp.ge.u32 %p0, %r1, %r3; @%p0 bra E_RP;\n"
"    ld.param.u32 %r4, [p_nq]; ld.param.u32 %r5, [p_nkv]; ld.param.u32 %r6, [p_rope_pos]; ld.param.u32 %r16, [p_kv_slot];\n"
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
"    mul.lo.u32 %r12, %r5, %r2; mul.lo.u32 %r13, %r16, %r12;\n"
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
"}\n\n"
".visible .entry qwen_gqa_attn_online_bf16(\n"
"    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache, .param .u64 p_out,\n"
"    .param .u32 p_seqlen, .param .u32 p_nkv, .param .u32 p_gqa, .param .u32 p_hdim\n"
") {\n"
"    .shared .align 4 .f32 sq[128];\n"
"    .shared .align 4 .f32 stile[128];\n"
"    .shared .align 4 .f32 sred[128];\n"
"    .reg .pred %p<7>; .reg .u32 %r<20>; .reg .f32 %f<20>; .reg .u64 %rd<20>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n"
"    ld.param.u32 %r2, [p_seqlen]; ld.param.u32 %r3, [p_nkv]; ld.param.u32 %r4, [p_gqa]; ld.param.u32 %r5, [p_hdim];\n"
"    div.u32 %r6, %r0, %r4; mul.lo.u32 %r7, %r3, %r5; mul.lo.u32 %r8, %r6, %r5;\n"
"    mul.lo.u32 %r9, %r0, %r5; add.u32 %r9, %r9, %r1;\n"
"    ld.param.u64 %rd0, [p_q]; cvt.u64.u32 %rd1, %r9; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    ld.global.f32 %f0, [%rd1];\n"
"    mov.u64 %rd2, sq; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n"
"    st.shared.f32 [%rd4], %f0; bar.sync 0;\n"
"    ld.param.u64 %rd5, [p_kcache]; ld.param.u64 %rd18, [p_vcache];\n"
"    mov.u64 %rd6, stile; mov.u64 %rd16, sred; add.u64 %rd17, %rd16, %rd3;\n"
"    mov.f32 %f14, 0fFF7FFFFF; mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000; mov.u32 %r10, 0;\n"
"OA_TILE:\n"
"    setp.ge.u32 %p0, %r10, %r2; @%p0 bra OA_FIN;\n"
"    add.u32 %r11, %r10, %r1; mov.f32 %f1, 0fFF7FFFFF;\n"
"    setp.ge.u32 %p1, %r11, %r2; @%p1 bra OA_SCW;\n"
"    mul.lo.u32 %r12, %r11, %r7; add.u32 %r12, %r12, %r8;\n"
"    cvt.u64.u32 %rd7, %r12; shl.b64 %rd7, %rd7, 1; add.u64 %rd8, %rd5, %rd7;\n"
"    mov.f32 %f1, 0f00000000; mov.u32 %r13, 0;\n"
"OA_DOT:\n"
"    setp.ge.u32 %p2, %r13, %r5; @%p2 bra OA_DS;\n"
"    cvt.u64.u32 %rd9, %r13; shl.b64 %rd10, %rd9, 2; add.u64 %rd11, %rd2, %rd10; ld.shared.f32 %f2, [%rd11];\n"
"    shl.b64 %rd12, %rd9, 1; add.u64 %rd13, %rd8, %rd12; ld.global.u16 %r15, [%rd13]; shl.b32 %r15, %r15, 16; mov.b32 %f3, %r15;\n"
"    fma.rn.f32 %f1, %f2, %f3, %f1; add.u32 %r13, %r13, 1; bra OA_DOT;\n"
"OA_DS:\n"
"    mul.f32 %f1, %f1, 0f3DB504F3;\n"
"OA_SCW:\n"
"    add.u64 %rd14, %rd6, %rd3; st.shared.f32 [%rd14], %f1;\n"
"    st.shared.f32 [%rd17], %f1; bar.sync 0; mov.u32 %r14, 64;\n"
"OA_MR:\n"
"    setp.eq.u32 %p3, %r14, 0; @%p3 bra OA_EX;\n"
"    setp.lt.u32 %p4, %r1, %r14; @!%p4 bra OA_MRS;\n"
"    add.u32 %r15, %r1, %r14; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd16, %rd14;\n"
"    ld.shared.f32 %f4, [%rd17]; ld.shared.f32 %f5, [%rd15]; max.f32 %f4, %f4, %f5; st.shared.f32 [%rd17], %f4;\n"
"OA_MRS:\n"
"    bar.sync 0; shr.u32 %r14, %r14, 1; bra OA_MR;\n"
"OA_EX:\n"
"    ld.shared.f32 %f6, [%rd16]; bar.sync 0;\n"
"    max.f32 %f7, %f14, %f6;\n"
"    sub.f32 %f8, %f14, %f7; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f9, %f8;\n"
"    mul.f32 %f15, %f15, %f9; mul.f32 %f16, %f16, %f9; mov.f32 %f14, %f7;\n"
"    mov.f32 %f10, 0f00000000;\n"
"    setp.ge.u32 %p1, %r11, %r2; @%p1 bra OA_WW;\n"
"    sub.f32 %f10, %f1, %f7; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n"
"OA_WW:\n"
"    add.u64 %rd14, %rd6, %rd3; st.shared.f32 [%rd14], %f10;\n"
"    st.shared.f32 [%rd17], %f10; bar.sync 0; mov.u32 %r14, 64;\n"
"OA_SR:\n"
"    setp.eq.u32 %p3, %r14, 0; @%p3 bra OA_VL0;\n"
"    setp.lt.u32 %p4, %r1, %r14; @!%p4 bra OA_SRS;\n"
"    add.u32 %r15, %r1, %r14; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd16, %rd14;\n"
"    ld.shared.f32 %f4, [%rd17]; ld.shared.f32 %f5, [%rd15]; add.f32 %f4, %f4, %f5; st.shared.f32 [%rd17], %f4;\n"
"OA_SRS:\n"
"    bar.sync 0; shr.u32 %r14, %r14, 1; bra OA_SR;\n"
"OA_VL0:\n"
"    ld.shared.f32 %f11, [%rd16]; add.f32 %f15, %f15, %f11;\n"
"    sub.u32 %r16, %r2, %r10; min.u32 %r16, %r16, 128; mov.u32 %r17, 0;\n"
"OA_VL:\n"
"    setp.ge.u32 %p5, %r17, %r16; @%p5 bra OA_NX;\n"
"    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd6, %rd14; ld.shared.f32 %f12, [%rd15];\n"
"    add.u32 %r18, %r10, %r17; mul.lo.u32 %r19, %r18, %r7; add.u32 %r19, %r19, %r8; add.u32 %r19, %r19, %r1;\n"
"    cvt.u64.u32 %rd7, %r19; shl.b64 %rd7, %rd7, 1; add.u64 %rd8, %rd18, %rd7;\n"
"    ld.global.u16 %r15, [%rd8]; shl.b32 %r15, %r15, 16; mov.b32 %f13, %r15;\n"
"    fma.rn.f32 %f16, %f12, %f13, %f16; add.u32 %r17, %r17, 1; bra OA_VL;\n"
"OA_NX:\n"
"    bar.sync 0; add.u32 %r10, %r10, 128; bra OA_TILE;\n"
"OA_FIN:\n"
"    rcp.rn.f32 %f17, %f15; mul.f32 %f16, %f16, %f17;\n"
"    ld.param.u64 %rd0, [p_out]; cvt.u64.u32 %rd1, %r9; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n"
"    st.global.f32 [%rd1], %f16; ret;\n"
"}\n\n"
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
"}\n\n"
".visible .entry qwen_add_res(.param .u64 p_dst, .param .u64 p_src, .param .u32 p_n) {\n"
"    .reg .pred %p0; .reg .u32 %r<5>; .reg .f32 %f<3>; .reg .u64 %rd<6>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_AR;\n"
"    ld.param.u64 %rd0, [p_dst]; ld.param.u64 %rd1, [p_src]; cvt.u64.u32 %rd2, %r3; shl.b64 %rd2, %rd2, 2;\n"
"    add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;\n"
"    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; add.f32 %f2, %f0, %f1; st.global.f32 [%rd3], %f2;\n"
"E_AR: ret;\n"
"}\n\n"
".visible .entry kv_cat_roundtrip_q7(\n"
"    .param .u64 p_bank, .param .u64 p_in, .param .u64 p_out, .param .u32 p_n, .param .u32 p_omit\n"
") {\n"
"    .reg .pred %p<5>; .reg .u32 %r<8>; .reg .u64 %rd<18>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2; ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra E_KVC;\n"
"    ld.param.u64 %rd0, [p_bank]; ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out]; ld.param.u32 %r5, [p_omit];\n"
"    mov.u64 %rd14, 0x00000FFFFFFFFFFF; mov.u64 %rd15, 17592186044399; mov.u64 %rd16, 0xFFFFEFFFFFFFFFFF;\n"
"    cvt.u64.u32 %rd3, %r3;\n"
"    shl.b64 %rd4, %rd3, 3; add.u64 %rd5, %rd0, %rd4;\n"
"    shl.b64 %rd6, %rd3, 2; add.u64 %rd7, %rd1, %rd6; add.u64 %rd8, %rd2, %rd6;\n"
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
"}\n\n"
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

#define Q7_VOCAB   152064U
#define Q7_D       3584U
#define Q7_LAYERS  28U
#define Q7_QHEADS  28U
#define Q7_KVHEADS 4U
#define Q7_GQA     7U
#define Q7_HDIM    128U
#define Q7_KVDIM   512U
#define Q7_DFF     18944U
#define Q7_MAX_SEQ 2048U
#define KV_POS_U32 (Q7_LAYERS * Q7_KVDIM)

typedef struct {
    void *dl;
    fn_cuInit cuInit; fn_cuDeviceGet cuDeviceGet; fn_cuDeviceGetName cuDeviceGetName;
    fn_cuCtxCreate_v2 cuCtxCreate; fn_cuCtxDestroy_v2 cuCtxDestroy;
    fn_cuStreamCreate cuStreamCreate; fn_cuStreamDestroy_v2 cuStreamDestroy; fn_cuStreamSynchronize cuStreamSynchronize;
    fn_cuMemAlloc_v2 cuMemAlloc; fn_cuMemFree_v2 cuMemFree;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD; fn_cuMemcpyDtoH_v2 cuMemcpyDtoH; fn_cuMemcpyDtoD_v2 cuMemcpyDtoD;
    fn_cuMemsetD8_v2 cuMemsetD8;
    fn_cuModuleLoadDataEx cuModuleLoadDataEx; fn_cuModuleUnload cuModuleUnload;
    fn_cuModuleGetFunction cuModuleGetFunction; fn_cuLaunchKernel cuLaunchKernel;
    CUdevice dev; CUcontext ctx; CUmodule mod; CUstream st;
    CUfunction fn_emb, fn_rms_b, fn_q8_v4, fn_q8_b8, fn_bf16_v4, fn_rope, fn_attn_on, fn_swiglu, fn_add;
    CUfunction fn_kv_cat, fn_merkle;
    char dev_name[128];
} GpuCtx;

#define LOAD_SYM(g, name, sym) do { (g)->name = (fn_##sym)dlsym((g)->dl, #sym); if (!(g)->name) return -1; } while (0)

static int gpu_init(GpuCtx *g) {
    memset(g, 0, sizeof(*g));
    g->dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g->dl) return -1;
    LOAD_SYM(g, cuInit, cuInit); LOAD_SYM(g, cuDeviceGet, cuDeviceGet); LOAD_SYM(g, cuDeviceGetName, cuDeviceGetName);
    LOAD_SYM(g, cuCtxCreate, cuCtxCreate_v2); LOAD_SYM(g, cuCtxDestroy, cuCtxDestroy_v2);
    LOAD_SYM(g, cuStreamCreate, cuStreamCreate); LOAD_SYM(g, cuStreamDestroy, cuStreamDestroy_v2);
    LOAD_SYM(g, cuStreamSynchronize, cuStreamSynchronize);
    LOAD_SYM(g, cuMemAlloc, cuMemAlloc_v2); LOAD_SYM(g, cuMemFree, cuMemFree_v2);
    LOAD_SYM(g, cuMemcpyHtoD, cuMemcpyHtoD_v2); LOAD_SYM(g, cuMemcpyDtoH, cuMemcpyDtoH_v2);
    LOAD_SYM(g, cuMemcpyDtoD, cuMemcpyDtoD_v2); LOAD_SYM(g, cuMemsetD8, cuMemsetD8_v2);
    LOAD_SYM(g, cuModuleLoadDataEx, cuModuleLoadDataEx); LOAD_SYM(g, cuModuleUnload, cuModuleUnload);
    LOAD_SYM(g, cuModuleGetFunction, cuModuleGetFunction); LOAD_SYM(g, cuLaunchKernel, cuLaunchKernel);
    if (g->cuInit(0) != 0 || g->cuDeviceGet(&g->dev, 0) != 0) return -1;
    g->cuDeviceGetName(g->dev_name, (int)sizeof(g->dev_name), g->dev);
    if (g->cuCtxCreate(&g->ctx, 0, g->dev) != 0 || g->cuStreamCreate(&g->st, 0) != 0) return -1;
    char elog[8192]; memset(elog, 0, sizeof(elog));
    int opts[2] = { 5, 6 }; void *vals[2] = { elog, (void *)(uintptr_t)sizeof(elog) };
    if (g->cuModuleLoadDataEx(&g->mod, PTX_WAVE57A, 2, opts, vals) != 0) { fprintf(stderr, "PTX err:\n%s\n", elog); return -1; }
    if (g->cuModuleGetFunction(&g->fn_emb, g->mod, "qwen_embed_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_rms_b, g->mod, "qwen_rmsnorm_batch_f32") != 0 ||
        g->cuModuleGetFunction(&g->fn_q8_v4, g->mod, "qwen_matvec_q80_v4") != 0 ||
        g->cuModuleGetFunction(&g->fn_q8_b8, g->mod, "qwen_gemm_q80_b8") != 0 ||
        g->cuModuleGetFunction(&g->fn_bf16_v4, g->mod, "qwen_matvec_bf16_v4") != 0 ||
        g->cuModuleGetFunction(&g->fn_rope, g->mod, "qwen_rope_kv_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_attn_on, g->mod, "qwen_gqa_attn_online_bf16") != 0 ||
        g->cuModuleGetFunction(&g->fn_swiglu, g->mod, "qwen_swiglu") != 0 ||
        g->cuModuleGetFunction(&g->fn_add, g->mod, "qwen_add_res") != 0 ||
        g->cuModuleGetFunction(&g->fn_kv_cat, g->mod, "kv_cat_roundtrip_q7") != 0 ||
        g->cuModuleGetFunction(&g->fn_merkle, g->mod, "merkle_hash_u64") != 0) return -1;
    return 0;
}

typedef struct {
    CUdeviceptr d_weights;
    uint64_t    weights_bytes, off_embed, off_lmhead, off_outnorm, off_layers, layer_stride, mlp_qs_rel;
    CUdeviceptr d_kcache, d_vcache, d_kcache_v0, d_vcache_v0;
    CUdeviceptr d_cos, d_sin;
    CUdeviceptr d_X, d_XN, d_Q, d_K, d_V, d_Att, d_O, d_Gate, d_Up, d_Down;
    CUdeviceptr d_logits, d_merkle, d_kv_in, d_kv_out;
    float      *h_logits_cur, *h_logits_ord;
    uint64_t   *h_merkle;
    uint32_t    prefix_T;
    uint32_t    state_ver;
} Engine;

static uint64_t read_u64_meta(const char *json, const char *key) {
    char pat[128]; snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0ULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return (uint64_t)strtoull(p, NULL, 10);
}

static int engine_load(GpuCtx *g, Engine *e, const char *packed_bin, const char *meta_json) {
    memset(e, 0, sizeof(*e));
    FILE *mf = fopen(meta_json, "rb");
    if (!mf) return -1;
    char mbuf[8192]; size_t mr = fread(mbuf, 1, sizeof(mbuf) - 1, mf); mbuf[mr] = '\0'; fclose(mf);
    e->weights_bytes = read_u64_meta(mbuf, "packed_bytes");
    e->off_embed = read_u64_meta(mbuf, "embed_tokens_bf16");
    e->off_lmhead = read_u64_meta(mbuf, "lm_head_bf16");
    e->off_outnorm = read_u64_meta(mbuf, "output_norm_f32");
    e->off_layers = read_u64_meta(mbuf, "layers_base");
    e->layer_stride = read_u64_meta(mbuf, "layer_stride");
    e->mlp_qs_rel = read_u64_meta(mbuf, "mlp_qs_rel_off");
    if (!e->weights_bytes) return -1;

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

    size_t kv_full_b = (size_t)Q7_LAYERS * Q7_MAX_SEQ * Q7_KVDIM * 2ULL;
    if (g->cuMemAlloc(&e->d_kcache, kv_full_b) != 0 || g->cuMemAlloc(&e->d_vcache, kv_full_b) != 0 ||
        g->cuMemAlloc(&e->d_kcache_v0, kv_full_b) != 0 || g->cuMemAlloc(&e->d_vcache_v0, kv_full_b) != 0) return -1;

    const uint32_t HALF = Q7_HDIM / 2U;
    float *h_cos = (float *)malloc((size_t)Q7_MAX_SEQ * HALF * sizeof(float));
    float *h_sin = (float *)malloc((size_t)Q7_MAX_SEQ * HALF * sizeof(float));
    for (uint32_t pos = 0; pos < Q7_MAX_SEQ; pos++) {
        for (uint32_t i = 0; i < HALF; i++) {
            double ang = (double)pos / pow(1000000.0, (double)(2U * i) / (double)Q7_HDIM);
            h_cos[pos * HALF + i] = (float)cos(ang);
            h_sin[pos * HALF + i] = (float)sin(ang);
        }
    }
    g->cuMemAlloc(&e->d_cos, (size_t)Q7_MAX_SEQ * HALF * 4ULL);
    g->cuMemAlloc(&e->d_sin, (size_t)Q7_MAX_SEQ * HALF * 4ULL);
    g->cuMemcpyHtoD(e->d_cos, h_cos, (size_t)Q7_MAX_SEQ * HALF * 4ULL);
    g->cuMemcpyHtoD(e->d_sin, h_sin, (size_t)Q7_MAX_SEQ * HALF * 4ULL);
    free(h_cos); free(h_sin);

    g->cuMemAlloc(&e->d_X,    (size_t)Q7_MAX_SEQ * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_XN,   (size_t)8U * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Q,    (size_t)8U * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_K,    (size_t)8U * Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_V,    (size_t)8U * Q7_KVDIM * 4ULL);
    g->cuMemAlloc(&e->d_Att,  (size_t)8U * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_O,    (size_t)8U * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_Gate, (size_t)8U * Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_Up,   (size_t)8U * Q7_DFF * 4ULL);
    g->cuMemAlloc(&e->d_Down, (size_t)8U * Q7_D * 4ULL);
    g->cuMemAlloc(&e->d_logits, (size_t)Q7_VOCAB * 4ULL);
    g->cuMemAlloc(&e->d_merkle, 65536ULL * 8ULL);
    g->cuMemAlloc(&e->d_kv_in,  (size_t)KV_POS_U32 * 4ULL);
    g->cuMemAlloc(&e->d_kv_out, (size_t)KV_POS_U32 * 4ULL);

    e->h_logits_cur = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_logits_ord = (float *)malloc(Q7_VOCAB * sizeof(float));
    e->h_merkle = (uint64_t *)malloc(65536ULL * sizeof(uint64_t));
    return 0;
}

static CUdeviceptr mlp_bank(const Engine *e, uint32_t L) {
    return e->d_weights + e->off_layers + (uint64_t)L * e->layer_stride + e->mlp_qs_rel;
}

static uint64_t merkle_hash_buf(GpuCtx *g, Engine *e, CUdeviceptr ptr, uint64_t nbytes) {
    uint64_t nw = nbytes / 8ULL;
    void *a[3] = { &ptr, &nw, &e->d_merkle };
    g->cuLaunchKernel(g->fn_merkle, 256, 1, 1, 256, 1, 1, 0, g->st, a, NULL);
    g->cuStreamSynchronize(g->st);
    g->cuMemcpyDtoH(e->h_merkle, e->d_merkle, 65536ULL * 8ULL);
    uint64_t acc = 0x517CC1B727220A95ULL;
    for (uint32_t i = 0; i < 65536U; i++) { acc ^= e->h_merkle[i]; acc *= 0x94D049BB133111EBULL; acc ^= (acc >> 31); }
    return acc;
}

/* Deterministic FULL-28-LAYER digest of committed live KV prefix [0..prefix_T-1] (K+V) */
static uint64_t kv_prefix_digest(GpuCtx *g, Engine *e) {
    const size_t kv_layer_b = (size_t)Q7_MAX_SEQ * Q7_KVDIM * 2ULL;
    const size_t pref_b = (size_t)e->prefix_T * Q7_KVDIM * 2ULL;
    uint64_t acc = 0x243F6A8885A308D3ULL;
    uint8_t *buf = (uint8_t *)malloc(pref_b);
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        g->cuMemcpyDtoH(buf, e->d_kcache + (uint64_t)L * kv_layer_b, pref_b);
        for (size_t i = 0; i + 8 <= pref_b; i += 8) {
            uint64_t v = 0ULL; memcpy(&v, buf + i, 8);
            acc ^= v; acc *= 0x94D049BB133111EBULL; acc ^= (acc >> 31);
        }
        g->cuMemcpyDtoH(buf, e->d_vcache + (uint64_t)L * kv_layer_b, pref_b);
        for (size_t i = 0; i + 8 <= pref_b; i += 8) {
            uint64_t v = 0ULL; memcpy(&v, buf + i, 8);
            acc ^= v; acc *= 0x94D049BB133111EBULL; acc ^= (acc >> 31);
        }
    }
    free(buf);
    return acc;
}

static void layer14_sha(GpuCtx *g, Engine *e, char hex[65]) {
    const size_t N = 16ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)malloc(N);
    g->cuMemcpyDtoH(buf, mlp_bank(e, 14U), N);
    sha256_hex(buf, N, hex);
    free(buf);
}

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t bi = 0U; float bv = v[0];
    for (uint32_t i = 1U; i < n; i++) if (v[i] > bv) { bv = v[i]; bi = i; }
    return bi;
}

static double cos_sim_f32(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double da = (double)a[i], db = (double)b[i];
        dot += da * db; na += da * da; nb += db * db;
    }
    return dot / (sqrt(na * nb) + 1e-18);
}

static void launch_proj_q80(
    GpuCtx *g, CUdeviceptr qs, CUdeviceptr sc, CUdeviceptr X, CUdeviceptr bias, CUdeviceptr Out,
    uint32_t M, uint32_t K, uint32_t B_cur
) {
    if (B_cur == 8U) {
        void *a[7] = { &qs, &sc, &X, &bias, &Out, &M, &K };
        g->cuLaunchKernel(g->fn_q8_b8, (M + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st, a, NULL);
    } else {
        for (uint32_t b = 0; b < B_cur; b++) {
            CUdeviceptr xb = X + (uint64_t)b * K * 4ULL;
            CUdeviceptr ob = Out + (uint64_t)b * M * 4ULL;
            void *a[7] = { &qs, &sc, &xb, &bias, &ob, &M, &K };
            g->cuLaunchKernel(g->fn_q8_v4, (M + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st, a, NULL);
        }
    }
}

static void qwen7_step_token(
    GpuCtx *g, Engine *e, uint32_t tok, uint32_t pos, uint32_t seqlen, int want_logits
) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    uint64_t null_ptr = 0ULL;
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    void *a_em[4] = { &p_emb, &e->d_O, &tok, &d };
    g->cuLaunchKernel(g->fn_emb, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_em, NULL);

    const size_t kv_layer_b = (size_t)Q7_MAX_SEQ * Q7_KVDIM * 2ULL;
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
        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_b;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_b;

        void *a_rn1[4] = { &e->d_O, &p_anorm, &e->d_XN, &d };
        g->cuLaunchKernel(g->fn_rms_b, 1, 1, 1, 256, 1, 1, 0, g->st, a_rn1, NULL);
        launch_proj_q80(g, p_qqs, p_qsc, e->d_XN, p_qbias, e->d_Q, d, d, 1U);
        launch_proj_q80(g, p_kqs, p_ksc, e->d_XN, p_kbias, e->d_K, kv, d, 1U);
        launch_proj_q80(g, p_vqs, p_vsc, e->d_XN, p_vbias, e->d_V, kv, d, 1U);

        void *a_rp[12] = { &e->d_Q, &e->d_K, &e->d_V, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &pos, &pos, &nq, &nkv, &hd };
        g->cuLaunchKernel(g->fn_rope, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st, a_rp, NULL);
        void *a_at[8] = { &e->d_Q, &kc_L, &vc_L, &e->d_Att, &seqlen, &nkv, &gqa, &hd };
        g->cuLaunchKernel(g->fn_attn_on, nq, 1, 1, hd, 1, 1, 0, g->st, a_at, NULL);

        launch_proj_q80(g, p_oqs, p_osc, e->d_Att, null_ptr, e->d_Down, d, d, 1U);
        void *a_r1[3] = { &e->d_O, &e->d_Down, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_r1, NULL);

        void *a_rn2[4] = { &e->d_O, &p_fnorm, &e->d_XN, &d };
        g->cuLaunchKernel(g->fn_rms_b, 1, 1, 1, 256, 1, 1, 0, g->st, a_rn2, NULL);
        launch_proj_q80(g, p_gqs, p_gsc, e->d_XN, null_ptr, e->d_Gate, dff, d, 1U);
        launch_proj_q80(g, p_uqs, p_usc, e->d_XN, null_ptr, e->d_Up, dff, d, 1U);
        void *a_sg[3] = { &e->d_Gate, &e->d_Up, &dff };
        g->cuLaunchKernel(g->fn_swiglu, (dff + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_sg, NULL);
        launch_proj_q80(g, p_dqs, p_dsc, e->d_Gate, null_ptr, e->d_Down, d, dff, 1U);
        void *a_r2[3] = { &e->d_O, &e->d_Down, &d };
        g->cuLaunchKernel(g->fn_add, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_r2, NULL);
    }
    if (want_logits) {
        CUdeviceptr p_on = e->d_weights + e->off_outnorm;
        void *a_rnf[4] = { &e->d_O, &p_on, &e->d_XN, &d };
        g->cuLaunchKernel(g->fn_rms_b, 1, 1, 1, 256, 1, 1, 0, g->st, a_rnf, NULL);
        uint32_t voc = Q7_VOCAB;
        CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
        void *a_lm[5] = { &p_lm, &e->d_XN, &e->d_logits, &voc, &d };
        g->cuLaunchKernel(g->fn_bf16_v4, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st, a_lm, NULL);
    }
}

static double prefill_28layer_batched(GpuCtx *g, Engine *e, const uint32_t *toks, uint32_t T, int want_logits) {
    uint32_t d = Q7_D, kv = Q7_KVDIM, dff = Q7_DFF, nq = Q7_QHEADS, nkv = Q7_KVHEADS, gqa = Q7_GQA, hd = Q7_HDIM;
    uint64_t null_ptr = 0ULL;
    const size_t kv_layer_b = (size_t)Q7_MAX_SEQ * Q7_KVDIM * 2ULL;

    g->cuStreamSynchronize(g->st);
    double t0 = now_ms();
    CUdeviceptr p_emb = e->d_weights + e->off_embed;
    for (uint32_t i = 0; i < T; i++) {
        CUdeviceptr dst = e->d_X + (uint64_t)i * Q7_D * 4ULL;
        uint32_t tk = toks[i];
        void *a_em[4] = { &p_emb, &dst, &tk, &d };
        g->cuLaunchKernel(g->fn_emb, (d + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_em, NULL);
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
        CUdeviceptr kc_L = e->d_kcache + (uint64_t)L * kv_layer_b;
        CUdeviceptr vc_L = e->d_vcache + (uint64_t)L * kv_layer_b;

        for (uint32_t i0 = 0; i0 < T; i0 += 8U) {
            uint32_t B_cur = (T - i0 >= 8U) ? 8U : (T - i0);
            CUdeviceptr xi = e->d_X + (uint64_t)i0 * Q7_D * 4ULL;
            void *a_rn1[4] = { &xi, &p_anorm, &e->d_XN, &d };
            g->cuLaunchKernel(g->fn_rms_b, B_cur, 1, 1, 256, 1, 1, 0, g->st, a_rn1, NULL);
            launch_proj_q80(g, p_qqs, p_qsc, e->d_XN, p_qbias, e->d_Q, d, d, B_cur);
            launch_proj_q80(g, p_kqs, p_ksc, e->d_XN, p_kbias, e->d_K, kv, d, B_cur);
            launch_proj_q80(g, p_vqs, p_vsc, e->d_XN, p_vbias, e->d_V, kv, d, B_cur);
            for (uint32_t b = 0; b < B_cur; b++) {
                uint32_t pos = i0 + b, sl = pos + 1U;
                CUdeviceptr qb = e->d_Q + (uint64_t)b * Q7_D * 4ULL;
                CUdeviceptr kb = e->d_K + (uint64_t)b * Q7_KVDIM * 4ULL;
                CUdeviceptr vb = e->d_V + (uint64_t)b * Q7_KVDIM * 4ULL;
                CUdeviceptr ab = e->d_Att + (uint64_t)b * Q7_D * 4ULL;
                void *a_rp[12] = { &qb, &kb, &vb, &kc_L, &vc_L, &e->d_cos, &e->d_sin, &pos, &pos, &nq, &nkv, &hd };
                g->cuLaunchKernel(g->fn_rope, nq + nkv, 1, 1, hd / 2U, 1, 1, 0, g->st, a_rp, NULL);
                void *a_at[8] = { &qb, &kc_L, &vc_L, &ab, &sl, &nkv, &gqa, &hd };
                g->cuLaunchKernel(g->fn_attn_on, nq, 1, 1, hd, 1, 1, 0, g->st, a_at, NULL);
            }
            launch_proj_q80(g, p_oqs, p_osc, e->d_Att, null_ptr, e->d_Down, d, d, B_cur);
            uint32_t bd = B_cur * d;
            void *a_r1[3] = { &xi, &e->d_Down, &bd };
            g->cuLaunchKernel(g->fn_add, (bd + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_r1, NULL);

            void *a_rn2[4] = { &xi, &p_fnorm, &e->d_XN, &d };
            g->cuLaunchKernel(g->fn_rms_b, B_cur, 1, 1, 256, 1, 1, 0, g->st, a_rn2, NULL);
            launch_proj_q80(g, p_gqs, p_gsc, e->d_XN, null_ptr, e->d_Gate, dff, d, B_cur);
            launch_proj_q80(g, p_uqs, p_usc, e->d_XN, null_ptr, e->d_Up, dff, d, B_cur);
            uint32_t bff = B_cur * dff;
            void *a_sg[3] = { &e->d_Gate, &e->d_Up, &bff };
            g->cuLaunchKernel(g->fn_swiglu, (bff + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_sg, NULL);
            launch_proj_q80(g, p_dqs, p_dsc, e->d_Gate, null_ptr, e->d_Down, d, dff, B_cur);
            void *a_r2[3] = { &xi, &e->d_Down, &bd };
            g->cuLaunchKernel(g->fn_add, (bd + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a_r2, NULL);
        }
    }

    if (want_logits) {
        CUdeviceptr xlast = e->d_X + (uint64_t)(T - 1U) * Q7_D * 4ULL;
        CUdeviceptr p_on = e->d_weights + e->off_outnorm;
        void *a_rnf[4] = { &xlast, &p_on, &e->d_XN, &d };
        g->cuLaunchKernel(g->fn_rms_b, 1, 1, 1, 256, 1, 1, 0, g->st, a_rnf, NULL);
        uint32_t voc = Q7_VOCAB;
        CUdeviceptr p_lm = e->d_weights + e->off_lmhead;
        void *a_lm[5] = { &p_lm, &e->d_XN, &e->d_logits, &voc, &d };
        g->cuLaunchKernel(g->fn_bf16_v4, (voc + 7U) / 8U, 1, 1, 256, 1, 1, 0, g->st, a_lm, NULL);
    }
    g->cuStreamSynchronize(g->st);
    return now_ms() - t0;
}

/* Full-span L2 norm across ALL span_len positions and ALL 28 layers (K+V) */
static double kv_span_l2_norm(GpuCtx *g, Engine *e, uint32_t p_edit, uint32_t span_len) {
    const size_t kv_layer_b = (size_t)Q7_MAX_SEQ * Q7_KVDIM * 2ULL;
    uint16_t kbuf[Q7_KVDIM], vbuf[Q7_KVDIM];
    double s2 = 0.0;
    for (uint32_t s = 0; s < span_len; s++) {
        uint32_t pos = p_edit + s;
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr kp = e->d_kcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * Q7_KVDIM * 2ULL;
            CUdeviceptr vp = e->d_vcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * Q7_KVDIM * 2ULL;
            g->cuMemcpyDtoH(kbuf, kp, Q7_KVDIM * 2ULL);
            g->cuMemcpyDtoH(vbuf, vp, Q7_KVDIM * 2ULL);
            for (uint32_t j = 0; j < Q7_KVDIM; j++) {
                uint32_t uk = ((uint32_t)kbuf[j]) << 16, uv = ((uint32_t)vbuf[j]) << 16;
                float fk = 0.0f, fv = 0.0f;
                memcpy(&fk, &uk, 4); memcpy(&fv, &uv, 4);
                s2 += (double)fk * (double)fk + (double)fv * (double)fv;
            }
        }
    }
    return sqrt(s2);
}

/* Causal Layer-14 P44 catalytic carrier: writes recovered KV bytes BACK into d_kcache/d_vcache!
 * corrupt_mode:
 *   0 = clean bit-exact write-back
 *   1 = Layer-14-ONLY localized knockout (zeroes ONLY Layer 14 K+V = 2,048 B/pos)
 *   2 = All-28-layer recovered-slice knockout (zeroes entire d_kv_out = 57,344 B/pos)
 *   3 = Matched-byte neutral-position knockout (writes clean slice to pos, zeroes 57,344 B at neutral_pos)
 */
static int kv_roundtrip_pos(GpuCtx *g, Engine *e, uint32_t pos, uint32_t omit_uncompute, int corrupt_mode, uint32_t neutral_pos, int *bit_exact) {
    const size_t kv_layer_b = (size_t)Q7_MAX_SEQ * Q7_KVDIM * 2ULL;
    const size_t row_b = (size_t)Q7_KVDIM * 2ULL;
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr kp = e->d_kcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * row_b;
        CUdeviceptr vp = e->d_vcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * row_b;
        g->cuMemcpyDtoD(e->d_kv_in + (uint64_t)L * row_b * 2ULL, kp, row_b);
        g->cuMemcpyDtoD(e->d_kv_in + (uint64_t)L * row_b * 2ULL + row_b, vp, row_b);
    }
    g->cuStreamSynchronize(NULL);
    CUdeviceptr bank = mlp_bank(e, 14U);
    uint32_t n = KV_POS_U32;
    void *a[5] = { &bank, &e->d_kv_in, &e->d_kv_out, &n, &omit_uncompute };
    g->cuLaunchKernel(g->fn_kv_cat, (n + 255U) / 256U, 1, 1, 256, 1, 1, 0, g->st, a, NULL);
    g->cuStreamSynchronize(g->st);

    uint32_t *hi = (uint32_t *)malloc((size_t)n * 4ULL);
    uint32_t *ho = (uint32_t *)malloc((size_t)n * 4ULL);
    g->cuMemcpyDtoH(hi, e->d_kv_in, (size_t)n * 4ULL);
    g->cuMemcpyDtoH(ho, e->d_kv_out, (size_t)n * 4ULL);
    int eq = (memcmp(hi, ho, (size_t)n * 4ULL) == 0);
    free(hi); free(ho);
    if (bit_exact) *bit_exact = eq;
    if (!eq && !omit_uncompute) return -1;

    if (corrupt_mode == 1) {
        /* Localized Layer-14-ONLY knockout: 2,048 bytes per token (10,240 B across 5 tokens) */
        g->cuMemsetD8(e->d_kv_out + (uint64_t)14U * row_b * 2ULL, 0, row_b * 2ULL);
    } else if (corrupt_mode == 2) {
        /* All-28-layer recovered-slice knockout: 57,344 bytes per token */
        g->cuMemsetD8(e->d_kv_out, 0, (size_t)n * 4ULL);
    }
    for (uint32_t L = 0; L < Q7_LAYERS; L++) {
        CUdeviceptr kp = e->d_kcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * row_b;
        CUdeviceptr vp = e->d_vcache + (uint64_t)L * kv_layer_b + (uint64_t)pos * row_b;
        g->cuMemcpyDtoD(kp, e->d_kv_out + (uint64_t)L * row_b * 2ULL, row_b);
        g->cuMemcpyDtoD(vp, e->d_kv_out + (uint64_t)L * row_b * 2ULL + row_b, row_b);
    }
    if (corrupt_mode == 3 && neutral_pos < e->prefix_T) {
        /* Matched-byte neutral-position knockout: zero same 57,344 B at neutral log position */
        for (uint32_t L = 0; L < Q7_LAYERS; L++) {
            CUdeviceptr kp = e->d_kcache + (uint64_t)L * kv_layer_b + (uint64_t)neutral_pos * row_b;
            CUdeviceptr vp = e->d_vcache + (uint64_t)L * kv_layer_b + (uint64_t)neutral_pos * row_b;
            g->cuMemsetD8(kp, 0, row_b);
            g->cuMemsetD8(vp, 0, row_b);
        }
    }
    g->cuStreamSynchronize(NULL);
    g->cuStreamSynchronize(g->st);
    return 0;
}

static uint32_t parse_csv_str(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U;
    const char *p = s;
    while (*p && n < cap) {
        char *endp = NULL;
        unsigned long v = strtoul(p, &endp, 10);
        if (endp == p) break;
        out[n++] = (uint32_t)v;
        if (*endp == ',') p = endp + 1;
        else break;
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 4 || strcmp(argv[1], "--serve") != 0) {
        fprintf(stderr, "Usage: %s --serve <packed.bin> <meta.json>\n", argv[0]);
        return 2;
    }
    GpuCtx g; if (gpu_init(&g) != 0) return 1;
    Engine e; if (engine_load(&g, &e, argv[2], argv[3]) != 0) return 1;

    uint64_t mk0 = merkle_hash_buf(&g, &e, e.d_weights, e.weights_bytes);
    char sha0[65], sha1[65]; layer14_sha(&g, &e, sha0);
    size_t kv_full_b = (size_t)Q7_LAYERS * Q7_MAX_SEQ * Q7_KVDIM * 2ULL;

    printf("{\"ready\":true,\"gpu\":\"%s\",\"merkle_pre\":\"%016" PRIx64 "\",\"layer14_sha256\":\"%s\"}\n",
           g.dev_name, mk0, sha0);
    fflush(stdout);

    static char line[65536];
    uint32_t toks[Q7_MAX_SEQ];
    while (fgets(line, (int)sizeof(line), stdin) != NULL) {
        size_t ll = strlen(line);
        while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
        if (ll == 0) continue;

        if (strncmp(line, "PREFILL_COMMIT ", 15) == 0) {
            uint32_t T = parse_csv_str(line + 15, toks, Q7_MAX_SEQ);
            if (T == 0U || T + 96U > Q7_MAX_SEQ) { printf("{\"ok\":false,\"err\":\"bad_T\"}\n"); fflush(stdout); continue; }
            g.cuMemsetD8(e.d_kcache, 0, kv_full_b); g.cuMemsetD8(e.d_vcache, 0, kv_full_b);
            double ms = prefill_28layer_batched(&g, &e, toks, T, 0);
            g.cuMemcpyDtoD(e.d_kcache_v0, e.d_kcache, kv_full_b);
            g.cuMemcpyDtoD(e.d_vcache_v0, e.d_vcache, kv_full_b);
            g.cuStreamSynchronize(g.st);
            e.prefix_T = T;
            e.state_ver = 0U;
            uint64_t kvh = kv_prefix_digest(&g, &e);
            printf("{\"ok\":true,\"T\":%u,\"state_ver\":%u,\"kv_digest\":\"%016" PRIx64 "\",\"prefill_ms\":%.2f}\n",
                   T, e.state_ver, kvh, ms);
            fflush(stdout);
        } else if (strcmp(line, "RESTORE_V0") == 0) {
            /* Synchronize legacy default stream 0 (used by cuMemcpyDtoD) before and after copy! */
            g.cuStreamSynchronize(g.st);
            g.cuStreamSynchronize(NULL);
            double t0 = now_ms();
            g.cuMemcpyDtoD(e.d_kcache, e.d_kcache_v0, kv_full_b);
            g.cuMemcpyDtoD(e.d_vcache, e.d_vcache_v0, kv_full_b);
            g.cuStreamSynchronize(NULL);
            double restore_ms = now_ms() - t0;
            e.state_ver = 0U;
            uint64_t kvh = kv_prefix_digest(&g, &e);
            printf("{\"ok\":true,\"state_ver\":0,\"kv_digest\":\"%016" PRIx64 "\",\"restore_ms\":%.3f}\n", kvh, restore_ms);
            fflush(stdout);
        } else if (strncmp(line, "COMMIT_EDIT ", 12) == 0) {
            /* COMMIT_EDIT <mode> <p_edit> <span_len> <corrupt_mode> <span_toks_csv>
             * Mutates LIVE d_kcache/d_vcache IN-PLACE (zero backup restore!), advancing state_ver! */
            char mode[32]; uint32_t p_edit = 0U, span_len = 0U; int corrupt_mode = 0; int cons = 0;
            char *p = line + 12;
            char *sp = strchr(p, ' '); if (!sp) { printf("{\"ok\":false}\n"); fflush(stdout); continue; }
            size_t ml = (size_t)(sp - p); if (ml >= sizeof(mode)) ml = sizeof(mode) - 1U;
            memcpy(mode, p, ml); mode[ml] = '\0';
            if (sscanf(sp + 1, "%u %u %d %n", &p_edit, &span_len, &corrupt_mode, &cons) < 3) {
                printf("{\"ok\":false,\"err\":\"bad_args\"}\n"); fflush(stdout); continue;
            }
            uint32_t n_sp = parse_csv_str(sp + 1 + cons, toks, 64U);
            if (n_sp != span_len || p_edit + span_len > e.prefix_T) {
                printf("{\"ok\":false,\"err\":\"bad_span\"}\n"); fflush(stdout); continue;
            }
            int use_cat = (strcmp(mode, "cat_sel") == 0);
            uint32_t neutral_base = (e.prefix_T > 32U) ? (e.prefix_T - 20U) : 0U;
            g.cuStreamSynchronize(g.st);
            double t0 = now_ms(), cat_tx_ms = 0.0;
            int rt_exact = 1;
            for (uint32_t s = 0; s < span_len; s++) {
                uint32_t pos = p_edit + s;
                qwen7_step_token(&g, &e, toks[s], pos, pos + 1U, 0);
                if (use_cat) {
                    g.cuStreamSynchronize(g.st);
                    double tx0 = now_ms(); int ex = 0;
                    if (kv_roundtrip_pos(&g, &e, pos, 0U, corrupt_mode, neutral_base + s, &ex) != 0 || !ex) rt_exact = 0;
                    cat_tx_ms += (now_ms() - tx0);
                }
            }
            g.cuStreamSynchronize(g.st);
            double edit_ms = now_ms() - t0;
            e.state_ver += 1U;
            double l2_span = kv_span_l2_norm(&g, &e, p_edit, span_len);
            uint64_t kvh = kv_prefix_digest(&g, &e);
            printf("{\"ok\":true,\"mode\":\"%s\",\"state_ver\":%u,\"kv_digest\":\"%016" PRIx64 "\","
                   "\"edit_ms\":%.2f,\"cat_tx_ms\":%.3f,\"rt_exact\":%s,\"kv_span_l2\":%.4f}\n",
                   mode, e.state_ver, kvh, edit_ms, cat_tx_ms, rt_exact ? "true" : "false", l2_span);
            fflush(stdout);
        } else if (strncmp(line, "QUERY_LIVE ", 11) == 0) {
            /* QUERY_LIVE <suffix_csv> <id0> <id1> <n_gen> <cmp_ord>
             * Reads DIRECTLY off the CURRENT committed live KV state [0..prefix_T-1] without backup restore! */
            char *csv = line + 11;
            char *sp = strchr(csv, ' '); if (!sp) { printf("{\"ok\":false}\n"); fflush(stdout); continue; }
            *sp = '\0';
            uint32_t id0 = 0U, id1 = 0U, n_gen = 1U; int cmp_ord = 0;
            if (sscanf(sp + 1, "%u %u %u %d", &id0, &id1, &n_gen, &cmp_ord) != 4 || n_gen == 0U || n_gen > 8U) {
                printf("{\"ok\":false}\n"); fflush(stdout); continue;
            }
            uint32_t S = parse_csv_str(csv, toks, 256U);
            g.cuStreamSynchronize(g.st);
            double t0 = now_ms();
            for (uint32_t s = 0; s < S; s++) {
                uint32_t pos = e.prefix_T + s;
                qwen7_step_token(&g, &e, toks[s], pos, pos + 1U, (s + 1U == S));
            }
            g.cuStreamSynchronize(g.st);
            double ms = now_ms() - t0;
            g.cuMemcpyDtoH(e.h_logits_cur, e.d_logits, Q7_VOCAB * 4ULL);
            double cos_ord = cmp_ord ? cos_sim_f32(e.h_logits_ord, e.h_logits_cur, Q7_VOCAB) : 1.0;
            double l0 = (double)e.h_logits_cur[id0], l1 = (double)e.h_logits_cur[id1];
            double p0 = 1.0 / (1.0 + exp(l1 - l0)), p1 = 1.0 - p0;
            uint32_t gen[8]; gen[0] = argmax_f32(e.h_logits_cur, Q7_VOCAB);
            for (uint32_t k = 1; k < n_gen; k++) {
                uint32_t pos = e.prefix_T + S + k - 1U;
                qwen7_step_token(&g, &e, gen[k - 1], pos, pos + 1U, 1);
                g.cuStreamSynchronize(g.st);
                g.cuMemcpyDtoH(e.h_logits_cur, e.d_logits, Q7_VOCAB * 4ULL);
                gen[k] = argmax_f32(e.h_logits_cur, Q7_VOCAB);
            }
            uint64_t kvh = kv_prefix_digest(&g, &e);
            printf("{\"ok\":true,\"state_ver\":%u,\"kv_digest\":\"%016" PRIx64 "\",\"ms\":%.2f,"
                   "\"cos_vs_ord\":%.6f,\"logit0\":%.5f,\"logit1\":%.5f,\"p0\":%.6f,\"p1\":%.6f,\"gen\":[",
                   e.state_ver, kvh, ms, cos_ord, l0, l1, p0, p1);
            for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", gen[k]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "ORD_FULL ", 9) == 0) {
            /* ORD_FULL <id0> <id1> <n_gen> <save_ref> <full_csv> */
            uint32_t id0 = 0U, id1 = 0U, n_gen = 1U; int save_ref = 0, cons = 0;
            if (sscanf(line + 9, "%u %u %u %d %n", &id0, &id1, &n_gen, &save_ref, &cons) < 4) {
                printf("{\"ok\":false}\n"); fflush(stdout); continue;
            }
            uint32_t T = parse_csv_str(line + 9 + cons, toks, Q7_MAX_SEQ);
            g.cuMemsetD8(e.d_kcache, 0, kv_full_b); g.cuMemsetD8(e.d_vcache, 0, kv_full_b);
            double ms = prefill_28layer_batched(&g, &e, toks, T, 1);
            g.cuMemcpyDtoH(e.h_logits_cur, e.d_logits, Q7_VOCAB * 4ULL);
            if (save_ref) memcpy(e.h_logits_ord, e.h_logits_cur, Q7_VOCAB * 4ULL);
            uint32_t gen[8]; gen[0] = argmax_f32(e.h_logits_cur, Q7_VOCAB);
            for (uint32_t k = 1; k < n_gen; k++) {
                uint32_t pos = T + k - 1U;
                qwen7_step_token(&g, &e, gen[k - 1], pos, pos + 1U, 1);
                g.cuStreamSynchronize(g.st);
                g.cuMemcpyDtoH(e.h_logits_cur, e.d_logits, Q7_VOCAB * 4ULL);
                gen[k] = argmax_f32(e.h_logits_cur, Q7_VOCAB);
            }
            printf("{\"ok\":true,\"T\":%u,\"ms\":%.2f,\"gen\":[", T, ms);
            for (uint32_t k = 0; k < n_gen; k++) printf("%s%u", k ? "," : "", gen[k]);
            printf("]}\n");
            fflush(stdout);
        } else if (strcmp(line, "VERIFY_QUIT") == 0) {
            uint64_t mk1 = merkle_hash_buf(&g, &e, e.d_weights, e.weights_bytes);
            layer14_sha(&g, &e, sha1);
            int weights_exact = (mk0 == mk1 && strcmp(sha0, sha1) == 0);
            uint8_t *h_bak = (uint8_t *)malloc((size_t)KV_POS_U32 * 8ULL);
            g.cuMemcpyDtoH(h_bak, mlp_bank(&e, 14U), (size_t)KV_POS_U32 * 8ULL);
            int ex_k = 0; kv_roundtrip_pos(&g, &e, 0U, 1U, 0, 0U, &ex_k);
            int kill_caught = (merkle_hash_buf(&g, &e, e.d_weights, e.weights_bytes) != mk0);
            g.cuMemcpyHtoD(mlp_bank(&e, 14U), h_bak, (size_t)KV_POS_U32 * 8ULL);
            free(h_bak);
            printf("{\"ok\":true,\"weights_bit_exact\":%s,\"kill_caught\":%s,"
                   "\"merkle_pre\":\"%016" PRIx64 "\",\"layer14_sha256\":\"%s\"}\n",
                   weights_exact ? "true" : "false", kill_caught ? "true" : "false", mk0, sha0);
            fflush(stdout);
            return (weights_exact && kill_caught) ? 0 : 1;
        } else {
            printf("{\"ok\":false,\"err\":\"unknown_cmd\"}\n");
            fflush(stdout);
        }
    }
    return 0;
}
