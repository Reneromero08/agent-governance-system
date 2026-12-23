/*
 * wall2_coupled_gpu_v67.c - Zero-AVX C11 OpenMP + RTX 3060 PTX 7.0 Microscope for Wall-2
 * 3rd Unrestricted Core Family: `coupled_2tape_nonoblivious` (Axis-15b).
 *
 * Matches immutable `core_wall2_harness.oracle_coupled_2tape_nonoblivious` bit-for-bit on BOTH
 * CPU OpenMP and NVIDIA RTX 3060 inline PTX 7.0 (zero nvcc, zero AVX/AVX2/BMI1/BMI2).
 */
#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint8_t  mul[120 * 120];
    uint8_t  nlL[120];
    uint8_t  nlR[120];
    uint32_t id_elem;
    uint32_t gL0, gL1;
    uint32_t gR0, gR1;
} w2c_s5_table_t;

static double _now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void _sleep_us(uint32_t us) {
    if (us == 0u) return;
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000u);
    req.tv_nsec = (long)(us % 1000000u) * 1000L;
    nanosleep(&req, NULL);
}

/* =========================================================================
 * 1. Exact CPU OpenMP Reference (Bit-for-Bit Identical to core_wall2_harness)
 * ========================================================================= */

int w2c_cpu_coupled_2tape_batch(
    const w2c_s5_table_t *tbl,
    const uint32_t *init_t0,
    const uint32_t *init_t1,
    uint32_t n_cases,
    uint32_t width_w,
    uint32_t steps,
    uint32_t *final_t0_out,
    uint32_t *final_t1_out,
    uint8_t  *final_q_out,
    uint8_t  *final_h0_out,
    uint8_t  *final_h1_out,
    uint32_t *reversals_out,
    int n_threads
) {
    if (!tbl || !init_t0 || !init_t1 || !final_t0_out || !final_t1_out || !final_q_out) return -1;
    if (width_w < 2u || width_w > 32u) return -2;
    if (n_threads < 1) n_threads = 1;

    const uint8_t *mul = tbl->mul;
    const uint8_t *nlL = tbl->nlL;
    const uint8_t *nlR = tbl->nlR;
    const uint32_t id_e = tbl->id_elem;
    const uint32_t gL0 = tbl->gL0, gL1 = tbl->gL1;
    const uint32_t gR0 = tbl->gR0, gR1 = tbl->gR1;
    const uint32_t half_w = (width_w / 2u >= 2u) ? (width_w / 2u) : 2u;

    uint32_t idx;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (idx = 0; idx < n_cases; ++idx) {
        uint32_t t0 = init_t0[idx];
        uint32_t t1 = init_t1[idx];
        int32_t h0 = 0;
        int32_t h1 = (int32_t)(width_w - 1u);
        int32_t d0 = 1;
        int32_t d1 = -1;
        uint32_t q = id_e;
        uint32_t rev = 0u;

        for (uint32_t s = 0u; s < steps; ++s) {
            uint32_t b0 = (t0 >> (uint32_t)h0) & 1u;
            uint32_t b1 = (t1 >> (uint32_t)h1) & 1u;

            uint32_t inp0 = b0 ^ b1;
            uint32_t q1 = (uint32_t)mul[q * 120u + (inp0 ? gL1 : gL0)];
            uint32_t w0 = inp0 ^ (uint32_t)nlL[q1];

            uint32_t inp1 = b1 ^ w0;
            uint32_t q2 = (uint32_t)mul[q1 * 120u + (inp1 ? gR1 : gR0)];
            uint32_t w1 = inp1 ^ (uint32_t)nlR[q2];

            t0 = (t0 & ~(1u << (uint32_t)h0)) | (w0 << (uint32_t)h0);
            t1 = (t1 & ~(1u << (uint32_t)h1)) | (w1 << (uint32_t)h1);
            q = q2;

            uint32_t rem = s % half_w;
            if ((q & 7u) == 3u && rem == 0u) {
                d0 = -d0;
                rev += 1u;
            }
            if (((q >> 2u) & 7u) == 5u && rem == 1u) {
                d1 = -d1;
                rev += 1u;
            }

            int32_t mv0 = ((w0 ^ (q & 1u) ^ 1u) != 0u) ? d0 : 0;
            int32_t mv1 = ((w1 ^ ((q >> 1u) & 1u) ^ 1u) != 0u) ? d1 : 0;

            int32_t nh0 = h0 + mv0;
            if (nh0 < 0 || nh0 >= (int32_t)width_w) {
                d0 = -d0;
                rev += 1u;
                nh0 = h0 + d0;
                if (nh0 < 0) nh0 = 0;
                if (nh0 >= (int32_t)width_w) nh0 = (int32_t)(width_w - 1u);
            }
            int32_t nh1 = h1 + mv1;
            if (nh1 < 0 || nh1 >= (int32_t)width_w) {
                d1 = -d1;
                rev += 1u;
                nh1 = h1 + d1;
                if (nh1 < 0) nh1 = 0;
                if (nh1 >= (int32_t)width_w) nh1 = (int32_t)(width_w - 1u);
            }
            h0 = nh0;
            h1 = nh1;
        }
        final_t0_out[idx] = t0;
        final_t1_out[idx] = t1;
        final_q_out[idx] = (uint8_t)q;
        if (final_h0_out) final_h0_out[idx] = (uint8_t)h0;
        if (final_h1_out) final_h1_out[idx] = (uint8_t)h1;
        if (reversals_out) reversals_out[idx] = rev;
    }
    return 0;
}

/* =========================================================================
 * 2. Native CUDA Driver API (libcuda.so.1) + Inline PTX 7.0 Kernel (Zero nvcc)
 * ========================================================================= */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **
);

static const char *W2C_PTX_SRC =
".version 7.0\n"
".target sm_75\n"
".address_size 64\n"
"\n"
".visible .entry w2c_ptx_coupled_2tape(\n"
"    .param .u64 p_mul,\n"
"    .param .u64 p_nlL,\n"
"    .param .u64 p_nlR,\n"
"    .param .u64 p_in0,\n"
"    .param .u64 p_in1,\n"
"    .param .u64 p_out0,\n"
"    .param .u64 p_out1,\n"
"    .param .u64 p_fq,\n"
"    .param .u64 p_fh0,\n"
"    .param .u64 p_fh1,\n"
"    .param .u64 p_rev,\n"
"    .param .u32 p_n,\n"
"    .param .u32 p_w,\n"
"    .param .u32 p_steps,\n"
"    .param .u32 p_halfw,\n"
"    .param .u32 p_id,\n"
"    .param .u32 p_gL0,\n"
"    .param .u32 p_gL1,\n"
"    .param .u32 p_gR0,\n"
"    .param .u32 p_gR1\n"
")\n"
"{\n"
"    .reg .pred %p<16>;\n"
"    .reg .u32  %r<36>;\n"
"    .reg .s32  %rs<12>;\n"
"    .reg .u64  %rd<20>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x;\n"
"    mov.u32 %r1, %ntid.x;\n"
"    mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_n];\n"
"    setp.ge.u32 %p0, %r3, %r4;\n"
"    @%p0 bra DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_mul];\n"
"    ld.param.u64 %rd1, [p_nlL];\n"
"    ld.param.u64 %rd2, [p_nlR];\n"
"    ld.param.u64 %rd3, [p_in0];\n"
"    ld.param.u64 %rd4, [p_in1];\n"
"    ld.param.u64 %rd5, [p_out0];\n"
"    ld.param.u64 %rd6, [p_out1];\n"
"    ld.param.u64 %rd7, [p_fq];\n"
"    ld.param.u64 %rd8, [p_fh0];\n"
"    ld.param.u64 %rd9, [p_fh1];\n"
"    ld.param.u64 %rd10, [p_rev];\n"
"\n"
"    ld.param.u32 %r5, [p_w];\n"
"    ld.param.u32 %r6, [p_steps];\n"
"    ld.param.u32 %r7, [p_halfw];\n"
"    ld.param.u32 %r8, [p_id];\n"
"    ld.param.u32 %r9, [p_gL0];\n"
"    ld.param.u32 %r10, [p_gL1];\n"
"    ld.param.u32 %r11, [p_gR0];\n"
"    ld.param.u32 %r12, [p_gR1];\n"
"\n"
"    cvt.u64.u32 %rd11, %r3;\n"       /* idx64 */
"    shl.b64 %rd12, %rd11, 2;\n"      /* idx64 * 4 */
"    add.u64 %rd13, %rd3, %rd12;\n"
"    ld.global.u32 %r13, [%rd13];\n"  /* %r13 = t0 */
"    add.u64 %rd13, %rd4, %rd12;\n"
"    ld.global.u32 %r14, [%rd13];\n"  /* %r14 = t1 */
"\n"
"    mov.s32 %rs0, 0;\n"              /* h0 = 0 */
"    sub.u32 %r15, %r5, 1;\n"
"    mov.s32 %rs1, %r15;\n"           /* h1 = w - 1 */
"    mov.s32 %rs2, 1;\n"              /* d0 = +1 */
"    mov.s32 %rs3, -1;\n"             /* d1 = -1 */
"    mov.s32 %rs4, %r5;\n"            /* w signed */
"    mov.s32 %rs5, %r15;\n"           /* w-1 signed */
"    mov.u32 %r16, %r8;\n"            /* q = id_elem */
"    mov.u32 %r17, 0;\n"              /* rev = 0 */
"    mov.u32 %r18, 0;\n"              /* step s = 0 */
"\n"
"LOOP:\n"
"    setp.ge.u32 %p1, %r18, %r6;\n"
"    @%p1 bra STORE;\n"
"\n"
"    /* b0 = (t0 >> h0) & 1; b1 = (t1 >> h1) & 1 */\n"
"    mov.u32 %r19, %rs0;\n"
"    mov.u32 %r20, %rs1;\n"
"    shr.u32 %r21, %r13, %r19;\n"
"    and.b32 %r21, %r21, 1;\n"        /* b0 */
"    shr.u32 %r22, %r14, %r20;\n"
"    and.b32 %r22, %r22, 1;\n"        /* b1 */
"\n"
"    /* inp0 = b0 ^ b1; q1 = mul[q*120 + gL]; w0 = inp0 ^ nlL[q1] */\n"
"    xor.b32 %r23, %r21, %r22;\n"
"    setp.ne.u32 %p2, %r23, 0;\n"
"    selp.u32 %r24, %r10, %r9, %p2;\n"
"    mad.lo.u32 %r25, %r16, 120, %r24;\n"
"    cvt.u64.u32 %rd14, %r25;\n"
"    add.u64 %rd14, %rd0, %rd14;\n"
"    ld.global.u8 %r26, [%rd14];\n"    /* q1 */
"    cvt.u64.u32 %rd15, %r26;\n"
"    add.u64 %rd15, %rd1, %rd15;\n"
"    ld.global.u8 %r27, [%rd15];\n"    /* nlL[q1] */
"    xor.b32 %r27, %r23, %r27;\n"      /* w0 */
"\n"
"    /* inp1 = b1 ^ w0; q2 = mul[q1*120 + gR]; w1 = inp1 ^ nlR[q2] */\n"
"    xor.b32 %r28, %r22, %r27;\n"
"    setp.ne.u32 %p3, %r28, 0;\n"
"    selp.u32 %r24, %r12, %r11, %p3;\n"
"    mad.lo.u32 %r25, %r26, 120, %r24;\n"
"    cvt.u64.u32 %rd14, %r25;\n"
"    add.u64 %rd14, %rd0, %rd14;\n"
"    ld.global.u8 %r16, [%rd14];\n"    /* q = q2 */
"    cvt.u64.u32 %rd15, %r16;\n"
"    add.u64 %rd15, %rd2, %rd15;\n"
"    ld.global.u8 %r29, [%rd15];\n"    /* nlR[q2] */
"    xor.b32 %r29, %r28, %r29;\n"      /* w1 */
"\n"
"    /* Write w0 -> t0[h0], w1 -> t1[h1] */\n"
"    mov.u32 %r30, 1;\n"
"    shl.b32 %r31, %r30, %r19;\n"
"    not.b32 %r31, %r31;\n"
"    and.b32 %r13, %r13, %r31;\n"
"    shl.b32 %r32, %r27, %r19;\n"
"    or.b32  %r13, %r13, %r32;\n"
"\n"
"    shl.b32 %r31, %r30, %r20;\n"
"    not.b32 %r31, %r31;\n"
"    and.b32 %r14, %r14, %r31;\n"
"    shl.b32 %r32, %r29, %r20;\n"
"    or.b32  %r14, %r14, %r32;\n"
"\n"
"    /* rem = s % half_w */\n"
"    rem.u32 %r33, %r18, %r7;\n"
"    and.b32 %r34, %r16, 7;\n"
"    setp.eq.u32 %p4, %r34, 3;\n"
"    setp.eq.u32 %p5, %r33, 0;\n"
"    and.pred %p4, %p4, %p5;\n"
"    @!%p4 bra CHK_D1;\n"
"    neg.s32 %rs2, %rs2;\n"
"    add.u32 %r17, %r17, 1;\n"
"CHK_D1:\n"
"    shr.u32 %r34, %r16, 2;\n"
"    and.b32 %r34, %r34, 7;\n"
"    setp.eq.u32 %p6, %r34, 5;\n"
"    setp.eq.u32 %p7, %r33, 1;\n"
"    and.pred %p6, %p6, %p7;\n"
"    @!%p6 bra MOVE_H0;\n"
"    neg.s32 %rs3, %rs3;\n"
"    add.u32 %r17, %r17, 1;\n"
"\n"
"MOVE_H0:\n"
"    and.b32 %r35, %r16, 1;\n"
"    xor.b32 %r35, %r27, %r35;\n"
"    xor.b32 %r35, %r35, 1;\n"
"    setp.ne.u32 %p8, %r35, 0;\n"
"    selp.s32 %rs6, %rs2, 0, %p8;\n"
"    add.s32 %rs7, %rs0, %rs6;\n"      /* nh0 */
"    setp.lt.s32 %p9, %rs7, 0;\n"
"    setp.ge.s32 %p10, %rs7, %rs4;\n"
"    or.pred %p9, %p9, %p10;\n"
"    @!%p9 bra SET_H0;\n"
"    neg.s32 %rs2, %rs2;\n"
"    add.u32 %r17, %r17, 1;\n"
"    add.s32 %rs7, %rs0, %rs2;\n"
"    max.s32 %rs7, %rs7, 0;\n"
"    min.s32 %rs7, %rs7, %rs5;\n"
"SET_H0:\n"
"    mov.s32 %rs0, %rs7;\n"
"\n"
"MOVE_H1:\n"
"    shr.u32 %r35, %r16, 1;\n"
"    and.b32 %r35, %r35, 1;\n"
"    xor.b32 %r35, %r29, %r35;\n"
"    xor.b32 %r35, %r35, 1;\n"
"    setp.ne.u32 %p11, %r35, 0;\n"
"    selp.s32 %rs8, %rs3, 0, %p11;\n"
"    add.s32 %rs9, %rs1, %rs8;\n"      /* nh1 */
"    setp.lt.s32 %p12, %rs9, 0;\n"
"    setp.ge.s32 %p13, %rs9, %rs4;\n"
"    or.pred %p12, %p12, %p13;\n"
"    @!%p12 bra SET_H1;\n"
"    neg.s32 %rs3, %rs3;\n"
"    add.u32 %r17, %r17, 1;\n"
"    add.s32 %rs9, %rs1, %rs3;\n"
"    max.s32 %rs9, %rs9, 0;\n"
"    min.s32 %rs9, %rs9, %rs5;\n"
"SET_H1:\n"
"    mov.s32 %rs1, %rs9;\n"
"\n"
"    add.u32 %r18, %r18, 1;\n"
"    bra LOOP;\n"
"\n"
"STORE:\n"
"    add.u64 %rd16, %rd5, %rd12;\n"
"    st.global.u32 [%rd16], %r13;\n"
"    add.u64 %rd16, %rd6, %rd12;\n"
"    st.global.u32 [%rd16], %r14;\n"
"    add.u64 %rd16, %rd7, %rd11;\n"
"    st.global.u8  [%rd16], %r16;\n"
"    mov.u32 %r19, %rs0;\n"
"    add.u64 %rd16, %rd8, %rd11;\n"
"    st.global.u8  [%rd16], %r19;\n"
"    mov.u32 %r20, %rs1;\n"
"    add.u64 %rd16, %rd9, %rd11;\n"
"    st.global.u8  [%rd16], %r20;\n"
"    add.u64 %rd16, %rd10, %rd12;\n"
"    st.global.u32 [%rd16], %r17;\n"
"DONE:\n"
"    ret;\n"
"}\n";

typedef struct {
    int ready;
    void *dl;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_c2;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuCtxSynchronize cuCtxSynchronize;
    fn_cuMemAlloc cuMemAlloc;
    fn_cuMemFree cuMemFree;
    fn_cuMemcpyHtoD cuMemcpyHtoD;
    fn_cuMemcpyDtoH cuMemcpyDtoH;
    fn_cuLaunchKernel cuLaunchKernel;
} w2c_cuda_state_t;

static w2c_cuda_state_t G_W2C_CU = {0};

static int _w2c_init_cuda(void) {
    if (G_W2C_CU.ready > 0) {
        G_W2C_CU.cuCtxSetCurrent(G_W2C_CU.ctx);
        return 0;
    }
    if (G_W2C_CU.ready < 0) return -1;

    void *dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) { G_W2C_CU.ready = -1; return -1; }

    fn_cuInit p_init = (fn_cuInit)dlsym(dl, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)dlsym(dl, "cuDeviceGet");
    fn_cuCtxCreate p_ccre = (fn_cuCtxCreate)dlsym(dl, "cuCtxCreate_v2");
    fn_cuModuleLoadData p_mld = (fn_cuModuleLoadData)dlsym(dl, "cuModuleLoadData");
    fn_cuModuleGetFunction p_mgf = (fn_cuModuleGetFunction)dlsym(dl, "cuModuleGetFunction");

    G_W2C_CU.cuCtxSetCurrent = (fn_cuCtxSetCurrent)dlsym(dl, "cuCtxSetCurrent");
    G_W2C_CU.cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(dl, "cuCtxSynchronize");
    G_W2C_CU.cuMemAlloc = (fn_cuMemAlloc)dlsym(dl, "cuMemAlloc_v2");
    G_W2C_CU.cuMemFree = (fn_cuMemFree)dlsym(dl, "cuMemFree_v2");
    G_W2C_CU.cuMemcpyHtoD = (fn_cuMemcpyHtoD)dlsym(dl, "cuMemcpyHtoD_v2");
    G_W2C_CU.cuMemcpyDtoH = (fn_cuMemcpyDtoH)dlsym(dl, "cuMemcpyDtoH_v2");
    G_W2C_CU.cuLaunchKernel = (fn_cuLaunchKernel)dlsym(dl, "cuLaunchKernel");

    if (!p_init || !p_dget || !p_ccre || !p_mld || !p_mgf || !G_W2C_CU.cuLaunchKernel) {
        G_W2C_CU.ready = -1; return -1;
    }
    CUdevice dev = 0;
    if (p_init(0) != 0 || p_dget(&dev, 0) != 0 || p_ccre(&G_W2C_CU.ctx, 0, dev) != 0) {
        G_W2C_CU.ready = -1; return -1;
    }
    if (p_mld(&G_W2C_CU.mod, W2C_PTX_SRC) != 0) {
        G_W2C_CU.ready = -1; return -1;
    }
    if (p_mgf(&G_W2C_CU.fn_c2, G_W2C_CU.mod, "w2c_ptx_coupled_2tape") != 0) {
        G_W2C_CU.ready = -1; return -1;
    }
    G_W2C_CU.dl = dl;
    G_W2C_CU.ready = 1;
    return 0;
}

int w2c_gpu_coupled_2tape_batch(
    const w2c_s5_table_t *tbl,
    const uint32_t *init_t0,
    const uint32_t *init_t1,
    uint32_t n_cases,
    uint32_t width_w,
    uint32_t steps,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    uint32_t *final_t0_out,
    uint32_t *final_t1_out,
    uint8_t  *final_q_out,
    uint8_t  *final_h0_out,
    uint8_t  *final_h1_out,
    uint32_t *reversals_out,
    double   *out_kernel_ms
) {
    if (!tbl || !init_t0 || !init_t1 || !final_t0_out || !final_t1_out || !final_q_out) return -1;
    if (width_w < 2u || width_w > 32u) return -2;
    size_t need_bytes = (size_t)n_cases * 24u + 32768u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need_bytes) return -3;
    if (_w2c_init_cuda() != 0) return -4;

    CUdeviceptr d_mul = 0, d_nlL = 0, d_nlR = 0;
    CUdeviceptr d_in0 = 0, d_in1 = 0, d_out0 = 0, d_out1 = 0;
    CUdeviceptr d_fq = 0, d_fh0 = 0, d_fh1 = 0, d_rev = 0;
    int rc = 0;

    if (G_W2C_CU.cuMemAlloc(&d_mul, 120u * 120u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_nlL, 120u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_nlR, 120u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_in0, (size_t)n_cases * 4u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_in1, (size_t)n_cases * 4u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_out0, (size_t)n_cases * 4u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_out1, (size_t)n_cases * 4u) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_fq, (size_t)n_cases) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_fh0, (size_t)n_cases) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_fh1, (size_t)n_cases) != 0 ||
        G_W2C_CU.cuMemAlloc(&d_rev, (size_t)n_cases * 4u) != 0) {
        rc = -5;
        goto cleanup;
    }

    G_W2C_CU.cuMemcpyHtoD(d_mul, tbl->mul, 120u * 120u);
    G_W2C_CU.cuMemcpyHtoD(d_nlL, tbl->nlL, 120u);
    G_W2C_CU.cuMemcpyHtoD(d_nlR, tbl->nlR, 120u);
    G_W2C_CU.cuMemcpyHtoD(d_in0, init_t0, (size_t)n_cases * 4u);
    G_W2C_CU.cuMemcpyHtoD(d_in1, init_t1, (size_t)n_cases * 4u);

    uint32_t p_n = n_cases, p_w = width_w, p_steps = steps;
    uint32_t p_halfw = (width_w / 2u >= 2u) ? (width_w / 2u) : 2u;
    uint32_t p_id = tbl->id_elem;
    uint32_t p_gL0 = tbl->gL0, p_gL1 = tbl->gL1, p_gR0 = tbl->gR0, p_gR1 = tbl->gR1;

    void *args[20] = {
        &d_mul, &d_nlL, &d_nlR, &d_in0, &d_in1, &d_out0, &d_out1,
        &d_fq, &d_fh0, &d_fh1, &d_rev,
        &p_n, &p_w, &p_steps, &p_halfw, &p_id,
        &p_gL0, &p_gL1, &p_gR0, &p_gR1
    };

    unsigned int block = 256u;
    unsigned int grid = (n_cases + block - 1u) / block;
    double tk0 = _now_ms();
    if (G_W2C_CU.cuLaunchKernel(G_W2C_CU.fn_c2, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_W2C_CU.cuCtxSynchronize() != 0) {
        rc = -6;
        goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (yield_us > 0u) _sleep_us(yield_us);

    G_W2C_CU.cuMemcpyDtoH(final_t0_out, d_out0, (size_t)n_cases * 4u);
    G_W2C_CU.cuMemcpyDtoH(final_t1_out, d_out1, (size_t)n_cases * 4u);
    G_W2C_CU.cuMemcpyDtoH(final_q_out, d_fq, (size_t)n_cases);
    if (final_h0_out) G_W2C_CU.cuMemcpyDtoH(final_h0_out, d_fh0, (size_t)n_cases);
    if (final_h1_out) G_W2C_CU.cuMemcpyDtoH(final_h1_out, d_fh1, (size_t)n_cases);
    if (reversals_out) G_W2C_CU.cuMemcpyDtoH(reversals_out, d_rev, (size_t)n_cases * 4u);

cleanup:
    if (d_rev)  G_W2C_CU.cuMemFree(d_rev);
    if (d_fh1)  G_W2C_CU.cuMemFree(d_fh1);
    if (d_fh0)  G_W2C_CU.cuMemFree(d_fh0);
    if (d_fq)   G_W2C_CU.cuMemFree(d_fq);
    if (d_out1) G_W2C_CU.cuMemFree(d_out1);
    if (d_out0) G_W2C_CU.cuMemFree(d_out0);
    if (d_in1)  G_W2C_CU.cuMemFree(d_in1);
    if (d_in0)  G_W2C_CU.cuMemFree(d_in0);
    if (d_nlR)  G_W2C_CU.cuMemFree(d_nlR);
    if (d_nlL)  G_W2C_CU.cuMemFree(d_nlL);
    if (d_mul)  G_W2C_CU.cuMemFree(d_mul);
    return rc;
}
