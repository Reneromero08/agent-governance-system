/*
 * plugin_wall2_s5_gpu.c - Zero-AVX C11 OpenMP + RTX 3060 PTX 7.0 Wall-2 S_5 & TreeEval Microscope.
 *
 * Points the desktop-safe native CUDA Driver API (libcuda.so.1, zero nvcc, zero PyTorch CUDA)
 * directly at the exact non-abelian S_5 ping-pong and tall-skinny TreeEval physics of
 * `core_wall2_harness.py`:
 *   - Register-resident w-bit (w <= 32) S_5 ping-pong forward AND exact algebraic backward
 *     reversal (`step_lr^-1`, `step_rl^-1`) across 262,144+ trajectories in milliseconds.
 *   - Exact `tall_skinny_treeeval` (`_tree_node_fn` with exact 120x120 S_5 table) batch scanner.
 *   - Identical OpenMP CPU fallback for `--gear eco` and CPU-only hosts (Phenom).
 *   - Compiles with ZERO AVX/AVX2/BMI1/BMI2 instructions.
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/catos_wall2_gpu.h"

#include <dlfcn.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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
 * 1. Exact CPU OpenMP Reference Implementations (Bit-for-Bit Identical to GPU)
 * ========================================================================= */

int w2_cpu_s5_pingpong_batch(
    const w2_s5_table_t *tbl,
    const uint32_t *init_tapes,
    uint32_t n_tapes,
    uint32_t width_w,
    uint32_t t_sweeps,
    int do_reverse,
    uint32_t *final_tapes_out,
    uint8_t *final_q_out,
    uint32_t *restored_tapes_out,
    uint8_t *restored_q_out,
    int n_threads
) {
    if (!tbl || !init_tapes || !final_tapes_out || !final_q_out) return -1;
    if (width_w == 0 || width_w > 32) return -2;
    if (n_threads < 1) n_threads = 1;

    const uint8_t *mul = tbl->mul;
    const uint8_t *nlL = tbl->nlL;
    const uint8_t *nlR = tbl->nlR;
    const uint32_t id_e = tbl->id_elem;
    const uint32_t gL0 = tbl->gL0, gL1 = tbl->gL1;
    const uint32_t gR0 = tbl->gR0, gR1 = tbl->gR1;
    const uint32_t igL0 = tbl->inv_gL0, igL1 = tbl->inv_gL1;
    const uint32_t igR0 = tbl->inv_gR0, igR1 = tbl->inv_gR1;

    uint32_t idx;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (idx = 0; idx < n_tapes; ++idx) {
        uint32_t tape = init_tapes[idx];
        uint32_t q = id_e;
        for (uint32_t r = 0; r < t_sweeps; ++r) {
            if ((r & 1u) == 0u) {
                for (uint32_t c = 0; c < width_w; ++c) {
                    uint32_t bit = (tape >> c) & 1u;
                    uint32_t g = bit ? gL1 : gL0;
                    q = (uint32_t)mul[q * 120u + g];
                    uint32_t nl = (uint32_t)nlL[q];
                    tape ^= (nl << c);
                }
            } else {
                for (uint32_t k = 0; k < width_w; ++k) {
                    uint32_t c = (width_w - 1u) - k;
                    uint32_t bit = (tape >> c) & 1u;
                    uint32_t g = bit ? gR1 : gR0;
                    q = (uint32_t)mul[q * 120u + g];
                    uint32_t nl = (uint32_t)nlR[q];
                    tape ^= (nl << c);
                }
            }
        }
        final_tapes_out[idx] = tape;
        final_q_out[idx] = (uint8_t)q;

        if (do_reverse && restored_tapes_out && restored_q_out) {
            for (uint32_t rr = t_sweeps; rr > 0u; --rr) {
                uint32_t r = rr - 1u;
                if ((r & 1u) == 0u) {
                    /* Inverse of left->right sweep runs right->left */
                    for (uint32_t k = 0; k < width_w; ++k) {
                        uint32_t c = (width_w - 1u) - k;
                        uint32_t nl = (uint32_t)nlL[q];
                        tape ^= (nl << c);
                        uint32_t orig_bit = (tape >> c) & 1u;
                        uint32_t ig = orig_bit ? igL1 : igL0;
                        q = (uint32_t)mul[q * 120u + ig];
                    }
                } else {
                    /* Inverse of right->left sweep runs left->right */
                    for (uint32_t c = 0; c < width_w; ++c) {
                        uint32_t nl = (uint32_t)nlR[q];
                        tape ^= (nl << c);
                        uint32_t orig_bit = (tape >> c) & 1u;
                        uint32_t ig = orig_bit ? igR1 : igR0;
                        q = (uint32_t)mul[q * 120u + ig];
                    }
                }
            }
            restored_tapes_out[idx] = tape;
            restored_q_out[idx] = (uint8_t)q;
        }
    }
    return 0;
}

int w2_cpu_treeeval_batch(
    const w2_s5_table_t *tbl,
    const uint64_t *packed_leaves,
    uint32_t n_instances,
    uint32_t n_leaves,
    uint32_t height_h,
    uint32_t bits_b,
    uint8_t *root_out,
    int n_threads
) {
    if (!tbl || !packed_leaves || !root_out) return -1;
    if (n_leaves == 0 || n_leaves > 16 || bits_b == 0 || bits_b > 4) return -2;
    if (n_threads < 1) n_threads = 1;

    const uint8_t *mul = tbl->mul;
    const uint8_t *nlL = tbl->nlL;
    const uint32_t gL0 = tbl->gL0, gL1 = tbl->gL1;
    const uint32_t mask = (1u << bits_b) - 1u;

    uint32_t idx;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (idx = 0; idx < n_instances; ++idx) {
        uint64_t cur = packed_leaves[idx];
        for (uint32_t lvl = 1; lvl <= height_h; ++lvl) {
            uint64_t nxt = 0ULL;
            for (uint32_t i = 0; i < n_leaves; ++i) {
                uint32_t li = (2u * i) % n_leaves;
                uint32_t ri = (2u * i + 1u) % n_leaves;
                uint32_t lv = (uint32_t)((cur >> (li * bits_b)) & (uint64_t)mask);
                uint32_t rv = (uint32_t)((cur >> (ri * bits_b)) & (uint64_t)mask);
                uint32_t base = (lv * 7u + rv * 13u + lvl * 3u + i) % 120u;
                uint32_t g = (lv & 1u) ? gL1 : gL0;
                uint32_t q = (uint32_t)mul[base * 120u + g];
                uint32_t mix = ((lv ^ (rv << 1u) ^ (q & mask)) + (lv & rv) + (uint32_t)nlL[q]) & mask;
                nxt |= ((uint64_t)mix << (i * bits_b));
            }
            cur = nxt;
        }
        root_out[idx] = (uint8_t)(cur & (uint64_t)mask);
    }
    return 0;
}

/* =========================================================================
 * 2. Minimal CUDA Driver API Loader (Zero nvcc / Zero libcuda.so build dep)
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
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **
);

/* Portable PTX 7.0 kernels bit-for-bit identical to w2_cpu_s5_pingpong_batch & w2_cpu_treeeval_batch */
static const char W2_PTX_SRC[] =
".version 7.0\n"
".target sm_60\n"
".address_size 64\n"
"\n"
".visible .entry w2_ptx_s5_pingpong(\n"
"    .param .u64 p_mul,\n"
"    .param .u64 p_nlL,\n"
"    .param .u64 p_nlR,\n"
"    .param .u64 p_init,\n"
"    .param .u64 p_ftape,\n"
"    .param .u64 p_fq,\n"
"    .param .u64 p_rtape,\n"
"    .param .u64 p_rq,\n"
"    .param .u32 p_n,\n"
"    .param .u32 p_w,\n"
"    .param .u32 p_t,\n"
"    .param .u32 p_dorev,\n"
"    .param .u32 p_id,\n"
"    .param .u32 p_gL0,\n"
"    .param .u32 p_gL1,\n"
"    .param .u32 p_gR0,\n"
"    .param .u32 p_gR1,\n"
"    .param .u32 p_igL0,\n"
"    .param .u32 p_igL1,\n"
"    .param .u32 p_igR0,\n"
"    .param .u32 p_igR1\n"
") {\n"
"    .reg .pred %p<12>;\n"
"    .reg .u32  %r<32>;\n"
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
"    ld.param.u64 %rd3, [p_init];\n"
"    ld.param.u64 %rd4, [p_ftape];\n"
"    ld.param.u64 %rd5, [p_fq];\n"
"    ld.param.u64 %rd6, [p_rtape];\n"
"    ld.param.u64 %rd7, [p_rq];\n"
"\n"
"    ld.param.u32 %r5, [p_w];\n"
"    ld.param.u32 %r6, [p_t];\n"
"    ld.param.u32 %r7, [p_dorev];\n"
"    ld.param.u32 %r8, [p_id];\n"
"    ld.param.u32 %r9, [p_gL0];\n"
"    ld.param.u32 %r10, [p_gL1];\n"
"    ld.param.u32 %r11, [p_gR0];\n"
"    ld.param.u32 %r12, [p_gR1];\n"
"    ld.param.u32 %r13, [p_igL0];\n"
"    ld.param.u32 %r14, [p_igL1];\n"
"    ld.param.u32 %r15, [p_igR0];\n"
"    ld.param.u32 %r16, [p_igR1];\n"
"\n"
"    cvt.u64.u32 %rd8, %r3;\n"
"    shl.b64 %rd9, %rd8, 2;\n"
"    add.u64 %rd10, %rd3, %rd9;\n"
"    ld.global.u32 %r17, [%rd10];\n"   /* %r17 = tape */
"    mov.u32 %r18, %r8;\n"             /* %r18 = q */
"\n"
"    /* Forward sweeps r = 0 .. t-1 */\n"
"    mov.u32 %r19, 0;\n"
"FWD_R:\n"
"    setp.ge.u32 %p1, %r19, %r6;\n"
"    @%p1 bra FWD_DONE;\n"
"    and.b32 %r20, %r19, 1;\n"
"    setp.eq.u32 %p2, %r20, 0;\n"
"    @!%p2 bra FWD_RL;\n"
"\n"
"    /* Left -> Right */\n"
"    mov.u32 %r21, 0;\n"
"FWD_LR_C:\n"
"    setp.ge.u32 %p3, %r21, %r5;\n"
"    @%p3 bra FWD_NEXT_R;\n"
"    shr.u32 %r22, %r17, %r21;\n"
"    and.b32 %r22, %r22, 1;\n"
"    setp.ne.u32 %p4, %r22, 0;\n"
"    selp.u32 %r23, %r10, %r9, %p4;\n"
"    mad.lo.u32 %r24, %r18, 120, %r23;\n"
"    cvt.u64.u32 %rd11, %r24;\n"
"    add.u64 %rd11, %rd0, %rd11;\n"
"    ld.global.u8 %r18, [%rd11];\n"
"    cvt.u64.u32 %rd12, %r18;\n"
"    add.u64 %rd12, %rd1, %rd12;\n"
"    ld.global.u8 %r25, [%rd12];\n"
"    shl.b32 %r25, %r25, %r21;\n"
"    xor.b32 %r17, %r17, %r25;\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra FWD_LR_C;\n"
"\n"
"FWD_RL:\n"
"    /* Right -> Left */\n"
"    mov.u32 %r21, 0;\n"
"FWD_RL_C:\n"
"    setp.ge.u32 %p3, %r21, %r5;\n"
"    @%p3 bra FWD_NEXT_R;\n"
"    sub.u32 %r26, %r5, 1;\n"
"    sub.u32 %r26, %r26, %r21;\n"
"    shr.u32 %r22, %r17, %r26;\n"
"    and.b32 %r22, %r22, 1;\n"
"    setp.ne.u32 %p4, %r22, 0;\n"
"    selp.u32 %r23, %r12, %r11, %p4;\n"
"    mad.lo.u32 %r24, %r18, 120, %r23;\n"
"    cvt.u64.u32 %rd11, %r24;\n"
"    add.u64 %rd11, %rd0, %rd11;\n"
"    ld.global.u8 %r18, [%rd11];\n"
"    cvt.u64.u32 %rd12, %r18;\n"
"    add.u64 %rd12, %rd2, %rd12;\n"
"    ld.global.u8 %r25, [%rd12];\n"
"    shl.b32 %r25, %r25, %r26;\n"
"    xor.b32 %r17, %r17, %r25;\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra FWD_RL_C;\n"
"\n"
"FWD_NEXT_R:\n"
"    add.u32 %r19, %r19, 1;\n"
"    bra FWD_R;\n"
"\n"
"FWD_DONE:\n"
"    add.u64 %rd13, %rd4, %rd9;\n"
"    st.global.u32 [%rd13], %r17;\n"
"    add.u64 %rd14, %rd5, %rd8;\n"
"    st.global.u8 [%rd14], %r18;\n"
"\n"
"    setp.eq.u32 %p5, %r7, 0;\n"
"    @%p5 bra DONE;\n"
"\n"
"    /* Exact algebraic backward reversal rr = t .. 1 */\n"
"    mov.u32 %r19, %r6;\n"
"REV_R:\n"
"    setp.eq.u32 %p6, %r19, 0;\n"
"    @%p6 bra REV_DONE;\n"
"    sub.u32 %r19, %r19, 1;\n"
"    and.b32 %r20, %r19, 1;\n"
"    setp.eq.u32 %p7, %r20, 0;\n"
"    @!%p7 bra REV_RL;\n"
"\n"
"    /* Inverse of L->R runs R->L */\n"
"    mov.u32 %r21, 0;\n"
"REV_LR_C:\n"
"    setp.ge.u32 %p8, %r21, %r5;\n"
"    @%p8 bra REV_R;\n"
"    sub.u32 %r26, %r5, 1;\n"
"    sub.u32 %r26, %r26, %r21;\n"
"    cvt.u64.u32 %rd12, %r18;\n"
"    add.u64 %rd12, %rd1, %rd12;\n"
"    ld.global.u8 %r25, [%rd12];\n"
"    shl.b32 %r25, %r25, %r26;\n"
"    xor.b32 %r17, %r17, %r25;\n"
"    shr.u32 %r22, %r17, %r26;\n"
"    and.b32 %r22, %r22, 1;\n"
"    setp.ne.u32 %p9, %r22, 0;\n"
"    selp.u32 %r23, %r14, %r13, %p9;\n"
"    mad.lo.u32 %r24, %r18, 120, %r23;\n"
"    cvt.u64.u32 %rd11, %r24;\n"
"    add.u64 %rd11, %rd0, %rd11;\n"
"    ld.global.u8 %r18, [%rd11];\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra REV_LR_C;\n"
"\n"
"REV_RL:\n"
"    /* Inverse of R->L runs L->R */\n"
"    mov.u32 %r21, 0;\n"
"REV_RL_C:\n"
"    setp.ge.u32 %p8, %r21, %r5;\n"
"    @%p8 bra REV_R;\n"
"    cvt.u64.u32 %rd12, %r18;\n"
"    add.u64 %rd12, %rd2, %rd12;\n"
"    ld.global.u8 %r25, [%rd12];\n"
"    shl.b32 %r25, %r25, %r21;\n"
"    xor.b32 %r17, %r17, %r25;\n"
"    shr.u32 %r22, %r17, %r21;\n"
"    and.b32 %r22, %r22, 1;\n"
"    setp.ne.u32 %p9, %r22, 0;\n"
"    selp.u32 %r23, %r16, %r15, %p9;\n"
"    mad.lo.u32 %r24, %r18, 120, %r23;\n"
"    cvt.u64.u32 %rd11, %r24;\n"
"    add.u64 %rd11, %rd0, %rd11;\n"
"    ld.global.u8 %r18, [%rd11];\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra REV_RL_C;\n"
"\n"
"REV_DONE:\n"
"    add.u64 %rd15, %rd6, %rd9;\n"
"    st.global.u32 [%rd15], %r17;\n"
"    add.u64 %rd16, %rd7, %rd8;\n"
"    st.global.u8 [%rd16], %r18;\n"
"DONE:\n"
"    ret;\n"
"}\n"
"\n"
".visible .entry w2_ptx_treeeval(\n"
"    .param .u64 p_mul,\n"
"    .param .u64 p_nlL,\n"
"    .param .u64 p_leaves,\n"
"    .param .u64 p_out,\n"
"    .param .u32 p_n,\n"
"    .param .u32 p_nleaves,\n"
"    .param .u32 p_h,\n"
"    .param .u32 p_b,\n"
"    .param .u32 p_gL0,\n"
"    .param .u32 p_gL1\n"
") {\n"
"    .reg .pred %p<6>;\n"
"    .reg .u32  %r<30>;\n"
"    .reg .u64  %rd<16>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x;\n"
"    mov.u32 %r1, %ntid.x;\n"
"    mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_n];\n"
"    setp.ge.u32 %p0, %r3, %r4;\n"
"    @%p0 bra TE_DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_mul];\n"
"    ld.param.u64 %rd1, [p_nlL];\n"
"    ld.param.u64 %rd2, [p_leaves];\n"
"    ld.param.u64 %rd3, [p_out];\n"
"    ld.param.u32 %r5, [p_nleaves];\n"
"    ld.param.u32 %r6, [p_h];\n"
"    ld.param.u32 %r7, [p_b];\n"
"    ld.param.u32 %r8, [p_gL0];\n"
"    ld.param.u32 %r9, [p_gL1];\n"
"\n"
"    mov.u32 %r10, 1;\n"
"    shl.b32 %r10, %r10, %r7;\n"
"    sub.u32 %r10, %r10, 1;\n"          /* %r10 = mask */
"    cvt.u64.u32 %rd4, %r3;\n"
"    shl.b64 %rd5, %rd4, 3;\n"
"    add.u64 %rd5, %rd2, %rd5;\n"
"    ld.global.u64 %rd6, [%rd5];\n"     /* %rd6 = cur packed leaves */
"\n"
"    mov.u32 %r11, 1;\n"                /* lvl = 1 .. h */
"TE_LVL:\n"
"    setp.gt.u32 %p1, %r11, %r6;\n"
"    @%p1 bra TE_STORE;\n"
"    mov.u64 %rd7, 0;\n"                /* nxt = 0 */
"    mov.u32 %r12, 0;\n"                /* i = 0 .. nleaves-1 */
"TE_I:\n"
"    setp.ge.u32 %p2, %r12, %r5;\n"
"    @%p2 bra TE_NEXT_LVL;\n"
"    shl.b32 %r13, %r12, 1;\n"
"    rem.u32 %r14, %r13, %r5;\n"        /* li = (2*i) % nleaves */
"    add.u32 %r15, %r13, 1;\n"
"    rem.u32 %r15, %r15, %r5;\n"        /* ri = (2*i+1) % nleaves */
"    mul.lo.u32 %r16, %r14, %r7;\n"
"    shr.u64 %rd8, %rd6, %r16;\n"
"    cvt.u32.u64 %r17, %rd8;\n"
"    and.b32 %r17, %r17, %r10;\n"       /* lv */
"    mul.lo.u32 %r18, %r15, %r7;\n"
"    shr.u64 %rd9, %rd6, %r18;\n"
"    cvt.u32.u64 %r19, %rd9;\n"
"    and.b32 %r19, %r19, %r10;\n"       /* rv */
"    mul.lo.u32 %r20, %r17, 7;\n"
"    mad.lo.u32 %r20, %r19, 13, %r20;\n"
"    mad.lo.u32 %r20, %r11, 3, %r20;\n"
"    add.u32 %r20, %r20, %r12;\n"
"    rem.u32 %r20, %r20, 120;\n"        /* base */
"    and.b32 %r21, %r17, 1;\n"
"    setp.ne.u32 %p3, %r21, 0;\n"
"    selp.u32 %r22, %r9, %r8, %p3;\n"   /* g */
"    mad.lo.u32 %r23, %r20, 120, %r22;\n"
"    cvt.u64.u32 %rd10, %r23;\n"
"    add.u64 %rd10, %rd0, %rd10;\n"
"    ld.global.u8 %r24, [%rd10];\n"     /* q */
"    cvt.u64.u32 %rd11, %r24;\n"
"    add.u64 %rd11, %rd1, %rd11;\n"
"    ld.global.u8 %r25, [%rd11];\n"     /* nlL[q] */
"    shl.b32 %r26, %r19, 1;\n"          /* rv << 1 */
"    and.b32 %r27, %r24, %r10;\n"       /* q & mask */
"    xor.b32 %r26, %r17, %r26;\n"
"    xor.b32 %r26, %r26, %r27;\n"
"    and.b32 %r28, %r17, %r19;\n"       /* lv & rv */
"    add.u32 %r26, %r26, %r28;\n"
"    add.u32 %r26, %r26, %r25;\n"
"    and.b32 %r26, %r26, %r10;\n"       /* mix */
"    mul.lo.u32 %r29, %r12, %r7;\n"
"    cvt.u64.u32 %rd12, %r26;\n"
"    shl.b64 %rd12, %rd12, %r29;\n"
"    or.b64 %rd7, %rd7, %rd12;\n"
"    add.u32 %r12, %r12, 1;\n"
"    bra TE_I;\n"
"\n"
"TE_NEXT_LVL:\n"
"    mov.u64 %rd6, %rd7;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra TE_LVL;\n"
"\n"
"TE_STORE:\n"
"    cvt.u32.u64 %r26, %rd6;\n"
"    and.b32 %r26, %r26, %r10;\n"
"    add.u64 %rd13, %rd3, %rd4;\n"
"    st.global.u8 [%rd13], %r26;\n"
"TE_DONE:\n"
"    ret;\n"
"}\n";

typedef struct {
    int ready;
    void *dl;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_s5;
    CUfunction fn_te;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuCtxSynchronize cuCtxSynchronize;
    fn_cuMemAlloc cuMemAlloc;
    fn_cuMemFree cuMemFree;
    fn_cuMemcpyHtoD cuMemcpyHtoD;
    fn_cuMemcpyDtoH cuMemcpyDtoH;
    fn_cuLaunchKernel cuLaunchKernel;
} w2_cuda_state_t;

static w2_cuda_state_t G_W2_CU = {0};

static int _w2_init_cuda(void) {
    if (G_W2_CU.ready > 0) {
        G_W2_CU.cuCtxSetCurrent(G_W2_CU.ctx);
        return 0;
    }
    if (G_W2_CU.ready < 0) return -1;

    void *dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) { G_W2_CU.ready = -1; return -1; }

    fn_cuInit p_init = (fn_cuInit)dlsym(dl, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)dlsym(dl, "cuDeviceGet");
    fn_cuCtxCreate p_ccre = (fn_cuCtxCreate)dlsym(dl, "cuCtxCreate_v2");
    fn_cuModuleLoadData p_mld = (fn_cuModuleLoadData)dlsym(dl, "cuModuleLoadData");
    fn_cuModuleGetFunction p_mgf = (fn_cuModuleGetFunction)dlsym(dl, "cuModuleGetFunction");

    G_W2_CU.cuCtxSetCurrent = (fn_cuCtxSetCurrent)dlsym(dl, "cuCtxSetCurrent");
    G_W2_CU.cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(dl, "cuCtxSynchronize");
    G_W2_CU.cuMemAlloc = (fn_cuMemAlloc)dlsym(dl, "cuMemAlloc_v2");
    G_W2_CU.cuMemFree = (fn_cuMemFree)dlsym(dl, "cuMemFree_v2");
    G_W2_CU.cuMemcpyHtoD = (fn_cuMemcpyHtoD)dlsym(dl, "cuMemcpyHtoD_v2");
    G_W2_CU.cuMemcpyDtoH = (fn_cuMemcpyDtoH)dlsym(dl, "cuMemcpyDtoH_v2");
    G_W2_CU.cuLaunchKernel = (fn_cuLaunchKernel)dlsym(dl, "cuLaunchKernel");

    if (!p_init || !p_dget || !p_ccre || !p_mld || !p_mgf || !G_W2_CU.cuLaunchKernel) {
        G_W2_CU.ready = -1; return -1;
    }
    CUdevice dev = 0;
    if (p_init(0) != 0 || p_dget(&dev, 0) != 0 || p_ccre(&G_W2_CU.ctx, 0, dev) != 0) {
        G_W2_CU.ready = -1; return -1;
    }
    if (p_mld(&G_W2_CU.mod, W2_PTX_SRC) != 0) {
        G_W2_CU.ready = -1; return -1;
    }
    if (p_mgf(&G_W2_CU.fn_s5, G_W2_CU.mod, "w2_ptx_s5_pingpong") != 0 ||
        p_mgf(&G_W2_CU.fn_te, G_W2_CU.mod, "w2_ptx_treeeval") != 0) {
        G_W2_CU.ready = -1; return -1;
    }
    G_W2_CU.dl = dl;
    G_W2_CU.ready = 1;
    return 0;
}

int w2_gpu_s5_pingpong_batch(
    const w2_s5_table_t *tbl,
    const uint32_t *init_tapes,
    uint32_t n_tapes,
    uint32_t width_w,
    uint32_t t_sweeps,
    int do_reverse,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    uint32_t *final_tapes_out,
    uint8_t *final_q_out,
    uint32_t *restored_tapes_out,
    uint8_t *restored_q_out,
    double *out_kernel_ms
) {
    if (!tbl || !init_tapes || !final_tapes_out || !final_q_out) return -1;
    if (width_w == 0 || width_w > 32) return -2;
    size_t need_bytes = (size_t)n_tapes * (do_reverse ? 14u : 9u) + 32768u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need_bytes) return -3;
    if (_w2_init_cuda() != 0) return -4;

    CUdeviceptr d_mul = 0, d_nlL = 0, d_nlR = 0;
    CUdeviceptr d_init = 0, d_ft = 0, d_fq = 0, d_rt = 0, d_rq = 0;
    int rc = 0;

    if (G_W2_CU.cuMemAlloc(&d_mul, 120u * 120u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_nlL, 120u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_nlR, 120u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_init, (size_t)n_tapes * 4u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_ft, (size_t)n_tapes * 4u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_fq, (size_t)n_tapes) != 0) {
        rc = -5;
        goto cleanup;
    }
    if (do_reverse) {
        if (G_W2_CU.cuMemAlloc(&d_rt, (size_t)n_tapes * 4u) != 0 ||
            G_W2_CU.cuMemAlloc(&d_rq, (size_t)n_tapes) != 0) {
            rc = -5;
            goto cleanup;
        }
    }

    G_W2_CU.cuMemcpyHtoD(d_mul, tbl->mul, 120u * 120u);
    G_W2_CU.cuMemcpyHtoD(d_nlL, tbl->nlL, 120u);
    G_W2_CU.cuMemcpyHtoD(d_nlR, tbl->nlR, 120u);
    G_W2_CU.cuMemcpyHtoD(d_init, init_tapes, (size_t)n_tapes * 4u);

    uint32_t p_n = n_tapes, p_w = width_w, p_t = t_sweeps, p_rev = do_reverse ? 1u : 0u;
    uint32_t p_id = tbl->id_elem;
    uint32_t p_gL0 = tbl->gL0, p_gL1 = tbl->gL1, p_gR0 = tbl->gR0, p_gR1 = tbl->gR1;
    uint32_t p_igL0 = tbl->inv_gL0, p_igL1 = tbl->inv_gL1, p_igR0 = tbl->inv_gR0, p_igR1 = tbl->inv_gR1;

    void *args[21] = {
        &d_mul, &d_nlL, &d_nlR, &d_init, &d_ft, &d_fq, &d_rt, &d_rq,
        &p_n, &p_w, &p_t, &p_rev, &p_id,
        &p_gL0, &p_gL1, &p_gR0, &p_gR1,
        &p_igL0, &p_igL1, &p_igR0, &p_igR1
    };

    unsigned int block = 256u;
    unsigned int grid = (n_tapes + block - 1u) / block;
    double tk0 = _now_ms();
    if (G_W2_CU.cuLaunchKernel(G_W2_CU.fn_s5, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_W2_CU.cuCtxSynchronize() != 0) {
        rc = -6;
        goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (yield_us > 0u) _sleep_us(yield_us);

    G_W2_CU.cuMemcpyDtoH(final_tapes_out, d_ft, (size_t)n_tapes * 4u);
    G_W2_CU.cuMemcpyDtoH(final_q_out, d_fq, (size_t)n_tapes);
    if (do_reverse && restored_tapes_out && restored_q_out) {
        G_W2_CU.cuMemcpyDtoH(restored_tapes_out, d_rt, (size_t)n_tapes * 4u);
        G_W2_CU.cuMemcpyDtoH(restored_q_out, d_rq, (size_t)n_tapes);
    }

cleanup:
    if (d_rq) G_W2_CU.cuMemFree(d_rq);
    if (d_rt) G_W2_CU.cuMemFree(d_rt);
    if (d_fq) G_W2_CU.cuMemFree(d_fq);
    if (d_ft) G_W2_CU.cuMemFree(d_ft);
    if (d_init) G_W2_CU.cuMemFree(d_init);
    if (d_nlR) G_W2_CU.cuMemFree(d_nlR);
    if (d_nlL) G_W2_CU.cuMemFree(d_nlL);
    if (d_mul) G_W2_CU.cuMemFree(d_mul);
    return rc;
}

int w2_gpu_treeeval_batch(
    const w2_s5_table_t *tbl,
    const uint64_t *packed_leaves,
    uint32_t n_instances,
    uint32_t n_leaves,
    uint32_t height_h,
    uint32_t bits_b,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    uint8_t *root_out,
    double *out_kernel_ms
) {
    if (!tbl || !packed_leaves || !root_out) return -1;
    if (n_leaves == 0 || n_leaves > 16 || bits_b == 0 || bits_b > 4) return -2;
    size_t need_bytes = (size_t)n_instances * 9u + 32768u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need_bytes) return -3;
    if (_w2_init_cuda() != 0) return -4;

    CUdeviceptr d_mul = 0, d_nlL = 0, d_in = 0, d_out = 0;
    int rc = 0;
    if (G_W2_CU.cuMemAlloc(&d_mul, 120u * 120u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_nlL, 120u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_in, (size_t)n_instances * 8u) != 0 ||
        G_W2_CU.cuMemAlloc(&d_out, (size_t)n_instances) != 0) {
        rc = -5;
        goto cleanup;
    }

    G_W2_CU.cuMemcpyHtoD(d_mul, tbl->mul, 120u * 120u);
    G_W2_CU.cuMemcpyHtoD(d_nlL, tbl->nlL, 120u);
    G_W2_CU.cuMemcpyHtoD(d_in, packed_leaves, (size_t)n_instances * 8u);

    uint32_t p_n = n_instances, p_nl = n_leaves, p_h = height_h, p_b = bits_b;
    uint32_t p_gL0 = tbl->gL0, p_gL1 = tbl->gL1;
    void *args[10] = { &d_mul, &d_nlL, &d_in, &d_out, &p_n, &p_nl, &p_h, &p_b, &p_gL0, &p_gL1 };
    unsigned int block = 256u;
    unsigned int grid = (n_instances + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_W2_CU.cuLaunchKernel(G_W2_CU.fn_te, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_W2_CU.cuCtxSynchronize() != 0) {
        rc = -6;
        goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (yield_us > 0u) _sleep_us(yield_us);

    G_W2_CU.cuMemcpyDtoH(root_out, d_out, (size_t)n_instances);

cleanup:
    if (d_out) G_W2_CU.cuMemFree(d_out);
    if (d_in) G_W2_CU.cuMemFree(d_in);
    if (d_nlL) G_W2_CU.cuMemFree(d_nlL);
    if (d_mul) G_W2_CU.cuMemFree(d_mul);
    return rc;
}
