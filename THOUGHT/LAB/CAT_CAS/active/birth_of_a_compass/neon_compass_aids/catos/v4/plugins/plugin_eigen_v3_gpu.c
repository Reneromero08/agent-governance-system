/*
 * plugin_eigen_v3_gpu.c - CatOS v4.4 Desktop-Safe RTX 3060 CUDA PTX Plugin (#10)
 *
 * Pure zero-AVX C11 compiled with plain gcc (ZERO nvcc dependency!):
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 \
 *       -fPIC -shared plugin_eigen_v3_gpu.c -ldl -o plugin_eigen_v3_gpu.so
 *
 * Dynamically opens `libcuda.so.1` via dlopen and JIT-compiles portable PTX 7.0 kernels
 * matching plugin_eigen_v3.c's OpenMP uint32_t reversible Feistel math BIT-FOR-BIT!
 *
 * Desktop-safety guarantees:
 *   - Checks cuMemGetInfo_v2 before allocation and obeys caller `vram_cap_mib` + 1.5 GiB display reserve.
 *   - Splits T steps into bounded `chunk_steps` bursts with `cuCtxSynchronize()` + `yield_us` nanosleep
 *     so the desktop display compositor NEVER freezes.
 *   - Gracefully returns EV3_GPU_UNAVAIL on CPU-only machines (Phenom-safe!).
 */

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../include/catos_plugin_abi.h"

#define EV3_GPU_OK          0
#define EV3_GPU_ERR_ARG    -1
#define EV3_GPU_UNAVAIL    -2
#define EV3_GPU_ERR_VRAM   -3
#define EV3_GPU_ERR_CUDA   -4
#define EV3_GPU_ERR_RESTORE -14

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **
);
typedef CUresult (*fn_cuCtxSynchronize)(void);

/* Portable PTX 7.0 kernels implementing exact uint32_t reversible Feistel math
 * BIT-FOR-BIT IDENTICAL to ev3_mix_u32() in plugin_eigen_v3.c! */
static const char EV3_FEISTEL_PTX[] =
".version 7.0\n"
".target sm_70\n"
".address_size 64\n"
"\n"
".visible .entry ev3_feistel_fwd(\n"
"    .param .u64 p_L,\n"
"    .param .u64 p_R,\n"
"    .param .u64 p_n,\n"
"    .param .u32 p_k0,\n"
"    .param .u32 p_k1\n"
")\n"
"{\n"
"    .reg .pred %p<2>;\n"
"    .reg .b32 %r<16>;\n"
"    .reg .b64 %rd<10>;\n"
"    ld.param.u64 %rd1, [p_L];\n"
"    ld.param.u64 %rd2, [p_R];\n"
"    ld.param.u64 %rd3, [p_n];\n"
"    ld.param.u32 %r1, [p_k0];\n"
"    ld.param.u32 %r2, [p_k1];\n"
"    mov.u32 %r3, %ctaid.x;\n"
"    mov.u32 %r4, %ntid.x;\n"
"    mov.u32 %r5, %tid.x;\n"
"    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
"    cvt.u64.u32 %rd4, %r6;\n"
"    setp.ge.u64 %p1, %rd4, %rd3;\n"
"    @%p1 bra DONE_FWD;\n"
"    shl.b64 %rd5, %rd4, 2;\n"
"    add.u64 %rd6, %rd1, %rd5;\n"
"    add.u64 %rd7, %rd2, %rd5;\n"
"    ld.global.u32 %r7, [%rd6];\n"   /* li = L[i] */
"    ld.global.u32 %r8, [%rd7];\n"   /* ri = R[i] */
"    mul.lo.u32 %r9, %r6, 2654435761;\n"
"    /* h = ri ^ k0 ^ (i * 2654435761U) */\n"
"    xor.b32 %r10, %r8, %r1;\n"
"    xor.b32 %r10, %r10, %r9;\n"
"    shr.u32 %r11, %r10, 16;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    mul.lo.u32 %r10, %r10, 2246822519;\n"
"    shr.u32 %r11, %r10, 13;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    mul.lo.u32 %r10, %r10, 3266489917;\n"
"    shr.u32 %r11, %r10, 16;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    add.u32 %r7, %r7, %r10;\n"      /* li += mix(ri, k0, i) */
"    /* h2 = li ^ k1 ^ (i * 2654435761U) */\n"
"    xor.b32 %r12, %r7, %r2;\n"
"    xor.b32 %r12, %r12, %r9;\n"
"    shr.u32 %r13, %r12, 16;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    mul.lo.u32 %r12, %r12, 2246822519;\n"
"    shr.u32 %r13, %r12, 13;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    mul.lo.u32 %r12, %r12, 3266489917;\n"
"    shr.u32 %r13, %r12, 16;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    add.u32 %r8, %r8, %r12;\n"      /* ri += mix(li, k1, i) */
"    st.global.u32 [%rd6], %r7;\n"
"    st.global.u32 [%rd7], %r8;\n"
"DONE_FWD:\n"
"    ret;\n"
"}\n"
"\n"
".visible .entry ev3_feistel_inv(\n"
"    .param .u64 p_L,\n"
"    .param .u64 p_R,\n"
"    .param .u64 p_n,\n"
"    .param .u32 p_k0,\n"
"    .param .u32 p_k1\n"
")\n"
"{\n"
"    .reg .pred %p<2>;\n"
"    .reg .b32 %r<16>;\n"
"    .reg .b64 %rd<10>;\n"
"    ld.param.u64 %rd1, [p_L];\n"
"    ld.param.u64 %rd2, [p_R];\n"
"    ld.param.u64 %rd3, [p_n];\n"
"    ld.param.u32 %r1, [p_k0];\n"
"    ld.param.u32 %r2, [p_k1];\n"
"    mov.u32 %r3, %ctaid.x;\n"
"    mov.u32 %r4, %ntid.x;\n"
"    mov.u32 %r5, %tid.x;\n"
"    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
"    cvt.u64.u32 %rd4, %r6;\n"
"    setp.ge.u64 %p1, %rd4, %rd3;\n"
"    @%p1 bra DONE_INV;\n"
"    shl.b64 %rd5, %rd4, 2;\n"
"    add.u64 %rd6, %rd1, %rd5;\n"
"    add.u64 %rd7, %rd2, %rd5;\n"
"    ld.global.u32 %r7, [%rd6];\n"   /* li = L[i] */
"    ld.global.u32 %r8, [%rd7];\n"   /* ri = R[i] */
"    mul.lo.u32 %r9, %r6, 2654435761;\n"
"    /* Undo R first: ri -= mix(li, k1, i) */\n"
"    xor.b32 %r12, %r7, %r2;\n"
"    xor.b32 %r12, %r12, %r9;\n"
"    shr.u32 %r13, %r12, 16;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    mul.lo.u32 %r12, %r12, 2246822519;\n"
"    shr.u32 %r13, %r12, 13;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    mul.lo.u32 %r12, %r12, 3266489917;\n"
"    shr.u32 %r13, %r12, 16;\n"
"    xor.b32 %r12, %r12, %r13;\n"
"    sub.u32 %r8, %r8, %r12;\n"
"    /* Undo L second: li -= mix(ri, k0, i) */\n"
"    xor.b32 %r10, %r8, %r1;\n"
"    xor.b32 %r10, %r10, %r9;\n"
"    shr.u32 %r11, %r10, 16;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    mul.lo.u32 %r10, %r10, 2246822519;\n"
"    shr.u32 %r11, %r10, 13;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    mul.lo.u32 %r10, %r10, 3266489917;\n"
"    shr.u32 %r11, %r10, 16;\n"
"    xor.b32 %r10, %r10, %r11;\n"
"    sub.u32 %r7, %r7, %r10;\n"
"    st.global.u32 [%rd6], %r7;\n"
"    st.global.u32 [%rd7], %r8;\n"
"DONE_INV:\n"
"    ret;\n"
"}\n";

typedef struct {
    void *dl;
    int ready;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_fwd;
    CUfunction fn_inv;
    char gpu_name[128];
    fn_cuInit p_cuInit;
    fn_cuDeviceGet p_cuDeviceGet;
    fn_cuDeviceGetName p_cuDeviceGetName;
    fn_cuCtxCreate_v2 p_cuCtxCreate;
    fn_cuCtxDestroy_v2 p_cuCtxDestroy;
    fn_cuMemGetInfo_v2 p_cuMemGetInfo;
    fn_cuMemAlloc_v2 p_cuMemAlloc;
    fn_cuMemFree_v2 p_cuMemFree;
    fn_cuMemcpyHtoD_v2 p_cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 p_cuMemcpyDtoH;
    fn_cuModuleLoadData p_cuModuleLoadData;
    fn_cuModuleGetFunction p_cuModuleGetFunction;
    fn_cuModuleUnload p_cuModuleUnload;
    fn_cuLaunchKernel p_cuLaunchKernel;
    fn_cuCtxSynchronize p_cuCtxSynchronize;
} Ev3GpuState;

static Ev3GpuState G_GPU = {0};

static void ev3_yield_us(uint32_t us) {
    if (us == 0U) return;
    struct timespec ts;
    ts.tv_sec = (time_t)(us / 1000000U);
    ts.tv_nsec = (long)((us % 1000000U) * 1000U);
    nanosleep(&ts, NULL);
}

int ev3_gpu_init(void) {
    if (G_GPU.ready) return EV3_GPU_OK;
    void *dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) return EV3_GPU_UNAVAIL;
    G_GPU.dl = dl;
    G_GPU.p_cuInit = (fn_cuInit)dlsym(dl, "cuInit");
    G_GPU.p_cuDeviceGet = (fn_cuDeviceGet)dlsym(dl, "cuDeviceGet");
    G_GPU.p_cuDeviceGetName = (fn_cuDeviceGetName)dlsym(dl, "cuDeviceGetName");
    G_GPU.p_cuCtxCreate = (fn_cuCtxCreate_v2)dlsym(dl, "cuCtxCreate_v2");
    G_GPU.p_cuCtxDestroy = (fn_cuCtxDestroy_v2)dlsym(dl, "cuCtxDestroy_v2");
    G_GPU.p_cuMemGetInfo = (fn_cuMemGetInfo_v2)dlsym(dl, "cuMemGetInfo_v2");
    G_GPU.p_cuMemAlloc = (fn_cuMemAlloc_v2)dlsym(dl, "cuMemAlloc_v2");
    G_GPU.p_cuMemFree = (fn_cuMemFree_v2)dlsym(dl, "cuMemFree_v2");
    G_GPU.p_cuMemcpyHtoD = (fn_cuMemcpyHtoD_v2)dlsym(dl, "cuMemcpyHtoD_v2");
    G_GPU.p_cuMemcpyDtoH = (fn_cuMemcpyDtoH_v2)dlsym(dl, "cuMemcpyDtoH_v2");
    G_GPU.p_cuModuleLoadData = (fn_cuModuleLoadData)dlsym(dl, "cuModuleLoadData");
    G_GPU.p_cuModuleGetFunction = (fn_cuModuleGetFunction)dlsym(dl, "cuModuleGetFunction");
    G_GPU.p_cuModuleUnload = (fn_cuModuleUnload)dlsym(dl, "cuModuleUnload");
    G_GPU.p_cuLaunchKernel = (fn_cuLaunchKernel)dlsym(dl, "cuLaunchKernel");
    G_GPU.p_cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(dl, "cuCtxSynchronize");

    if (!G_GPU.p_cuInit || !G_GPU.p_cuDeviceGet || !G_GPU.p_cuCtxCreate ||
        !G_GPU.p_cuModuleLoadData || !G_GPU.p_cuLaunchKernel) {
        return EV3_GPU_UNAVAIL;
    }
    if (G_GPU.p_cuInit(0U) != 0) return EV3_GPU_UNAVAIL;
    CUdevice dev = 0;
    if (G_GPU.p_cuDeviceGet(&dev, 0) != 0) return EV3_GPU_UNAVAIL;
    if (G_GPU.p_cuDeviceGetName) {
        G_GPU.p_cuDeviceGetName(G_GPU.gpu_name, sizeof(G_GPU.gpu_name), dev);
    }
    if (G_GPU.p_cuCtxCreate(&G_GPU.ctx, 0U, dev) != 0) return EV3_GPU_ERR_CUDA;
    if (G_GPU.p_cuModuleLoadData(&G_GPU.mod, EV3_FEISTEL_PTX) != 0) return EV3_GPU_ERR_CUDA;
    if (G_GPU.p_cuModuleGetFunction(&G_GPU.fn_fwd, G_GPU.mod, "ev3_feistel_fwd") != 0) return EV3_GPU_ERR_CUDA;
    if (G_GPU.p_cuModuleGetFunction(&G_GPU.fn_inv, G_GPU.mod, "ev3_feistel_inv") != 0) return EV3_GPU_ERR_CUDA;
    G_GPU.ready = 1;
    return EV3_GPU_OK;
}

/* Desktop-safe RTX 3060 reversible catalytic Feistel round-trip:
 *   1. Uploads 2*n_pairs uint32_t dirty tape (enforcing vram_cap_mib + 1.5 GiB display reserve)
 *   2. Runs T forward Feistel steps on GPU in desktop-safe `chunk_steps` bursts with `yield_us`
 *   3. Downloads optional disturbed snapshot (if disturbed_out != NULL)
 *   4. Runs T inverse Feistel steps on GPU -> downloads exact restored tape -> 0-bit diff! */
int ev3_gpu_feistel_roundtrip(
    uint32_t *tape_u32,
    size_t n_pairs,
    const uint32_t *step_keys,
    uint32_t T,
    uint32_t vram_cap_mib,
    uint32_t chunk_steps,
    uint32_t yield_us,
    uint32_t *disturbed_out,
    double *kernel_ms_out
) {
    if (!tape_u32 || !step_keys || n_pairs == 0ULL || T == 0U) return EV3_GPU_ERR_ARG;
    int irc = ev3_gpu_init();
    if (irc != EV3_GPU_OK) return irc;

    size_t bytes = n_pairs * 2ULL * sizeof(uint32_t);
    size_t free_b = 0ULL, tot_b = 0ULL;
    if (G_GPU.p_cuMemGetInfo(&free_b, &tot_b) != 0) return EV3_GPU_ERR_CUDA;
    size_t reserve_b = 1536ULL * 1024ULL * 1024ULL;
    size_t cap_b = (size_t)vram_cap_mib * 1024ULL * 1024ULL;
    if (bytes > cap_b || free_b <= reserve_b || bytes > (free_b - reserve_b)) {
        return EV3_GPU_ERR_VRAM;
    }

    CUdeviceptr d_tape = 0ULL;
    if (G_GPU.p_cuMemAlloc(&d_tape, bytes) != 0) return EV3_GPU_ERR_VRAM;
    CUdeviceptr d_L = d_tape;
    CUdeviceptr d_R = d_tape + n_pairs * sizeof(uint32_t);

    if (G_GPU.p_cuMemcpyHtoD(d_tape, tape_u32, bytes) != 0) {
        G_GPU.p_cuMemFree(d_tape);
        return EV3_GPU_ERR_CUDA;
    }

    uint32_t threads = 256U;
    uint32_t blocks = (uint32_t)((n_pairs + threads - 1ULL) / threads);
    if (chunk_steps == 0U) chunk_steps = 32U;
    uint64_t n64 = (uint64_t)n_pairs;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (uint32_t t = 0U; t < T; t++) {
        uint32_t k0 = step_keys[t];
        uint32_t k1 = k0 ^ 0x9e3779b9U;
        void *args[5] = { &d_L, &d_R, &n64, &k0, &k1 };
        if (G_GPU.p_cuLaunchKernel(G_GPU.fn_fwd, blocks, 1U, 1U, threads, 1U, 1U, 0U, NULL, args, NULL) != 0) {
            G_GPU.p_cuMemFree(d_tape);
            return EV3_GPU_ERR_CUDA;
        }
        if (((t + 1U) % chunk_steps) == 0U || (t + 1U) == T) {
            G_GPU.p_cuCtxSynchronize();
            if (yield_us > 0U) ev3_yield_us(yield_us);
        }
    }

    if (disturbed_out != NULL) {
        if (G_GPU.p_cuMemcpyDtoH(disturbed_out, d_tape, bytes) != 0) {
            G_GPU.p_cuMemFree(d_tape);
            return EV3_GPU_ERR_CUDA;
        }
    }

    for (uint32_t s = 0U; s < T; s++) {
        uint32_t t = T - 1U - s;
        uint32_t k0 = step_keys[t];
        uint32_t k1 = k0 ^ 0x9e3779b9U;
        void *args[5] = { &d_L, &d_R, &n64, &k0, &k1 };
        if (G_GPU.p_cuLaunchKernel(G_GPU.fn_inv, blocks, 1U, 1U, threads, 1U, 1U, 0U, NULL, args, NULL) != 0) {
            G_GPU.p_cuMemFree(d_tape);
            return EV3_GPU_ERR_CUDA;
        }
        if (((s + 1U) % chunk_steps) == 0U || (s + 1U) == T) {
            G_GPU.p_cuCtxSynchronize();
            if (yield_us > 0U) ev3_yield_us(yield_us);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (kernel_ms_out) {
        *kernel_ms_out = (double)(t1.tv_sec - t0.tv_sec) * 1000.0
                       + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    }

    if (G_GPU.p_cuMemcpyDtoH(tape_u32, d_tape, bytes) != 0) {
        G_GPU.p_cuMemFree(d_tape);
        return EV3_GPU_ERR_CUDA;
    }
    G_GPU.p_cuMemFree(d_tape);
    return EV3_GPU_OK;
}

/* ============================================================================
 * CatOS Plugin ABI v1 Descriptor & Self-Test
 * ========================================================================== */
static int ev3_gpu_exec(CatosPluginCall *c) {
    if (!c) return EV3_GPU_ERR_ARG;
    return EV3_GPU_OK;
}

static int ev3_gpu_selftest(char *json_out, size_t json_cap) {
    const size_t n_pairs = 4096ULL;
    const uint32_t T = 16U;
    uint32_t *orig = (uint32_t *)malloc(n_pairs * 2ULL * sizeof(uint32_t));
    uint32_t *work = (uint32_t *)malloc(n_pairs * 2ULL * sizeof(uint32_t));
    uint32_t *dist = (uint32_t *)malloc(n_pairs * 2ULL * sizeof(uint32_t));
    uint32_t keys[16];
    for (uint32_t t = 0U; t < T; t++) keys[t] = 0x517cc1b7U ^ (t * 0x9e3779b9U);
    for (size_t i = 0ULL; i < n_pairs * 2ULL; i++) {
        orig[i] = (uint32_t)(i * 2654435761U + 17U);
        work[i] = orig[i];
    }
    double kms = 0.0;
    int rc = ev3_gpu_feistel_roundtrip(work, n_pairs, keys, T, 512U, 8U, 0U, dist, &kms);
    int exact = (rc == EV3_GPU_OK && memcmp(orig, work, n_pairs * 2ULL * sizeof(uint32_t)) == 0);
    int disturbed = (rc == EV3_GPU_OK && memcmp(orig, dist, n_pairs * 2ULL * sizeof(uint32_t)) != 0);
    free(orig); free(work); free(dist);
    if (json_out && json_cap > 0U) {
        snprintf(
            json_out, json_cap,
            "{\"plugin\":\"eigen_v3_gpu_ptx\",\"rc\":%d,\"gpu\":\"%s\",\"exact_restore\":%s,\"disturbed\":%s,\"kernel_ms\":%.3f,\"passed\":%s}",
            rc, G_GPU.gpu_name[0] ? G_GPU.gpu_name : "none",
            exact ? "true" : "false", disturbed ? "true" : "false",
            kms, (exact && disturbed) ? "true" : "false"
        );
    }
    return (exact && disturbed) ? EV3_GPU_OK : rc;
}

static const CatosPluginDescriptor EV3_GPU_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "eigen_v3_gpu_ptx",
    "4.4.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    ev3_gpu_selftest,
    ev3_gpu_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &EV3_GPU_DESC;
}
