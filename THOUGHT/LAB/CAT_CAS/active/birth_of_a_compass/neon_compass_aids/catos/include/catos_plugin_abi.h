#ifndef CATOS_PLUGIN_ABI_H
#define CATOS_PLUGIN_ABI_H

/*
 * catos_plugin_abi.h - CatOS v2.1 Stable Dynamic Plugin ABI v1 & Portable Hardware Capability Matrix.
 *
 * Allows GPU, CPU, and .holo codec plugins to be built as independent shared libraries (.so)
 * and hot-loaded at runtime via dlopen() / catos_plugin_describe() without recompiling the core.
 * Pure C11, zero AVX/AVX2/BMI1/BMI2 assumptions (runs cleanly from AMD Phenom to RTX 3060).
 */

#include <stddef.h>
#include <stdint.h>

#define CATOS_PLUGIN_ABI_VERSION 1U

/* Hardware capability bitmask for portable runtime dispatch */
#define CATOS_CAP_CPU_X86_BASE   (1U << 0) /* Generic x86-64 / Phenom-safe (0 AVX/BMI) */
#define CATOS_CAP_GPU_SCALAR_PTX (1U << 1) /* Legacy NVIDIA CUDA driver PTX (sm_50+) */
#define CATOS_CAP_GPU_DP4A       (1U << 2) /* Hardware dp4a.s32.s32 (sm_61+) */
#define CATOS_CAP_GPU_FP16_TC    (1U << 3) /* FP16 Tensor Cores mma.m16n8k16 (sm_80+/sm_86) */

typedef enum {
    CATOS_PLUGIN_KIND_CPU_CATALYTIC = 1,
    CATOS_PLUGIN_KIND_HOLO_CODEC    = 2,
    CATOS_PLUGIN_KIND_GPU_KERNEL    = 3
} CatosPluginKind;

/* Generic plugin invocation packet (input/output buffers + JSON diagnostic summary) */
typedef struct {
    void     *in_buf;
    size_t    in_bytes;
    void     *out_buf;
    size_t    out_bytes;
    uint32_t  param0;
    uint32_t  param1;
    uint32_t  param2;
    uint32_t  param3;
    double    metric0;
    double    metric1;
    double    metric2;
    char     *json_out;
    size_t    json_cap;
} CatosPluginCall;

typedef int (*catos_plugin_selftest_fn)(char *json_out, size_t json_cap);
typedef int (*catos_plugin_exec_fn)(CatosPluginCall *call);

typedef struct {
    uint32_t                 abi_version;
    const char              *name;
    const char              *version;
    CatosPluginKind          kind;
    uint32_t                 required_caps;
    catos_plugin_selftest_fn self_test;
    catos_plugin_exec_fn     exec;
} CatosPluginDescriptor;

/* Symbol every CatOS v2.1 dynamic .so plugin MUST export */
typedef const CatosPluginDescriptor *(*catos_plugin_describe_fn)(void);

/* Native Binary .holo v2 Container Header (ZERO sidecar .bin files!) */
#define CATOS_HOLO2_MAGIC_0 'H'
#define CATOS_HOLO2_MAGIC_1 'O'
#define CATOS_HOLO2_MAGIC_2 'L'
#define CATOS_HOLO2_MAGIC_3 'O'
#define CATOS_HOLO2_MAGIC_4 '2'
#define CATOS_HOLO2_MAGIC_5 '\0'
#define CATOS_HOLO2_VER_MAJ 2U
#define CATOS_HOLO2_VER_MIN 1U

typedef struct {
    char     name[32];
    uint64_t offset;
    uint64_t size;
    uint8_t  sha256[32];
} CatosHolo2Section;

#endif /* CATOS_PLUGIN_ABI_H */
