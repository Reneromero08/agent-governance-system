#ifndef CATOS_CORE_H
#define CATOS_CORE_H

/*
 * catos_core.h - CatOS v1.0 Unified Modular Catalytic Operating System ABI.
 *
 * Single freestanding-safe C11 header (zero external dependencies, zero AVX/AVX2/BMI)
 * uniting ALL THREE hardware substrates and ALL catalytic compute engines:
 *
 *   Substrates:
 *     1. CATOS_SUBSTRATE_QEMU_BAREMETAL  - 32-bit freestanding QEMU -m 16M micro-kernel
 *     2. CATOS_SUBSTRATE_LINUX_CATMEMD   - Hardened Wave 51A/51B AF_UNIX + SO_PEERCRED daemon
 *     3. CATOS_SUBSTRATE_GPU_VRAM_LLM    - RTX 3060 >90% Full-VRAM Live Qwen2.5-7B-Instruct
 *
 *   Compute Engines:
 *     1. CATOS_ENG_WALL3_B3_NONLINEAR    - Lean-4 Theorem 5 B_3 (6d+3c, t=4 vs oblivious 9)
 *     2. CATOS_ENG_WALL3_B3SQ_TENSOR     - Lean-4 Theorem 9 B_3^2 (12d+6c, t=16 vs oblivious 65)
 *     3. CATOS_ENG_K2_3XOR_SAT           - Catalytic Z/2^32Z phase-tape 3-XOR / K_2 verifier
 *     4. CATOS_ENG_HOLO_SVD_CSR_RAG      - Real-corpus .holo-SVD + CSR 2-hop retrieval
 *     5. CATOS_ENG_S5_CRT3               - 3-tenant orthogonal non-abelian S_5 CRT
 *     6. CATOS_ENG_H3_BF16               - Exact IEEE-754 BF16 H_3(Z_16369) arithmetic
 */

#include <stddef.h>
#include <stdint.h>

#define CATOS_ABI_VERSION 0x00010000U /* v1.0.0 */

typedef enum {
    CATOS_SUBSTRATE_QEMU_BAREMETAL = 1,
    CATOS_SUBSTRATE_LINUX_CATMEMD  = 2,
    CATOS_SUBSTRATE_GPU_VRAM_LLM   = 3
} CatosSubstrateKind;

typedef enum {
    CATOS_ENG_WALL3_B3_NONLINEAR = 1,
    CATOS_ENG_WALL3_B3SQ_TENSOR  = 2,
    CATOS_ENG_K2_3XOR_SAT        = 3,
    CATOS_ENG_HOLO_SVD_CSR_RAG   = 4,
    CATOS_ENG_S5_CRT3            = 5,
    CATOS_ENG_H3_BF16            = 6
} CatosEngineKind;

typedef struct {
    CatosSubstrateKind substrate;
    uint32_t           bank_id;
    uint32_t           flags;
    uint32_t           active;
    void              *host_ptr;     /* Valid for QEMU / Linux RAM banks */
    uint64_t           device_ptr;   /* Valid for GPU VRAM layer banks */
    uint64_t           byte_len;
    uint8_t            pre_sha256[32];
} CatosBankLease;

typedef struct {
    CatosEngineKind engine;
    uint64_t        ops_executed;
    uint64_t        catalytic_passes;
    uint64_t        oblivious_passes_ref;
    uint64_t        result_checksum;
    uint32_t        restored_exact;
    uint32_t        kill_control_caught;
} CatosEngineReport;

typedef struct CatosSubstrateOps {
    CatosSubstrateKind kind;
    const char        *name;
    int (*acquire_bank)(void *ctx, uint32_t bank_id, CatosBankLease *out_lease);
    int (*release_bank)(void *ctx, CatosBankLease *lease);
    int (*verify_bank)(void *ctx, const CatosBankLease *lease, uint8_t post_sha[32]);
} CatosSubstrateOps;

/* =========================================================================
 * Pure freestanding FIPS 180-4 SHA-256 (zero libc, works on QEMU + Linux)
 * ========================================================================= */
static const uint32_t CATOS_SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t catos_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static inline void catos_sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)blk[4U * i] << 24) | ((uint32_t)blk[4U * i + 1U] << 16) |
               ((uint32_t)blk[4U * i + 2U] << 8) | (uint32_t)blk[4U * i + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = catos_rotr32(w[i - 15U], 7U) ^ catos_rotr32(w[i - 15U], 18U) ^ (w[i - 15U] >> 3);
        uint32_t s1 = catos_rotr32(w[i - 2U], 17U) ^ catos_rotr32(w[i - 2U], 19U) ^ (w[i - 2U] >> 10);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = catos_rotr32(e, 6U) ^ catos_rotr32(e, 11U) ^ catos_rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + CATOS_SHA256_K[i] + w[i];
        uint32_t S0 = catos_rotr32(a, 2U) ^ catos_rotr32(a, 13U) ^ catos_rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static inline void catos_sha256(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint32_t off = 0U;
    while (len - off >= 64U) {
        catos_sha256_compress(h, data + off);
        off += 64U;
    }
    uint8_t pad[128];
    uint32_t rem = len - off;
    for (uint32_t i = 0U; i < rem; i++) pad[i] = data[off + i];
    pad[rem] = 0x80U;
    uint32_t total = (rem < 56U) ? 64U : 128U;
    for (uint32_t i = rem + 1U; i < total - 8U; i++) pad[i] = 0U;
    uint64_t bits = (uint64_t)len * 8ULL;
    for (uint32_t i = 0U; i < 8U; i++) {
        pad[total - 1U - i] = (uint8_t)(bits >> (8U * i));
    }
    catos_sha256_compress(h, pad);
    if (total == 128U) catos_sha256_compress(h, pad + 64U);
    for (uint32_t i = 0U; i < 8U; i++) {
        out[4U * i + 0U] = (uint8_t)(h[i] >> 24);
        out[4U * i + 1U] = (uint8_t)(h[i] >> 16);
        out[4U * i + 2U] = (uint8_t)(h[i] >> 8);
        out[4U * i + 3U] = (uint8_t)(h[i]);
    }
}

static inline int catos_sha256_eq(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0U;
    for (uint32_t i = 0U; i < 32U; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return (diff == 0U) ? 1 : 0;
}

#endif /* CATOS_CORE_H */
