/*
 * neo_bf16_k16_cat_attention.c - Disk-Backed MAP_SHARED BF16 K=16 Multi-Bank Catalytic Product &
 * Crash-Recovery Bridge uniting NEO OP199 (exact BF16/FP16 mantissa H_3 parity) + Wall-3 V25
 * (K=16 ring banks + SIGKILL recovery) + Wave 50A `libcatmem_crashsafe_v2.h` (zero-AVX, zero `/dev/shm`).
 *
 * Proves on a 4 MiB (4,194,304 B) disk-backed MAP_SHARED K=16 BF16 weight slab:
 *   1. Full IEEE-754 exact BF16 product via 4-nibble Heisenberg H_3(Z_16369) inside borrowed Bank 0
 *      words (including V23 tail-bug trigger 0xFFFFFFFFF0000000ULL & CAT24_CRT_LIMIT) while Tenant 0
 *      AND Tenant 2 (`S_5` `BNODE_OR`) are simultaneously active and independently verified by value:
 *      - 4,096 sampled normal BF16 products (0-ULP bit-exact IEEE-754 float32 parity)
 *      - 12 explicit IEEE-754 edge-case products (+0, -0, -0*1, 0*Inf->NaN, Inf*1.5->+Inf,
 *        NaN propagation, BF16 subnormal 0x0001*0x7F00=2^-6, FP32 subnormal output 2^-127,
 *        underflow 2^-252->+0, overflow 3*2^127->+Inf, negative subnormal, signed underflow -> -0).
 *   2. Real nonzero-edge (deg_in=2, D=2, n=32) `PUSH_FWD` + `SHIFT_FWD` + `param_armed` process-crash
 *      recovery via `fork()` + `SIGKILL` on Banks 1, 2, 3:
 *      - Verifies pre-kill mutation actually changed bank bytes/header (nontrivial beta > 0)
 *      - Verifies live-PID recovery refusal (`CAT22_RECOVER_BUSY`), dead-worker wait-free MCIV
 *        reads with `mciv_max_reads >= 3` (proving nonzero-edge PUSH_FWD reconstruction!) and `0`
 *        drift / `0` nonfinite on all read words, exact post-recovery header reset (`bank_active==0`,
 *        `intent_idx==UINT64_MAX`, `param_armed==0`, `phase==IDLE`, even `seq`/`epoch`), and
 *        100% SHA-256 restoration of all 4 MiB payload bytes!
 *      - Honest scope: process-crash consistency over disk-backed MAP_SHARED (not power-loss sync),
 *        elementwise BF16 product parity (not full softmax), and serialized crash-window snapshots.
 */

#define _POSIX_C_SOURCE 200809L
#include "libcatmem_crashsafe_v2.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define K_BANKS       16U
#define BANK_WORDS    32768U  /* 256 KiB per bank -> 4 MiB total = 2,097,152 BF16 lanes */
#define TOTAL_WORDS   (K_BANKS * BANK_WORDS)
#define PAYLOAD_BYTES ((size_t)TOTAL_WORDS * sizeof(uint64_t))
#define HDR_OFFSET    8192U

typedef struct {
    CatV2BankHeader banks[K_BANKS];
    _Atomic uint32_t ready_flag;
} Bf16SlabSuper;

_Static_assert(sizeof(Bf16SlabSuper) <= HDR_OFFSET, "Bf16SlabSuper must fit in HDR_OFFSET");

static const uint32_t K256_B[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t ror32_b(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_blk_b(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (unsigned j = 0; j < 16u; j++)
        w[j] = ((uint32_t)blk[4*j]<<24)|((uint32_t)blk[4*j+1]<<16)|((uint32_t)blk[4*j+2]<<8)|(uint32_t)blk[4*j+3];
    for (unsigned j = 16u; j < 64u; j++) {
        uint32_t x = w[j-15u], y = w[j-2u];
        w[j] = w[j-16u] + (ror32_b(x,7)^ror32_b(x,18)^(x>>3)) + w[j-7u] + (ror32_b(y,17)^ror32_b(y,19)^(y>>10));
    }
    uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (unsigned j = 0; j < 64u; j++) {
        uint32_t S1 = ror32_b(e,6)^ror32_b(e,11)^ror32_b(e,25), ch = (e&f)^((~e)&g), t1 = h+S1+ch+K256_B[j]+w[j];
        uint32_t S0 = ror32_b(a,2)^ror32_b(a,13)^ror32_b(a,22), maj = (a&b)^(a&c)^(b&c), t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256_b(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64];
    uint32_t bi = 0u;
    for (size_t i = 0; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64u) { sha256_blk_b(st, blk); bi = 0u; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80u;
    if (bi > 56u) { while (bi < 64u) blk[bi++] = 0u; sha256_blk_b(st, blk); bi = 0u; }
    while (bi < 56u) blk[bi++] = 0u;
    for (int j = 7; j >= 0; j--) blk[56u + (unsigned)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFu);
    sha256_blk_b(st, blk);
    for (unsigned k = 0; k < 8u; k++) {
        out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16);
        out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFu);
    }
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); /* quiet NaN */
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + round_bias) >> 16);
}

/* Full IEEE-754 exact BF16 product via 4-nibble Heisenberg H_3(Z_16369) inside live borrowed words.
 * Handles +0/-0, BF16 subnormals, Inf/NaN, 0*Inf->NaN, FP32 subnormal output with RNE, underflow, overflow. */
static int bf16_mul_catalytic_h3(
    const Cat24CrtCtx *crt, uint64_t *rx, uint64_t *ry, uint64_t *rz,
    uint16_t a_bf16, uint16_t b_bf16, float *out_f32
) {
    uint32_t sa = (a_bf16 >> 15) & 1u, ea = (a_bf16 >> 7) & 0xFFu, fa = a_bf16 & 0x7Fu;
    uint32_t sb = (b_bf16 >> 15) & 1u, eb = (b_bf16 >> 7) & 0xFFu, fb = b_bf16 & 0x7Fu;
    uint32_t s_out = sa ^ sb;

    int a_nan = (ea == 0xFFu && fa != 0u), b_nan = (eb == 0xFFu && fb != 0u);
    int a_inf = (ea == 0xFFu && fa == 0u), b_inf = (eb == 0xFFu && fb == 0u);
    int a_zero = (ea == 0u && fa == 0u),   b_zero = (eb == 0u && fb == 0u);

    uint32_t bits = 0u;
    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        bits = 0x7FC00000u; /* canonical quiet NaN */
        memcpy(out_f32, &bits, sizeof(float));
        return 0;
    }
    if (a_inf || b_inf) {
        bits = (s_out << 31) | 0x7F800000u;
        memcpy(out_f32, &bits, sizeof(float));
        return 0;
    }
    if (a_zero || b_zero) {
        bits = (s_out << 31);
        memcpy(out_f32, &bits, sizeof(float));
        return 0;
    }

    int32_t exp_a, exp_b;
    uint32_t ma, mb;
    if (ea == 0u) {
        exp_a = -126; ma = fa;
        while ((ma & 0x80u) == 0u) { ma <<= 1; exp_a--; }
    } else {
        exp_a = (int32_t)ea - 127; ma = fa | 0x80u;
    }
    if (eb == 0u) {
        exp_b = -126; mb = fb;
        while ((mb & 0x80u) == 0u) { mb <<= 1; exp_b--; }
    } else {
        exp_b = (int32_t)eb - 127; mb = fb | 0x80u;
    }

    uint64_t a_hi = (ma >> 4) & 0xFu, a_lo = ma & 0xFu;
    uint64_t b_hi = (mb >> 4) & 0xFu, b_lo = mb & 0xFu;
    uint64_t terms[4][2] = { {a_hi, b_hi}, {a_hi, b_lo}, {a_lo, b_hi}, {a_lo, b_lo} };
    uint32_t prod_parts[4] = {0u, 0u, 0u, 0u};

    for (int t = 0; t < 4; t++) {
        uint64_t r0 = 0ULL, r1 = 0ULL;
        if (cat24_crt_get_checked(crt, c22_load_word(rz, 0U), 1U, &r0) != 0) return -1;
        if (cat24_crt_h3_mul_acc(crt, rx, ry, rz, 1U, terms[t][0], terms[t][1]) != 0) return -1;
        if (cat24_crt_get_checked(crt, c22_load_word(rz, 0U), 1U, &r1) != 0) return -1;
        uint64_t p = (r1 + CAT24_Q1 - r0) % CAT24_Q1;
        if (cat24_crt_sub(crt, rz, 1U, p) != 0) return -1;
        prod_parts[t] = (uint32_t)p;
    }

    uint32_t mant_prod = (prod_parts[0] << 8) + ((prod_parts[1] + prod_parts[2]) << 4) + prod_parts[3];
    int32_t exp_unb = exp_a + exp_b;
    uint32_t sig24;
    if (mant_prod & (1u << 15)) {
        exp_unb += 1;
        sig24 = mant_prod << 8; /* bit 23 set */
    } else {
        sig24 = mant_prod << 9; /* bit 23 set */
    }

    int32_t biased = exp_unb + 127;
    if (biased >= 255) {
        bits = (s_out << 31) | 0x7F800000u;
    } else if (biased >= 1) {
        bits = (s_out << 31) | ((uint32_t)biased << 23) | (sig24 & 0x7FFFFFu);
    } else {
        /* FP32 subnormal / underflow with round-to-nearest-even */
        int32_t shift = 1 - biased;
        if (shift >= 26) {
            bits = (s_out << 31);
        } else {
            uint32_t q = sig24 >> (uint32_t)shift;
            uint32_t rem_mask = (1u << (uint32_t)shift) - 1u;
            uint32_t rem = sig24 & rem_mask;
            uint32_t half = 1u << (uint32_t)(shift - 1);
            if (rem > half || (rem == half && (q & 1u))) q++;
            bits = (s_out << 31) | q; /* handles carry into biased==1 automatically */
        }
    }
    memcpy(out_f32, &bits, sizeof(float));
    return 0;
}

static int check_hdr_clean(const CatV2BankHeader *h) {
    uint64_t ep = atomic_load_explicit(&h->epoch, memory_order_seq_cst);
    uint64_t sq = atomic_load_explicit(&h->seq, memory_order_seq_cst);
    uint64_t cp = atomic_load_explicit(&h->cur_packed, memory_order_seq_cst);
    return ((ep & 1ULL) == 0ULL && (sq & 1ULL) == 0ULL &&
            (uint32_t)(cp & 7ULL) == CAT22_LR_IDLE &&
            atomic_load_explicit(&h->bank_active, memory_order_seq_cst) == 0U &&
            atomic_load_explicit(&h->intent_idx, memory_order_seq_cst) == UINT64_MAX &&
            atomic_load_explicit(&h->param_armed, memory_order_seq_cst) == 0U &&
            atomic_load_explicit(&h->recover_lock, memory_order_seq_cst) == 0U);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <disk_slab_path>\n", argv[0]); return 2; }
    const char *slab_path = argv[1];
    size_t map_bytes = HDR_OFFSET + PAYLOAD_BYTES;
    int exit_rc = 1;

    int fd = open(slab_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) { perror("open"); return 2; }
    if (ftruncate(fd, (off_t)map_bytes) != 0) { perror("ftruncate"); close(fd); return 2; }
    uint8_t *raw = (uint8_t *)mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (raw == MAP_FAILED) { perror("mmap"); close(fd); return 2; }

    /* SHA-256 FIPS 180-4 KAT self-test ("abc") */
    uint8_t kat[32];
    const uint8_t abc_exp[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    sha256_b((const uint8_t *)"abc", 3U, kat);
    int sha_kat_ok = (memcmp(kat, abc_exp, 32U) == 0);

    Bf16SlabSuper *sb = (Bf16SlabSuper *)raw;
    memset(sb, 0, HDR_OFFSET);
    uint64_t *payload = (uint64_t *)(raw + HDR_OFFSET);

    uint64_t rng = 0x51B0CAFE12345678ULL;
    for (uint32_t i = 0U; i < TOTAL_WORDS; i++) {
        uint64_t w = 0ULL;
        for (unsigned lane = 0U; lane < 4U; lane++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float val = ((float)((int32_t)((rng >> 40) & 0xFFFFu) - 32768) / 32768.0f) * 1.75f;
            if (fabsf(val) < 0.05f) val = (val < 0.0f) ? -0.125f : 0.125f;
            w |= ((uint64_t)f32_to_bf16_rne(val)) << (lane * 16U);
        }
        payload[i] = w;
    }
    payload[0] = 0xBF80BF80BF80BF80ULL;
    payload[1] = 0xFFFFFFFFF0000000ULL;
    payload[2] = CAT24_CRT_LIMIT;

    uint8_t full_sha0[32], full_sha1[32];
    sha256_b((const uint8_t *)payload, PAYLOAD_BYTES, full_sha0);

    /* Nonzero degree-2 graph (n=32, D=2 -> n_reg=64 words) so PUSH_FWD actually exercises multi-edge MCIV! */
    const uint32_t gn = 32U, gD = 2U, gn_reg = gn * gD;
    uint32_t in_ptr[33];
    uint32_t in_nbr[64];
    for (uint32_t v = 0U; v < gn; v++) {
        in_ptr[v] = 2U * v;
        in_nbr[2U * v]     = (v + gn - 1U) % gn;
        in_nbr[2U * v + 1U] = (v + gn - 3U) % gn;
    }
    in_ptr[gn] = 2U * gn;

    for (uint32_t b = 0U; b < K_BANKS; b++) {
        CatV2BankHeader *h = &sb->banks[b];
        memset(h, 0, sizeof(*h));
        h->n = gn; h->D = gD; h->n_reg = gn_reg; h->s = 0U; h->t = 17U;
        atomic_store_explicit(&h->intent_idx, UINT64_MAX, memory_order_relaxed);
    }

    /* PART 1: Full IEEE-754 BF16 4-nibble H_3 product parity (4,096 normal + 12 special edge cases)
     * inside Bank 0 WHILE Tenant 0 and Tenant 2 (S_5 BNODE_OR) are simultaneously active & value-checked! */
    Cat24VM vm;
    if (!cat24_vm_init(&vm, payload, BANK_WORDS)) goto cleanup;
    if (cat24_lease_push_crt(&vm.pool, 0U, 256U) != 0) goto cleanup;

    uint64_t t0_pre = 0ULL, s5_pre = 0ULL, s5_mid = 0ULL, s5_post = 0ULL;
    if (cat24_crt_get_checked(&vm.crt, payload[0], 0U, &t0_pre) != 0) goto cleanup;
    if (cat24_crt_add(&vm.crt, &payload[0], 0U, 7777ULL) != 0) goto cleanup;
    Cat24BoolNode or_nodes[3] = {
        { CAT24_BNODE_VAR, 0U, -1, -1 },
        { CAT24_BNODE_VAR, 1U, -1, -1 },
        { CAT24_BNODE_OR,  0U,  0,  1 },
    };
    uint8_t or_vars[2] = { 0U, 1U };
    if (cat24_crt_get_checked(&vm.crt, payload[2], 2U, &s5_pre) != 0) goto cleanup;
    if (cat24_crt_s5_eval_node(&vm.crt, or_nodes, 3U, 2, or_vars, 2U, vm.crt.s5.sigma_id, &payload[2], &vm.s5_gates_executed, 0U) != 0) goto cleanup;
    if (cat24_crt_get_checked(&vm.crt, payload[2], 2U, &s5_mid) != 0) goto cleanup;

    uint32_t bf16_exact_products = 0U, bf16_total_products = 4096U;
    for (uint32_t i = 0U; i < bf16_total_products; i++) {
        uint64_t w_src = payload[1024U + (i / 4U)];
        uint64_t v_src = payload[2048U + (i / 4U)];
        uint16_t a_bf = (uint16_t)((w_src >> ((i & 3U) * 16U)) & 0xFFFFu);
        uint16_t b_bf = (uint16_t)((v_src >> ((i & 3U) * 16U)) & 0xFFFFu);
        float ref_p = bf16_to_f32(a_bf) * bf16_to_f32(b_bf), cat_p = 0.0f;
        if (bf16_mul_catalytic_h3(&vm.crt, &payload[0], &payload[1], &payload[2], a_bf, b_bf, &cat_p) != 0) goto cleanup;
        uint32_t rb, cb;
        memcpy(&rb, &ref_p, 4U); memcpy(&cb, &cat_p, 4U);
        if (rb == cb) bf16_exact_products++;
    }

    const uint16_t edge_pairs[12][2] = {
        {0x0000u, 0x3F80u}, /* +0 * +1 = +0 */
        {0x8000u, 0x3F80u}, /* -0 * +1 = -0 */
        {0x8000u, 0xBF80u}, /* -0 * -1 = +0 */
        {0x0000u, 0x7F80u}, /* +0 * +Inf = NaN */
        {0x7F80u, 0x3FC0u}, /* +Inf * 1.5 = +Inf */
        {0xFF80u, 0x3FC0u}, /* -Inf * 1.5 = -Inf */
        {0x7FC1u, 0x3F80u}, /* NaN * 1 = NaN */
        {0x0001u, 0x7F00u}, /* subnormal 2^-133 * 2^127 = 2^-6 */
        {0x0080u, 0x3F00u}, /* min_normal * 0.5 = FP32 subnormal 2^-127 */
        {0x0080u, 0x0080u}, /* min_normal^2 -> underflow +0 */
        {0x8080u, 0x0080u}, /* -min_normal * min_normal -> underflow -0 */
        {0x4040u, 0x7F00u}, /* 3.0 * 2^127 -> overflow +Inf */
    };
    uint32_t edge_exact = 0U;
    for (int e = 0; e < 12; e++) {
        float ref_p = bf16_to_f32(edge_pairs[e][0]) * bf16_to_f32(edge_pairs[e][1]);
        float cat_p = 0.0f;
        if (bf16_mul_catalytic_h3(&vm.crt, &payload[0], &payload[1], &payload[2], edge_pairs[e][0], edge_pairs[e][1], &cat_p) != 0) goto cleanup;
        if (isnan(ref_p)) {
            if (isnan(cat_p)) edge_exact++;
        } else {
            uint32_t rb, cb;
            memcpy(&rb, &ref_p, 4U); memcpy(&cb, &cat_p, 4U);
            if (rb == cb) edge_exact++;
        }
    }

    /* Check Tenant 2 survived 4,108 H_3 operations intact, then unwind T2 -> T0 out-of-order */
    uint64_t s5_after_h3 = 0ULL;
    if (cat24_crt_get_checked(&vm.crt, payload[2], 2U, &s5_after_h3) != 0) goto cleanup;
    if (cat24_crt_s5_eval_node(&vm.crt, or_nodes, 3U, 2, or_vars, 2U, vm.crt.s5.inv[vm.crt.s5.sigma_id], &payload[2], &vm.s5_gates_executed, 0U) != 0) goto cleanup;
    if (cat24_crt_get_checked(&vm.crt, payload[2], 2U, &s5_post) != 0) goto cleanup;
    int t2_exact = ((uint8_t)s5_mid == vm.crt.s5.mul[(uint8_t)s5_pre][vm.crt.s5.sigma_id] &&
                    s5_after_h3 == s5_mid && s5_post == s5_pre);

    uint64_t t0_post = 0ULL;
    if (cat24_crt_get_checked(&vm.crt, payload[0], 0U, &t0_post) != 0) goto cleanup;
    int t0_exact = (((t0_post + CAT24_Q0 - t0_pre) % CAT24_Q0) == 7777ULL);
    if (cat24_crt_sub(&vm.crt, &payload[0], 0U, 7777ULL) != 0) goto cleanup;
    if (cat24_lease_pop(&vm.pool) != 0) goto cleanup;

    /* PART 2: Serialized-window fork() + SIGKILL crash-recovery on Banks 1, 2, 3 with REAL deg_in=2 PUSH_FWD */
    const uint32_t crash_banks[3] = { 1U, 2U, 3U };
    uint32_t live_refused = 0U, sigkill_healed = 0U, hdr_clean_after = 0U, pre_mutated_ok = 0U;
    uint32_t mciv_reads_checked = 0U, mciv_drift = 0U, mciv_nonfinite = 0U, max_reads = 0U;
    uint64_t mciv_retries = 0ULL;

    for (int mode = 0; mode < 3; mode++) {
        uint32_t b = crash_banks[mode];
        uint64_t *bptr = payload + (size_t)b * BANK_WORDS;
        uint64_t snap_words[64];
        memcpy(snap_words, bptr, sizeof(snap_words));
        uint8_t bsha0[32], bsha_pre[32], bsha1[32];
        sha256_b((const uint8_t *)bptr, (size_t)BANK_WORDS * 8U, bsha0);

        atomic_store_explicit(&sb->ready_flag, 0U, memory_order_seq_cst);
        pid_t pid = fork();
        if (pid < 0) goto cleanup;
        if (pid == 0) {
            CatV2BankHeader *h = &sb->banks[b];
            atomic_store_explicit(&h->worker_pid, (int32_t)getpid(), memory_order_seq_cst);
            atomic_store_explicit(&h->bank_active, 1U, memory_order_seq_cst);
            uint64_t beta = c22_find_valid_beta(bptr, gn_reg, CAT22_PM44_C0, 1U);
            CatV2Cursor c_shift = { CAT22_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
            cat_v2_atomic_set_cursor(h, c_shift, beta, CAT22_PM44_C0);

            if (mode == 0) {
                for (uint32_t k = 0U; k < 17U; k++) {
                    CatV2Cursor nxt = { CAT22_LR_SHIFT_FWD, k + 1U, 0U, 0U, 0U, 0U };
                    cat_v2_atomic_mutate(h, bptr, k, c22_load_word(bptr, k) + beta, nxt);
                }
            } else if (mode == 1) {
                /* Full shift + real deg_in=2 PUSH_FWD across layer 1 vertices 0..11 + armed intent on v=12! */
                for (uint32_t k = 0U; k < gn_reg; k++) {
                    CatV2Cursor nxt = { CAT22_LR_SHIFT_FWD, k + 1U, 0U, 0U, 0U, 0U };
                    cat_v2_atomic_mutate(h, bptr, k, c22_load_word(bptr, k) + beta, nxt);
                }
                CatV2Cursor c_push0 = { CAT22_LR_PUSH_FWD, 0U, 1U, 0U, 0U, 0U };
                cat_v2_atomic_mutate(h, bptr, 0U, c22_add_mod_val(c22_load_word(bptr, 0U), 1ULL, CAT22_PM44_C0), c_push0);
                for (uint32_t v = 0U; v < 12U; v++) {
                    uint32_t dst_idx = gn + v;
                    /* Edge 0: self-loop from layer 0 vertex v */
                    uint64_t d0 = c22_mod(c22_load_word(bptr, v), CAT22_PM44_C0);
                    CatV2Cursor n0 = { CAT22_LR_PUSH_FWD, 0U, 1U, 0U, v, 1U };
                    cat_v2_atomic_mutate(h, bptr, dst_idx, c22_add_mod_val(c22_load_word(bptr, dst_idx), d0, CAT22_PM44_C0), n0);
                    /* Edges 1..2: real in-neighbors from in_nbr */
                    for (uint32_t e = 0U; e < 2U; e++) {
                        uint32_t u = in_nbr[in_ptr[v] + e];
                        uint64_t de = c22_mod(c22_load_word(bptr, u), CAT22_PM44_C0);
                        CatV2Cursor ne = { CAT22_LR_PUSH_FWD, 0U, 1U, 0U, v, 2U + e };
                        cat_v2_atomic_mutate(h, bptr, dst_idx, c22_add_mod_val(c22_load_word(bptr, dst_idx), de, CAT22_PM44_C0), ne);
                    }
                }
                /* Leave v=12 mid-mutation with armed intent_idx */
                uint32_t dst12 = gn + 12U;
                uint64_t orig12 = c22_load_word(bptr, dst12);
                uint64_t s0 = atomic_load_explicit(&h->seq, memory_order_relaxed);
                atomic_store_explicit(&h->seq, s0 + 1ULL, memory_order_seq_cst);
                atomic_store_explicit(&h->prev_packed, atomic_load_explicit(&h->cur_packed, memory_order_relaxed), memory_order_relaxed);
                atomic_store_explicit(&h->intent_old, orig12, memory_order_relaxed);
                atomic_store_explicit(&h->intent_idx, (uint64_t)dst12, memory_order_seq_cst);
                c22_store_word(bptr, dst12, c22_add_mod_val(orig12, 19ULL, CAT22_PM44_C0));
            } else {
                for (uint32_t k = 0U; k < gn_reg; k++) {
                    CatV2Cursor nxt = { CAT22_LR_SHIFT_FWD, k + 1U, 0U, 0U, 0U, 0U };
                    cat_v2_atomic_mutate(h, bptr, k, c22_load_word(bptr, k) + beta, nxt);
                }
                uint64_t e0 = atomic_load_explicit(&h->epoch, memory_order_relaxed);
                uint64_t s0 = atomic_load_explicit(&h->seq, memory_order_relaxed);
                atomic_store_explicit(&h->epoch, e0 + 1ULL, memory_order_seq_cst);
                atomic_store_explicit(&h->seq, s0 + 1ULL, memory_order_seq_cst);
                atomic_store_explicit(&h->prev_packed, atomic_load_explicit(&h->cur_packed, memory_order_relaxed), memory_order_relaxed);
                atomic_store_explicit(&h->prev_beta, beta, memory_order_relaxed);
                atomic_store_explicit(&h->prev_c, CAT22_PM44_C0, memory_order_relaxed);
                atomic_store_explicit(&h->param_armed, 1U, memory_order_seq_cst);
                atomic_store_explicit(&h->beta, beta + CAT22_PM44_C1, memory_order_relaxed);
                atomic_store_explicit(&h->c, CAT22_PM44_C1, memory_order_relaxed);
            }
            atomic_store_explicit(&sb->ready_flag, 1U, memory_order_seq_cst);
            for (;;) pause();
        }

        while (atomic_load_explicit(&sb->ready_flag, memory_order_seq_cst) == 0U) {
            struct timespec ts = { 0, 1000000L };
            nanosleep(&ts, NULL);
        }
        /* Confirm payload actually mutated before kill */
        sha256_b((const uint8_t *)bptr, (size_t)BANK_WORDS * 8U, bsha_pre);
        if (memcmp(bsha0, bsha_pre, 32U) != 0) pre_mutated_ok++;

        if (cat_v2_crash_recover(&sb->banks[b], bptr, in_ptr, in_nbr) == CAT22_RECOVER_BUSY) live_refused++;
        if (mode == 0) {
            for (uint32_t k = 0U; k < gn_reg; k++) {
                uint64_t w = cat_v2_concurrent_read_u64(&sb->banks[b], bptr, in_ptr, in_nbr, k, &max_reads, &mciv_retries);
                mciv_reads_checked++;
                if (w != snap_words[k]) mciv_drift++;
                for (unsigned lane = 0U; lane < 4U; lane++) {
                    if (!isfinite(bf16_to_f32((uint16_t)((w >> (lane * 16U)) & 0xFFFFu)))) mciv_nonfinite++;
                }
            }
        }
        if (kill(pid, SIGKILL) != 0) goto cleanup;
        int st = 0;
        if (waitpid(pid, &st, 0) != pid || !WIFSIGNALED(st) || WTERMSIG(st) != SIGKILL) goto cleanup;

        for (uint32_t k = 0U; k < gn_reg; k++) {
            uint64_t w = cat_v2_concurrent_read_u64(&sb->banks[b], bptr, in_ptr, in_nbr, k, &max_reads, &mciv_retries);
            mciv_reads_checked++;
            if (w != snap_words[k]) mciv_drift++;
            for (unsigned lane = 0U; lane < 4U; lane++) {
                if (!isfinite(bf16_to_f32((uint16_t)((w >> (lane * 16U)) & 0xFFFFu)))) mciv_nonfinite++;
            }
        }
        uint64_t rec = cat_v2_crash_recover(&sb->banks[b], bptr, in_ptr, in_nbr);
        sha256_b((const uint8_t *)bptr, (size_t)BANK_WORDS * 8U, bsha1);
        if (rec != CAT22_RECOVER_BUSY && rec > 0ULL && memcmp(bsha0, bsha1, 32U) == 0) sigkill_healed++;
        if (check_hdr_clean(&sb->banks[b])) hdr_clean_after++;
    }

    sha256_b((const uint8_t *)payload, PAYLOAD_BYTES, full_sha1);
    int full_slab_sha_ok = (memcmp(full_sha0, full_sha1, 32U) == 0);

    printf("{\"sha256_kat_abc_ok\":%s,\"k_banks\":%u,\"bf16_lanes_in_slab\":%u,\"payload_bytes\":%zu,"
           "\"bf16_h3_normal_exact\":%u,\"bf16_h3_normal_total\":%u,"
           "\"bf16_ieee754_edge_exact\":%u,\"bf16_ieee754_edge_total\":12,"
           "\"t0_concurrent_exact\":%s,\"t2_s5_concurrent_exact\":%s,"
           "\"sigkill_windows_tested\":3,\"pre_kill_mutation_verified\":%u,"
           "\"live_pid_refused\":%u,\"sigkill_healed_sha256\":%u,\"post_recover_headers_clean\":%u,"
           "\"mciv_sampled_words_checked\":%u,\"mciv_drift_errors\":%u,"
           "\"mciv_sampled_nonfinite_errors\":%u,\"mciv_max_reads\":%u,"
           "\"full_payload_4mib_sha256_exact\":%s}\n",
           sha_kat_ok ? "true" : "false", K_BANKS, TOTAL_WORDS * 4U, PAYLOAD_BYTES,
           bf16_exact_products, bf16_total_products, edge_exact,
           t0_exact ? "true" : "false", t2_exact ? "true" : "false",
           pre_mutated_ok, live_refused, sigkill_healed, hdr_clean_after,
           mciv_reads_checked, mciv_drift, mciv_nonfinite, max_reads,
           full_slab_sha_ok ? "true" : "false");

    if (sha_kat_ok && bf16_exact_products == bf16_total_products && edge_exact == 12U &&
        t0_exact && t2_exact && pre_mutated_ok == 3U && live_refused == 3U &&
        sigkill_healed == 3U && hdr_clean_after == 3U &&
        mciv_drift == 0U && mciv_nonfinite == 0U && max_reads == 4U && full_slab_sha_ok) {
        exit_rc = 0;
    }

cleanup:
    munmap(raw, map_bytes);
    close(fd);
    return exit_rc;
}
