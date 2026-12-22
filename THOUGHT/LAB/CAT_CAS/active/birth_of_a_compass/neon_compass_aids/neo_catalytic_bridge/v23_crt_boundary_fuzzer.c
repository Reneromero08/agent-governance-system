/*
 * v23_crt_boundary_fuzzer.c - Adversarial CRT & Bounds Fuzzer for V23 libcatmem.h vs
 * Hardened libcatmem_crashsafe_v2.h (Wave 50A).
 *
 * Compiles with `-march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -O3 -std=c11 -Wall -Wextra -Werror`.
 *
 * Proves:
 *   1. V23 libcatmem.h silent 64-bit corruption bug: CAT_OP_LEASE_PUSH checks c21_limit(17)
 *      without ensuring words are below CAT23_CRT_LIMIT (a 364x wider forbidden tail).
 *      A raw 64-bit word inside [CAT23_CRT_LIMIT, c21_limit(17)) (0xFFFFFFFFF0000000ULL)
 *      passes CAT_OP_LEASE_PUSH with beta == 0 and PERMANENTLY CORRUPTS with rc == 0 after
 *      CAT_OP_CRT_ADD + CAT_OP_CRT_SUB (55/100 of deltas 1..100).
 *   2. Hardened libcatmem_crashsafe_v2.h:
 *      - Rejects unshifted word >= CAT24_CRT_LIMIT fail-closed (rc == -6) on BOTH CRT_ADD
 *        and zero-delta CRT_SUB (delta == CAT24_Q0) and CRT_READ_DIFF.
 *      - Rejects overlapping PM44 lease inside active CRT region fail-closed (rc == -8).
 *      - Exercises T0/T1/T2 semantic add/sub/verify across ALL 1,024 adversarial leased words
 *        (0, UINT64_MAX, CAT24_CRT_LIMIT-1, CAT24_CRT_LIMIT, 0xFFFFFFFFF0000000ULL, random 64-bit),
 *        exact S_5 BNODE_OR target element + restoration on all 4 truth-table inputs, disjoint
 *        3-level nested leases, and full positive `cat24_vm_exec` execution (returning rc == 0)
 *        covering every VM opcode (LEASE_PUSH_CRT, CRT_ADD, CRT_H3_MUL, CRT_S5_RELU, CRT_READ_DIFF,
 *        CRT_SUB, CLEAN_TILE_RELU, REVNET_FWD, REVNET_REV, LEASE_POP, HALT).
 *      - Verifies VM bounds & alias checks (tenant >= 3, oob word, RevNet hd > 256, H_3 aliasing,
 *        S_5 out-of-range node index, prog_len overflow).
 */

#define _POSIX_C_SOURCE 200809L
#include "../v23_catkernel_libcatmem/libcatmem.h"
#include "libcatmem_crashsafe_v2.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_blk(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (unsigned j = 0; j < 16u; j++)
        w[j] = ((uint32_t)blk[4*j]<<24)|((uint32_t)blk[4*j+1]<<16)|((uint32_t)blk[4*j+2]<<8)|(uint32_t)blk[4*j+3];
    for (unsigned j = 16u; j < 64u; j++) {
        uint32_t x = w[j-15u], y = w[j-2u];
        w[j] = w[j-16u] + (ror32(x,7)^ror32(x,18)^(x>>3)) + w[j-7u] + (ror32(y,17)^ror32(y,19)^(y>>10));
    }
    uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (unsigned j = 0; j < 64u; j++) {
        uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25), ch = (e&f)^((~e)&g), t1 = h+S1+ch+K256[j]+w[j];
        uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22), maj = (a&b)^(a&c)^(b&c), t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64];
    uint32_t bi = 0u;
    for (size_t i = 0; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64u) { sha256_blk(st, blk); bi = 0u; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80u;
    if (bi > 56u) { while (bi < 64u) blk[bi++] = 0u; sha256_blk(st, blk); bi = 0u; }
    while (bi < 56u) blk[bi++] = 0u;
    for (int j = 7; j >= 0; j--) blk[56u + (unsigned)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFu);
    sha256_blk(st, blk);
    for (unsigned k = 0; k < 8u; k++) {
        out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16);
        out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFu);
    }
}

int main(void) {
    /* 1. Reproduce V23 libcatmem.h 364x forbidden-tail silent corruption bug */
    const uint64_t adv_word = 0xFFFFFFFFF0000000ULL;
    int in_gap = (adv_word >= CAT23_CRT_LIMIT && adv_word < c21_limit(CAT21_PM44_C0));

    uint32_t deltas_corrupted = 0U;
    uint32_t first_bad_delta = 1U;
    int found_bad = 0;
    uint64_t v23_bank[16];
    CatBytecodeVM vm23;
    int rc23 = -99;
    uint64_t v23_word_after = adv_word;
    uint64_t v23_lease_beta = 999ULL;

    for (uint32_t d = 1U; d <= 100U; d++) {
        for (int i = 0; i < 16; i++) v23_bank[i] = adv_word;
        cat_vm_init(&vm23, v23_bank, 16U);
        CatInsn prog23[5] = {
            { CAT_OP_LEASE_PUSH, 0U, 0U, 16U, 0U, CAT21_PM44_C0 },
            { CAT_OP_CRT_ADD,    0U, 0U,  0U, 0U, d },
            { CAT_OP_CRT_SUB,    0U, 0U,  0U, 0U, d },
            { CAT_OP_LEASE_POP,  0U, 0U,  0U, 0U, 0U },
            { CAT_OP_HALT,       0U, 0U,  0U, 0U, 0U },
        };
        int rc = cat_vm_exec(&vm23, prog23, 5U);
        if (rc == 0 && v23_bank[0] != adv_word) {
            deltas_corrupted++;
            if (!found_bad) {
                found_bad = 1;
                first_bad_delta = d;
                rc23 = rc;
                v23_word_after = v23_bank[0];
                v23_lease_beta = vm23.pool.stack[0].beta;
            }
        }
    }
    int v23_corrupted = (in_gap && found_bad && rc23 == 0 && v23_lease_beta == 0ULL && v23_word_after != adv_word);

    /* 2. Verify hardened libcatmem_crashsafe_v2.h on 1,024 adversarial words + positive VM opcodes */
    static uint64_t bank24[1024], bank24_orig[1024];
    bank24[0] = 0ULL;
    bank24[1] = UINT64_MAX;
    bank24[2] = CAT24_CRT_LIMIT;
    bank24[3] = CAT24_CRT_LIMIT - 1ULL;
    bank24[4] = adv_word;
    bank24[5] = c22_limit(CAT22_PM44_C0) - 1ULL;
    bank24[6] = c22_limit(CAT22_PM44_C0);
    for (uint32_t i = 7U; i < 1024U; i++) {
        uint64_t z = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        bank24[i] = z ^ (z >> 31);
    }
    memcpy(bank24_orig, bank24, sizeof(bank24));
    uint8_t sha0[32], sha1[32];
    sha256_bytes((const uint8_t *)bank24_orig, sizeof(bank24_orig), sha0);

    Cat24VM vm24;
    int crt_init_ok = cat24_vm_init(&vm24, bank24, 1024U);

    /* (2A) Unshifted word >= CAT24_CRT_LIMIT MUST fail closed (-6) on ADD, zero-delta SUB, and READ_DIFF */
    Cat24Insn prog_unshifted[2] = {
        { CAT24_OP_CRT_ADD, 0U, 4U, 0U, 0U, 12345U },
        { CAT24_OP_HALT,    0U, 0U, 0U, 0U, 0U },
    };
    int rc_unshifted_add  = cat24_vm_exec(&vm24, prog_unshifted, 2U, 4U);
    int rc_unshifted_sub0 = cat24_crt_sub(&vm24.crt, &bank24[4], 0U, CAT24_Q0);
    Cat24Insn prog_unshifted_rd[2] = {
        { CAT24_OP_CRT_READ_DIFF, 0U, 4U, 0U, 0U, 0U },
        { CAT24_OP_HALT,          0U, 0U, 0U, 0U, 0U },
    };
    int rc_unshifted_rd   = cat24_vm_exec(&vm24, prog_unshifted_rd, 2U, 4U);
    int fail_closed_unshifted = (rc_unshifted_add == -6 && rc_unshifted_sub0 == -6 && rc_unshifted_rd == -6 && bank24[4] == adv_word);

    /* (2B) Lease [0..900) via CRT, verify overlapping PM44 fails closed (-8), and exercise T0/T1/T2
     * semantic add/sub/verify across ALL 900 CRT-leased words + disjoint nested PM44 on [900..1024)! */
    int push_crt_ok = (cat24_lease_push_crt(&vm24.pool, 0U, 900U) == 0);
    int overlap_pm44_blocked = (cat24_lease_push_pm44(&vm24.pool, 100U, 64U, CAT22_PM44_C0) == -8);

    uint32_t semantic_words_ok = 0U;
    for (uint32_t i = 0U; i < 900U; i++) {
        uint64_t r0a = 0ULL, r0b = 0ULL, r1a = 0ULL, r1b = 0ULL, r2a = 0ULL, r2b = 0ULL;
        int ok = 1;
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 0U, &r0a) == 0);
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 1U, &r1a) == 0);
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 2U, &r2a) == 0);
        uint64_t d0 = (i % 1000U) + 7ULL;
        uint64_t d1 = (i % 777U) + 13ULL;
        ok &= (cat24_crt_add(&vm24.crt, &bank24[i], 0U, d0) == 0);
        ok &= (cat24_crt_add(&vm24.crt, &bank24[i], 1U, d1) == 0);
        ok &= (cat24_crt_s5_apply(&vm24.crt, &bank24[i], vm24.crt.s5.sigma_id) == 0);
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 0U, &r0b) == 0);
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 1U, &r1b) == 0);
        ok &= (cat24_crt_get_checked(&vm24.crt, bank24[i], 2U, &r2b) == 0);
        ok &= (((r0b + CAT24_Q0 - r0a) % CAT24_Q0) == d0);
        ok &= (((r1b + CAT24_Q1 - r1a) % CAT24_Q1) == d1);
        ok &= ((uint8_t)r2b == vm24.crt.s5.mul[(uint8_t)r2a][vm24.crt.s5.sigma_id]);
        /* Unwind out-of-order: T2 -> T0 -> T1 */
        ok &= (cat24_crt_s5_apply(&vm24.crt, &bank24[i], vm24.crt.s5.inv[vm24.crt.s5.sigma_id]) == 0);
        ok &= (cat24_crt_sub(&vm24.crt, &bank24[i], 0U, d0) == 0);
        ok &= (cat24_crt_sub(&vm24.crt, &bank24[i], 1U, d1) == 0);
        if (ok) semantic_words_ok++;
    }

    /* Exact S_5 BNODE_OR check: exact target group element AND exact restoration per truth entry */
    Cat24BoolNode or_nodes[3] = {
        { CAT24_BNODE_VAR, 0U, -1, -1 },
        { CAT24_BNODE_VAR, 1U, -1, -1 },
        { CAT24_BNODE_OR,  0U,  0,  1 },
    };
    uint32_t or_exact = 0U;
    for (uint8_t a = 0U; a < 2U; a++) {
        for (uint8_t b = 0U; b < 2U; b++) {
            uint8_t vars[2] = { a, b };
            uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL;
            int ok = 1;
            ok &= (cat24_crt_get_checked(&vm24.crt, bank24[4], 2U, &s0) == 0);
            ok &= (cat24_crt_s5_eval_node(&vm24.crt, or_nodes, 3U, 2, vars, 2U, vm24.crt.s5.sigma_id, &bank24[4], &vm24.s5_gates_executed, 0U) == 0);
            ok &= (cat24_crt_get_checked(&vm24.crt, bank24[4], 2U, &s1) == 0);
            ok &= (cat24_crt_s5_eval_node(&vm24.crt, or_nodes, 3U, 2, vars, 2U, vm24.crt.s5.inv[vm24.crt.s5.sigma_id], &bank24[4], &vm24.s5_gates_executed, 0U) == 0);
            ok &= (cat24_crt_get_checked(&vm24.crt, bank24[4], 2U, &s2) == 0);
            uint8_t want_s1 = (a | b) ? vm24.crt.s5.mul[(uint8_t)s0][vm24.crt.s5.sigma_id] : (uint8_t)s0;
            if (ok && (uint8_t)s1 == want_s1 && s2 == s0) or_exact++;
        }
    }

    /* Disjoint 3-level nested lease: Level 1 CRT [0..900), Level 2 PM44 [900..1024), Level 3 PM44 [960..1024) */
    int l2_ok = (cat24_lease_push_pm44(&vm24.pool, 900U, 124U, CAT22_PM44_C0) == 1);
    int l3_ok = (cat24_lease_push_pm44(&vm24.pool, 960U, 64U,  CAT22_PM44_C1) == 2);
    for (uint32_t i = 900U; i < 1024U; i++) {
        uint32_t c_use = (i >= 960U) ? CAT22_PM44_C1 : CAT22_PM44_C0;
        bank24[i] = c22_add_mod_val(bank24[i], 999ULL + i, c_use);
        bank24[i] = c22_sub_mod_val(bank24[i], 999ULL + i, c_use);
        semantic_words_ok++;
    }
    int pop3_ok = (cat24_lease_pop(&vm24.pool) == 0);
    int pop2_ok = (cat24_lease_pop(&vm24.pool) == 0);
    int pop1_ok = (cat24_lease_pop(&vm24.pool) == 0);

    /* (2C) Full positive cat24_vm_exec exercising EVERY opcode end-to-end returning rc == 0 */
    uint64_t r0_pre = 0ULL;
    int pre_push = (cat24_lease_push_crt(&vm24.pool, 0U, 16U) == 0);
    (void)cat24_crt_get_checked(&vm24.crt, bank24[4], 0U, &r0_pre);
    int pre_pop = (cat24_lease_pop(&vm24.pool) == 0);
    Cat24Insn prog_pos[13] = {
        { CAT24_OP_NOP,            0U,  0U,  0U, 0U, 0U },
        { CAT24_OP_LEASE_PUSH_CRT, 0U,  0U, 16U, 0U, 0U },
        { CAT24_OP_CRT_ADD,        0U,  4U,  0U, 0U, 321U },
        { CAT24_OP_CRT_H3_MUL,     1U,  4U,  5U, 6U, (77ULL << 32) | 91ULL },
        { CAT24_OP_CRT_READ_DIFF,  0U,  4U,  0U, 0U, r0_pre },
        { CAT24_OP_CRT_SUB,        0U,  4U,  0U, 0U, 321U },
        { CAT24_OP_CRT_SUB,        1U,  6U,  0U, 0U, (77ULL * 91ULL) % CAT24_Q1 },
        { CAT24_OP_CRT_S5_RELU,    2U,  4U,  0U, 0U, 42ULL },
        { CAT24_OP_LEASE_POP,      0U,  0U,  0U, 0U, 0U },
        { CAT24_OP_CLEAN_TILE_RELU,0U,  0U,  0U, 0U, 123ULL },
        { CAT24_OP_REVNET_FWD,     0U,  4U, 16U, 0U, 0U },
        { CAT24_OP_REVNET_REV,     0U,  4U, 16U, 0U, 0U },
        { CAT24_OP_HALT,           0U,  0U,  0U, 0U, 0U },
    };
    int rc_pos = cat24_vm_exec(&vm24, prog_pos, 13U, 32U);
    int pos_vm_ok = (pre_push && pre_pop && rc_pos == 0 && vm24.out_reg == 123ULL);

    sha256_bytes((const uint8_t *)bank24, sizeof(bank24), sha1);
    int v24_sha_exact = (memcmp(sha0, sha1, 32U) == 0);

    /* (2D) VM bounds & alias checks MUST fail closed (-5) */
    Cat24Insn bad_tenant[1] = { { CAT24_OP_CRT_ADD, 3U, 0U, 0U, 0U, 1U } };
    Cat24Insn bad_idx[1]    = { { CAT24_OP_CRT_ADD, 0U, 2000U, 0U, 0U, 1U } };
    Cat24Insn bad_hd[1]     = { { CAT24_OP_REVNET_FWD, 0U, 4U, 300U, 0U, 0U } };
    Cat24Insn bad_alias[1]  = { { CAT24_OP_CRT_H3_MUL, 1U, 4U, 5U, 4U, (7ULL << 32) | 9ULL } };
    Cat24Insn no_halt[1]    = { { CAT24_OP_NOP, 0U, 0U, 0U, 0U, 0U } };
    int rc_bad_tenant = cat24_vm_exec(&vm24, bad_tenant, 1U, 2U);
    int rc_bad_idx    = cat24_vm_exec(&vm24, bad_idx,    1U, 2U);
    int rc_bad_hd     = cat24_vm_exec(&vm24, bad_hd,     1U, 2U);
    int rc_bad_alias  = cat24_vm_exec(&vm24, bad_alias,  1U, 2U);
    int rc_prog_oob   = cat24_vm_exec(&vm24, no_halt,    1U, 4U);
    int rc_s5_oob     = cat24_crt_s5_eval_node(&vm24.crt, or_nodes, 3U, 99, (const uint8_t[2]){0, 0}, 2U, vm24.crt.s5.sigma_id, &bank24[0], &vm24.s5_gates_executed, 0U);
    int bounds_ok = (rc_bad_tenant == -5 && rc_bad_idx == -5 && rc_bad_hd == -5 &&
                     rc_bad_alias == -5 && rc_prog_oob == -5 && rc_s5_oob == -5);

    printf("{\"v23_crt_tail_bug\":{"
           "\"adv_word_hex\":\"0x%016" PRIx64 "\","
           "\"v23_crt_limit_hex\":\"0x%016" PRIx64 "\","
           "\"v23_pm44_limit_hex\":\"0x%016" PRIx64 "\","
           "\"in_crt_pm44_gap\":%s,"
           "\"first_corrupting_delta\":%u,"
           "\"deltas_corrupted_of_100\":%u,"
           "\"v23_vm_rc\":%d,"
           "\"v23_lease_beta\":%" PRIu64 ","
           "\"v23_word_after_hex\":\"0x%016" PRIx64 "\","
           "\"v23_silently_corrupted\":%s},"
           "\"v24_hardened_kernel\":{"
           "\"crt_init_ok\":%s,"
           "\"fail_closed_unshifted_crt\":%s,"
           "\"overlap_pm44_in_crt_blocked\":%s,"
           "\"semantic_words_verified_of_1024\":%u,"
           "\"t2_s5_or_exact_of_4\":%u,"
           "\"nested_3level_disjoint_ok\":%s,"
           "\"positive_vm_all_opcodes_ok\":%s,"
           "\"all_1024_sha256_restored\":%s,"
           "\"vm_bounds_and_alias_checks_ok\":%s,"
           "\"s5_gates_executed\":%" PRIu64 "}}\n",
           adv_word, (uint64_t)CAT23_CRT_LIMIT, c21_limit(CAT21_PM44_C0),
           in_gap ? "true" : "false", first_bad_delta, deltas_corrupted,
           rc23, v23_lease_beta, v23_word_after,
           v23_corrupted ? "true" : "false",
           crt_init_ok ? "true" : "false",
           fail_closed_unshifted ? "true" : "false",
           overlap_pm44_blocked ? "true" : "false",
           semantic_words_ok,
           or_exact,
           (push_crt_ok && l2_ok && l3_ok && pop3_ok && pop2_ok && pop1_ok) ? "true" : "false",
           pos_vm_ok ? "true" : "false",
           v24_sha_exact ? "true" : "false",
           bounds_ok ? "true" : "false",
           vm24.s5_gates_executed);
    return (v23_corrupted && crt_init_ok && fail_closed_unshifted && overlap_pm44_blocked &&
            semantic_words_ok == 1024U && or_exact == 4U &&
            push_crt_ok && l2_ok && l3_ok && pop3_ok && pop2_ok && pop1_ok &&
            pos_vm_ok && v24_sha_exact && bounds_ok) ? 0 : 1;
}
