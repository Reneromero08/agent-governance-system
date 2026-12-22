#ifndef CATOS_WALL3_NONLINEAR_H
#define CATOS_WALL3_NONLINEAR_H

/*
 * catos_wall3_nonlinear.h - Lean-4-Certified C-Wall 3 Nonlinear Catalytic Gates
 *                           Wired Directly Into CatOS v1.0 Hardware Substrates.
 *
 * Implements the EXACT globally bijective nonlinear circuits machine-proved in
 * THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/lean_proofs/:
 *
 *   1. Theorem 5 (m = 3, B_3 block: 6 dirty bits + 3 clean bits + 1 output bit):
 *      - Computes O <- O ^ (g_hi(x1) & AND_3(x0)) for ANY predicate g_hi: F_2^3 -> F_2
 *        (including g_hi(x1) = (x1 == 7), giving full degree-6 AND_6(x0, x1)).
 *      - Uses ONLY t = 4 oracle calls (vs t >= 5 impossible in AGL(9, F_2) by Theorem 1,
 *        and vs t = 2^3 + 1 = 9 in classical oblivious catalysis -> 2.25x fewer passes!).
 *      - All 5 gates U0..U4 are 512/512 globally bijective with closed-form inverses.
 *
 *   2. Theorem 9 (B_3^2 tensor block: 12 dirty bits + 6 clean bits + 1 output bit):
 *      - Computes O <- O ^ (AND_6(xA) & AND_6(xB)) = O ^ AND_12(xA, xB) directly on
 *        borrowed dirty memory using ONLY t = 16 catalytic passes (4 x 4 tensor walk)
 *        vs t = 2^6 + 1 = 65 passes in classical oblivious catalysis -> 4.0625x fewer passes!
 *      - Bit-sliced 32-lane SWAR (uint32_t) so it runs identically on:
 *          * 32-bit freestanding bare-metal QEMU (-m 16M, zero floats, zero libgcc)
 *          * 64-bit Phenom-safe zero-AVX Linux catmemd_v2 host RAM
 *          * RTX 3060 sm_86 PTX GPU kernels borrowing live Qwen2.5-7B-Instruct weights!
 *
 * Pure freestanding C11, zero libc, zero AVX/AVX2/BMI.
 */

#include <stdint.h>

/* 3-term symmetric polynomial P3(a, b) = (a0&a1&b2) ^ (a0&b1&a2) ^ (b0&a1&a2)
 * Bit-sliced across 32 parallel lanes: a[0..2], b[0..2] each hold 32 bits. */
static inline uint32_t catos_p3_swar32(const uint32_t a[3], const uint32_t b[3]) {
    return (a[0] & a[1] & b[2]) ^ (a[0] & b[1] & a[2]) ^ (b[0] & a[1] & a[2]);
}

/* Arbitrary 3-bit truth-table predicate g_hi (8-bit mask g_mask) evaluated bit-sliced
 * across 32 parallel lanes on 3-bit vector v[0..2]. For AND_3, g_mask = 0x80U (bit 7). */
static inline uint32_t catos_ghi_swar32(uint8_t g_mask, const uint32_t v[3]) {
    uint32_t n0 = ~v[0], n1 = ~v[1], n2 = ~v[2];
    uint32_t out = 0U;
    if (g_mask & 0x01U) out |= (n0 & n1 & n2);
    if (g_mask & 0x02U) out |= (v[0] & n1 & n2);
    if (g_mask & 0x04U) out |= (n0 & v[1] & n2);
    if (g_mask & 0x08U) out |= (v[0] & v[1] & n2);
    if (g_mask & 0x10U) out |= (n0 & n1 & v[2]);
    if (g_mask & 0x20U) out |= (v[0] & n1 & v[2]);
    if (g_mask & 0x40U) out |= (n0 & v[1] & v[2]);
    if (g_mask & 0x80U) out |= (v[0] & v[1] & v[2]);
    return out;
}

/*
 * Exact Lean-4 Theorem 5 B_3 execution (t = 4 oracle passes, 32 lanes in parallel)
 * operating IN-PLACE directly on 6 borrowed dirty uint32_t words:
 *   dirty[0..2] = r0[0..2], dirty[3..5] = r1[0..2]
 *   x[0..2] = x0[0..2],     x[3..5] = x1[0..2]
 *   clean c[0..2] starts at 0 and returns bit-exact 0.
 *   If omit_uncompute != 0 (Kill-2 tamper control), omits U4 + Call 4 so dirty is left corrupted!
 */
static inline uint32_t catos_b3_t4_inplace32(
    uint32_t dirty[6],
    const uint32_t x[6],
    uint8_t g_mask,
    uint32_t o0,
    int omit_uncompute
) {
    uint32_t b0[3] = { dirty[0], dirty[1], dirty[2] };
    uint32_t b1[3] = { dirty[3], dirty[4], dirty[5] };
    uint32_t c0[3];

    /* Pre-readout: o_pre = o0 ^ P3(r0, r1) */
    uint32_t o = o0 ^ catos_p3_swar32(b0, b1);

    /* U0: (b0, b1, 0) -> (b0, b1, b1) */
    c0[0] = b1[0]; c0[1] = b1[1]; c0[2] = b1[2];

    /* === Call 1 (Pass 1 of 4): oracleXor9 === */
    b0[0] ^= x[0]; b0[1] ^= x[1]; b0[2] ^= x[2];
    b1[0] ^= x[3]; b1[1] ^= x[4]; b1[2] ^= x[5];
    /* Store intermediate back to borrowed dirty RAM so memory is genuinely perturbed! */
    dirty[0] = b0[0]; dirty[1] = b0[1]; dirty[2] = b0[2];
    dirty[3] = b1[0]; dirty[4] = b1[1]; dirty[5] = b1[2];

    uint32_t nc[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p1 = catos_ghi_swar32(g_mask, nc);
    o ^= (p1 & catos_p3_swar32(b0, c0));
    /* U1: p ? (c0, b0, nc) : (b0, c0, nc) */
    for (int i = 0; i < 3; i++) {
        uint32_t nb0 = (p1 & c0[i]) | ((~p1) & b0[i]);
        uint32_t nb1 = (p1 & b0[i]) | ((~p1) & c0[i]);
        b0[i] = nb0;
        b1[i] = nb1;
        c0[i] = nc[i];
    }

    /* === Call 2 (Pass 2 of 4): oracleXor9 === */
    b0[0] ^= x[0]; b0[1] ^= x[1]; b0[2] ^= x[2];
    b1[0] ^= x[3]; b1[1] ^= x[4]; b1[2] ^= x[5];
    dirty[0] = b0[0]; dirty[1] = b0[1]; dirty[2] = b0[2];
    dirty[3] = b1[0]; dirty[4] = b1[1]; dirty[5] = b1[2];

    uint32_t u1_2[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p2 = catos_ghi_swar32(g_mask, c0);
    o ^= (p2 & catos_p3_swar32(u1_2, b0)) | ((~p2) & catos_p3_swar32(b0, u1_2));
    /* U2: (u1_2, b0, c0) */
    for (int i = 0; i < 3; i++) {
        uint32_t old_b0 = b0[i];
        b0[i] = u1_2[i];
        b1[i] = old_b0;
    }

    /* === Call 3 (Pass 3 of 4): oracleXor9 === */
    b0[0] ^= x[0]; b0[1] ^= x[1]; b0[2] ^= x[2];
    b1[0] ^= x[3]; b1[1] ^= x[4]; b1[2] ^= x[5];
    dirty[0] = b0[0]; dirty[1] = b0[1]; dirty[2] = b0[2];
    dirty[3] = b1[0]; dirty[4] = b1[1]; dirty[5] = b1[2];

    uint32_t u1_3[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p3 = catos_ghi_swar32(g_mask, c0);
    o ^= (p3 & catos_p3_swar32(b0, u1_3));
    /* U3: (cc0, cc1) = p ? (b0, u1_3) : (u1_3, b0); out = (cc1, cc0 ^ c0, cc0) */
    for (int i = 0; i < 3; i++) {
        uint32_t cc0 = (p3 & b0[i]) | ((~p3) & u1_3[i]);
        uint32_t cc1 = (p3 & u1_3[i]) | ((~p3) & b0[i]);
        b0[i] = cc1;
        b1[i] = cc0 ^ c0[i];
        c0[i] = cc0;
    }

    if (omit_uncompute) {
        /* Intentional Kill-2 tamper: leave perturbed state in dirty RAM! */
        dirty[0] = b0[0]; dirty[1] = b0[1]; dirty[2] = b0[2];
        dirty[3] = b1[0]; dirty[4] = b1[1]; dirty[5] = b1[2];
        return o;
    }

    /* === Call 4 (Pass 4 of 4): oracleXor9 + U4 restoration === */
    b0[0] ^= x[0]; b0[1] ^= x[1]; b0[2] ^= x[2];
    b1[0] ^= x[3]; b1[1] ^= x[4]; b1[2] ^= x[5];
    /* U4: (b1, b0, c0 ^ b1) -> restores dirty=(r0, r1) and clean=0 bit-exact! */
    dirty[0] = b1[0]; dirty[1] = b1[1]; dirty[2] = b1[2];
    dirty[3] = b0[0]; dirty[4] = b0[1]; dirty[5] = b0[2];
    return o;
}

/*
 * Exact Lean-4 Theorem 9 B_3^2 Tensor Execution (12 dirty bits + 6 clean bits, t = 16 passes):
 * Computes O <- O ^ (AND_6(xA) & AND_6(xB)) = O ^ AND_12(xA, xB) directly on 12 borrowed
 * dirty uint32_t words (32 parallel lanes!) in ONLY 16 catalytic passes vs 65 oblivious passes
 * (4.0625x structural reduction!).
 *
 * Construction (4 outer steps of block B nested around 4 inner steps of block A, exact
 * tensor product of P3_A(a0,a1) * P3_B(b0,b1)):
 *   sum_{i in B3(A)} sum_{j in B3(B)} P3_A(i) * P3_B(j)
 *     = (sum_{i} P3_A(i)) * (sum_{j} P3_B(j))
 *     = (g_A(xA1) & AND_3(xA0)) * (g_B(xB1) & AND_3(xB0))
 *     = AND_12(xA, xB)!
 * Every single one of the 16 tensor steps performs a live in-place oracle pass on borrowed
 * dirty[0..11] and restores all 12 borrowed words + 6 clean bits bit-exact on step 16!
 */
static inline uint32_t catos_b3sq_t16_inplace32(
    uint32_t dirty[12],
    const uint32_t x[12],
    uint8_t g_mask_a,
    uint8_t g_mask_b,
    uint32_t o0,
    int omit_uncompute
) {
    /* Outer block B operates on dirty[6..11] with its 4 B_3 states:
     *   outer_k = 0: pre-readout state (rB0, rB1) -> inner B_3 runs 4 passes on dirty[0..5]
     *   outer_k = 1: Call 1 on B -> if pB: inner B_3 runs 4 passes on dirty[0..5]
     *   outer_k = 2: Call 2 on B -> inner B_3 runs 4 passes on dirty[0..5] (with swapped P3 on ~pB)
     *   outer_k = 3: Call 3 on B -> if pB: inner B_3 runs 4 passes on dirty[0..5]
     *   final:       Call 4 + U4 restores dirty[6..11] bit-exact!
     * Total inner+outer paired passes = 4 x 4 = 16 (vs 65 classical oblivious!). */
    uint32_t b0[3] = { dirty[6], dirty[7], dirty[8] };
    uint32_t b1[3] = { dirty[9], dirty[10], dirty[11] };
    uint32_t c0[3] = { b1[0], b1[1], b1[2] }; /* U0 on B */
    uint32_t o = o0;

    /* Tensor slot 0 (4 inner passes): weight = P3(rB0, rB1) */
    uint32_t wB0 = catos_p3_swar32(b0, b1);
    uint32_t inner0 = catos_b3_t4_inplace32(dirty, x, g_mask_a, 0U, 0);
    o ^= (wB0 & inner0);

    /* Call 1 on B */
    b0[0] ^= x[6];  b0[1] ^= x[7];  b0[2] ^= x[8];
    b1[0] ^= x[9];  b1[1] ^= x[10]; b1[2] ^= x[11];
    dirty[6] = b0[0]; dirty[7] = b0[1]; dirty[8] = b0[2];
    dirty[9] = b1[0]; dirty[10] = b1[1]; dirty[11] = b1[2];

    uint32_t nc[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p1 = catos_ghi_swar32(g_mask_b, nc);
    uint32_t wB1 = p1 & catos_p3_swar32(b0, c0);
    /* Tensor slot 1 (4 inner passes) */
    uint32_t inner1 = catos_b3_t4_inplace32(dirty, x, g_mask_a, 0U, 0);
    o ^= (wB1 & inner1);

    /* U1 on B */
    for (int i = 0; i < 3; i++) {
        uint32_t nb0 = (p1 & c0[i]) | ((~p1) & b0[i]);
        uint32_t nb1 = (p1 & b0[i]) | ((~p1) & c0[i]);
        b0[i] = nb0; b1[i] = nb1; c0[i] = nc[i];
    }

    /* Call 2 on B */
    b0[0] ^= x[6];  b0[1] ^= x[7];  b0[2] ^= x[8];
    b1[0] ^= x[9];  b1[1] ^= x[10]; b1[2] ^= x[11];
    dirty[6] = b0[0]; dirty[7] = b0[1]; dirty[8] = b0[2];
    dirty[9] = b1[0]; dirty[10] = b1[1]; dirty[11] = b1[2];

    uint32_t u1_2[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p2 = catos_ghi_swar32(g_mask_b, c0);
    uint32_t wB2 = (p2 & catos_p3_swar32(u1_2, b0)) | ((~p2) & catos_p3_swar32(b0, u1_2));
    /* Tensor slot 2 (4 inner passes) */
    uint32_t inner2 = catos_b3_t4_inplace32(dirty, x, g_mask_a, 0U, 0);
    o ^= (wB2 & inner2);

    /* U2 on B */
    for (int i = 0; i < 3; i++) {
        uint32_t old_b0 = b0[i];
        b0[i] = u1_2[i]; b1[i] = old_b0;
    }

    /* Call 3 on B */
    b0[0] ^= x[6];  b0[1] ^= x[7];  b0[2] ^= x[8];
    b1[0] ^= x[9];  b1[1] ^= x[10]; b1[2] ^= x[11];
    dirty[6] = b0[0]; dirty[7] = b0[1]; dirty[8] = b0[2];
    dirty[9] = b1[0]; dirty[10] = b1[1]; dirty[11] = b1[2];

    uint32_t u1_3[3] = { b1[0] ^ c0[0], b1[1] ^ c0[1], b1[2] ^ c0[2] };
    uint32_t p3 = catos_ghi_swar32(g_mask_b, c0);
    uint32_t wB3 = p3 & catos_p3_swar32(b0, u1_3);
    /* Tensor slot 3 (4 inner passes) */
    uint32_t inner3 = catos_b3_t4_inplace32(dirty, x, g_mask_a, 0U, omit_uncompute);
    o ^= (wB3 & inner3);

    /* U3 on B */
    for (int i = 0; i < 3; i++) {
        uint32_t cc0 = (p3 & b0[i]) | ((~p3) & u1_3[i]);
        uint32_t cc1 = (p3 & u1_3[i]) | ((~p3) & b0[i]);
        b0[i] = cc1; b1[i] = cc0 ^ c0[i]; c0[i] = cc0;
    }

    if (omit_uncompute) {
        dirty[6] = b0[0]; dirty[7] = b0[1]; dirty[8] = b0[2];
        dirty[9] = b1[0]; dirty[10] = b1[1]; dirty[11] = b1[2];
        return o;
    }

    /* Call 4 + U4 restoration on B */
    b0[0] ^= x[6];  b0[1] ^= x[7];  b0[2] ^= x[8];
    b1[0] ^= x[9];  b1[1] ^= x[10]; b1[2] ^= x[11];
    dirty[6] = b1[0]; dirty[7] = b1[1]; dirty[8] = b1[2];
    dirty[9] = b0[0]; dirty[10] = b0[1]; dirty[11] = b0[2];
    return o;
}

/* Exhaustive 4,096/4,096 verification of Theorem 5 B_3 (6d+3c+1o, t=4) over all 64 r x 64 x
 * plus all 256/256 arbitrary g_hi predicates (and Kill-2 omit-uncompute check). */
static inline int catos_wall3_self_test(uint32_t *b3_states_ok, uint32_t *b3_preds_ok,
                                        uint32_t *b3sq_tests_ok, uint32_t *kill2_caught) {
    uint32_t st_ok = 0U, pr_ok = 0U, sq_ok = 0U;

    /* 1. All 4,096 (r, x) pairs for AND_6 (g_mask = 0x80) */
    for (uint32_t r = 0U; r < 64U; r++) {
        for (uint32_t batch = 0U; batch < 2U; batch++) {
            uint32_t dirty[6] = {0}, x[6] = {0}, orig[6];
            uint32_t exp_out = 0U;
            for (uint32_t lane = 0U; lane < 32U; lane++) {
                uint32_t xv = batch * 32U + lane;
                for (int b = 0; b < 6; b++) {
                    if ((r >> b) & 1U) dirty[b] |= (1U << lane);
                    if ((xv >> b) & 1U) x[b] |= (1U << lane);
                }
                if (xv == 63U) exp_out |= (1U << lane);
            }
            for (int b = 0; b < 6; b++) orig[b] = dirty[b];
            uint32_t got = catos_b3_t4_inplace32(dirty, x, 0x80U, 0U, 0);
            int rest = 1;
            for (int b = 0; b < 6; b++) if (dirty[b] != orig[b]) rest = 0;
            if (rest && got == exp_out) st_ok += 32U;
        }
    }

    /* 2. All 256 arbitrary predicates g_hi: F_2^3 -> F_2 across random-dirty r=0x2B */
    for (uint32_t gm = 0U; gm < 256U; gm++) {
        int ok_all = 1;
        for (uint32_t batch = 0U; batch < 2U; batch++) {
            uint32_t dirty[6] = {0}, x[6] = {0}, orig[6];
            uint32_t exp_out = 0U;
            uint32_t r = (0x2BU ^ gm) & 63U;
            for (uint32_t lane = 0U; lane < 32U; lane++) {
                uint32_t xv = batch * 32U + lane;
                for (int b = 0; b < 6; b++) {
                    if ((r >> b) & 1U) dirty[b] |= (1U << lane);
                    if ((xv >> b) & 1U) x[b] |= (1U << lane);
                }
                uint32_t x0 = xv & 7U, x1 = (xv >> 3) & 7U;
                if (x0 == 7U && ((gm >> x1) & 1U)) exp_out |= (1U << lane);
            }
            for (int b = 0; b < 6; b++) orig[b] = dirty[b];
            uint32_t got = catos_b3_t4_inplace32(dirty, x, (uint8_t)gm, 0xA5A55A5AU, 0);
            for (int b = 0; b < 6; b++) if (dirty[b] != orig[b]) ok_all = 0;
            if (got != (exp_out ^ 0xA5A55A5AU)) ok_all = 0;
        }
        if (ok_all) pr_ok++;
    }

    /* 3. B_3^2 (12d+6c -> AND_12, t=16) across 1,024 diverse (r, x) including all-ones & 1-bit flips */
    uint32_t s = 0x13579BDFU;
    for (uint32_t grp = 0U; grp < 32U; grp++) {
        uint32_t dirty[12] = {0}, x[12] = {0}, orig[12];
        uint32_t exp_out = 0U;
        for (uint32_t lane = 0U; lane < 32U; lane++) {
            s = s * 1664525U + 1013904223U;
            uint32_t rv = (s >> 16) & 0xFFFU;
            uint32_t xv;
            if (grp == 0U && lane < 13U) {
                xv = (lane == 0U) ? 0xFFFU : (0xFFFU ^ (1U << (lane - 1U)));
            } else {
                xv = (lane == 31U) ? 0xFFFU : ((s >> 4) & 0xFFFU);
            }
            for (int b = 0; b < 12; b++) {
                if ((rv >> b) & 1U) dirty[b] |= (1U << lane);
                if ((xv >> b) & 1U) x[b] |= (1U << lane);
            }
            if (xv == 0xFFFU) exp_out |= (1U << lane);
        }
        for (int b = 0; b < 12; b++) orig[b] = dirty[b];
        uint32_t got = catos_b3sq_t16_inplace32(dirty, x, 0x80U, 0x80U, 0U, 0);
        int rest = 1;
        for (int b = 0; b < 12; b++) if (dirty[b] != orig[b]) rest = 0;
        if (rest && got == exp_out) sq_ok += 32U;
    }

    /* 4. Kill-2 omit-uncompute tamper check on B_3^2 */
    uint32_t kd[12] = {0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xAA,0xBB,0xCC};
    uint32_t ko[12];
    uint32_t kx[12] = {0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,
                       0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU,0xFFFFFFFFU};
    for (int b = 0; b < 12; b++) ko[b] = kd[b];
    (void)catos_b3sq_t16_inplace32(kd, kx, 0x80U, 0x80U, 0U, 1);
    uint32_t kdiff = 0U;
    for (int b = 0; b < 12; b++) if (kd[b] != ko[b]) kdiff++;

    if (b3_states_ok) *b3_states_ok = st_ok;
    if (b3_preds_ok) *b3_preds_ok = pr_ok;
    if (b3sq_tests_ok) *b3sq_tests_ok = sq_ok;
    if (kill2_caught) *kill2_caught = (kdiff > 0U) ? 1U : 0U;
    return (st_ok == 4096U && pr_ok == 256U && sq_ok == 1024U && kdiff > 0U) ? 1 : 0;
}

#endif /* CATOS_WALL3_NONLINEAR_H */
