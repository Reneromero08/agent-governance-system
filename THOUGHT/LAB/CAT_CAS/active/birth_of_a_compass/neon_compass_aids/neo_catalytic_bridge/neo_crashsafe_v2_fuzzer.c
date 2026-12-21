/*
 * neo_crashsafe_v2_fuzzer.c - Deterministic Instruction-Boundary + Live Fork/SIGKILL Fuzzer (Wave 49A).
 *
 * Tests:
 *   1. Sampled deterministic instruction-boundary snapshots of atomic_mutate (steps 0..9,
 *      including seq-even/epoch-odd) and atomic_set_cursor (steps 10..17, including between
 *      beta and c writes during an active non-idle beta change!) on BOTH v1 and v2.
 *   2. Verifies recovered header state invariants (seq/epoch even, intent_idx disarmed,
 *      param_armed == 0, phase == IDLE, bank_active == 0, recover_lock == 0) AND verifies
 *      cat_v2_crash_recover refuses recovery while worker_pid is alive!
 *   3. Synchronized concurrent stable-sequence negative control (guaranteed overlap).
 *   4. Live multi-process fork() + concurrent wait-free MCIV reading + real kill(pid, SIGKILL)
 *      + post-death concurrent reading + crash recovery SHA-256 verification!
 */

#define _POSIX_C_SOURCE 200809L
#include "../v20_catalytic_server/cat_crashsafe.h"
#include "cat_crashsafe_v2.h"
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define FUZZ_N    16U
#define FUZZ_D     4U
#define FUZZ_NREG ((FUZZ_D + 1U) * FUZZ_N)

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

static uint32_t g_in_ptr[FUZZ_N + 1U];
static uint32_t g_in_nbr[FUZZ_N * 2U];
static uint64_t g_orig[FUZZ_NREG];
static uint8_t  g_orig_sha[32];

static void build_fuzz_graph(void) {
    uint32_t pos = 0U;
    for (uint32_t v = 0U; v < FUZZ_N; v++) {
        g_in_ptr[v] = pos;
        if (v >= 2U) { g_in_nbr[pos++] = v - 2U; g_in_nbr[pos++] = v - 1U; }
        else if (v == 1U) { g_in_nbr[pos++] = 0U; }
    }
    g_in_ptr[FUZZ_N] = pos;
}

typedef struct {
    uint64_t sampled_boundaries_checked;
    uint64_t word_reads_checked;
    uint64_t v1_torn_reads;
    uint64_t v2_torn_reads;
    uint64_t v1_first_torn_phase;
    uint64_t v1_first_torn_step;
    uint64_t v1_first_torn_word;
    uint64_t v2_recover_ok;
    uint64_t v2_recover_fail;
    uint64_t v2_hdr_invariants_fail;
    uint32_t v2_max_reads;
    uint64_t v1_step6_torn_count;
} FuzzStats;

static void copy_v2_hdr(const CatV2BankHeader *src, CatV2BankHeader *dst) {
    memset(dst, 0, sizeof(*dst));
    atomic_init(&dst->seq, atomic_load_explicit(&src->seq, memory_order_seq_cst));
    atomic_init(&dst->intent_idx, atomic_load_explicit(&src->intent_idx, memory_order_seq_cst));
    atomic_init(&dst->intent_old, atomic_load_explicit(&src->intent_old, memory_order_seq_cst));
    atomic_init(&dst->cur_packed, atomic_load_explicit(&src->cur_packed, memory_order_seq_cst));
    atomic_init(&dst->prev_packed, atomic_load_explicit(&src->prev_packed, memory_order_seq_cst));
    atomic_init(&dst->param_armed, atomic_load_explicit(&src->param_armed, memory_order_seq_cst));
    atomic_init(&dst->recover_lock, atomic_load_explicit(&src->recover_lock, memory_order_seq_cst));
    atomic_init(&dst->beta, atomic_load_explicit(&src->beta, memory_order_seq_cst));
    atomic_init(&dst->prev_beta, atomic_load_explicit(&src->prev_beta, memory_order_seq_cst));
    atomic_init(&dst->c, atomic_load_explicit(&src->c, memory_order_seq_cst));
    atomic_init(&dst->prev_c, atomic_load_explicit(&src->prev_c, memory_order_seq_cst));
    atomic_init(&dst->epoch, atomic_load_explicit(&src->epoch, memory_order_seq_cst));
    dst->n = src->n; dst->D = src->D; dst->n_reg = src->n_reg;
    dst->s = src->s; dst->t = src->t; dst->q_max = src->q_max;
    atomic_init(&dst->worker_pid, atomic_load_explicit(&src->worker_pid, memory_order_seq_cst));
    atomic_init(&dst->worker_ready, atomic_load_explicit(&src->worker_ready, memory_order_seq_cst));
    atomic_init(&dst->bank_active, atomic_load_explicit(&src->bank_active, memory_order_seq_cst));
    atomic_init(&dst->stop_flag, atomic_load_explicit(&src->stop_flag, memory_order_seq_cst));
    atomic_init(&dst->jobs_completed, atomic_load_explicit(&src->jobs_completed, memory_order_seq_cst));
    dst->last_ans = src->last_ans;
    atomic_init(&dst->mutations_done, atomic_load_explicit(&src->mutations_done, memory_order_seq_cst));
}

static void mirror_v2_to_v1(const CatV2BankHeader *v2, CatShmHeader *v1) {
    memset(v1, 0, sizeof(*v1));
    atomic_init(&v1->seq, atomic_load_explicit(&v2->seq, memory_order_seq_cst));
    atomic_init(&v1->intent_idx, atomic_load_explicit(&v2->intent_idx, memory_order_seq_cst));
    atomic_init(&v1->intent_old, atomic_load_explicit(&v2->intent_old, memory_order_seq_cst));
    atomic_init(&v1->cur_packed, atomic_load_explicit(&v2->cur_packed, memory_order_seq_cst));
    atomic_init(&v1->prev_packed, atomic_load_explicit(&v2->prev_packed, memory_order_seq_cst));
    atomic_init(&v1->epoch, atomic_load_explicit(&v2->epoch, memory_order_seq_cst));
    v1->n = v2->n; v1->D = v2->D; v1->n_reg = v2->n_reg;
    v1->s = v2->s; v1->t = v2->t;
    v1->c = atomic_load_explicit(&v2->c, memory_order_seq_cst);
    v1->beta = atomic_load_explicit(&v2->beta, memory_order_seq_cst);
    v1->q_max = v2->q_max;
    atomic_init(&v1->worker_pid, 0);
    atomic_init(&v1->worker_ready, 1U);
}

static void check_snapshot(const CatV2BankHeader *hdr, const uint64_t *mem, uint32_t phase_tag, uint32_t step_tag, FuzzStats *st) {
    CatShmHeader v1;
    mirror_v2_to_v1(hdr, &v1);

    st->sampled_boundaries_checked++;
    for (uint32_t w = 0U; w < FUZZ_NREG; w++) {
        uint32_t r1 = 0U, r2 = 0U;
        uint64_t ret1 = 0ULL, ret2 = 0ULL;
        uint64_t got1 = cat_shm_concurrent_read_u64(&v1, mem, g_in_ptr, g_in_nbr, w, &r1, &ret1);
        uint64_t got2 = cat_v2_concurrent_read_u64(hdr, mem, g_in_ptr, g_in_nbr, w, &r2, &ret2);
        st->word_reads_checked++;
        if (r2 > st->v2_max_reads) st->v2_max_reads = r2;
        if (got1 != g_orig[w]) {
            if (st->v1_torn_reads == 0ULL) {
                st->v1_first_torn_phase = phase_tag;
                st->v1_first_torn_step = step_tag;
                st->v1_first_torn_word = w;
            }
            st->v1_torn_reads++;
            if (step_tag == 6U) st->v1_step6_torn_count++;
        }
        if (got2 != g_orig[w]) st->v2_torn_reads++;
    }

    CatV2BankHeader hcopy;
    copy_v2_hdr(hdr, &hcopy);
    uint64_t mcopy[FUZZ_NREG];
    memcpy(mcopy, mem, sizeof(mcopy));
    uint64_t ops = cat_v2_crash_recover(&hcopy, mcopy, g_in_ptr, g_in_nbr);
    uint8_t dig[32];
    sha256_bytes((const uint8_t *)mcopy, sizeof(mcopy), dig);
    if (ops != CAT22_RECOVER_BUSY && memcmp(dig, g_orig_sha, 32U) == 0) st->v2_recover_ok++;
    else st->v2_recover_fail++;

    /* Verify full recovered header state invariants */
    int hdr_ok = ((atomic_load_explicit(&hcopy.seq, memory_order_seq_cst) & 1ULL) == 0ULL)
              && ((atomic_load_explicit(&hcopy.epoch, memory_order_seq_cst) & 1ULL) == 0ULL)
              && (atomic_load_explicit(&hcopy.intent_idx, memory_order_seq_cst) == UINT64_MAX)
              && (atomic_load_explicit(&hcopy.param_armed, memory_order_seq_cst) == 0U)
              && (atomic_load_explicit(&hcopy.recover_lock, memory_order_seq_cst) == 0U)
              && (atomic_load_explicit(&hcopy.bank_active, memory_order_seq_cst) == 0U)
              && (atomic_load_explicit(&hcopy.beta, memory_order_seq_cst) == 0ULL)
              && (c22_unpack_cursor(atomic_load_explicit(&hcopy.cur_packed, memory_order_seq_cst)).phase == CAT22_LR_IDLE);
    if (!hdr_ok) st->v2_hdr_invariants_fail++;
}

static void fuzz_atomic_mutate(
    CatV2BankHeader *hdr, uint64_t *mem, uint32_t idx, uint64_t new_val, CatV2Cursor next_cur,
    uint32_t phase_tag, int sample_every_step, FuzzStats *st
) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    CatV2Cursor old_cur = c22_unpack_cursor(cur_w);
    int bump_ep = c22_cursor_epoch_changed(old_cur, next_cur);
    uint64_t e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);

    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 0U, st);
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
        if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 1U, st);
    }
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 2U, st);

    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 3U, st);

    atomic_store_explicit(&hdr->intent_old, c22_load_word(mem, idx), memory_order_relaxed);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 4U, st);

    atomic_store_explicit(&hdr->intent_idx, (uint64_t)idx, memory_order_seq_cst);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 5U, st);

    atomic_thread_fence(memory_order_seq_cst);
    c22_store_word(mem, idx, new_val);
    atomic_thread_fence(memory_order_seq_cst);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 6U, st);

    atomic_store_explicit(&hdr->cur_packed, c22_pack_cursor(next_cur), memory_order_seq_cst);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 7U, st);

    atomic_store_explicit(&hdr->intent_idx, UINT64_MAX, memory_order_seq_cst);
    if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 8U, st);

    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_seq_cst);
    if (bump_ep) {
        /* Step 9: seq EVEN while epoch STILL ODD */
        if (sample_every_step) check_snapshot(hdr, mem, phase_tag, 9U, st);
        atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_seq_cst);
    }
    atomic_fetch_add_explicit(&hdr->mutations_done, 1ULL, memory_order_relaxed);
}

static void fuzz_atomic_set_cursor(
    CatV2BankHeader *hdr, uint64_t *mem, CatV2Cursor next_cur, uint64_t new_beta, uint32_t new_c,
    uint32_t phase_tag, FuzzStats *st
) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    uint64_t old_beta = atomic_load_explicit(&hdr->beta, memory_order_relaxed);
    uint32_t old_c = atomic_load_explicit(&hdr->c, memory_order_relaxed);
    CatV2Cursor old_cur = c22_unpack_cursor(cur_w);
    int param_chg = (old_beta != new_beta) || (old_c != new_c);
    int bump_ep = c22_cursor_epoch_changed(old_cur, next_cur) || param_chg;
    uint64_t e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);

    check_snapshot(hdr, mem, phase_tag, 10U, st);
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
        check_snapshot(hdr, mem, phase_tag, 11U, st);
    }
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
    check_snapshot(hdr, mem, phase_tag, 12U, st);

    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    atomic_store_explicit(&hdr->prev_beta, old_beta, memory_order_relaxed);
    atomic_store_explicit(&hdr->prev_c, old_c, memory_order_relaxed);
    if (param_chg) {
        atomic_store_explicit(&hdr->param_armed, 1U, memory_order_seq_cst);
        check_snapshot(hdr, mem, phase_tag, 13U, st);
        atomic_store_explicit(&hdr->beta, new_beta, memory_order_relaxed);
        /* Step 14: beta updated, c NOT yet updated, cur_packed still OLD! */
        check_snapshot(hdr, mem, phase_tag, 14U, st);
        atomic_store_explicit(&hdr->c, new_c, memory_order_relaxed);
        check_snapshot(hdr, mem, phase_tag, 15U, st);
    }
    atomic_thread_fence(memory_order_seq_cst);
    atomic_store_explicit(&hdr->cur_packed, c22_pack_cursor(next_cur), memory_order_seq_cst);
    check_snapshot(hdr, mem, phase_tag, 16U, st);
    if (param_chg) {
        atomic_store_explicit(&hdr->param_armed, 0U, memory_order_seq_cst);
        check_snapshot(hdr, mem, phase_tag, 17U, st);
    }
    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_seq_cst);
    if (bump_ep) atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_seq_cst);
}

static void run_protocol_fuzz(int with_pre_set_cursor, FuzzStats *st) {
    memset(st, 0, sizeof(*st));
    uint64_t mem[FUZZ_NREG];
    memcpy(mem, g_orig, sizeof(mem));

    CatV2BankHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    atomic_init(&hdr.seq, 0ULL);
    atomic_init(&hdr.intent_idx, UINT64_MAX);
    atomic_init(&hdr.intent_old, 0ULL);
    atomic_init(&hdr.cur_packed, c22_pack_cursor((CatV2Cursor){ CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U }));
    atomic_init(&hdr.prev_packed, 0ULL);
    atomic_init(&hdr.param_armed, 0U);
    atomic_init(&hdr.recover_lock, 0U);
    atomic_init(&hdr.epoch, 0ULL);
    hdr.n = FUZZ_N; hdr.D = FUZZ_D; hdr.n_reg = FUZZ_NREG;
    hdr.s = 0U; hdr.t = 6U;
    uint32_t c_val = CAT22_PM44_C0;
    hdr.q_max = c22_q(c_val);
    uint64_t beta = c22_find_valid_beta(mem, FUZZ_NREG, c_val, 1U);
    atomic_init(&hdr.beta, 0ULL);
    atomic_init(&hdr.prev_beta, 0ULL);
    atomic_init(&hdr.c, c_val);
    atomic_init(&hdr.prev_c, c_val);
    atomic_init(&hdr.worker_pid, 0);
    atomic_init(&hdr.bank_active, 1U);

    CatV2Cursor cur = { CAT22_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
    fuzz_atomic_set_cursor(&hdr, mem, cur, beta, c_val, CAT22_LR_SHIFT_FWD, st);
    for (uint32_t i = 0U; i < FUZZ_NREG; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        int sample = (i < 4U || i == FUZZ_NREG / 2U || i + 2U >= FUZZ_NREG);
        fuzz_atomic_mutate(&hdr, mem, i, mem[i] + beta, nxt, CAT22_LR_SHIFT_FWD, sample, st);
        cur = nxt;
    }

    for (uint32_t b = 0U; b < 2U; b++) {
        cur = (CatV2Cursor){ CAT22_LR_PUSH_FWD, 0U, 0U, 0U, 0U, 0U };
        fuzz_atomic_set_cursor(&hdr, mem, cur, beta, c_val, CAT22_LR_PUSH_FWD, st);
        if (b == 1U) {
            CatV2Cursor nxt = cur; nxt.b_inc = 1U;
            fuzz_atomic_mutate(&hdr, mem, hdr.s, c22_add_mod_val(mem[hdr.s], 1ULL, c_val), nxt, CAT22_LR_PUSH_FWD, 1, st);
            cur = nxt;
        }
        for (uint32_t L = 0U; L < FUZZ_D; L++) {
            for (uint32_t v = 0U; v < FUZZ_N; v++) {
                uint32_t dst = (L + 1U) * FUZZ_N + v;
                uint64_t sv = c22_mod(mem[L * FUZZ_N + v], c_val);
                CatV2Cursor nxt = { CAT22_LR_PUSH_FWD, 0U, b, L, v, 1U };
                int sample = (L == 0U || L == 2U) && (v < 4U || v == FUZZ_N - 1U);
                fuzz_atomic_mutate(&hdr, mem, dst, c22_add_mod_val(mem[dst], sv, c_val), nxt, CAT22_LR_PUSH_FWD, sample, st);
                cur = nxt;
                uint32_t e0 = g_in_ptr[v], e1 = g_in_ptr[v + 1U];
                for (uint32_t e = e0; e < e1; e++) {
                    uint64_t uv = c22_mod(mem[L * FUZZ_N + g_in_nbr[e]], c_val);
                    nxt = cur; nxt.cur_edge_j = 2U + (e - e0);
                    fuzz_atomic_mutate(&hdr, mem, dst, c22_add_mod_val(mem[dst], uv, c_val), nxt, CAT22_LR_PUSH_FWD, sample, st);
                    cur = nxt;
                }
                if (with_pre_set_cursor) {
                    nxt = cur; nxt.cur_v = v + 1U; nxt.cur_edge_j = 0U;
                    if (v + 1U == FUZZ_N) { nxt.cur_layer = L + 1U; nxt.cur_v = 0U; }
                    fuzz_atomic_set_cursor(&hdr, mem, nxt, beta, c_val, CAT22_LR_PUSH_FWD, st);
                    cur = nxt;
                }
            }
        }

        cur = (CatV2Cursor){ CAT22_LR_PUSH_REV, 0U, b, FUZZ_D, 0U, 0U };
        fuzz_atomic_set_cursor(&hdr, mem, cur, beta, c_val, CAT22_LR_PUSH_REV, st);
        for (uint32_t L = FUZZ_D; L-- > 0U; ) {
            for (uint32_t v = FUZZ_N; v-- > 0U; ) {
                uint32_t e0 = g_in_ptr[v], e1 = g_in_ptr[v + 1U];
                uint32_t dst = (L + 1U) * FUZZ_N + v;
                int sample = (L == 0U || L == FUZZ_D - 1U) && (v < 3U || v + 3U >= FUZZ_N);
                if (with_pre_set_cursor) {
                    cur = (CatV2Cursor){ CAT22_LR_PUSH_REV, 0U, b, L, v, 1U + (e1 - e0) };
                    fuzz_atomic_set_cursor(&hdr, mem, cur, beta, c_val, CAT22_LR_PUSH_REV, st);
                }
                for (uint32_t e = e1; e-- > e0; ) {
                    uint64_t uv = c22_mod(mem[L * FUZZ_N + g_in_nbr[e]], c_val);
                    CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 1U + (e - e0) };
                    fuzz_atomic_mutate(&hdr, mem, dst, c22_sub_mod_val(mem[dst], uv, c_val), nxt, CAT22_LR_PUSH_REV, sample, st);
                    cur = nxt;
                }
                uint64_t sv = c22_mod(mem[L * FUZZ_N + v], c_val);
                CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 0U };
                fuzz_atomic_mutate(&hdr, mem, dst, c22_sub_mod_val(mem[dst], sv, c_val), nxt, CAT22_LR_PUSH_REV, sample, st);
                cur = nxt;
            }
        }
        if (b == 1U) {
            CatV2Cursor nxt = { CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
            fuzz_atomic_mutate(&hdr, mem, hdr.s, c22_sub_mod_val(mem[hdr.s], 1ULL, c_val), nxt, CAT22_LR_PUSH_REV, 1, st);
            cur = nxt;
        }
    }

    cur = (CatV2Cursor){ CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
    fuzz_atomic_set_cursor(&hdr, mem, cur, beta, c_val, CAT22_LR_SHIFT_REV, st);
    for (uint32_t i = 0U; i < FUZZ_NREG; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        int sample = (i < 4U || i == FUZZ_NREG / 2U || i + 2U >= FUZZ_NREG);
        fuzz_atomic_mutate(&hdr, mem, i, mem[i] - beta, nxt, CAT22_LR_SHIFT_REV, sample, st);
        cur = nxt;
    }
    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    fuzz_atomic_set_cursor(&hdr, mem, idle, 0ULL, c_val, CAT22_LR_IDLE, st);
}

/* Direct targeted regression for Reviewer 1's set_cursor mid-phase beta/c crash window! */
static int test_set_cursor_beta_crash_window(uint64_t *v1_torn_out, uint64_t *v2_torn_out) {
    uint64_t mem[FUZZ_NREG];
    memcpy(mem, g_orig, sizeof(mem));
    uint32_t c_val = CAT22_PM44_C0;
    uint64_t beta = c22_find_valid_beta(mem, FUZZ_NREG, c_val, 1U);
    /* Shift half the tape forward with beta */
    for (uint32_t i = 0U; i < FUZZ_NREG / 2U; i++) mem[i] += beta;

    CatV2BankHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    CatV2Cursor cur = { CAT22_LR_SHIFT_FWD, FUZZ_NREG / 2U, 0U, 0U, 0U, 0U };
    uint64_t cur_w = c22_pack_cursor(cur);
    atomic_init(&hdr.seq, 1ULL);
    atomic_init(&hdr.epoch, 1ULL);
    atomic_init(&hdr.intent_idx, UINT64_MAX);
    atomic_init(&hdr.cur_packed, cur_w);
    atomic_init(&hdr.prev_packed, cur_w);
    atomic_init(&hdr.prev_beta, beta);
    atomic_init(&hdr.prev_c, c_val);
    atomic_init(&hdr.param_armed, 1U);
    /* Simulate SIGKILL right after overwriting beta=0 and c=19 BEFORE cur_packed updated! */
    atomic_init(&hdr.beta, 0ULL);
    atomic_init(&hdr.c, CAT22_PM44_C1);
    atomic_init(&hdr.recover_lock, 0U);
    atomic_init(&hdr.worker_pid, 0);
    atomic_init(&hdr.bank_active, 1U);
    hdr.n = FUZZ_N; hdr.D = FUZZ_D; hdr.n_reg = FUZZ_NREG; hdr.s = 0U; hdr.t = 6U;

    CatShmHeader v1;
    mirror_v2_to_v1(&hdr, &v1);
    uint64_t v1_t = 0ULL, v2_t = 0ULL;
    for (uint32_t w = 0U; w < FUZZ_NREG; w++) {
        uint32_t r1 = 0U, r2 = 0U; uint64_t rt1 = 0ULL, rt2 = 0ULL;
        if (cat_shm_concurrent_read_u64(&v1, mem, g_in_ptr, g_in_nbr, w, &r1, &rt1) != g_orig[w]) v1_t++;
        if (cat_v2_concurrent_read_u64(&hdr, mem, g_in_ptr, g_in_nbr, w, &r2, &rt2) != g_orig[w]) v2_t++;
    }
    *v1_torn_out = v1_t;
    *v2_torn_out = v2_t;

    /* Also test crash recovery from this exact window */
    cat_v2_crash_recover(&hdr, mem, g_in_ptr, g_in_nbr);
    uint8_t dig[32];
    sha256_bytes((const uint8_t *)mem, sizeof(mem), dig);
    return (v2_t == 0ULL && memcmp(dig, g_orig_sha, 32U) == 0);
}

/* Negative control: cat_v2_crash_recover MUST refuse when worker_pid is alive! */
static int test_recover_refuses_live_worker(void) {
    CatV2BankHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    atomic_init(&hdr.worker_pid, (int32_t)getpid());
    atomic_init(&hdr.recover_lock, 0U);
    uint64_t mem[FUZZ_NREG];
    memcpy(mem, g_orig, sizeof(mem));
    return (cat_v2_crash_recover(&hdr, mem, g_in_ptr, g_in_nbr) == CAT22_RECOVER_BUSY);
}

typedef struct {
    CatV2BankHeader *hdr;
    _Atomic int ready;
    _Atomic int stop;
} ChurnCtx;

static void *seq_churn_thread(void *arg) {
    ChurnCtx *ctx = (ChurnCtx *)arg;
    atomic_store_explicit(&ctx->ready, 1, memory_order_release);
    uint64_t s = 1ULL;
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        s += 2ULL;
        atomic_store_explicit(&ctx->hdr->seq, s, memory_order_seq_cst);
    }
    return NULL;
}

static uint64_t test_stable_seq_rejection(void) {
    CatV2BankHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    atomic_init(&hdr.seq, 1ULL);
    atomic_init(&hdr.intent_idx, UINT64_MAX);
    atomic_init(&hdr.param_armed, 0U);
    atomic_init(&hdr.recover_lock, 0U);
    atomic_init(&hdr.cur_packed, c22_pack_cursor((CatV2Cursor){ CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U }));
    atomic_init(&hdr.epoch, 0ULL);
    atomic_init(&hdr.worker_pid, 0);
    atomic_init(&hdr.beta, 0ULL);
    atomic_init(&hdr.c, CAT22_PM44_C0);
    hdr.n = FUZZ_N; hdr.D = FUZZ_D; hdr.n_reg = FUZZ_NREG;

    ChurnCtx ctx = { &hdr, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, seq_churn_thread, &ctx);
    while (atomic_load_explicit(&ctx.ready, memory_order_acquire) == 0) {}
    uint64_t rejected = 0ULL;
    for (uint32_t i = 0U; i < 40000U; i++) {
        uint64_t out = 0ULL;
        uint32_t rds = 0U;
        if (!c22_try_dead_worker_read(&hdr, g_orig, g_in_ptr, g_in_nbr, FUZZ_N, 0U, 0U, &out, &rds)) {
            rejected++;
        }
    }
    atomic_store_explicit(&ctx.stop, 1, memory_order_release);
    pthread_join(th, NULL);
    return rejected;
}

/* Live multi-process fork() + concurrent wait-free MCIV + literal kill(pid, SIGKILL) + recovery! */
typedef struct {
    CatV2BankHeader hdr;
    uint64_t        mem[FUZZ_NREG];
} LiveShm;

static void live_worker_cycle(LiveShm *sh) {
    CatV2BankHeader *h = &sh->hdr;
    uint64_t *mem = sh->mem;
    uint32_t c_val = CAT22_PM44_C0;
    uint64_t beta = c22_find_valid_beta(mem, FUZZ_NREG, c_val, 1U);
    atomic_store_explicit(&h->bank_active, 1U, memory_order_seq_cst);
    CatV2Cursor cur = { CAT22_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, cur, beta, c_val);
    for (uint32_t i = 0U; i < FUZZ_NREG; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        cat_v2_atomic_mutate(h, mem, i, c22_load_word(mem, i) + beta, nxt);
        cur = nxt;
    }
    for (uint32_t b = 0U; b < 2U; b++) {
        cur = (CatV2Cursor){ CAT22_LR_PUSH_FWD, 0U, 0U, 0U, 0U, 0U };
        cat_v2_atomic_set_cursor(h, cur, beta, c_val);
        if (b == 1U) {
            CatV2Cursor nxt = cur; nxt.b_inc = 1U;
            cat_v2_atomic_mutate(h, mem, h->s, c22_add_mod_val(c22_load_word(mem, h->s), 1ULL, c_val), nxt);
            cur = nxt;
        }
        for (uint32_t L = 0U; L < FUZZ_D; L++) {
            for (uint32_t v = 0U; v < FUZZ_N; v++) {
                uint32_t dst = (L + 1U) * FUZZ_N + v;
                uint64_t sv = c22_mod(c22_load_word(mem, L * FUZZ_N + v), c_val);
                CatV2Cursor nxt = { CAT22_LR_PUSH_FWD, 0U, b, L, v, 1U };
                cat_v2_atomic_mutate(h, mem, dst, c22_add_mod_val(c22_load_word(mem, dst), sv, c_val), nxt);
                cur = nxt;
                uint32_t e0 = g_in_ptr[v], e1 = g_in_ptr[v + 1U];
                for (uint32_t e = e0; e < e1; e++) {
                    uint64_t uv = c22_mod(c22_load_word(mem, L * FUZZ_N + g_in_nbr[e]), c_val);
                    nxt = cur; nxt.cur_edge_j = 2U + (e - e0);
                    cat_v2_atomic_mutate(h, mem, dst, c22_add_mod_val(c22_load_word(mem, dst), uv, c_val), nxt);
                    cur = nxt;
                }
            }
        }
        cur = (CatV2Cursor){ CAT22_LR_PUSH_REV, 0U, b, FUZZ_D, 0U, 0U };
        cat_v2_atomic_set_cursor(h, cur, beta, c_val);
        for (uint32_t L = FUZZ_D; L-- > 0U; ) {
            for (uint32_t v = FUZZ_N; v-- > 0U; ) {
                uint32_t e0 = g_in_ptr[v], e1 = g_in_ptr[v + 1U];
                uint32_t dst = (L + 1U) * FUZZ_N + v;
                for (uint32_t e = e1; e-- > e0; ) {
                    uint64_t uv = c22_mod(c22_load_word(mem, L * FUZZ_N + g_in_nbr[e]), c_val);
                    CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 1U + (e - e0) };
                    cat_v2_atomic_mutate(h, mem, dst, c22_sub_mod_val(c22_load_word(mem, dst), uv, c_val), nxt);
                    cur = nxt;
                }
                uint64_t sv = c22_mod(c22_load_word(mem, L * FUZZ_N + v), c_val);
                CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 0U };
                cat_v2_atomic_mutate(h, mem, dst, c22_sub_mod_val(c22_load_word(mem, dst), sv, c_val), nxt);
                cur = nxt;
            }
        }
        if (b == 1U) {
            CatV2Cursor nxt = { CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
            cat_v2_atomic_mutate(h, mem, h->s, c22_sub_mod_val(c22_load_word(mem, h->s), 1ULL, c_val), nxt);
            cur = nxt;
        }
    }
    cur = (CatV2Cursor){ CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, cur, beta, c_val);
    for (uint32_t i = 0U; i < FUZZ_NREG; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        cat_v2_atomic_mutate(h, mem, i, c22_load_word(mem, i) - beta, nxt);
        cur = nxt;
    }
    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, idle, 0ULL, c_val);
    atomic_store_explicit(&h->bank_active, 0U, memory_order_seq_cst);
}

static int test_live_fork_sigkill(uint64_t *live_reads_out, uint64_t *live_errs_out, uint64_t *post_kill_errs_out) {
    LiveShm *sh = (LiveShm *)mmap(NULL, sizeof(LiveShm), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (sh == MAP_FAILED) return 0;
    memset(sh, 0, sizeof(*sh));
    memcpy(sh->mem, g_orig, sizeof(g_orig));
    atomic_init(&sh->hdr.seq, 0ULL);
    atomic_init(&sh->hdr.intent_idx, UINT64_MAX);
    atomic_init(&sh->hdr.param_armed, 0U);
    atomic_init(&sh->hdr.recover_lock, 0U);
    atomic_init(&sh->hdr.cur_packed, c22_pack_cursor((CatV2Cursor){ CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U }));
    atomic_init(&sh->hdr.epoch, 0ULL);
    atomic_init(&sh->hdr.c, CAT22_PM44_C0);
    sh->hdr.n = FUZZ_N; sh->hdr.D = FUZZ_D; sh->hdr.n_reg = FUZZ_NREG; sh->hdr.s = 0U; sh->hdr.t = 6U;

    pid_t pid = fork();
    if (pid < 0) { munmap(sh, sizeof(LiveShm)); return 0; }
    if (pid == 0) {
        atomic_store_explicit(&sh->hdr.worker_pid, (int32_t)getpid(), memory_order_seq_cst);
        atomic_store_explicit(&sh->hdr.worker_ready, 1U, memory_order_seq_cst);
        for (;;) live_worker_cycle(sh);
        _exit(0);
    }
    while (atomic_load_explicit(&sh->hdr.worker_ready, memory_order_acquire) == 0U) {}
    while (atomic_load_explicit(&sh->hdr.mutations_done, memory_order_acquire) < 64ULL) {}

    uint64_t live_reads = 0ULL, live_errs = 0ULL;
    for (uint32_t rep = 0U; rep < 200U; rep++) {
        for (uint32_t w = 0U; w < FUZZ_NREG; w++) {
            uint32_t r = 0U; uint64_t rt = 0ULL;
            uint64_t got = cat_v2_concurrent_read_u64(&sh->hdr, sh->mem, g_in_ptr, g_in_nbr, w, &r, &rt);
            live_reads++;
            if (got != g_orig[w]) live_errs++;
        }
    }
    /* Literal OS SIGKILL + reap */
    kill(pid, SIGKILL);
    (void)waitpid(pid, NULL, 0);

    uint64_t post_errs = 0ULL;
    for (uint32_t w = 0U; w < FUZZ_NREG; w++) {
        uint32_t r = 0U; uint64_t rt = 0ULL;
        if (cat_v2_concurrent_read_u64(&sh->hdr, sh->mem, g_in_ptr, g_in_nbr, w, &r, &rt) != g_orig[w]) post_errs++;
    }
    uint64_t ops = cat_v2_crash_recover(&sh->hdr, sh->mem, g_in_ptr, g_in_nbr);
    uint8_t dig[32];
    sha256_bytes((const uint8_t *)sh->mem, sizeof(sh->mem), dig);
    int ok = (live_errs == 0ULL && post_errs == 0ULL && ops != CAT22_RECOVER_BUSY && memcmp(dig, g_orig_sha, 32U) == 0);
    *live_reads_out = live_reads;
    *live_errs_out = live_errs;
    *post_kill_errs_out = post_errs;
    munmap(sh, sizeof(LiveShm));
    return ok;
}

int main(void) {
    build_fuzz_graph();
    for (uint32_t i = 0U; i < FUZZ_NREG; i++) {
        uint64_t x = ((uint64_t)i * 0x9E3779B97F4A7C15ULL) ^ 0xCAFEBABE12345678ULL;
        g_orig[i] = x & ((1ULL << 62) - 1ULL);
    }
    sha256_bytes((const uint8_t *)g_orig, sizeof(g_orig), g_orig_sha);

    FuzzStats st_no_pre, st_with_pre;
    run_protocol_fuzz(0, &st_no_pre);
    run_protocol_fuzz(1, &st_with_pre);

    uint64_t sc_v1_torn = 0ULL, sc_v2_torn = 0ULL;
    int sc_beta_ok = test_set_cursor_beta_crash_window(&sc_v1_torn, &sc_v2_torn);
    int rec_live_refused = test_recover_refuses_live_worker();
    uint64_t unstable_rejects = test_stable_seq_rejection();
    uint64_t live_reads = 0ULL, live_errs = 0ULL, post_kill_errs = 0ULL;
    int live_fork_ok = test_live_fork_sigkill(&live_reads, &live_errs, &post_kill_errs);

    printf("{\"without_pre_set_cursor\":{"
           "\"sampled_boundaries_checked\":%" PRIu64 ","
           "\"word_reads_checked\":%" PRIu64 ","
           "\"v1_torn_reads\":%" PRIu64 ","
           "\"v1_step6_torn_count\":%" PRIu64 ","
           "\"v1_first_torn_phase\":%" PRIu64 ","
           "\"v1_first_torn_step\":%" PRIu64 ","
           "\"v1_first_torn_word\":%" PRIu64 ","
           "\"v2_torn_reads\":%" PRIu64 ","
           "\"v2_max_reads\":%u,"
           "\"v2_recover_ok\":%" PRIu64 ","
           "\"v2_recover_fail\":%" PRIu64 ","
           "\"v2_hdr_invariants_fail\":%" PRIu64 "},"
           "\"with_pre_set_cursor\":{"
           "\"sampled_boundaries_checked\":%" PRIu64 ","
           "\"word_reads_checked\":%" PRIu64 ","
           "\"v1_torn_reads\":%" PRIu64 ","
           "\"v2_torn_reads\":%" PRIu64 ","
           "\"v2_max_reads\":%u,"
           "\"v2_recover_ok\":%" PRIu64 ","
           "\"v2_recover_fail\":%" PRIu64 ","
           "\"v2_hdr_invariants_fail\":%" PRIu64 "},"
           "\"set_cursor_beta_crash_window\":{"
           "\"v1_torn_reads\":%" PRIu64 ","
           "\"v2_torn_reads\":%" PRIu64 ","
           "\"v2_recovered_exact\":%s},"
           "\"recover_refuses_live_worker\":%s,"
           "\"stable_seq_unstable_rejections\":%" PRIu64 ","
           "\"live_fork_sigkill\":{"
           "\"live_concurrent_reads\":%" PRIu64 ","
           "\"live_concurrent_errs\":%" PRIu64 ","
           "\"post_sigkill_errs\":%" PRIu64 ","
           "\"sha256_recovered_exact\":%s}}\n",
           st_no_pre.sampled_boundaries_checked, st_no_pre.word_reads_checked,
           st_no_pre.v1_torn_reads, st_no_pre.v1_step6_torn_count,
           st_no_pre.v1_first_torn_phase, st_no_pre.v1_first_torn_step, st_no_pre.v1_first_torn_word,
           st_no_pre.v2_torn_reads, st_no_pre.v2_max_reads,
           st_no_pre.v2_recover_ok, st_no_pre.v2_recover_fail, st_no_pre.v2_hdr_invariants_fail,
           st_with_pre.sampled_boundaries_checked, st_with_pre.word_reads_checked,
           st_with_pre.v1_torn_reads, st_with_pre.v2_torn_reads,
           st_with_pre.v2_max_reads, st_with_pre.v2_recover_ok, st_with_pre.v2_recover_fail, st_with_pre.v2_hdr_invariants_fail,
           sc_v1_torn, sc_v2_torn, sc_beta_ok ? "true" : "false",
           rec_live_refused ? "true" : "false",
           unstable_rejects,
           live_reads, live_errs, post_kill_errs, live_fork_ok ? "true" : "false");

    return (st_no_pre.v2_torn_reads == 0ULL && st_with_pre.v2_torn_reads == 0ULL &&
            st_no_pre.v2_recover_fail == 0ULL && st_with_pre.v2_recover_fail == 0ULL &&
            st_no_pre.v2_hdr_invariants_fail == 0ULL && st_with_pre.v2_hdr_invariants_fail == 0ULL &&
            sc_beta_ok && rec_live_refused && unstable_rejects > 0ULL && live_fork_ok) ? 0 : 1;
}
