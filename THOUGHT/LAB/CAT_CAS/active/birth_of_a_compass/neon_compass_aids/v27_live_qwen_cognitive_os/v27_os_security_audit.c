/*
 * v27_os_security_audit.c - Verifies ALL 6 Neon Wave 51A catmemd/libcatmem_os security fixes
 * AND Wave 51B IEEE-754 BF16 4-nibble H_3 product parity (including edge cases) over `catmemd_v2`.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../neo_catalytic_bridge/libcatmem_crashsafe_v2.h"
#include "catmem_os_v2_ipc.h"

extern int catmem27_raw_rpc(const char *sock_path, const CatV27IpcReq *req, CatV27IpcResp *resp, int *fd_out);
extern int catmem27_lease_bank(const char *sock_path, uint32_t *bank_id_out, uint64_t *map_bytes_out, void **map_base_out, int *fd_out);
extern int catmem27_release_bank(const char *sock_path, uint32_t bank_id, void *map_base, uint64_t map_bytes, int fd);
extern int catmem27_query_status(const char *sock_path, CatV27IpcResp *resp_out);

#define A27_HDR_OFFSET 8192U
#define A27_BANK_WORDS 32768U

typedef struct {
    CatV2BankHeader banks[16];
    _Atomic uint32_t ready_flag;
} V27SlabSuperClient;

static void sleep_ms(int ms) {
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

static inline float bf16_to_f32_a(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Wave 51B exact IEEE-754 BF16 4-nibble Heisenberg H_3(Z_16369) product inside borrowed CRT bank */
static int bf16_mul_h3_exact(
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
        bits = 0x7FC00000u; memcpy(out_f32, &bits, sizeof(float)); return 0;
    }
    if (a_inf || b_inf) { bits = (s_out << 31) | 0x7F800000u; memcpy(out_f32, &bits, sizeof(float)); return 0; }
    if (a_zero || b_zero) { bits = (s_out << 31); memcpy(out_f32, &bits, sizeof(float)); return 0; }

    int32_t exp_a, exp_b; uint32_t ma, mb;
    if (ea == 0u) { exp_a = -126; ma = fa; while ((ma & 0x80u) == 0u) { ma <<= 1; exp_a--; } }
    else { exp_a = (int32_t)ea - 127; ma = fa | 0x80u; }
    if (eb == 0u) { exp_b = -126; mb = fb; while ((mb & 0x80u) == 0u) { mb <<= 1; exp_b--; } }
    else { exp_b = (int32_t)eb - 127; mb = fb | 0x80u; }

    uint64_t terms[4][2] = {
        { (ma >> 4) & 0xFu, (mb >> 4) & 0xFu }, { (ma >> 4) & 0xFu, mb & 0xFu },
        { ma & 0xFu, (mb >> 4) & 0xFu },        { ma & 0xFu, mb & 0xFu }
    };
    uint32_t parts[4] = {0, 0, 0, 0};
    for (int t = 0; t < 4; t++) {
        uint64_t r0 = 0ULL, r1 = 0ULL;
        if (cat24_crt_get_checked(crt, c22_load_word(rz, 0U), 1U, &r0) != 0) return -1;
        if (cat24_crt_h3_mul_acc(crt, rx, ry, rz, 1U, terms[t][0], terms[t][1]) != 0) return -1;
        if (cat24_crt_get_checked(crt, c22_load_word(rz, 0U), 1U, &r1) != 0) return -1;
        uint64_t p = (r1 + CAT24_Q1 - r0) % CAT24_Q1;
        if (cat24_crt_sub(crt, rz, 1U, p) != 0) return -1;
        parts[t] = (uint32_t)p;
    }
    uint32_t mprod = (parts[0] << 8) + ((parts[1] + parts[2]) << 4) + parts[3];
    int32_t e_unb = exp_a + exp_b;
    uint32_t sig24 = (mprod & (1u << 15)) ? (e_unb += 1, mprod << 8) : (mprod << 9);
    int32_t biased = e_unb + 127;
    if (biased >= 255) bits = (s_out << 31) | 0x7F800000u;
    else if (biased >= 1) bits = (s_out << 31) | ((uint32_t)biased << 23) | (sig24 & 0x7FFFFFu);
    else {
        int32_t sh = 1 - biased;
        if (sh >= 26) bits = (s_out << 31);
        else {
            uint32_t q = sig24 >> (uint32_t)sh;
            uint32_t rem = sig24 & ((1u << (uint32_t)sh) - 1u);
            uint32_t half = 1u << (uint32_t)(sh - 1);
            if (rem > half || (rem == half && (q & 1u))) q++;
            bits = (s_out << 31) | q;
        }
    }
    memcpy(out_f32, &bits, sizeof(float));
    return 0;
}

static int f32_exact_match(float a, float b) {
    uint32_t ua = 0U, ub = 0U;
    memcpy(&ua, &a, 4U); memcpy(&ub, &b, 4U);
    if (isnan(a) && isnan(b)) return 1;
    return ua == ub;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <sock_path>\n", argv[0]); return 2; }
    const char *sock = argv[1];

    /* 1. Test size_bytes uint64 wrap / oversize attack rejected fail-closed */
    CatV27IpcReq req; CatV27IpcResp resp;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_OVERFLOW;
    req.size_bytes = UINT64_MAX - 16ULL; /* Would wrap to 0 in V25! */
    int rc_wrap = catmem27_raw_rpc(sock, &req, &resp, NULL);
    int guard_wrap_ok = (rc_wrap != 0);

    /* 2. Test SO_PEERCRED owner check: parent leases bank, child tries forged RELEASE -> MUST get -5 EPERM! */
    uint32_t bid = 0U; uint64_t map_bytes = 0ULL; void *map_base = NULL; int sfd = -1;
    if (catmem27_lease_bank(sock, &bid, &map_bytes, &map_base, &sfd) != 0) return 3;

    pid_t thief = fork();
    if (thief == 0) {
        CatV27IpcReq treq; CatV27IpcResp tresp;
        memset(&treq, 0, sizeof(treq));
        treq.op = CAT_IPC_RELEASE_INPLACE;
        treq.arg_u32 = bid;
        treq.claimed_pid = (int32_t)getppid(); /* Forge parent's PID! */
        int trc = catmem27_raw_rpc(sock, &treq, &tresp, NULL);
        _exit((trc == CAT_IPC_ERR_EPERM) ? 0 : 1);
    }
    int st_thief = 0; waitpid(thief, &st_thief, 0);
    int guard_peercred_ok = (WIFEXITED(st_thief) && WEXITSTATUS(st_thief) == 0);

    /* 3. Test Wave 51B IEEE-754 BF16 4-nibble H_3 exact parity (12 edge cases + 1024 normal) + S_5 OR */
    uint64_t crt_bank[16];
    crt_bank[0] = 0xFFFFFFFFF0000000ULL; /* V23 tail bug trigger! */
    crt_bank[1] = CAT24_CRT_LIMIT;
    crt_bank[2] = UINT64_MAX;
    crt_bank[3] = 0ULL;
    for (int i = 4; i < 16; i++) crt_bank[i] = 0x123456789ABCDEF0ULL ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
    uint64_t crt_orig[16]; memcpy(crt_orig, crt_bank, sizeof(crt_bank));

    Cat24VM vm;
    if (!cat24_vm_init(&vm, crt_bank, 16U)) return 4;
    if (cat24_lease_push_crt(&vm.pool, 0U, 16U) != 0) return 4;

    /* Activate overlapping T2 (S_5 BNODE_OR on word 3) while running BF16 H_3 on words 0..2 */
    Cat24BoolNode or_nodes[3] = {
        { CAT24_BNODE_VAR, 0U, -1, -1 }, { CAT24_BNODE_VAR, 1U, -1, -1 }, { CAT24_BNODE_OR, 0U, 0, 1 }
    };
    const uint8_t or_vars[2] = { 0U, 1U };
    uint64_t s5_pre = 0ULL, s5_post = 0ULL, s5_ops = 0ULL;
    if (cat24_crt_get_checked(&vm.crt, crt_bank[3], 2U, &s5_pre) != 0) return 4;
    if (cat24_crt_s5_eval_node(&vm.crt, or_nodes, 3U, 2, or_vars, 2U, vm.crt.s5.alpha_id, &crt_bank[3], &s5_ops, 0U) != 0) return 4;

    const uint16_t edges[12][2] = {
        {0x0000u, 0x3F80u}, {0x8000u, 0x3F80u}, {0x0000u, 0x7F80u}, {0x7F80u, 0x3FC0u},
        {0x7FC1u, 0x3F80u}, {0x0001u, 0x7F00u}, {0x0080u, 0x0080u}, {0x0001u, 0x0001u},
        {0x7F40u, 0x7F40u}, {0x8001u, 0x3F80u}, {0x8001u, 0x0001u}, {0x3F80u, 0xBF80u}
    };
    int edge_ok = 0, norm_ok = 0;
    for (int i = 0; i < 12; i++) {
        float got = 0.0f, exp = bf16_to_f32_a(edges[i][0]) * bf16_to_f32_a(edges[i][1]);
        if (bf16_mul_h3_exact(&vm.crt, &crt_bank[0], &crt_bank[1], &crt_bank[2], edges[i][0], edges[i][1], &got) == 0 &&
            f32_exact_match(got, exp)) edge_ok++;
    }
    for (int i = 0; i < 1024; i++) {
        uint16_t a = (uint16_t)(0x3C00u + ((uint32_t)(i * 37) & 0x07FFu)) ^ ((i & 1) ? 0x8000u : 0u);
        uint16_t b = (uint16_t)(0x3C00u + ((uint32_t)(i * 73 + 19) & 0x07FFu)) ^ ((i & 2) ? 0x8000u : 0u);
        float got = 0.0f, exp = bf16_to_f32_a(a) * bf16_to_f32_a(b);
        if (bf16_mul_h3_exact(&vm.crt, &crt_bank[0], &crt_bank[1], &crt_bank[2], a, b, &got) == 0 &&
            f32_exact_match(got, exp)) norm_ok++;
    }
    if (cat24_crt_get_checked(&vm.crt, crt_bank[3], 2U, &s5_post) != 0) return 4;
    int s5_alive_exact = (s5_post == vm.crt.s5.mul[s5_pre][vm.crt.s5.alpha_id]);
    if (cat24_crt_s5_eval_node(&vm.crt, or_nodes, 3U, 2, or_vars, 2U, vm.crt.s5.inv[vm.crt.s5.alpha_id], &crt_bank[3], &s5_ops, 0U) != 0) return 4;
    if (cat24_lease_pop(&vm.pool) != 0) return 4;
    int crt_exact_restore = (memcmp(crt_bank, crt_orig, sizeof(crt_bank)) == 0);

    /* Release parent's in-place bank cleanly */
    if (catmem27_release_bank(sock, bid, map_base, map_bytes, sfd) != 0) return 5;

    /* 4. Test SIGKILL auto-reaping of overflow arena (closes Wave 51A leaked .arena catch!) */
    pid_t ovf_kid = fork();
    if (ovf_kid == 0) {
        CatV27IpcReq oreq; CatV27IpcResp oresp; int ofd = -1;
        memset(&oreq, 0, sizeof(oreq));
        oreq.op = CAT_IPC_LEASE_OVERFLOW;
        oreq.size_bytes = 4ULL * 1024ULL * 1024ULL;
        if (catmem27_raw_rpc(sock, &oreq, &oresp, &ofd) != 0 || ofd < 0) _exit(2);
        raise(SIGKILL); /* Die abruptly without releasing overflow lease! */
        _exit(3);
    }
    int st_ovf = 0; waitpid(ovf_kid, &st_ovf, 0);

    /* 5. Test SIGKILL in-place bank recovery during active SHIFT_FWD mutation */
    pid_t crash_kid = fork();
    if (crash_kid == 0) {
        uint32_t cbid = 0U; uint64_t cmb = 0ULL; void *cbase = NULL; int cfd = -1;
        if (catmem27_lease_bank(sock, &cbid, &cmb, &cbase, &cfd) != 0) _exit(2);
        V27SlabSuperClient *sb = (V27SlabSuperClient *)cbase;
        uint64_t *bptr = (uint64_t *)(void *)((uint8_t *)cbase + A27_HDR_OFFSET) + (size_t)cbid * A27_BANK_WORDS;
        CatV2BankHeader *h = &sb->banks[cbid];
        atomic_store_explicit(&h->worker_pid, (int32_t)getpid(), memory_order_seq_cst);
        atomic_store_explicit(&h->bank_active, 1U, memory_order_seq_cst);
        uint64_t beta = c22_find_valid_beta(bptr, A27_BANK_WORDS, CAT22_PM44_C0, 1U);
        cat_v2_atomic_set_cursor(h, (CatV2Cursor){CAT22_LR_SHIFT_FWD, 0U, 1U, 0U, 0U, 0U}, beta, CAT22_PM44_C0);
        for (uint32_t i = 0U; i < 64U; i++) {
            uint64_t nv = c22_load_word(bptr, i) + beta;
            cat_v2_atomic_mutate(h, bptr, i, nv, (CatV2Cursor){CAT22_LR_SHIFT_FWD, i + 1U, 1U, 0U, 0U, 0U});
        }
        raise(SIGKILL);
        _exit(3);
    }
    int st_crash = 0; waitpid(crash_kid, &st_crash, 0);
    sleep_ms(60);

    CatV27IpcResp st;
    if (catmem27_query_status(sock, &st) != 0) return 6;

    /* 6. Test calloc multiplication overflow returns NULL + ENOMEM (via volatile fn ptr to defeat GCC builtin folding) */
    void *(*volatile fn_calloc)(size_t, size_t) = calloc;
    size_t big_a = (SIZE_MAX / 2U) + 16U;
    size_t big_b = 4U;
    errno = 0;
    void *bad_c = fn_calloc(big_a, big_b);
    int guard_calloc_ok = (bad_c == NULL && errno == ENOMEM);

    int all_ok = (guard_wrap_ok && guard_peercred_ok && guard_calloc_ok &&
                  edge_ok == 12 && norm_ok == 1024 && s5_alive_exact && crt_exact_restore &&
                  st.crash_heals >= 1U && st.ovf_reaped >= 1U && st.active_ovf_count == 0U &&
                  st.eperm_rejects >= 1U && st.live_bf16_drift == 0ULL &&
                  st.live_bf16_nonfinite == 0ULL && st.slab_sha_ok == 1U);

    printf("{\"guard_size_wrap_rejected\":%s,\"guard_peercred_eperm\":%s,\"guard_calloc_overflow\":%s,"
           "\"bf16_h3_edges_12of12\":%d,\"bf16_h3_norm_1024of1024\":%d,\"s5_bnode_or_overlap\":%s,"
           "\"crt_exact_restore\":%s,\"crash_heals\":%u,\"ovf_reaped\":%u,\"active_ovf_leaks\":%u,"
           "\"eperm_rejects\":%u,\"live_bf16_rows\":%llu,\"live_bf16_drift\":%llu,"
           "\"live_bf16_max_reads\":%u,\"slab_sha_ok\":%s,\"all_passed\":%s}\n",
           guard_wrap_ok ? "true" : "false", guard_peercred_ok ? "true" : "false",
           guard_calloc_ok ? "true" : "false", edge_ok, norm_ok,
           s5_alive_exact ? "true" : "false", crt_exact_restore ? "true" : "false",
           st.crash_heals, st.ovf_reaped, st.active_ovf_count, st.eperm_rejects,
           (unsigned long long)st.live_bf16_rows, (unsigned long long)st.live_bf16_drift,
           st.live_bf16_max_reads, st.slab_sha_ok ? "true" : "false",
           all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}
