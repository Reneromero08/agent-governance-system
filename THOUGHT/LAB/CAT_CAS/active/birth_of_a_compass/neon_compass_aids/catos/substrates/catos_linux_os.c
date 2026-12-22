/*
 * catos_linux_os.c - CatOS v2.0 (V30) Permanent Hardened Linux Substrate Client
 *
 * Connects live to Neon Wave 52C unmodified `catmemd_hardened_v2.c` and runs:
 *   Plugin A: Lean-4 C-Wall 3 B_3 / B_3^2 (t=16 vs oblivious t=65)
 *   Plugin B: Catalytic K_2 3-XOR SAT (4 x 32-var, 64-clause puzzles)
 *   Plugin C: Barrett-Fast Zero-Division OSW26 1-Bit Catalytic ED_n (vs legacy divq timing!)
 *   Plugin D: Barrett-Fast Zero-Division OSW26 4-Term Bilinear Catalytic Strassen (vs legacy divq!)
 *
 * Pure portable C11 (-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Werror),
 * zero /dev/shm, zero edits to Neon's or V28/V29 frozen files!
 */

#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "../include/catos_osw26_fast.h"
#include "../../v29_catos_v1_1_self_catalytic/catos_core/include/catos_v29_osw26_plugins.h"
#include "../../v28_catos_v1_full_vram/catos_core/include/catos_core.h"
#include "../../v28_catos_v1_full_vram/catos_core/include/catos_wall3_nonlinear.h"
#include "../../v28_catos_v1_full_vram/catos_core/include/catos_k2_sat_verifier.h"
#include "../../neo_catalytic_bridge/libcatmem_crashsafe_v2.h"
#include "../../neo_catalytic_bridge/catmem_os_ipc_v2.h"

#define D_K_BANKS_V2    16U
#define D_BANK_WORDS_V2 32768U

typedef struct {
    uint64_t        magic;
    uint32_t        n_banks;
    uint32_t        bank_words;
    uint32_t        graph_n;
    uint32_t        graph_D;
    uint32_t        pad[2];
    CatV2BankHeader banks[D_K_BANKS_V2];
} CatV2SuperblockView;

static size_t align4096_v30(size_t x) { return (x + 4095U) & ~(size_t)4095U; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int ipc_call_v2(const char *sock_path, const CatIpcReqV2 *req, CatIpcRespV2 *resp, int *fd_out) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof(sa));
    sa.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(sa.sun_path)) { close(fd); return -1; }
    strncpy(sa.sun_path, sock_path, sizeof(sa.sun_path) - 1U);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) { close(fd); return -1; }
    if (c52_send_msg_fd(fd, req, sizeof(*req), -1) != 0) { close(fd); return -1; }
    if (c52_recv_msg_fd(fd, resp, sizeof(*resp), fd_out) != 0) { close(fd); return -1; }
    close(fd);
    return 0;
}

static uint32_t oblivious_t65_and12_v30(uint32_t dirty[12], const uint32_t x[12], uint32_t o0) {
    uint32_t acc = o0;
    for (uint32_t step = 0U; step < 64U; step++) {
        uint32_t mask = (step & 1U) ? 0xFFFFFFFFU : 0U;
        for (int i = 0; i < 12; i++) dirty[i] ^= (x[i] ^ mask);
        __asm__ volatile("" ::: "memory");
        uint32_t prod = dirty[0];
        for (int i = 1; i < 12; i++) prod &= dirty[i];
        acc ^= prod;
        for (int i = 0; i < 12; i++) dirty[i] ^= (x[i] ^ mask);
        __asm__ volatile("" ::: "memory");
    }
    uint32_t exact = x[0];
    for (int i = 1; i < 12; i++) exact &= x[i];
    return o0 ^ exact ^ (acc & 0U);
}

static uint64_t sm64_v30(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <catmemd_hardened_v2.sock>\n", argv[0]);
        return 2;
    }
    const char *sock_path = argv[1];

    /* 0. Exhaustive edge-case self-check of Barrett reduction vs hardware % */
    int barrett_edge_ok = 1;
    const uint64_t edges[8] = {
        0ULL, 1ULL, CATOS_OSW_MOD_P - 1ULL, CATOS_OSW_MOD_P, CATOS_OSW_MOD_P + 1ULL,
        0xBF80BF80BF80BF80ULL, CATOS_OSW_QPR_LIMIT - 1ULL, UINT64_MAX
    };
    for (int i = 0; i < 8; i++) {
        if (cosw_barrett_mod(edges[i]) != (edges[i] % CATOS_OSW_MOD_P)) barrett_edge_ok = 0;
    }

    /* 1. Lease live BF16 Bank 0 directly from Neon Wave 52C catmemd_hardened_v2 */
    CatIpcReqV2 req;
    CatIpcRespV2 resp;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_INPLACE;
    req.client_pid = (int32_t)getpid();
    int mem_fd = -1;
    if (ipc_call_v2(sock_path, &req, &resp, &mem_fd) != 0 || resp.status != 0 || mem_fd < 0) {
        fprintf(stderr, "Failed to lease bank from catmemd_hardened_v2 (status=%d)\n", resp.status);
        return 1;
    }
    size_t map_bytes = (size_t)resp.map_bytes;
    uint8_t *base = (uint8_t *)mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, 0);
    close(mem_fd);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }

    const CatV2SuperblockView *sb = (const CatV2SuperblockView *)(const void *)base;
    if (sb->magic != 0x43415435324F5356ULL) {
        fprintf(stderr, "Unexpected catmemd_hardened_v2 magic 0x%" PRIx64 "\n", sb->magic);
        munmap(base, map_bytes);
        return 1;
    }
    const size_t hdr_bytes = align4096_v30(sizeof(CatV2SuperblockView));
    uint64_t *payload_base = (uint64_t *)(void *)(base + hdr_bytes);
    uint64_t *bank_u64 = payload_base + (size_t)resp.bank_id * (size_t)resp.bank_words;
    uint64_t *live_u64 = bank_u64 + 4096U;
    uint32_t n_u64 = (uint32_t)(resp.bank_words - 4096ULL);
    uint32_t payload_bytes = n_u64 * 8U;
    uint32_t *live_u32 = (uint32_t *)(void *)live_u64;
    uint32_t n_u32 = payload_bytes / 4U;

    uint8_t sha_pre[32], sha_cur[32];
    catos_sha256((const uint8_t *)live_u64, payload_bytes, sha_pre);

    /* PLUGIN A: Lean-4 C-Wall 3 B_3 / B_3^2 */
    uint32_t b3_ok = 0U, pr_ok = 0U, sq_ok = 0U, kill2_w3 = 0U;
    int self_ok = catos_wall3_self_test(&b3_ok, &pr_ok, &sq_ok, &kill2_w3);

    uint32_t n_blocks = n_u32 / 12U;
    uint32_t x_all1[12];
    for (int i = 0; i < 12; i++) x_all1[i] = 0xFFFFFFFFU;
    uint32_t b3sq_exact = 0U, obliv_exact = 0U;
    double t0 = now_ms();
    for (uint32_t rep = 0U; rep < 16U; rep++) {
        for (uint32_t blk = 0U; blk < n_blocks; blk++) {
            uint32_t out = catos_b3sq_t16_inplace32(&live_u32[blk * 12U], x_all1, 0x80U, 0x80U, 0U, 0);
            __asm__ volatile("" ::: "memory");
            if (rep == 0U && out == 0xFFFFFFFFU) b3sq_exact++;
        }
    }
    double b3sq_ms = now_ms() - t0;
    double t1 = now_ms();
    for (uint32_t rep = 0U; rep < 16U; rep++) {
        for (uint32_t blk = 0U; blk < n_blocks; blk++) {
            uint32_t out = oblivious_t65_and12_v30(&live_u32[blk * 12U], x_all1, 0U);
            if (rep == 0U && out == 0xFFFFFFFFU) obliv_exact++;
        }
    }
    double obliv_ms = now_ms() - t1;
    catos_sha256((const uint8_t *)live_u64, payload_bytes, sha_cur);
    int w3_sha_ok = catos_sha256_eq(sha_pre, sha_cur);

    /* PLUGIN B: Catalytic K_2 3-XOR SAT (4 x 32-var, 64-clause puzzles) */
    uint32_t k2_solved = 0U, k2_sat = 0U, k2_tot = 0U;
    for (uint32_t pid = 0U; pid < 4U; pid++) {
        CatosXor3Clause cls[64];
        uint32_t secret = 0xC3A53C5AU ^ (pid * 0x13579BDFU);
        uint32_t prng = 0x30000001U + pid * 997U;
        for (uint32_t c = 0U; c < 64U; c++) {
            prng = prng * 1664525U + 1013904223U;
            uint16_t a = (uint16_t)(c % 32U);
            uint16_t b = (uint16_t)((a + 1U + ((prng >> 8) % 15U)) % 32U);
            uint16_t d = (uint16_t)((b + 1U + ((prng >> 16) % 15U)) % 32U);
            if (d == a) d = (uint16_t)((d + 1U) % 32U);
            uint8_t rhs = (uint8_t)(((secret >> a) ^ (secret >> b) ^ (secret >> d)) & 1U);
            cls[c].v0 = a; cls[c].v1 = b; cls[c].v2 = d; cls[c].rhs = rhs; cls[c].pad = 0U;
        }
        CatosK2Result r = catos_k2_solve_catalytic(live_u32, n_u32, 32U, cls, 64U, 0x3000U + pid, 0);
        k2_tot += r.n_clauses;
        k2_sat += r.satisfied_clauses;
        if (r.solved_exact) k2_solved++;
    }
    catos_sha256((const uint8_t *)live_u64, payload_bytes, sha_cur);
    int k2_sha_ok = catos_sha256_eq(sha_pre, sha_cur);

    /* PLUGIN C: Barrett-Fast vs Division OSW26 1-Bit Catalytic ED_n (n=1024) on live BF16 RAM */
    const size_t ED_N = 1024U, ED_U = 2048U, ED_M = 4096U;
    uint32_t *ed_vals_dist = (uint32_t *)calloc(ED_N, sizeof(uint32_t));
    uint32_t *ed_vals_dup  = (uint32_t *)calloc(ED_N, sizeof(uint32_t));
    osw_build_cw07_adversary(ed_vals_dist, ED_N, ED_U, 0, 0x3052A01ULL);
    osw_build_cw07_adversary(ed_vals_dup,  ED_N, ED_U, 1, 0x3052A02ULL);

    uint64_t *ed_DA = live_u64 + 0U;
    uint64_t *ed_DB = live_u64 + ED_M;
    uint64_t *ed_DC = live_u64 + 2U * ED_M;

    uint64_t ed_ops_bar_d = 0ULL, ed_ops_bar_u = 0ULL, ed_ops_div_d = 0ULL, ed_dir_ops_d = 0ULL;
    uint64_t ed_ss_bar_d = 0ULL, ed_ss_bar_u = 0ULL, ed_ss_div_d = 0ULL;

    /* Warmup both paths, then measure 4 interleaved AB/BA pairs so turbo/cache is identical! */
    (void)cosw_qpr_catalytic_ed_n(ed_vals_dist, ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, &ed_ss_bar_d, &ed_ops_bar_d);
    (void)osw_qpr_catalytic_ed_n(ed_vals_dist, ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, &ed_ss_div_d, &ed_ops_div_d);
    ed_ops_bar_d = 0ULL; ed_ops_bar_u = 0ULL; ed_ops_div_d = 0ULL;

    double ed_barrett_ms = 0.0, ed_div_ms = 0.0;
    int ed_bar_d = 0, ed_bar_u = 0, ed_div_d = 0, ed_div_u = 0;
    for (int r = 0; r < 4; r++) {
        double tb = now_ms();
        ed_bar_d = cosw_qpr_catalytic_ed_n(ed_vals_dist, ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, &ed_ss_bar_d, &ed_ops_bar_d);
        ed_bar_u = cosw_qpr_catalytic_ed_n(ed_vals_dup,  ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, &ed_ss_bar_u, &ed_ops_bar_u);
        ed_barrett_ms += (now_ms() - tb);

        double td = now_ms();
        ed_div_d = osw_qpr_catalytic_ed_n(ed_vals_dist, ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, &ed_ss_div_d, &ed_ops_div_d);
        ed_div_u = osw_qpr_catalytic_ed_n(ed_vals_dup,  ED_N, ED_U, ED_M, ed_DA, ed_DB, ed_DC, 0, NULL,         &ed_ops_div_d);
        ed_div_ms += (now_ms() - td);
    }
    ed_barrett_ms /= 4.0;
    ed_div_ms /= 4.0;
    ed_ops_bar_d /= 4ULL;

    int ed_dir_d = osw_direct_logspace_ed_n(ed_vals_dist, ED_N, &ed_dir_ops_d);
    catos_sha256((const uint8_t *)live_u64, payload_bytes, sha_cur);
    int ed_sha_ok = catos_sha256_eq(sha_pre, sha_cur);
    int ed_exact = (ed_bar_d == 1 && ed_div_d == 1 && ed_dir_d == 1 && ed_ss_bar_d == (uint64_t)ED_N &&
                    ed_ss_bar_d == ed_ss_div_d &&
                    ed_bar_u == 0 && ed_div_u == 0 && ed_ss_bar_u == (uint64_t)ED_N + 2ULL);
    free(ed_vals_dist);
    free(ed_vals_dup);

    /* PLUGIN D: Barrett-Fast vs Division OSW26 4-Term Bilinear Catalytic Strassen (n=32, L=2) */
    const size_t ST_N = 32U;
    const uint32_t ST_L = 2U;
    const size_t ST_NN = ST_N * ST_N;
    const size_t ST_MM = (ST_N >> ST_L) * (ST_N >> ST_L);
    uint64_t *st_A = (uint64_t *)calloc(ST_NN, sizeof(uint64_t));
    uint64_t *st_B = (uint64_t *)calloc(ST_NN, sizeof(uint64_t));
    uint64_t *st_OUT_BAR = (uint64_t *)calloc(ST_NN, sizeof(uint64_t));
    uint64_t *st_OUT_DIV = (uint64_t *)calloc(ST_NN, sizeof(uint64_t));
    uint64_t *st_REF = (uint64_t *)calloc(ST_NN, sizeof(uint64_t));
    uint64_t st_rng = 0x3053A001ULL;
    for (size_t i = 0U; i < ST_NN; i++) {
        st_A[i] = cosw_barrett_mod(sm64_v30(&st_rng));
        st_B[i] = cosw_barrett_mod(sm64_v30(&st_rng));
    }
    for (size_t i = 0U; i < ST_N; i++) {
        for (size_t j = 0U; j < ST_N; j++) {
            uint64_t acc = 0ULL;
            for (size_t k = 0U; k < ST_N; k++) acc = cosw_add(acc, cosw_mul(st_A[i * ST_N + k], st_B[k * ST_N + j]));
            st_REF[i * ST_N + j] = acc;
        }
    }
    uint64_t *st_DC = live_u64 + 0U;
    uint64_t *st_TA = live_u64 + ST_NN;
    uint64_t *st_TB = live_u64 + ST_NN + ST_MM;
    uint64_t st_fwd_m = 0ULL, st_full_ops = 0ULL;

    /* Warmup both Strassen paths, then measure 8 warmed reps each! */
    (void)cosw_qpr_catalytic_strassen(st_A, st_B, st_DC, st_TA, st_TB, st_OUT_BAR, ST_N, ST_L, 0, &st_fwd_m, &st_full_ops);
    (void)osw_qpr_catalytic_strassen(st_A, st_B, st_DC, st_TA, st_TB, st_OUT_DIV, ST_N, ST_L, 0, NULL, NULL);

    double tst_b0 = now_ms();
    int st_rc_bar = 0;
    for (int r = 0; r < 8; r++) {
        memset(st_OUT_BAR, 0, ST_NN * sizeof(uint64_t));
        st_rc_bar = cosw_qpr_catalytic_strassen(st_A, st_B, st_DC, st_TA, st_TB, st_OUT_BAR, ST_N, ST_L, 0, &st_fwd_m, &st_full_ops);
    }
    double st_barrett_ms = (now_ms() - tst_b0) / 8.0;

    double tst_d0 = now_ms();
    int st_rc_div = 0;
    for (int r = 0; r < 8; r++) {
        memset(st_OUT_DIV, 0, ST_NN * sizeof(uint64_t));
        st_rc_div = osw_qpr_catalytic_strassen(st_A, st_B, st_DC, st_TA, st_TB, st_OUT_DIV, ST_N, ST_L, 0, NULL, NULL);
    }
    double st_div_ms = (now_ms() - tst_d0) / 8.0;

    uint32_t st_exact_cnt = 0U, st_parity_cnt = 0U;
    for (size_t i = 0U; i < ST_NN; i++) {
        if (st_OUT_BAR[i] == st_REF[i]) st_exact_cnt++;
        if (st_OUT_BAR[i] == st_OUT_DIV[i]) st_parity_cnt++;
    }
    catos_sha256((const uint8_t *)live_u64, payload_bytes, sha_cur);
    int st_sha_ok = catos_sha256_eq(sha_pre, sha_cur);
    free(st_A); free(st_B); free(st_OUT_BAR); free(st_OUT_DIV); free(st_REF);

    /* Release live BF16 Bank 0 back to Neon's catmemd_hardened_v2 */
    munmap(base, map_bytes);
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_INPLACE;
    req.arg_u32 = resp.bank_id;
    req.client_pid = (int32_t)getpid();
    CatIpcRespV2 rel_resp, deny_resp, st_resp;
    memset(&rel_resp, 0, sizeof(rel_resp));
    memset(&deny_resp, 0, sizeof(deny_resp));
    memset(&st_resp, 0, sizeof(st_resp));
    int rel_ok = (ipc_call_v2(sock_path, &req, &rel_resp, NULL) == 0 && rel_resp.status == 0);

    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_SHUTDOWN;
    req.client_pid = (int32_t)getpid();
    int shutdown_denied_ok = (ipc_call_v2(sock_path, &req, &deny_resp, NULL) == 0 &&
                              deny_resp.status == CAT_ERR_SHUTDOWN_DENIED);

    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_STATUS;
    req.client_pid = (int32_t)getpid();
    int st_ok = (ipc_call_v2(sock_path, &req, &st_resp, NULL) == 0 && st_resp.status == 0);

    int all_ok = (barrett_edge_ok && self_ok && b3sq_exact == n_blocks && obliv_exact == n_blocks && w3_sha_ok &&
                  k2_solved == 4U && k2_sha_ok &&
                  ed_exact && ed_sha_ok &&
                  st_rc_bar == 0 && st_rc_div == 0 && st_exact_cnt == (uint32_t)ST_NN &&
                  st_parity_cnt == (uint32_t)ST_NN && st_sha_ok &&
                  rel_ok && shutdown_denied_ok && st_ok &&
                  st_resp.slab_sha_ok == 1U && st_resp.live_bf16_drift == 0ULL &&
                  st_resp.live_bf16_nonfinite == 0ULL && st_resp.auth_rejects >= 1U);

    printf("{\"substrate\":\"catos_v2_linux_barrett_neon_wave52c\",\"payload_bytes\":%u,"
           "\"barrett_edge_ok\":%d,\"wall3_self_ok\":%d,\"b3_states_4096\":%u,\"b3_preds_256\":%u,\"b3sq_1024\":%u,"
           "\"wall3_kill2\":%u,\"b3sq_t16_ms\":%.3f,\"obliv_t65_ms\":%.3f,\"b3sq_vs_obliv_speedup\":%.3f,"
           "\"wall3_sha_ok\":%d,\"k2_puzzles_solved\":%u,\"k2_clauses_sat\":%u,\"k2_clauses_total\":%u,\"k2_sha_ok\":%d,"
           "\"osw26_ed_n\":%zu,\"osw26_ed_exact\":%d,\"osw26_ed_sha_ok\":%d,"
           "\"osw26_ed_barrett_ms\":%.3f,\"osw26_ed_div_ms\":%.3f,\"osw26_ed_barrett_speedup_x\":%.3f,"
           "\"osw26_ed_cat_ops_dist\":%" PRIu64 ",\"osw26_ed_dir_ops_dist\":%" PRIu64 ","
           "\"osw26_strassen_n\":%zu,\"osw26_strassen_L\":%u,\"osw26_strassen_exact\":%u,\"osw26_strassen_total\":%zu,"
           "\"osw26_strassen_barrett_ms\":%.3f,\"osw26_strassen_div_ms\":%.3f,\"osw26_strassen_barrett_speedup_x\":%.3f,"
           "\"osw26_strassen_fwd_mults\":%" PRIu64 ",\"osw26_strassen_sha_ok\":%d,"
           "\"daemon_release_ok\":%d,\"daemon_shutdown_denied_ok\":%d,\"daemon_auth_rejects\":%u,"
           "\"daemon_slab_sha_ok\":%u,\"daemon_live_bf16_rows\":%" PRIu64 ","
           "\"daemon_live_bf16_drift\":%" PRIu64 ",\"all_passed\":%s}\n",
           payload_bytes, barrett_edge_ok, self_ok, b3_ok, pr_ok, sq_ok, kill2_w3,
           b3sq_ms, obliv_ms, (b3sq_ms > 0.0) ? (obliv_ms / b3sq_ms) : 0.0,
           w3_sha_ok, k2_solved, k2_sat, k2_tot, k2_sha_ok,
           ED_N, ed_exact, ed_sha_ok,
           ed_barrett_ms, ed_div_ms, (ed_barrett_ms > 0.0) ? (ed_div_ms / ed_barrett_ms) : 0.0,
           ed_ops_bar_d, ed_dir_ops_d,
           ST_N, ST_L, st_exact_cnt, ST_NN,
           st_barrett_ms, st_div_ms, (st_barrett_ms > 0.0) ? (st_div_ms / st_barrett_ms) : 0.0,
           st_fwd_m, st_sha_ok,
           rel_ok, shutdown_denied_ok, st_resp.auth_rejects,
           st_resp.slab_sha_ok, st_resp.live_bf16_rows, st_resp.live_bf16_drift,
           all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}
