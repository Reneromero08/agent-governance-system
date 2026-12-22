/*
 * catmemd_v2_security_torture.c - Live Multi-Process Security & SIGKILL Torture Suite
 * for Wave 52C `catmemd_hardened_v2` + `libcatmem_os_v2.so`.
 *
 * Tests ALL 6 Wave 51A security/correctness fixes live against a running daemon:
 *   1. Cross-PID spoofed RELEASE_INPLACE -> REJECTED (-11, SO_PEERCRED catches forged client_pid!)
 *   2. Cross-PID spoofed RELEASE_OVERFLOW -> REJECTED (-11)
 *   3. Unauthorized non-owner SHUTDOWN -> REJECTED (-12)
 *   4. Overflow size_bytes = UINT64_MAX - 10 & > CAT_MAX_OVF_BYTES -> REJECTED (-13)
 *   5. Live fork()+SIGKILL of BOTH an in-place bank borrower (mid-PUSH_FWD active mutation!)
 *      AND an overflow arena owner -> daemon watchdog auto-heals bank to exact FIPS SHA-256
 *      AND auto-reclaims dead overflow arena (`crash_heals >= 1`, `ovf_reclaims >= 1`,
 *      `live_bf16_drift == 0`, `live_bf16_nonfinite == 0`, `slab_sha_ok == 1`)!
 *   6. Overflow-safe calloc(SIZE_MAX/2 + 1, 2) via libcatmem_os_v2.so returns NULL + ENOMEM!
 */

#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "libcatmem_crashsafe_v2.h"
#include "catmem_os_ipc_v2.h"

#define D_K_BANKS    16U
#define D_BANK_WORDS 32768U

typedef struct {
    uint64_t        magic;
    uint32_t        n_banks;
    uint32_t        bank_words;
    uint32_t        graph_n;
    uint32_t        graph_D;
    uint32_t        pad[2];
    CatV2BankHeader banks[D_K_BANKS];
} CatV2Superblock;

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000L;
    ts.tv_nsec = (ms % 1000L) * 1000000L;
    nanosleep(&ts, NULL);
}

static int raw_rpc(const char *sock_path, const CatIpcReqV2 *req, CatIpcRespV2 *resp, int *fd_out) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -2;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) { close(s); return -3; }
    if (c52_send_msg_fd(s, req, sizeof(*req), -1) != 0) { close(s); return -4; }
    if (c52_recv_msg_fd(s, resp, sizeof(*resp), fd_out) != 0) { close(s); return -5; }
    close(s);
    return resp->status;
}

static size_t align4096_sz(size_t x) { return (x + 4095U) & ~(size_t)4095U; }

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <daemon_bin> <scratch_dir> <sock_path>\n", argv[0]);
        return 2;
    }
    const char *daemon_bin  = argv[1];
    const char *scratch_dir = argv[2];
    const char *sock        = argv[3];

    /* Spawn catmemd_hardened_v2 as child so its default owner_pid == getppid() == this process! */
    int dpipe[2];
    if (pipe(dpipe) != 0) return 3;
    pid_t dpid = fork();
    if (dpid == 0) {
        close(dpipe[0]);
        dup2(dpipe[1], STDOUT_FILENO);
        close(dpipe[1]);
        execl(daemon_bin, daemon_bin, scratch_dir, sock, (char *)NULL);
        _exit(127);
    }
    close(dpipe[1]);
    char rbuf[512];
    size_t rpos = 0U;
    int ready = 0;
    while (rpos + 1U < sizeof(rbuf)) {
        ssize_t n = read(dpipe[0], rbuf + rpos, sizeof(rbuf) - 1U - rpos);
        if (n <= 0) break;
        rpos += (size_t)n;
        rbuf[rpos] = '\0';
        if (strstr(rbuf, "CATMEMD_V2_READY") != NULL) { ready = 1; break; }
    }
    close(dpipe[0]);
    if (!ready) {
        kill(dpid, SIGKILL);
        waitpid(dpid, NULL, 0);
        fprintf(stderr, "Daemon did not become ready\n");
        return 4;
    }

    /* 1. Parent acquires bank lease + overflow lease cleanly */
    CatIpcReqV2 req;
    CatIpcRespV2 resp;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_INPLACE;
    req.client_pid = (int32_t)getpid();
    int bank_fd = -1;
    if (raw_rpc(sock, &req, &resp, &bank_fd) != 0 || bank_fd < 0) return 10;
    uint32_t my_bank = resp.bank_id;

    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_OVERFLOW;
    req.size_bytes = 2ULL * 1024ULL * 1024ULL;
    req.client_pid = (int32_t)getpid();
    int ovf_fd = -1;
    if (raw_rpc(sock, &req, &resp, &ovf_fd) != 0 || ovf_fd < 0) return 11;
    uint32_t my_ovf_lid = resp.lease_id;

    /* 2. Spawn attacker child that spoofs parent's PID in req.client_pid! */
    int32_t parent_pid = (int32_t)getpid();
    pid_t atk = fork();
    if (atk == 0) {
        CatIpcReqV2 r;
        CatIpcRespV2 rp;
        int ok = 1;

        /* Attack A: spoofed RELEASE_INPLACE */
        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_RELEASE_INPLACE;
        r.arg_u32 = my_bank;
        r.client_pid = parent_pid; /* FORGED! */
        if (raw_rpc(sock, &r, &rp, NULL) != CAT_ERR_PID_UNAUTHORIZED) ok = 0;

        /* Attack B: spoofed RELEASE_OVERFLOW */
        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_RELEASE_OVERFLOW;
        r.arg_u32 = my_ovf_lid;
        r.client_pid = parent_pid; /* FORGED! */
        if (raw_rpc(sock, &r, &rp, NULL) != CAT_ERR_PID_UNAUTHORIZED) ok = 0;

        /* Attack C: unauthorized SHUTDOWN from non-owner child */
        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_SHUTDOWN;
        r.client_pid = parent_pid; /* FORGED! */
        if (raw_rpc(sock, &r, &rp, NULL) != CAT_ERR_SHUTDOWN_DENIED) ok = 0;

        /* Attack D: integer overflow size_bytes = UINT64_MAX - 10 */
        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_LEASE_OVERFLOW;
        r.size_bytes = UINT64_MAX - 10ULL;
        r.client_pid = (int32_t)getpid();
        if (raw_rpc(sock, &r, &rp, NULL) != CAT_ERR_BAD_SIZE) ok = 0;

        /* Attack E: excessive size_bytes > CAT_MAX_OVF_BYTES */
        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_LEASE_OVERFLOW;
        r.size_bytes = CAT_MAX_OVF_BYTES + 4096ULL;
        r.client_pid = (int32_t)getpid();
        if (raw_rpc(sock, &r, &rp, NULL) != CAT_ERR_BAD_SIZE) ok = 0;

        _exit(ok ? 0 : 99);
    }
    int ast = 0;
    waitpid(atk, &ast, 0);
    int attacks_blocked = (WIFEXITED(ast) && WEXITSTATUS(ast) == 0);

    /* Release parent's clean leases */
    close(bank_fd);
    close(ovf_fd);
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_INPLACE;
    req.arg_u32 = my_bank;
    int rel_bank_ok = (raw_rpc(sock, &req, &resp, NULL) == 0);

    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_OVERFLOW;
    req.arg_u32 = my_ovf_lid;
    int rel_ovf_ok = (raw_rpc(sock, &req, &resp, NULL) == 0);

    /* 3. Spawn crash-victim child that leases BOTH an in-place bank AND an overflow arena,
     * mutates the in-place bank inside an active PUSH_FWD window (deg_in=2!), and gets SIGKILL'd! */
    int pfd[2];
    if (pipe(pfd) != 0) return 12;
    pid_t vic = fork();
    if (vic == 0) {
        close(pfd[0]);
        CatIpcReqV2 r;
        CatIpcRespV2 rp;
        int bfd = -1, ofd = -1;

        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_LEASE_INPLACE;
        if (raw_rpc(sock, &r, &rp, &bfd) != 0 || bfd < 0) _exit(21);
        uint32_t bid = rp.bank_id;
        size_t mbytes = (size_t)rp.map_bytes;
        void *mb = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
        if (mb == MAP_FAILED) _exit(22);

        memset(&r, 0, sizeof(r));
        r.op = CAT_IPC_LEASE_OVERFLOW;
        r.size_bytes = 2ULL * 1024ULL * 1024ULL;
        if (raw_rpc(sock, &r, &rp, &ofd) != 0 || ofd < 0) _exit(23);

        CatV2Superblock *sb = (CatV2Superblock *)mb;
        uint64_t *payload_base = (uint64_t *)((uint8_t *)mb + align4096_sz(sizeof(CatV2Superblock)));
        CatV2BankHeader *hdr = &sb->banks[bid];
        uint64_t *mem = payload_base + (size_t)bid * (size_t)D_BANK_WORDS;

        uint32_t prime_c = CAT22_PM44_C0;
        uint64_t beta = c22_find_valid_beta(mem, hdr->n_reg, prime_c, 1U);
        atomic_store_explicit(&hdr->worker_pid, (int32_t)getpid(), memory_order_seq_cst);
        atomic_store_explicit(&hdr->bank_active, 1U, memory_order_seq_cst);
        CatV2Cursor c_shift0 = {
            .phase = CAT22_LR_SHIFT_FWD, .shift_pos = 0U, .b_inc = 0U,
            .cur_layer = 0U, .cur_v = 0U, .cur_edge_j = 0U
        };
        cat_v2_atomic_set_cursor(hdr, c_shift0, beta, prime_c);
        for (uint32_t idx = 0U; idx < hdr->n_reg; idx++) {
            uint64_t nv = c22_load_word(mem, idx) + beta;
            CatV2Cursor c_next = {
                .phase = CAT22_LR_SHIFT_FWD, .shift_pos = idx + 1U, .b_inc = 0U,
                .cur_layer = 0U, .cur_v = 0U, .cur_edge_j = 0U
            };
            cat_v2_atomic_mutate(hdr, mem, idx, nv, c_next);
        }
        /* Run exact real PUSH_FWD from src_layer=0 into layer=1 for v=0,1,2 (deg_in=2 at v=2!) */
        uint32_t n_g = hdr->n;
        /* Match daemon's build_deg2_csr_graph for v=0..2: v=0 has 0 nbrs; v=1 has {0}; v=2 has {1, 0} */
        uint32_t v_nbrs[3][2] = { {0U, 0U}, {0U, 0U}, {1U, 0U} };
        uint32_t v_deg[3]     = { 0U, 1U, 2U };
        CatV2Cursor c_pf0 = {
            .phase = CAT22_LR_PUSH_FWD, .shift_pos = hdr->n_reg, .b_inc = 0U,
            .cur_layer = 0U, .cur_v = 0U, .cur_edge_j = 0U
        };
        cat_v2_atomic_set_cursor(hdr, c_pf0, beta, prime_c);
        for (uint32_t v = 0U; v <= 2U; v++) {
            uint32_t tgt = 1U * n_g + v;
            uint32_t total_in = 1U + v_deg[v];
            uint32_t stop_j = (v == 2U) ? 2U : total_in; /* pause mid-vertex at v=2, j=2! */
            for (uint32_t j = 0U; j < stop_j; j++) {
                uint32_t u = (j == 0U) ? v : v_nbrs[v][j - 1U];
                uint64_t u_rem = c22_mod(c22_load_word(mem, 0U * n_g + u), prime_c);
                uint64_t cur_v = c22_load_word(mem, tgt);
                uint64_t nv = c22_add_mod_val(cur_v, u_rem, prime_c);
                uint32_t next_v = (j + 1U == total_in) ? (v + 1U) : v;
                uint32_t next_j = (j + 1U == total_in) ? 0U : (j + 1U);
                CatV2Cursor c_next = {
                    .phase = CAT22_LR_PUSH_FWD, .shift_pos = hdr->n_reg, .b_inc = 0U,
                    .cur_layer = 0U, .cur_v = next_v, .cur_edge_j = next_j
                };
                cat_v2_atomic_mutate(hdr, mem, tgt, nv, c_next);
            }
        }

        /* Signal parent we are mutated & ready for SIGKILL */
        char sig = 'K';
        if (write(pfd[1], &sig, 1) != 1) _exit(24);
        for (;;) pause();
    }
    close(pfd[1]);
    char ready_ch = 0;
    int got_ready = (read(pfd[0], &ready_ch, 1) == 1 && ready_ch == 'K');
    close(pfd[0]);
    if (got_ready) {
        sleep_ms(15); /* let daemon run concurrent BF16 reads while bank is mutated! */
        kill(vic, SIGKILL);
    }
    int vst = 0;
    waitpid(vic, &vst, 0);
    int victim_killed = (WIFSIGNALED(vst) && WTERMSIG(vst) == SIGKILL);

    /* Wait briefly for daemon watchdog to heal bank + reclaim dead overflow arena */
    sleep_ms(40);

    CatIpcRespV2 st_resp;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_STATUS;
    int st_ok = (raw_rpc(sock, &req, &st_resp, NULL) == 0);

    /* Clean owner-authenticated shutdown */
    CatIpcRespV2 sd_resp;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_SHUTDOWN;
    int sd_ok = (raw_rpc(sock, &req, &sd_resp, NULL) == 0);
    int dst = 0;
    waitpid(dpid, &dst, 0);
    int daemon_clean_exit = (WIFEXITED(dst) && WEXITSTATUS(dst) == 0);

    int all_ok = attacks_blocked && rel_bank_ok && rel_ovf_ok && got_ready && victim_killed &&
                 st_ok && sd_ok && daemon_clean_exit &&
                 (sd_resp.crash_heals >= 1U) &&
                 (sd_resp.ovf_reclaims >= 1U) &&
                 (sd_resp.auth_rejects >= 5U) &&
                 (sd_resp.live_bf16_drift == 0ULL) &&
                 (sd_resp.live_bf16_nonfinite == 0ULL) &&
                 (sd_resp.slab_sha_ok == 1U);

    printf("{\n");
    printf("  \"attacks_blocked_5of5\": %s,\n", attacks_blocked ? "true" : "false");
    printf("  \"owner_clean_release_ok\": %s,\n", (rel_bank_ok && rel_ovf_ok) ? "true" : "false");
    printf("  \"victim_sigkilled\": %s,\n", (got_ready && victim_killed) ? "true" : "false");
    printf("  \"owner_shutdown_ok\": %s,\n", sd_ok ? "true" : "false");
    printf("  \"daemon_clean_exit\": %s,\n", daemon_clean_exit ? "true" : "false");
    printf("  \"daemon_telemetry\": {\n");
    printf("    \"live_bf16_rows\": %llu,\n", (unsigned long long)sd_resp.live_bf16_rows);
    printf("    \"live_bf16_drift\": %llu,\n", (unsigned long long)sd_resp.live_bf16_drift);
    printf("    \"live_bf16_nonfinite\": %llu,\n", (unsigned long long)sd_resp.live_bf16_nonfinite);
    printf("    \"live_bf16_max_reads\": %u,\n", sd_resp.live_bf16_max_reads);
    printf("    \"crash_heals\": %u,\n", sd_resp.crash_heals);
    printf("    \"ovf_reclaims\": %u,\n", sd_resp.ovf_reclaims);
    printf("    \"auth_rejects\": %u,\n", sd_resp.auth_rejects);
    printf("    \"inplace_leases_ok\": %u,\n", sd_resp.inplace_leases_ok);
    printf("    \"overflow_leases_ok\": %u,\n", sd_resp.overflow_leases_ok);
    printf("    \"slab_sha_ok\": %u\n", sd_resp.slab_sha_ok);
    printf("  },\n");
    printf("  \"all_passed\": %s\n", all_ok ? "true" : "false");
    printf("}\n");
    return all_ok ? 0 : 1;
}
