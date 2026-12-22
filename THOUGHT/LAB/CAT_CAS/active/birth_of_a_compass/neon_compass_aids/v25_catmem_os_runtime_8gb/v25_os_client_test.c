/*
 * v25_os_client_test.c - Multi-process Catalytic Client linked dynamically against `libcatmem_os.so`.
 *
 * Tests against a live running `catmemd` daemon over AF_UNIX + SCM_RIGHTS:
 *   1. Clean in-place catalytic leasing of 2 live BF16 banks (true zero-extra-RAM borrowing,
 *      exact STCONN compute ans==1, reversible uncompute, daemon SHA-256 verification on release).
 *   2. Literal `SIGKILL` crash test across 3 separate forked client processes killed mid-lease
 *      (SHIFT_FWD, PUSH_FWD, and Neon Wave 49A armed `param_armed`!): verifies `catmemd`'s
 *      automatic watchdog detects every dead client PID and heals all 3 banks back to 100%
 *      FIPS 180-4 SHA-256 exact while `catmemd`'s live BF16 inference reader sees 0 drift!
 */

#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../v24_catkernel_os_v2/libcatmem_v2.h"
#include "catmem_os_ipc.h"

extern int catmem_client_lease_bank(const char *sock_path, uint32_t *bank_id_out, uint64_t *map_bytes_out, void **map_base_out, int *fd_out);
extern int catmem_client_release_bank(const char *sock_path, uint32_t bank_id, void *map_base, uint64_t map_bytes, int fd);
extern int catmem_client_query_status(const char *sock_path, CatIpcResp *resp_out);

static void build_csr_graph(uint32_t n, uint32_t **ptr_out, uint32_t **nbr_out) {
    uint32_t *in_ptr = (uint32_t *)calloc((size_t)n + 1U, sizeof(uint32_t));
    uint32_t *in_nbr = (uint32_t *)calloc((size_t)n * 3U, sizeof(uint32_t));
    uint32_t pos = 0U;
    for (uint32_t v = 0U; v < n; v++) {
        in_ptr[v] = pos;
        if (v > 0U && v <= 6U) {
            in_nbr[pos++] = v - 1U;
        } else if (v > 6U) {
            in_nbr[pos++] = (v * 37U + 13U) % (n - 7U) + 7U;
            in_nbr[pos++] = (v * 101U + 29U) % (n - 7U) + 7U;
        }
    }
    in_ptr[n] = pos;
    *ptr_out = in_ptr;
    *nbr_out = in_nbr;
}

static void attach_slab_from_map(CatOsSlab *slab, void *map_base, uint64_t map_bytes, int fd) {
    memset(slab, 0, sizeof(*slab));
    slab->fd = fd;
    slab->map_bytes = (size_t)map_bytes;
    slab->map_base = map_base;
    slab->sb = (CatOsSuperblock *)map_base;
    slab->payload_base = (uint64_t *)((uint8_t *)map_base + c24_align4096(sizeof(CatOsSuperblock)));
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <sock_path>\n", argv[0]); return 2; }
    const char *sock = argv[1];

    uint32_t *in_ptr = NULL, *in_nbr = NULL;
    build_csr_graph(2048U, &in_ptr, &in_nbr);

    /* 1. Two clean in-place leases over AF_UNIX + SCM_RIGHTS */
    int clean_ok = 0;
    for (int rep = 0; rep < 2; rep++) {
        uint32_t bid = 0U; uint64_t mbytes = 0ULL; void *mbase = NULL; int fd = -1;
        if (catmem_client_lease_bank(sock, &bid, &mbytes, &mbase, &fd) != 0) return 3;
        CatOsSlab slab;
        attach_slab_from_map(&slab, mbase, mbytes, fd);
        uint32_t ans = 0U;
        cat_os_borrow_bank_job(&slab, bid, in_ptr, in_nbr, CAT22_PM44_C0, CAT24_FAULT_NONE, &ans);
        int rel_rc = catmem_client_release_bank(sock, bid, mbase, mbytes, fd);
        if (ans == 1U && rel_rc == 0) clean_ok++;
    }

    /* 2. Three forked clients literally SIGKILL'd mid-lease across SHIFT_FWD, PUSH_FWD, and PARAM_ARMED! */
    const uint32_t faults[3] = { CAT24_FAULT_SHIFT_FWD, CAT24_FAULT_PUSH_FWD, CAT24_FAULT_PARAM };
    int sigkills_injected = 0;
    for (int fi = 0; fi < 3; fi++) {
        /* Parent gets a bank lease inside child so client_pid == child pid! */
        int pfd[2];
        if (pipe(pfd) != 0) return 4;
        pid_t pid = fork();
        if (pid < 0) return 5;
        if (pid == 0) {
            close(pfd[0]);
            uint32_t bid = 0U; uint64_t mbytes = 0ULL; void *mbase = NULL; int fd = -1;
            if (catmem_client_lease_bank(sock, &bid, &mbytes, &mbase, &fd) != 0) _exit(11);
            CatOsSlab slab;
            attach_slab_from_map(&slab, mbase, mbytes, fd);
            atomic_store_explicit(&slab.sb->banks[bid].worker_ready, 0U, memory_order_seq_cst);
            /* Tell parent which bank_id we hold so parent waits for worker_ready==2 */
            if (write(pfd[1], &bid, sizeof(bid)) != (ssize_t)sizeof(bid)) _exit(12);
            close(pfd[1]);
            uint32_t ans = 0U;
            cat_os_borrow_bank_job(&slab, bid, in_ptr, in_nbr, CAT22_PM44_C0, faults[fi], &ans);
            _exit(0);
        }
        close(pfd[1]);
        uint32_t child_bid = 0U;
        if (read(pfd[0], &child_bid, sizeof(child_bid)) != (ssize_t)sizeof(child_bid)) return 6;
        close(pfd[0]);

        /* Give child time to reach armed crash state inside cat_os_borrow_bank_job, then literal SIGKILL! */
        struct timespec ts40 = { 0, 40000000L };
        nanosleep(&ts40, NULL);
        kill(pid, SIGKILL);
        int st = 0;
        waitpid(pid, &st, 0);
        if (WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL) sigkills_injected++;
        /* Let catmemd watchdog tick (2ms poll) detect ESRCH and heal the bank automatically! */
        struct timespec ts30 = { 0, 30000000L };
        nanosleep(&ts30, NULL);
    }

    CatIpcResp st_resp;
    if (catmem_client_query_status(sock, &st_resp) != 0) return 7;

    int ok = (clean_ok == 2 && sigkills_injected == 3 &&
              st_resp.live_bf16_rows > 0ULL &&
              st_resp.live_bf16_drift == 0ULL &&
              st_resp.live_bf16_nonfinite == 0ULL &&
              st_resp.live_bf16_max_reads <= 4U &&
              st_resp.crash_heals >= 3U &&
              st_resp.inplace_leases_ok >= 2U &&
              st_resp.slab_sha_ok == 1U);

    printf("{\"clean_inplace_leases\":%d,\"sigkills_injected\":%d,"
           "\"daemon_crash_heals\":%u,\"daemon_live_bf16_rows\":%llu,"
           "\"daemon_live_bf16_drift\":%llu,\"daemon_live_bf16_nonfinite\":%llu,"
           "\"daemon_max_reads\":%u,\"daemon_slab_sha_ok\":%s,\"all_passed\":%s}\n",
           clean_ok, sigkills_injected, st_resp.crash_heals,
           (unsigned long long)st_resp.live_bf16_rows,
           (unsigned long long)st_resp.live_bf16_drift,
           (unsigned long long)st_resp.live_bf16_nonfinite,
           st_resp.live_bf16_max_reads,
           st_resp.slab_sha_ok ? "true" : "false",
           ok ? "true" : "false");

    free(in_ptr);
    free(in_nbr);
    return ok ? 0 : 1;
}
