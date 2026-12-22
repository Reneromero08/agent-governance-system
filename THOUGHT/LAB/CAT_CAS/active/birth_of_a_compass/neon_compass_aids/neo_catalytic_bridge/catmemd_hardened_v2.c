/*
 * catmemd_hardened_v2.c - Wave 52C Hardened Catalytic Memory OS Daemon
 *
 * Pure portable C11 (-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Werror),
 * zero /dev/shm, zero V23 libcatmem.h dependency (built directly on Wave 50A libcatmem_crashsafe_v2.h!).
 *
 * Fixes ALL 6 security and correctness defects found in V25 catmemd.c:
 *   1. Kernel SO_PEERCRED authentication (ucred.uid + ucred.pid); untrusted req.client_pid ignored.
 *   2. Cross-PID RELEASE_INPLACE / RELEASE_OVERFLOW rejected fail-closed (-11).
 *   3. CAT_IPC_SHUTDOWN restricted to authorized owner_pid (-12).
 *   4. Overflow-safe size validation: size_bytes == 0 or > CAT_MAX_OVF_BYTES rejected (-13).
 *   5. Dead-PID reclamation for BOTH leases[] (in-place banks healed via cat_v2_crash_recover)
 *      AND ovfs[] (unlinks leaked overflow arenas when owner_pid dies -> prevents DoS).
 *   6. Direct inclusion of hardened Wave 50A libcatmem_crashsafe_v2.h (no V23 CRT tail bug).
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include "libcatmem_crashsafe_v2.h"
#include "catmem_os_ipc_v2.h"

/* FIPS 180-4 SHA-256 */
static const uint32_t SHA_K52[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};
static inline uint32_t ror32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
static void sha_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)b[4U*i] << 24) | ((uint32_t)b[4U*i + 1U] << 16) |
               ((uint32_t)b[4U*i + 2U] << 8) | (uint32_t)b[4U*i + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = ror32(w[i-15U], 7U) ^ ror32(w[i-15U], 18U) ^ (w[i-15U] >> 3);
        uint32_t s1 = ror32(w[i-2U], 17U) ^ ror32(w[i-2U], 19U) ^ (w[i-2U] >> 10);
        w[i] = w[i-16U] + s0 + w[i-7U] + s1;
    }
    uint32_t a=st[0], bb=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = ror32(e, 6U) ^ ror32(e, 11U) ^ ror32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K52[i] + w[i];
        uint32_t S0 = ror32(a, 2U) ^ ror32(a, 13U) ^ ror32(a, 22U);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void sha256_buf(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64];
    uint32_t bi = 0U;
    for (size_t i = 0U; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64U) { sha_blk(st, blk); bi = 0U; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80U;
    if (bi > 56U) { while (bi < 64U) blk[bi++] = 0U; sha_blk(st, blk); bi = 0U; }
    while (bi < 56U) blk[bi++] = 0U;
    for (int j = 7; j >= 0; j--) blk[56U + (uint32_t)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    sha_blk(st, blk);
    for (uint32_t k = 0U; k < 8U; k++) {
        out[4U*k]    = (uint8_t)(st[k] >> 24);
        out[4U*k+1U] = (uint8_t)(st[k] >> 16);
        out[4U*k+2U] = (uint8_t)(st[k] >> 8);
        out[4U*k+3U] = (uint8_t)(st[k] & 0xFFU);
    }
}

static uint64_t sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#define D_K_BANKS    16U
#define D_BANK_WORDS 32768U /* 256 KB x 16 = 4.00 MB live BF16 weights */
#define D_GRAPH_N    2048U
#define D_GRAPH_D    4U
#define D_MAX_OVF    64U

typedef struct {
    uint64_t        magic;
    uint32_t        n_banks;
    uint32_t        bank_words;
    uint32_t        graph_n;
    uint32_t        graph_D;
    uint32_t        pad[2];
    CatV2BankHeader banks[D_K_BANKS];
} CatV2Superblock;

typedef struct {
    int             in_use;
    int32_t         owner_pid;
    uint32_t        lease_id;
} BankLeaseV2;

typedef struct {
    int             in_use;
    int32_t         owner_pid;
    uint32_t        lease_id;
    char            path[512];
} OvfLeaseV2;

static void build_deg2_csr_graph(uint32_t n, uint32_t **ptr_out, uint32_t **nbr_out) {
    uint32_t *in_ptr = (uint32_t *)calloc((size_t)n + 1U, sizeof(uint32_t));
    uint32_t *in_nbr = (uint32_t *)calloc((size_t)n * 2U, sizeof(uint32_t));
    uint32_t pos = 0U;
    for (uint32_t v = 0U; v < n; v++) {
        in_ptr[v] = pos;
        if (v > 0U && v <= 6U) {
            in_nbr[pos++] = v - 1U;
            if (v >= 2U) in_nbr[pos++] = v - 2U; /* real deg_in = 2! */
        } else if (v > 6U) {
            in_nbr[pos++] = (v * 37U + 13U) % (n - 7U) + 7U;
            in_nbr[pos++] = (v * 101U + 29U) % (n - 7U) + 7U;
        }
    }
    in_ptr[n] = pos;
    *ptr_out = in_ptr;
    *nbr_out = in_nbr;
}

static size_t align4096_sz(size_t x) { return (x + 4095U) & ~(size_t)4095U; }

static double read_bf16_row_v2(
    const CatV2Superblock *sb, const uint64_t *payload_base, uint32_t bank_id,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t word_offset, uint32_t n_u64_words, const float *x_f32,
    int bypass_protect, uint32_t *max_reads_io, uint64_t *retries_io
) {
    const CatV2BankHeader *hdr = &sb->banks[bank_id];
    const uint64_t *mem = payload_base + (size_t)bank_id * (size_t)D_BANK_WORDS;
    double acc = 0.0;
    for (uint32_t i = 0U; i < n_u64_words; i++) {
        uint32_t widx = word_offset + i;
        uint64_t w = bypass_protect
                   ? c22_load_word(mem, widx)
                   : cat_v2_concurrent_read_u64(hdr, mem, in_ptr, in_nbr, widx, max_reads_io, retries_io);
        float w0 = bf16_to_f32((uint16_t)(w & 0xFFFFULL));
        float w1 = bf16_to_f32((uint16_t)((w >> 16) & 0xFFFFULL));
        float w2 = bf16_to_f32((uint16_t)((w >> 32) & 0xFFFFULL));
        float w3 = bf16_to_f32((uint16_t)((w >> 48) & 0xFFFFULL));
        uint32_t base = i * 4U;
        acc += (double)w0 * (double)x_f32[base + 0U];
        acc += (double)w1 * (double)x_f32[base + 1U];
        acc += (double)w2 * (double)x_f32[base + 2U];
        acc += (double)w3 * (double)x_f32[base + 3U];
    }
    return acc;
}

static void sweep_dead_leases(
    CatV2Superblock *sb, uint64_t *payload_base,
    BankLeaseV2 leases[D_K_BANKS], OvfLeaseV2 ovfs[D_MAX_OVF],
    const uint8_t bank_sha0[D_K_BANKS][32],
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t *crash_heals, uint32_t *ovf_reclaims
) {
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        if (leases[b].in_use && !c22_pid_alive(leases[b].owner_pid)) {
            int32_t hpid = atomic_load_explicit(&sb->banks[b].worker_pid, memory_order_seq_cst);
            if (!c22_pid_alive(hpid)) {
                uint64_t *bmem = payload_base + (size_t)b * (size_t)D_BANK_WORDS;
                uint64_t ops = cat_v2_crash_recover(&sb->banks[b], bmem, in_ptr, in_nbr);
                if (ops != CAT22_RECOVER_BUSY) {
                    uint8_t cur_sha[32];
                    sha256_buf((const uint8_t *)bmem, (size_t)D_BANK_WORDS * 8U, cur_sha);
                    if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) {
                        (*crash_heals)++;
                    }
                    leases[b].in_use = 0;
                    leases[b].owner_pid = 0;
                    leases[b].lease_id = 0U;
                }
            }
        }
    }
    for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
        if (ovfs[i].in_use && !c22_pid_alive(ovfs[i].owner_pid)) {
            unlink(ovfs[i].path);
            ovfs[i].in_use = 0;
            ovfs[i].owner_pid = 0;
            ovfs[i].lease_id = 0U;
            ovfs[i].path[0] = '\0';
            (*ovf_reclaims)++;
        }
    }
}

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <scratch_dir> <sock_path> [owner_pid]\n", argv[0]);
        return 2;
    }
    const char *scratch_dir = argv[1];
    const char *sock_path   = argv[2];
    int32_t shutdown_owner_pid = (argc >= 4) ? (int32_t)atoi(argv[3]) : (int32_t)getppid();
    uid_t daemon_uid = geteuid();

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* NO SA_RESTART so SIGTERM/SIGINT cleanly interrupt accept/recv */
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    uint32_t *in_ptr = NULL, *in_nbr = NULL;
    build_deg2_csr_graph(D_GRAPH_N, &in_ptr, &in_nbr);

    char slab_path[512];
    int sn = snprintf(slab_path, sizeof(slab_path), "%s/catmemd_v2_live_bf16.slab", scratch_dir);
    if (sn < 0 || (size_t)sn >= sizeof(slab_path)) return 3;

    const size_t hdr_bytes = align4096_sz(sizeof(CatV2Superblock));
    const size_t pay_bytes = (size_t)D_K_BANKS * (size_t)D_BANK_WORDS * sizeof(uint64_t);
    const size_t map_bytes = align4096_sz(hdr_bytes + pay_bytes);

    unlink(slab_path);
    int sfd = open(slab_path, O_CREAT | O_RDWR | O_EXCL | O_NOFOLLOW, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t)map_bytes) != 0) {
        if (sfd >= 0) close(sfd);
        return 3;
    }
    void *map_base = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (map_base == MAP_FAILED) {
        close(sfd);
        unlink(slab_path);
        return 3;
    }
    memset(map_base, 0, hdr_bytes);
    CatV2Superblock *sb = (CatV2Superblock *)map_base;
    uint64_t *payload_base = (uint64_t *)((uint8_t *)map_base + hdr_bytes);

    sb->magic = 0x43415435324F5356ULL; /* "CAT52OSV" */
    sb->n_banks = D_K_BANKS;
    sb->bank_words = D_BANK_WORDS;
    sb->graph_n = D_GRAPH_N;
    sb->graph_D = D_GRAPH_D;

    uint32_t n_reg = D_GRAPH_N * (D_GRAPH_D + 1U);
    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        CatV2BankHeader *h = &sb->banks[b];
        atomic_store_explicit(&h->seq, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->intent_idx, UINT64_MAX, memory_order_relaxed);
        atomic_store_explicit(&h->intent_old, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->cur_packed, c22_pack_cursor(idle), memory_order_relaxed);
        atomic_store_explicit(&h->prev_packed, c22_pack_cursor(idle), memory_order_relaxed);
        atomic_store_explicit(&h->param_armed, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->recover_lock, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->beta, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->prev_beta, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->c, CAT22_PM44_C0, memory_order_relaxed);
        atomic_store_explicit(&h->prev_c, CAT22_PM44_C0, memory_order_relaxed);
        atomic_store_explicit(&h->epoch, 0ULL, memory_order_relaxed);
        h->n = D_GRAPH_N;
        h->D = D_GRAPH_D;
        h->n_reg = n_reg;
        h->s = 0U;
        h->t = 4U;
        h->q_max = c22_q(CAT22_PM44_C0);
        atomic_store_explicit(&h->worker_pid, 0, memory_order_relaxed);
        atomic_store_explicit(&h->worker_ready, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->bank_active, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->stop_flag, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->jobs_completed, 0U, memory_order_relaxed);
        h->last_ans = 0U;
        atomic_store_explicit(&h->mutations_done, 0ULL, memory_order_relaxed);
    }

    uint64_t rng = 0x52C00C0DE1234567ULL;
    for (size_t i = 0U; i < (size_t)D_K_BANKS * (size_t)D_BANK_WORDS; i++) {
        uint16_t b0 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b1 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b2 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b3 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        payload_base[i] = (uint64_t)b0 | ((uint64_t)b1 << 16) | ((uint64_t)b2 << 32) | ((uint64_t)b3 << 48);
    }
    atomic_thread_fence(memory_order_seq_cst);

    uint8_t full_sha0[32];
    uint8_t bank_sha0[D_K_BANKS][32];
    sha256_buf((const uint8_t *)payload_base, pay_bytes, full_sha0);
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        sha256_buf((const uint8_t *)(payload_base + (size_t)b * (size_t)D_BANK_WORDS),
                   (size_t)D_BANK_WORDS * 8U, bank_sha0[b]);
    }

    const uint32_t ROW_WORDS = 32U;
    float x_vec[128];
    for (uint32_t i = 0U; i < 128U; i++) x_vec[i] = 0.05f * (float)((int)(i % 19U) - 9);
    double ref_rows[D_K_BANKS][4];
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        for (uint32_t r = 0U; r < 4U; r++) {
            ref_rows[b][r] = read_bf16_row_v2(
                sb, payload_base, b, in_ptr, in_nbr, r * 1024U, ROW_WORDS, x_vec, 1, NULL, NULL
            );
        }
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    /* Validate socket path length BEFORE unlink/socket creation! */
    if (strlen(sock_path) >= sizeof(addr.sun_path)) return 4;
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return 4;
    unlink(sock_path);
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    mode_t old_um = umask(0077); /* socket born 0600 atomically: no bind-to-chmod race! */
    int bind_rc = bind(srv, (struct sockaddr *)&addr, sizeof(addr));
    umask(old_um);
    if (bind_rc != 0 || listen(srv, 32) != 0) {
        close(srv);
        return 5;
    }

    printf("CATMEMD_V2_READY sock=%s pid=%d owner=%d\n", sock_path, (int)getpid(), (int)shutdown_owner_pid);
    fflush(stdout);

    BankLeaseV2 leases[D_K_BANKS];
    memset(leases, 0, sizeof(leases));
    OvfLeaseV2 ovfs[D_MAX_OVF];
    memset(ovfs, 0, sizeof(ovfs));

    uint32_t next_lease_id = 1U;
    uint64_t live_rows = 0ULL, live_drift = 0ULL, live_nonfinite = 0ULL, retries = 0ULL;
    uint32_t live_max_reads = 0U;
    uint32_t crash_heals = 0U, inplace_ok = 0U, overflow_ok = 0U;
    uint32_t ovf_reclaims = 0U, auth_rejects = 0U;
    uint32_t rr_bank = 0U;

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd = srv;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 2);

        uint32_t cb = (rr_bank++) & (D_K_BANKS - 1U);
        for (uint32_t r = 0U; r < 4U; r++) {
            double got = read_bf16_row_v2(
                sb, payload_base, cb, in_ptr, in_nbr, r * 1024U, ROW_WORDS, x_vec,
                0, &live_max_reads, &retries
            );
            live_rows++;
            if (!isfinite(got)) live_nonfinite++;
            if (got != ref_rows[cb][r]) live_drift++;
        }

        sweep_dead_leases(sb, payload_base, leases, ovfs, bank_sha0,
                          in_ptr, in_nbr, &crash_heals, &ovf_reclaims);

        if (pr <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) continue;

        /* Bounded 250ms socket timeouts so a stalled client cannot DoS the single-threaded daemon! */
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        /* Authenticate via SO_PEERCRED + UID BEFORE blocking on request payload! */
        struct ucred cred;
        socklen_t clen = sizeof(cred);
        int cred_ok = (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cred, &clen) == 0 &&
                       clen == sizeof(cred) && cred.pid > 0);
        if (!cred_ok || cred.uid != daemon_uid) {
            CatIpcRespV2 err_resp;
            memset(&err_resp, 0, sizeof(err_resp));
            err_resp.status = cred_ok ? CAT_ERR_UID_MISMATCH : CAT_ERR_PEERCRED_FAILED;
            auth_rejects++;
            c52_send_msg_fd(cfd, &err_resp, sizeof(err_resp), -1);
            close(cfd);
            continue;
        }

        CatIpcReqV2 req;
        if (c52_recv_msg_fd(cfd, &req, sizeof(req), NULL) != 0) {
            close(cfd);
            continue;
        }

        CatIpcRespV2 resp;
        memset(&resp, 0, sizeof(resp));
        int send_fd = -1;

        {
            int32_t peer_pid = (int32_t)cred.pid; /* kernel-authenticated ONLY! */

            if (req.op == CAT_IPC_LEASE_INPLACE) {
                uint32_t chosen = D_K_BANKS;
                for (uint32_t b = 0U; b < D_K_BANKS; b++) {
                    if (!leases[b].in_use) { chosen = b; break; }
                }
                if (chosen < D_K_BANKS) {
                    leases[chosen].in_use = 1;
                    leases[chosen].owner_pid = peer_pid;
                    leases[chosen].lease_id = next_lease_id++;
                    resp.status = 0;
                    resp.lease_id = leases[chosen].lease_id;
                    resp.bank_id = chosen;
                    resp.has_fd = 1U;
                    resp.map_bytes = (uint64_t)map_bytes;
                    resp.bank_words = D_BANK_WORDS;
                    send_fd = sfd;
                } else {
                    resp.status = -1;
                }
            } else if (req.op == CAT_IPC_RELEASE_INPLACE) {
                uint32_t b = req.arg_u32;
                if (b < D_K_BANKS && leases[b].in_use) {
                    if (leases[b].owner_pid != peer_pid) {
                        resp.status = CAT_ERR_PID_UNAUTHORIZED;
                        auth_rejects++;
                    } else {
                        uint8_t cur_sha[32];
                        sha256_buf((const uint8_t *)(payload_base + (size_t)b * (size_t)D_BANK_WORDS),
                                   (size_t)D_BANK_WORDS * 8U, cur_sha);
                        if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) {
                            leases[b].in_use = 0;
                            leases[b].owner_pid = 0;
                            leases[b].lease_id = 0U;
                            inplace_ok++;
                            resp.status = 0;
                        } else {
                            resp.status = -2;
                        }
                    }
                } else {
                    resp.status = -1;
                }
            } else if (req.op == CAT_IPC_LEASE_OVERFLOW) {
                if (req.size_bytes == 0ULL || req.size_bytes > CAT_MAX_OVF_BYTES ||
                    req.size_bytes > UINT64_MAX - 4095ULL) {
                    resp.status = CAT_ERR_BAD_SIZE;
                    auth_rejects++;
                } else {
                    uint32_t slot = D_MAX_OVF;
                    for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
                        if (!ovfs[i].in_use) { slot = i; break; }
                    }
                    if (slot < D_MAX_OVF) {
                        uint64_t sz = (req.size_bytes + 4095ULL) & ~4095ULL;
                        uint32_t lid = next_lease_id++;
                        int on = snprintf(ovfs[slot].path, sizeof(ovfs[slot].path),
                                          "%s/catmemd_v2_ovf_%u.arena", scratch_dir, lid);
                        int ofd = -1;
                        if (on > 0 && (size_t)on < sizeof(ovfs[slot].path)) {
                            ofd = open(ovfs[slot].path, O_CREAT | O_RDWR | O_EXCL | O_NOFOLLOW, 0600);
                        }
                        if (ofd >= 0 && ftruncate(ofd, (off_t)sz) == 0) {
                            ovfs[slot].in_use = 1;
                            ovfs[slot].owner_pid = peer_pid;
                            ovfs[slot].lease_id = lid;
                            resp.status = 0;
                            resp.lease_id = lid;
                            resp.has_fd = 1U;
                            resp.map_bytes = sz;
                            send_fd = ofd;
                        } else {
                            if (ofd >= 0) close(ofd);
                            unlink(ovfs[slot].path);
                            ovfs[slot].path[0] = '\0';
                            resp.status = -3;
                        }
                    } else {
                        resp.status = -1;
                    }
                }
            } else if (req.op == CAT_IPC_RELEASE_OVERFLOW) {
                uint32_t lid = req.arg_u32;
                resp.status = -1;
                for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
                    if (ovfs[i].in_use && ovfs[i].lease_id == lid) {
                        if (ovfs[i].owner_pid != peer_pid) {
                            resp.status = CAT_ERR_PID_UNAUTHORIZED;
                            auth_rejects++;
                        } else {
                            unlink(ovfs[i].path);
                            ovfs[i].in_use = 0;
                            ovfs[i].owner_pid = 0;
                            ovfs[i].lease_id = 0U;
                            ovfs[i].path[0] = '\0';
                            overflow_ok++;
                            resp.status = 0;
                        }
                        break;
                    }
                }
            } else if (req.op == CAT_IPC_STATUS || req.op == CAT_IPC_SHUTDOWN) {
                if (req.op == CAT_IPC_SHUTDOWN && shutdown_owner_pid > 0 && peer_pid != shutdown_owner_pid) {
                    resp.status = CAT_ERR_SHUTDOWN_DENIED;
                    auth_rejects++;
                } else {
                    sweep_dead_leases(sb, payload_base, leases, ovfs, bank_sha0,
                                      in_ptr, in_nbr, &crash_heals, &ovf_reclaims);
                    uint8_t cur_full[32];
                    sha256_buf((const uint8_t *)payload_base, pay_bytes, cur_full);
                    resp.status = 0;
                    resp.live_bf16_rows = live_rows;
                    resp.live_bf16_drift = live_drift;
                    resp.live_bf16_nonfinite = live_nonfinite;
                    resp.live_bf16_max_reads = live_max_reads;
                    resp.crash_heals = crash_heals;
                    resp.inplace_leases_ok = inplace_ok;
                    resp.overflow_leases_ok = overflow_ok;
                    resp.ovf_reclaims = ovf_reclaims;
                    resp.auth_rejects = auth_rejects;
                    resp.slab_sha_ok = (memcmp(cur_full, full_sha0, 32U) == 0) ? 1U : 0U;
                    if (req.op == CAT_IPC_SHUTDOWN) g_stop = 1;
                }
            } else {
                resp.status = -4;
            }
        }

        c52_send_msg_fd(cfd, &resp, sizeof(resp), send_fd);
        if (send_fd >= 0 && send_fd != sfd) close(send_fd);
        close(cfd);
    }

    for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
        if (ovfs[i].in_use) unlink(ovfs[i].path);
    }
    close(srv);
    unlink(sock_path);
    munmap(map_base, map_bytes);
    close(sfd);
    unlink(slab_path);
    free(in_ptr);
    free(in_nbr);
    return 0;
}
