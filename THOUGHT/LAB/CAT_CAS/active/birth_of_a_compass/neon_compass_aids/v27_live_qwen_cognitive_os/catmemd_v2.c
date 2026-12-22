/*
 * catmemd_v2.c - Grand Unification V27 Hardened Catalytic Memory OS Daemon.
 *
 * Directly includes Neon Wave 50A `../neo_catalytic_bridge/libcatmem_crashsafe_v2.h` and closes
 * ALL 6 Neon Wave 51A security/robustness catches:
 *   1. SO_PEERCRED kernel peer PID/UID authentication (ignores untrusted req.claimed_pid).
 *   2. Owner-checked RELEASE_INPLACE, RELEASE_OVERFLOW, and UID/owner-checked SHUTDOWN (-5 EPERM).
 *   3. Strict size_bytes overflow cap (1..256 MiB) prior to page rounding (zero uint64 wrap).
 *   4. Overflow lease owner_pid tracking + automatic SIGKILL dead-client .arena file reaping.
 *   5. Direct Wave 50A `libcatmem_crashsafe_v2.h` + `cat_crashsafe_v2.h` (zero V23/V24 legacy include).
 *   6. Zero AVX/AVX2/BMI1/BMI2 (Phenom-safe `-march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2`) & zero /dev/shm.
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
#include <sys/un.h>
#include <unistd.h>

#include "../neo_catalytic_bridge/libcatmem_crashsafe_v2.h"
#include "catmem_os_v2_ipc.h"

#define D27_K_BANKS    16U
#define D27_BANK_WORDS 32768U /* 256 KiB x 16 = 4.00 MiB live BF16 slab */
#define D27_HDR_OFFSET 8192U
#define D27_GRAPH_N    2048U
#define D27_GRAPH_D    4U
#define D27_MAX_OVF    64U

typedef struct {
    CatV2BankHeader banks[D27_K_BANKS];
    _Atomic uint32_t ready_flag;
} V27SlabSuper;

_Static_assert(sizeof(V27SlabSuper) <= D27_HDR_OFFSET, "V27SlabSuper exceeds D27_HDR_OFFSET");

/* FIPS 180-4 SHA-256 */
static const uint32_t SHA_K27[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};
static inline uint32_t ror32_27(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
static void sha_blk_27(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)b[4U*i]<<24) | ((uint32_t)b[4U*i+1U]<<16) |
               ((uint32_t)b[4U*i+2U]<<8) | (uint32_t)b[4U*i+3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = ror32_27(w[i-15U], 7U) ^ ror32_27(w[i-15U], 18U) ^ (w[i-15U] >> 3);
        uint32_t s1 = ror32_27(w[i-2U], 17U) ^ ror32_27(w[i-2U], 19U) ^ (w[i-2U] >> 10);
        w[i] = w[i-16U] + s0 + w[i-7U] + s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = ror32_27(e,6U) ^ ror32_27(e,11U) ^ ror32_27(e,25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K27[i] + w[i];
        uint32_t S0 = ror32_27(a,2U) ^ ror32_27(a,13U) ^ ror32_27(a,22U);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void sha256_27(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64]; uint32_t bi = 0U;
    for (size_t i = 0U; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64U) { sha_blk_27(st, blk); bi = 0U; }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80U;
    if (bi > 56U) { while (bi < 64U) blk[bi++] = 0U; sha_blk_27(st, blk); bi = 0U; }
    while (bi < 56U) blk[bi++] = 0U;
    for (int j = 7; j >= 0; j--) blk[56U + (uint32_t)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    sha_blk_27(st, blk);
    for (uint32_t k = 0U; k < 8U; k++) {
        out[4U*k]   = (uint8_t)(st[k] >> 24); out[4U*k+1U] = (uint8_t)(st[k] >> 16);
        out[4U*k+2U]= (uint8_t)(st[k] >> 8);  out[4U*k+3U] = (uint8_t)(st[k] & 0xFFU);
    }
}

static uint64_t sm64_27(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline float bf16_to_f32_27(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static inline uint16_t f32_to_bf16_27(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void build_csr_27(uint32_t n, uint32_t **ptr_out, uint32_t **nbr_out) {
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

static double read_bf16_row_v2(
    const V27SlabSuper *sb, const uint64_t *payload_base, uint32_t bank_id,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t row_off, uint32_t row_words, const float *x_vec,
    int raw_direct, uint32_t *max_reads_out, uint64_t *retries_out
) {
    const uint64_t *bptr = payload_base + (size_t)bank_id * (size_t)D27_BANK_WORDS;
    const CatV2BankHeader *hdr = &sb->banks[bank_id];
    double acc = 0.0;
    for (uint32_t i = 0U; i < row_words; i++) {
        uint32_t widx = row_off + i;
        uint64_t w = 0ULL;
        if (raw_direct) {
            w = c22_load_word(bptr, widx);
        } else {
            uint32_t n_reads = 0U;
            uint64_t ret = 0ULL;
            w = cat_v2_concurrent_read_u64(hdr, bptr, in_ptr, in_nbr, widx, &n_reads, &ret);
            if (max_reads_out && n_reads > *max_reads_out) *max_reads_out = n_reads;
            if (retries_out) *retries_out += ret;
        }
        uint16_t b0 = (uint16_t)(w & 0xFFFFU);
        uint16_t b1 = (uint16_t)((w >> 16) & 0xFFFFU);
        uint16_t b2 = (uint16_t)((w >> 32) & 0xFFFFU);
        uint16_t b3 = (uint16_t)((w >> 48) & 0xFFFFU);
        acc += (double)bf16_to_f32_27(b0) * (double)x_vec[4U * i + 0U];
        acc += (double)bf16_to_f32_27(b1) * (double)x_vec[4U * i + 1U];
        acc += (double)bf16_to_f32_27(b2) * (double)x_vec[4U * i + 2U];
        acc += (double)bf16_to_f32_27(b3) * (double)x_vec[4U * i + 3U];
    }
    return acc;
}

typedef struct {
    int      in_use;
    int32_t  owner_pid;
    uint32_t lease_id;
} BankLeaseV2;

typedef struct {
    int      in_use;
    int32_t  owner_pid;
    uint32_t lease_id;
    char     path[512];
} OvfLeaseV2;

static volatile sig_atomic_t g_stop27 = 0;
static void on_sig27(int s) { (void)s; g_stop27 = 1; }

static void reap_dead_leases(
    V27SlabSuper *sb, uint64_t *payload_base, const uint8_t bank_sha0[D27_K_BANKS][32],
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    BankLeaseV2 leases[D27_K_BANKS], OvfLeaseV2 ovfs[D27_MAX_OVF],
    uint32_t *crash_heals, uint32_t *ovf_reaped
) {
    for (uint32_t b = 0U; b < D27_K_BANKS; b++) {
        if (leases[b].in_use && !c22_pid_alive(leases[b].owner_pid)) {
            int32_t hpid = atomic_load_explicit(&sb->banks[b].worker_pid, memory_order_seq_cst);
            if (!c22_pid_alive(hpid)) {
                uint64_t *bptr = payload_base + (size_t)b * (size_t)D27_BANK_WORDS;
                uint64_t ops = cat_v2_crash_recover(&sb->banks[b], bptr, in_ptr, in_nbr);
                if (ops != CAT22_RECOVER_BUSY) {
                    uint8_t cur_sha[32];
                    sha256_27((const uint8_t *)bptr, (size_t)D27_BANK_WORDS * 8U, cur_sha);
                    if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) (*crash_heals)++;
                    leases[b].in_use = 0;
                    leases[b].owner_pid = 0;
                }
            }
        }
    }
    for (uint32_t i = 0U; i < D27_MAX_OVF; i++) {
        if (ovfs[i].in_use && !c22_pid_alive(ovfs[i].owner_pid)) {
            unlink(ovfs[i].path);
            ovfs[i].in_use = 0;
            ovfs[i].owner_pid = 0;
            (*ovf_reaped)++;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <scratch_dir> <sock_path> [owner_pid]\n", argv[0]);
        return 2;
    }
    const char *scratch_dir = argv[1];
    const char *sock_path   = argv[2];
    int32_t shutdown_owner_pid = (argc >= 4) ? (int32_t)atoi(argv[3]) : (int32_t)getppid();
    uint32_t my_uid = (uint32_t)getuid();

    signal(SIGTERM, on_sig27);
    signal(SIGINT, on_sig27);
    signal(SIGPIPE, SIG_IGN);

    char slab_path[512];
    snprintf(slab_path, sizeof(slab_path), "%s/catmemd_v2_live_bf16.slab", scratch_dir);

    uint32_t *in_ptr = NULL, *in_nbr = NULL;
    build_csr_27(D27_GRAPH_N, &in_ptr, &in_nbr);

    const size_t PAYLOAD_BYTES = (size_t)D27_K_BANKS * (size_t)D27_BANK_WORDS * sizeof(uint64_t);
    const size_t MAP_BYTES = D27_HDR_OFFSET + PAYLOAD_BYTES;
    int sfd = open(slab_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t)MAP_BYTES) != 0) {
        if (sfd >= 0) close(sfd);
        return 3;
    }
    uint8_t *raw = (uint8_t *)mmap(NULL, MAP_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (raw == MAP_FAILED) {
        close(sfd);
        return 3;
    }

    V27SlabSuper *sb = (V27SlabSuper *)raw;
    uint64_t *payload_base = (uint64_t *)(void *)(raw + D27_HDR_OFFSET);
    memset(sb, 0, sizeof(*sb));
    for (uint32_t b = 0U; b < D27_K_BANKS; b++) {
        CatV2BankHeader *h = &sb->banks[b];
        atomic_init(&h->epoch, 0ULL);
        atomic_init(&h->seq, 0ULL);
        atomic_init(&h->cur_packed, c22_pack_cursor((CatV2Cursor){CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U}));
        atomic_init(&h->prev_packed, c22_pack_cursor((CatV2Cursor){CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U}));
        atomic_init(&h->worker_pid, 0);
        atomic_init(&h->bank_active, 0U);
        atomic_init(&h->param_armed, 0U);
        atomic_init(&h->recover_lock, 0U);
        atomic_init(&h->intent_idx, UINT64_MAX);
        atomic_init(&h->intent_old, 0ULL);
        atomic_init(&h->c, CAT22_PM44_C0);
        atomic_init(&h->prev_c, CAT22_PM44_C0);
        atomic_init(&h->beta, 0ULL);
        atomic_init(&h->prev_beta, 0ULL);
        h->n_reg = D27_BANK_WORDS;
        h->n = D27_GRAPH_N;
        h->D = D27_GRAPH_D;
        h->s = 0U;
        h->t = 4U;
        h->q_max = c22_q(CAT22_PM44_C0);
    }

    uint64_t rng = 0x2700C0DE12345678ULL;
    for (size_t i = 0U; i < (size_t)D27_K_BANKS * (size_t)D27_BANK_WORDS; i++) {
        uint16_t b0 = f32_to_bf16_27(((float)((int64_t)(sm64_27(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b1 = f32_to_bf16_27(((float)((int64_t)(sm64_27(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b2 = f32_to_bf16_27(((float)((int64_t)(sm64_27(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b3 = f32_to_bf16_27(((float)((int64_t)(sm64_27(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        payload_base[i] = (uint64_t)b0 | ((uint64_t)b1 << 16) | ((uint64_t)b2 << 32) | ((uint64_t)b3 << 48);
    }
    atomic_store_explicit(&sb->ready_flag, 1U, memory_order_seq_cst);

    uint8_t full_sha0[32];
    uint8_t bank_sha0[D27_K_BANKS][32];
    sha256_27((const uint8_t *)payload_base, PAYLOAD_BYTES, full_sha0);
    for (uint32_t b = 0U; b < D27_K_BANKS; b++) {
        sha256_27((const uint8_t *)(payload_base + (size_t)b * D27_BANK_WORDS),
                  (size_t)D27_BANK_WORDS * 8U, bank_sha0[b]);
    }

    const uint32_t ROW_WORDS = 32U;
    float x_vec[128];
    for (uint32_t i = 0U; i < 128U; i++) x_vec[i] = 0.05f * (float)((int)(i % 19U) - 9);
    double ref_rows[D27_K_BANKS][4];
    for (uint32_t b = 0U; b < D27_K_BANKS; b++) {
        for (uint32_t r = 0U; r < 4U; r++) {
            ref_rows[b][r] = read_bf16_row_v2(sb, payload_base, b, in_ptr, in_nbr,
                                              r * 1024U, ROW_WORDS, x_vec, 1, NULL, NULL);
        }
    }

    unlink(sock_path);
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return 4;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        close(srv);
        return 5;
    }

    printf("CATMEMD_V2_READY sock=%s pid=%d\n", sock_path, (int)getpid());
    fflush(stdout);

    BankLeaseV2 leases[D27_K_BANKS];
    memset(leases, 0, sizeof(leases));
    OvfLeaseV2 ovfs[D27_MAX_OVF];
    memset(ovfs, 0, sizeof(ovfs));

    uint32_t next_lease_id = 1U;
    uint64_t live_rows = 0ULL, live_drift = 0ULL, live_nonfinite = 0ULL, retries = 0ULL;
    uint32_t live_max_reads = 0U, crash_heals = 0U, ovf_reaped = 0U, eperm_rejects = 0U;
    uint32_t inplace_ok = 0U, overflow_ok = 0U, rr_bank = 0U;

    while (!g_stop27) {
        struct pollfd pfd = { srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, 2);

        uint32_t cb = (rr_bank++) & (D27_K_BANKS - 1U);
        for (uint32_t r = 0U; r < 4U; r++) {
            double got = read_bf16_row_v2(sb, payload_base, cb, in_ptr, in_nbr,
                                          r * 1024U, ROW_WORDS, x_vec, 0, &live_max_reads, &retries);
            live_rows++;
            if (!isfinite(got)) live_nonfinite++;
            if (got != ref_rows[cb][r]) live_drift++;
        }

        reap_dead_leases(sb, payload_base, bank_sha0, in_ptr, in_nbr, leases, ovfs, &crash_heals, &ovf_reaped);

        if (pr <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) continue;

        int32_t peer_pid = -1;
        uint32_t peer_uid = UINT32_MAX;
        if (c27_get_peer_cred(cfd, &peer_pid, &peer_uid) != 0 || peer_uid != my_uid) {
            close(cfd);
            continue;
        }

        CatV27IpcReq req;
        if (c27_recv_msg_fd(cfd, &req, sizeof(req), NULL) != 0) {
            close(cfd);
            continue;
        }

        CatV27IpcResp resp;
        memset(&resp, 0, sizeof(resp));
        int send_fd = -1;

        if (req.op == CAT_IPC_LEASE_INPLACE) {
            uint32_t chosen = D27_K_BANKS;
            for (uint32_t b = 0U; b < D27_K_BANKS; b++) {
                if (!leases[b].in_use) { chosen = b; break; }
            }
            if (chosen < D27_K_BANKS) {
                leases[chosen].in_use = 1;
                leases[chosen].owner_pid = peer_pid; /* Kernel-authenticated SO_PEERCRED! */
                leases[chosen].lease_id = next_lease_id++;
                resp.status = 0;
                resp.lease_id = leases[chosen].lease_id;
                resp.bank_id = chosen;
                resp.has_fd = 1U;
                resp.map_bytes = MAP_BYTES;
                resp.bank_words = D27_BANK_WORDS;
                send_fd = sfd;
            } else {
                resp.status = CAT_IPC_ERR_GENERIC;
            }
        } else if (req.op == CAT_IPC_RELEASE_INPLACE) {
            uint32_t b = req.arg_u32;
            if (b >= D27_K_BANKS || !leases[b].in_use) {
                resp.status = CAT_IPC_ERR_GENERIC;
            } else if (leases[b].owner_pid != peer_pid) {
                eperm_rejects++;
                resp.status = CAT_IPC_ERR_EPERM;
            } else {
                uint8_t cur_sha[32];
                sha256_27((const uint8_t *)(payload_base + (size_t)b * D27_BANK_WORDS),
                          (size_t)D27_BANK_WORDS * 8U, cur_sha);
                if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) {
                    leases[b].in_use = 0;
                    leases[b].owner_pid = 0;
                    inplace_ok++;
                    resp.status = 0;
                } else {
                    resp.status = CAT_IPC_ERR_DIRTY;
                }
            }
        } else if (req.op == CAT_IPC_LEASE_OVERFLOW) {
            uint32_t slot = D27_MAX_OVF;
            for (uint32_t i = 0U; i < D27_MAX_OVF; i++) {
                if (!ovfs[i].in_use) { slot = i; break; }
            }
            /* Strict overflow guard BEFORE page rounding (closes Wave 51A uint64 wrap!) */
            if (slot < D27_MAX_OVF && req.size_bytes > 0ULL && req.size_bytes <= CAT_IPC_MAX_OVF_BYTES) {
                uint64_t sz = (req.size_bytes + 4095ULL) & ~4095ULL;
                uint32_t lid = next_lease_id++;
                snprintf(ovfs[slot].path, sizeof(ovfs[slot].path), "%s/catmemd_v2_ovf_%u.arena", scratch_dir, lid);
                int ofd = open(ovfs[slot].path, O_CREAT | O_RDWR | O_TRUNC, 0600);
                if (ofd >= 0 && ftruncate(ofd, (off_t)sz) == 0) {
                    ovfs[slot].in_use = 1;
                    ovfs[slot].owner_pid = peer_pid; /* Track owner PID for SIGKILL reaping! */
                    ovfs[slot].lease_id = lid;
                    resp.status = 0;
                    resp.lease_id = lid;
                    resp.has_fd = 1U;
                    resp.map_bytes = sz;
                    send_fd = ofd;
                } else {
                    if (ofd >= 0) close(ofd);
                    unlink(ovfs[slot].path);
                    resp.status = CAT_IPC_ERR_IO;
                }
            } else {
                resp.status = CAT_IPC_ERR_GENERIC;
            }
        } else if (req.op == CAT_IPC_RELEASE_OVERFLOW) {
            uint32_t lid = req.arg_u32;
            resp.status = CAT_IPC_ERR_GENERIC;
            for (uint32_t i = 0U; i < D27_MAX_OVF; i++) {
                if (ovfs[i].in_use && ovfs[i].lease_id == lid) {
                    if (ovfs[i].owner_pid != peer_pid) {
                        eperm_rejects++;
                        resp.status = CAT_IPC_ERR_EPERM;
                    } else {
                        unlink(ovfs[i].path);
                        ovfs[i].in_use = 0;
                        ovfs[i].owner_pid = 0;
                        overflow_ok++;
                        resp.status = 0;
                    }
                    break;
                }
            }
        } else if (req.op == CAT_IPC_STATUS || req.op == CAT_IPC_SHUTDOWN) {
            if (req.op == CAT_IPC_SHUTDOWN && shutdown_owner_pid > 0 && peer_pid != shutdown_owner_pid) {
                eperm_rejects++;
                resp.status = CAT_IPC_ERR_EPERM;
            } else {
                reap_dead_leases(sb, payload_base, bank_sha0, in_ptr, in_nbr, leases, ovfs, &crash_heals, &ovf_reaped);
                uint8_t cur_full[32];
                sha256_27((const uint8_t *)payload_base, PAYLOAD_BYTES, cur_full);
                uint32_t active_ovf = 0U;
                for (uint32_t i = 0U; i < D27_MAX_OVF; i++) if (ovfs[i].in_use) active_ovf++;
                resp.status = 0;
                resp.live_bf16_rows = live_rows;
                resp.live_bf16_drift = live_drift;
                resp.live_bf16_nonfinite = live_nonfinite;
                resp.live_bf16_max_reads = live_max_reads;
                resp.crash_heals = crash_heals;
                resp.ovf_reaped = ovf_reaped;
                resp.eperm_rejects = eperm_rejects;
                resp.inplace_leases_ok = inplace_ok;
                resp.overflow_leases_ok = overflow_ok;
                resp.slab_sha_ok = (memcmp(cur_full, full_sha0, 32U) == 0) ? 1U : 0U;
                resp.active_ovf_count = active_ovf;
                if (req.op == CAT_IPC_SHUTDOWN) g_stop27 = 1;
            }
        } else {
            resp.status = CAT_IPC_ERR_BADOP;
        }

        c27_send_msg_fd(cfd, &resp, sizeof(resp), send_fd);
        if (send_fd >= 0 && send_fd != sfd) close(send_fd);
        close(cfd);
    }

    for (uint32_t i = 0U; i < D27_MAX_OVF; i++) {
        if (ovfs[i].in_use) unlink(ovfs[i].path);
    }
    close(srv);
    unlink(sock_path);
    munmap(raw, MAP_BYTES);
    close(sfd);
    unlink(slab_path);
    free(in_ptr);
    free(in_nbr);
    return 0;
}
