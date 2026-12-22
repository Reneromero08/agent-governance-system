/*
 * catmemd.c - Grand Unification V25 Catalytic Memory OS Daemon (Pure C11, zero AVX, zero /dev/shm).
 *
 * Manages:
 *   1. A live disk-backed MAP_SHARED K=16 BF16 Transformer Weight Slab (4.00 MB, 2,097,152 BF16 weights)
 *      protected by Neon Wave 49A `cat_crashsafe_v2.h` via `libcatmem_v2.h`, while continuously running
 *      live concurrent BF16 matvec inference reads on every poll tick!
 *   2. AF_UNIX + SCM_RIGHTS leasing of idle live BF16 banks to catalytic-aware processes (`CAT_IPC_LEASE_INPLACE`)
 *      with an automatic SIGKILL crash watchdog: if a borrower process is killed mid-lease, `catmemd` detects
 *      the dead socket/PID (ESRCH) and automatically heals the bank back to 100% FIPS 180-4 SHA-256 exact!
 *   3. AF_UNIX + SCM_RIGHTS reclaimable disk-backed MAP_SHARED overflow arenas (`CAT_IPC_LEASE_OVERFLOW`)
 *      serving transparent `LD_PRELOAD=libcatmem_os.so` `malloc()`/`free()` hooks for unmodified legacy binaries
 *      under hard Linux cgroup caps (`MemoryMax=64M, MemorySwapMax=0`)!
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "../v24_catkernel_os_v2/libcatmem_v2.h"
#include "catmem_os_ipc.h"

/* FIPS 180-4 SHA-256 */
static const uint32_t SHA_K25[64] = {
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
        w[i] = ((uint32_t)b[4U*i]<<24) | ((uint32_t)b[4U*i+1U]<<16) |
               ((uint32_t)b[4U*i+2U]<<8) | (uint32_t)b[4U*i+3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = ror32(w[i-15U], 7U) ^ ror32(w[i-15U], 18U) ^ (w[i-15U] >> 3);
        uint32_t s1 = ror32(w[i-2U], 17U) ^ ror32(w[i-2U], 19U) ^ (w[i-2U] >> 10);
        w[i] = w[i-16U] + s0 + w[i-7U] + s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = ror32(e,6U) ^ ror32(e,11U) ^ ror32(e,25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K25[i] + w[i];
        uint32_t S0 = ror32(a,2U) ^ ror32(a,13U) ^ ror32(a,22U);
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
    uint8_t blk[64]; uint32_t bi = 0U;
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
        out[4U*k]   = (uint8_t)(st[k] >> 24); out[4U*k+1U] = (uint8_t)(st[k] >> 16);
        out[4U*k+2U]= (uint8_t)(st[k] >> 8);  out[4U*k+3U] = (uint8_t)(st[k] & 0xFFU);
    }
}

static uint64_t sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0U; memcpy(&u, &f, sizeof(u)); return (uint16_t)(u >> 16);
}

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

#define D_K_BANKS    16U
#define D_BANK_WORDS 32768U /* 256 KB x 16 = 4.00 MB live BF16 weights */
#define D_GRAPH_N    2048U
#define D_GRAPH_D    4U
#define D_MAX_OVF    64U

typedef struct {
    int      in_use;
    int32_t  client_pid;
    uint32_t lease_id;
} BankLease;

typedef struct {
    int      in_use;
    uint32_t lease_id;
    char     path[512];
} OvfLease;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <scratch_dir> <sock_path>\n", argv[0]);
        return 2;
    }
    const char *scratch_dir = argv[1];
    const char *sock_path   = argv[2];
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);
    signal(SIGPIPE, SIG_IGN);

    char slab_path[512];
    snprintf(slab_path, sizeof(slab_path), "%s/catmemd_live_bf16.slab", scratch_dir);

    uint32_t *in_ptr = NULL, *in_nbr = NULL;
    build_csr_graph(D_GRAPH_N, &in_ptr, &in_nbr);

    CatOsSlab slab;
    if (cat_os_create_disk_slab(&slab, slab_path, D_K_BANKS, D_BANK_WORDS, D_GRAPH_N, D_GRAPH_D, 0U, 4U) != 0) {
        fprintf(stderr, "catmemd: failed to create disk slab at %s\n", slab_path);
        return 3;
    }

    /* Populate live 4.00 MB (2,097,152 BF16 weights) deterministically */
    const size_t PAYLOAD_BYTES = (size_t)D_K_BANKS * (size_t)D_BANK_WORDS * sizeof(uint64_t);
    uint64_t rng = 0x2500C0DE12345678ULL;
    for (size_t i = 0U; i < (size_t)D_K_BANKS * (size_t)D_BANK_WORDS; i++) {
        uint16_t b0 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b1 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b2 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        uint16_t b3 = f32_to_bf16(((float)((int64_t)(sm64(&rng) % 2001ULL) - 1000LL)) * 0.001f);
        slab.payload_base[i] = (uint64_t)b0 | ((uint64_t)b1 << 16) | ((uint64_t)b2 << 32) | ((uint64_t)b3 << 48);
    }
    atomic_thread_fence(memory_order_seq_cst);

    uint8_t full_sha0[32];
    uint8_t bank_sha0[D_K_BANKS][32];
    sha256_buf((const uint8_t *)slab.payload_base, PAYLOAD_BYTES, full_sha0);
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        sha256_buf((const uint8_t *)cat_os_bank_cptr(&slab, b), (size_t)D_BANK_WORDS * 8U, bank_sha0[b]);
    }

    /* Reference BF16 matvec rows across all 16 banks */
    const uint32_t ROW_WORDS = 32U;
    float x_vec[128];
    for (uint32_t i = 0U; i < 128U; i++) x_vec[i] = 0.05f * (float)((int)(i % 19U) - 9);
    double ref_rows[D_K_BANKS][4];
    for (uint32_t b = 0U; b < D_K_BANKS; b++) {
        for (uint32_t r = 0U; r < 4U; r++) {
            ref_rows[b][r] = cat_os_read_bf16_row(&slab, b, in_ptr, in_nbr, r * 1024U, ROW_WORDS, x_vec, 1, NULL, NULL);
        }
    }

    /* Bind AF_UNIX listening socket */
    unlink(sock_path);
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return 4;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        fprintf(stderr, "catmemd: bind/listen failed on %s: %s\n", sock_path, strerror(errno));
        close(srv);
        return 5;
    }

    /* Signal ready to launcher */
    printf("CATMEMD_READY sock=%s pid=%d\n", sock_path, (int)getpid());
    fflush(stdout);

    BankLease leases[D_K_BANKS];
    memset(leases, 0, sizeof(leases));
    OvfLease ovfs[D_MAX_OVF];
    memset(ovfs, 0, sizeof(ovfs));

    uint32_t next_lease_id = 1U;
    uint64_t live_rows = 0ULL, live_drift = 0ULL, live_nonfinite = 0ULL, retries = 0ULL;
    uint32_t live_max_reads = 0U;
    uint32_t crash_heals = 0U, inplace_ok = 0U, overflow_ok = 0U;
    uint32_t rr_bank = 0U;

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd = srv;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 2); /* 2 ms watchdog & live BF16 serving tick */

        /* Live concurrent BF16 matvec inference pass over rotating bank (protected by cat_crashsafe_v2.h!) */
        uint32_t cb = (rr_bank++) & (D_K_BANKS - 1U);
        for (uint32_t r = 0U; r < 4U; r++) {
            double got = cat_os_read_bf16_row(&slab, cb, in_ptr, in_nbr, r * 1024U, ROW_WORDS, x_vec,
                                              0, &live_max_reads, &retries);
            live_rows++;
            if (!isfinite(got)) live_nonfinite++;
            if (got != ref_rows[cb][r]) live_drift++;
        }

        /* Automatic SIGKILL Crash Watchdog: scan active in-place leases for dead PIDs! */
        for (uint32_t b = 0U; b < D_K_BANKS; b++) {
            if (leases[b].in_use && !c22_pid_alive(leases[b].client_pid)) {
                /* Wait until header worker_pid is also confirmed dead (fail-closed) */
                int32_t hpid = atomic_load_explicit(&slab.sb->banks[b].worker_pid, memory_order_seq_cst);
                if (!c22_pid_alive(hpid)) {
                    uint64_t ops = cat_os_recover_bank(&slab, b, in_ptr, in_nbr);
                    if (ops != CAT22_RECOVER_BUSY) {
                        uint8_t cur_sha[32];
                        sha256_buf((const uint8_t *)cat_os_bank_cptr(&slab, b), (size_t)D_BANK_WORDS * 8U, cur_sha);
                        if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) {
                            crash_heals++;
                        }
                        leases[b].in_use = 0;
                        leases[b].client_pid = 0;
                    }
                }
            }
        }

        if (pr <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) continue;

        CatIpcReq req;
        if (c25_recv_msg_fd(cfd, &req, sizeof(req), NULL) != 0) {
            close(cfd);
            continue;
        }

        CatIpcResp resp;
        memset(&resp, 0, sizeof(resp));
        int send_fd = -1;

        if (req.op == CAT_IPC_LEASE_INPLACE) {
            uint32_t chosen = D_K_BANKS;
            for (uint32_t b = 0U; b < D_K_BANKS; b++) {
                if (!leases[b].in_use) { chosen = b; break; }
            }
            if (chosen < D_K_BANKS) {
                leases[chosen].in_use = 1;
                leases[chosen].client_pid = req.client_pid;
                leases[chosen].lease_id = next_lease_id++;
                resp.status = 0;
                resp.lease_id = leases[chosen].lease_id;
                resp.bank_id = chosen;
                resp.has_fd = 1U;
                resp.map_bytes = slab.map_bytes;
                resp.bank_words = D_BANK_WORDS;
                send_fd = slab.fd;
            } else {
                resp.status = -1;
            }
        } else if (req.op == CAT_IPC_RELEASE_INPLACE) {
            uint32_t b = req.arg_u32;
            if (b < D_K_BANKS && leases[b].in_use) {
                uint8_t cur_sha[32];
                sha256_buf((const uint8_t *)cat_os_bank_cptr(&slab, b), (size_t)D_BANK_WORDS * 8U, cur_sha);
                if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) {
                    leases[b].in_use = 0;
                    leases[b].client_pid = 0;
                    inplace_ok++;
                    resp.status = 0;
                } else {
                    resp.status = -2; /* Client failed to uncompute exact! */
                }
            } else {
                resp.status = -1;
            }
        } else if (req.op == CAT_IPC_LEASE_OVERFLOW) {
            uint32_t slot = D_MAX_OVF;
            for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
                if (!ovfs[i].in_use) { slot = i; break; }
            }
            if (slot < D_MAX_OVF && req.size_bytes > 0ULL) {
                uint64_t sz = (req.size_bytes + 4095ULL) & ~4095ULL;
                uint32_t lid = next_lease_id++;
                snprintf(ovfs[slot].path, sizeof(ovfs[slot].path), "%s/catmemd_ovf_%u.arena", scratch_dir, lid);
                int ofd = open(ovfs[slot].path, O_CREAT | O_RDWR | O_TRUNC, 0600);
                if (ofd >= 0 && ftruncate(ofd, (off_t)sz) == 0) {
                    ovfs[slot].in_use = 1;
                    ovfs[slot].lease_id = lid;
                    resp.status = 0;
                    resp.lease_id = lid;
                    resp.has_fd = 1U;
                    resp.map_bytes = sz;
                    send_fd = ofd;
                } else {
                    if (ofd >= 0) close(ofd);
                    unlink(ovfs[slot].path);
                    resp.status = -3;
                }
            } else {
                resp.status = -1;
            }
        } else if (req.op == CAT_IPC_RELEASE_OVERFLOW) {
            uint32_t lid = req.arg_u32;
            resp.status = -1;
            for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
                if (ovfs[i].in_use && ovfs[i].lease_id == lid) {
                    unlink(ovfs[i].path);
                    ovfs[i].in_use = 0;
                    overflow_ok++;
                    resp.status = 0;
                    break;
                }
            }
        } else if (req.op == CAT_IPC_STATUS || req.op == CAT_IPC_SHUTDOWN) {
            /* Before reporting status, heal any dead leases immediately */
            for (uint32_t b = 0U; b < D_K_BANKS; b++) {
                if (leases[b].in_use && !c22_pid_alive(leases[b].client_pid)) {
                    int32_t hpid = atomic_load_explicit(&slab.sb->banks[b].worker_pid, memory_order_seq_cst);
                    if (!c22_pid_alive(hpid)) {
                        uint64_t ops = cat_os_recover_bank(&slab, b, in_ptr, in_nbr);
                        if (ops != CAT22_RECOVER_BUSY) {
                            uint8_t cur_sha[32];
                            sha256_buf((const uint8_t *)cat_os_bank_cptr(&slab, b), (size_t)D_BANK_WORDS * 8U, cur_sha);
                            if (memcmp(cur_sha, bank_sha0[b], 32U) == 0) crash_heals++;
                            leases[b].in_use = 0;
                            leases[b].client_pid = 0;
                        }
                    }
                }
            }
            uint8_t cur_full[32];
            sha256_buf((const uint8_t *)slab.payload_base, PAYLOAD_BYTES, cur_full);
            resp.status = 0;
            resp.live_bf16_rows = live_rows;
            resp.live_bf16_drift = live_drift;
            resp.live_bf16_nonfinite = live_nonfinite;
            resp.live_bf16_max_reads = live_max_reads;
            resp.crash_heals = crash_heals;
            resp.inplace_leases_ok = inplace_ok;
            resp.overflow_leases_ok = overflow_ok;
            resp.slab_sha_ok = (memcmp(cur_full, full_sha0, 32U) == 0) ? 1U : 0U;
            if (req.op == CAT_IPC_SHUTDOWN) g_stop = 1;
        } else {
            resp.status = -4;
        }

        c25_send_msg_fd(cfd, &resp, sizeof(resp), send_fd);
        if (send_fd >= 0 && send_fd != slab.fd) close(send_fd);
        close(cfd);
    }

    for (uint32_t i = 0U; i < D_MAX_OVF; i++) {
        if (ovfs[i].in_use) unlink(ovfs[i].path);
    }
    close(srv);
    unlink(sock_path);
    cat_os_close_slab(&slab);
    unlink(slab_path);
    free(in_ptr);
    free(in_nbr);
    return 0;
}
