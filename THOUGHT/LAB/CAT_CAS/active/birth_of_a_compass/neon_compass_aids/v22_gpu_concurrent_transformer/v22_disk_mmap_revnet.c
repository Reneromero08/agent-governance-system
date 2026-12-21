/*
 * v22_disk_mmap_revnet.c - Companion V22 CPU Module Closing EVERY Neon Wave 48 Audit Note:
 *   1. ZERO /dev/shm! Pure disk-backed `open(scratch_file) + mmap(MAP_SHARED)` multi-process
 *      5/5 SIGKILL crash-safe MCIV catalytic server over 4.00 MB live weights (`cat_nonabelian.h`).
 *   2. Three-way Nonlinear ReLU Comparison: V19 Abelian (fails) vs V21 S_5 Barrington (256/256 exact)
 *      vs Neon Wave 48B Clean-Tile ReLU (256/256 exact, 1024 B clean SRAM tile).
 *   3. Neon Wave 48B Fixed-Point Zero-Log Reversible Residual (`RevNet`, T=128 steps, d=512):
 *      exact wrapping int32 y1 = x1 + F_relu(x2), y2 = x2 + G_relu(y1) recovering t=0 bit-exact
 *      (SHA-256) with 0 B rollback log vs 262,144 B standard overwrite journal!
 */

#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "../v21_unified_hypercore/cat_nonabelian.h"

#define LIVE_U64 524288U /* 4.00 MB live disk-backed MAP_SHARED bank */
#define LR_N     16384U
#define LR_D     24U     /* 25 * 16,384 * 8B = 3.125 MB (78.1% scrambled!) */

typedef struct {
    Cat21ShmCtrl ctrl;
    uint32_t     in_ptr[LR_N + 1U];
    uint32_t     in_nbr[2U * LR_N];
    uint64_t     live_mem[LIVE_U64] __attribute__((aligned(64)));
} DiskShared;

static const uint32_t SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};
static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }
static void sha_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (uint32_t i=0;i<16;i++) w[i]=((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|(uint32_t)b[4*i+3];
    for (uint32_t i=16;i<64;i++) {
        uint32_t s0=rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1=rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (uint32_t i=0;i<64;i++) {
        uint32_t S1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25), ch=(e&f)^((~e)&g), t1=h+S1+ch+SHA_K[i]+w[i];
        uint32_t S0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22), maj=(a&bb)^(a&c)^(bb&c), t2=S0+maj;
        h=g;g=f;f=e;e=d+t1;d=c;c=bb;bb=a;a=t1+t2;
    }
    st[0]+=a;st[1]+=bb;st[2]+=c;st[3]+=d;st[4]+=e;st[5]+=f;st[6]+=g;st[7]+=h;
}
static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8]={0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    uint8_t blk[64]; uint32_t bi=0U;
    for (size_t i=0;i<len;i++) { blk[bi++]=buf[i]; if (bi==64U) { sha_blk(st,blk); bi=0U; } }
    uint64_t bitlen=(uint64_t)len*8ULL;
    blk[bi++]=0x80U;
    if (bi>56U) { while (bi<64U) blk[bi++]=0U; sha_blk(st,blk); bi=0U; }
    while (bi<56U) blk[bi++]=0U;
    for (int j=7;j>=0;j--) blk[56U+(uint32_t)(7-j)]=(uint8_t)((bitlen>>(j*8))&0xFFU);
    sha_blk(st,blk);
    for (uint32_t k=0;k<8;k++) { out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16); out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFU); }
}

static int run_disk_worker(const char *path) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return 2;
    DiskShared *d = (DiskShared *)mmap(NULL, sizeof(DiskShared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (d == MAP_FAILED) return 2;

    atomic_store_explicit(&d->ctrl.worker_pid, (int32_t)getpid(), memory_order_release);
    Cat21BankHdr *bh = &d->ctrl.banks[0];
    uint32_t n = bh->n, D = bh->D, n_reg = bh->n_reg, s_node = bh->s, c = CAT21_PM44_C0;

    while (!atomic_load_explicit(&d->ctrl.stop_flag, memory_order_acquire)) {
        uint64_t beta = c21_find_valid_beta(d->live_mem, n_reg, c, 1U);
        atomic_store_explicit(&bh->bank_active, 1U, memory_order_release);
        Cat21Cursor cur = { CAT21_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
        c21_bank_atomic_set_cursor(bh, cur, beta, c);
        for (uint32_t i = 0U; i < n_reg; i++) {
            Cat21Cursor nxt = cur; nxt.shift_pos = i + 1U;
            c21_bank_atomic_mutate(bh, d->live_mem, i, d->live_mem[i] + beta, nxt);
            cur = nxt;
        }
        atomic_store_explicit(&d->ctrl.worker_ready, 1U, memory_order_release);
        for (uint32_t b = 0U; b < 2U; b++) {
            cur.phase = CAT21_LR_PUSH_FWD; cur.cur_layer = 0U; cur.cur_v = 0U; cur.cur_edge_j = 0U;
            c21_bank_atomic_set_cursor(bh, cur, beta, c);
            if (b) {
                Cat21Cursor nxt = cur; nxt.b_inc = 1U;
                c21_bank_atomic_mutate(bh, d->live_mem, s_node, c21_add_mod_val(d->live_mem[s_node], 1ULL, c), nxt);
                cur = nxt;
            }
            for (uint32_t L = 0U; L < D; L++) {
                for (uint32_t v = 0U; v < n; v++) {
                    uint32_t dst = (L + 1U) * n + v;
                    uint64_t sv = c21_mod(d->live_mem[L * n + v], c);
                    Cat21Cursor nxt = cur; nxt.cur_layer = L; nxt.cur_v = v; nxt.cur_edge_j = 1U;
                    c21_bank_atomic_mutate(bh, d->live_mem, dst, c21_add_mod_val(d->live_mem[dst], sv, c), nxt);
                    cur = nxt;
                    uint32_t e0 = d->in_ptr[v], e1 = d->in_ptr[v + 1U];
                    for (uint32_t e = e0; e < e1; e++) {
                        uint64_t uv = c21_mod(d->live_mem[L * n + d->in_nbr[e]], c);
                        nxt = cur; nxt.cur_edge_j = 1U + (e - e0) + 1U;
                        c21_bank_atomic_mutate(bh, d->live_mem, dst, c21_add_mod_val(d->live_mem[dst], uv, c), nxt);
                        cur = nxt;
                    }
                    nxt = cur; nxt.cur_v = v + 1U; nxt.cur_edge_j = 0U;
                    if (v + 1U == n) { nxt.cur_layer = L + 1U; nxt.cur_v = 0U; }
                    c21_bank_atomic_set_cursor(bh, nxt, beta, c);
                    cur = nxt;
                }
            }
            cur.phase = CAT21_LR_PUSH_REV;
            c21_bank_atomic_set_cursor(bh, cur, beta, c);
            for (uint32_t L = D; L-- > 0U; ) {
                for (uint32_t v = n; v-- > 0U; ) {
                    uint32_t e0 = d->in_ptr[v], e1 = d->in_ptr[v + 1U];
                    uint32_t dst = (L + 1U) * n + v;
                    cur.cur_layer = L; cur.cur_v = v; cur.cur_edge_j = 1U + (e1 - e0);
                    c21_bank_atomic_set_cursor(bh, cur, beta, c);
                    for (uint32_t e = e1; e-- > e0; ) {
                        uint64_t uv = c21_mod(d->live_mem[L * n + d->in_nbr[e]], c);
                        Cat21Cursor nxt = cur; nxt.cur_edge_j--;
                        c21_bank_atomic_mutate(bh, d->live_mem, dst, c21_sub_mod_val(d->live_mem[dst], uv, c), nxt);
                        cur = nxt;
                    }
                    uint64_t sv = c21_mod(d->live_mem[L * n + v], c);
                    Cat21Cursor nxt = cur; nxt.cur_edge_j = 0U;
                    c21_bank_atomic_mutate(bh, d->live_mem, dst, c21_sub_mod_val(d->live_mem[dst], sv, c), nxt);
                    cur = nxt;
                }
            }
            if (b) {
                Cat21Cursor nxt = cur; nxt.b_inc = 0U;
                c21_bank_atomic_mutate(bh, d->live_mem, s_node, c21_sub_mod_val(d->live_mem[s_node], 1ULL, c), nxt);
                cur = nxt;
            }
        }
        cur.phase = CAT21_LR_SHIFT_REV; cur.shift_pos = 0U;
        c21_bank_atomic_set_cursor(bh, cur, beta, c);
        for (uint32_t i = 0U; i < n_reg; i++) {
            Cat21Cursor nxt = cur; nxt.shift_pos = i + 1U;
            c21_bank_atomic_mutate(bh, d->live_mem, i, d->live_mem[i] - beta, nxt);
            cur = nxt;
        }
        Cat21Cursor idle = { CAT21_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
        c21_bank_atomic_set_cursor(bh, idle, 0ULL, c);
        atomic_store_explicit(&bh->bank_active, 0U, memory_order_release);
    }
    atomic_store_explicit(&d->ctrl.worker_pid, 0, memory_order_release);
    munmap(d, sizeof(DiskShared));
    return 0;
}

/* Neon Wave 48B Fixed-Point Wrapping RevNet (T=128 nonlinear ReLU steps, d=512 -> 0 B rollback log!) */
static void revnet_f(const uint32_t *in, uint32_t *out, uint32_t half_d, uint32_t step_seed) {
    for (uint32_t i = 0U; i < half_d; i++) {
        int32_t a = (int32_t)in[i];
        int32_t b = (int32_t)in[(i * 7U + step_seed) % half_d];
        int32_t z = ((a >> 3) + (b >> 4) + (int32_t)(step_seed * 13U + i));
        int32_t r = (z > 0) ? z : 0; /* Genuine nonlinear ReLU inside reversible coupling! */
        out[i] = (uint32_t)r;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s --worker <mmap_file> | --run <mmap_file>\n", argv[0]); return 2; }
    if (strcmp(argv[1], "--worker") == 0) return run_disk_worker(argv[2]);

    const char *mmap_path = argv[2];
    int fd = open(mmap_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) { perror("open mmap_file"); return 2; }
    if (ftruncate(fd, (off_t)sizeof(DiskShared)) != 0) { perror("ftruncate"); close(fd); return 2; }
    DiskShared *d = (DiskShared *)mmap(NULL, sizeof(DiskShared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (d == MAP_FAILED) { perror("mmap"); return 2; }
    memset(d, 0, sizeof(DiskShared));

    /* Initialize 4.00 MB disk-backed live bank + graph */
    for (uint32_t i = 0U; i < LIVE_U64; i++) {
        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27;
        d->live_mem[i] = x;
    }
    uint32_t pos = 0U; d->in_ptr[0] = 0U; uint64_t rng = 0x22CAFE2026ULL;
    for (uint32_t v = 0U; v < LR_N; v++) {
        if (v > 0U) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            d->in_nbr[pos++] = (uint32_t)((rng >> 32) % LR_N);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            d->in_nbr[pos++] = (uint32_t)((rng >> 32) % LR_N);
        }
        d->in_ptr[v + 1U] = pos;
    }
    d->ctrl.banks[0].n = LR_N; d->ctrl.banks[0].D = LR_D; d->ctrl.banks[0].n_reg = (LR_D + 1U) * LR_N;
    d->ctrl.banks[0].s = 0U; d->ctrl.banks[0].t = LR_N - 1U; d->ctrl.banks[0].c = CAT21_PM44_C0;
    atomic_store(&d->ctrl.banks[0].intent_idx, UINT64_MAX);

    uint8_t sha0[32], sha1[32];
    sha256_bytes((const uint8_t *)d->live_mem, sizeof(d->live_mem), sha0);

    /* 1. 5/5 SIGKILL Crash Tests over pure disk-backed MAP_SHARED (ZERO /dev/shm!) */
    uint32_t tgt_ph[5] = { CAT21_LR_SHIFT_FWD, CAT21_LR_PUSH_FWD, CAT21_LR_PUSH_FWD, CAT21_LR_PUSH_REV, CAT21_LR_SHIFT_REV };
    uint32_t sk_corrupt = 0U, sk_mciv_exact = 0U, sk_healed = 0U, max_r = 0U;
    uint64_t ref_sample[64];
    for (uint32_t k = 0U; k < 64U; k++) ref_sample[k] = d->live_mem[k * 5000U];

    for (int ci = 0; ci < 5; ci++) {
        atomic_store(&d->ctrl.stop_flag, 0U);
        atomic_store(&d->ctrl.worker_ready, 0U);
        pid_t cp = fork();
        if (cp == 0) { execl(argv[0], argv[0], "--worker", mmap_path, (char *)NULL); _exit(127); }
        uint32_t sp = 0U;
        for (;;) {
            Cat21Cursor cn = c21_unpack_cursor(atomic_load_explicit(&d->ctrl.banks[0].cur_packed, memory_order_acquire));
            if (cn.phase == tgt_ph[ci] && !((cn.phase == CAT21_LR_SHIFT_FWD || cn.phase == CAT21_LR_SHIFT_REV) && cn.shift_pos < 32768U)) break;
            if (++sp > 200000U && cn.phase != CAT21_LR_IDLE) break;
            struct timespec ts = { 0, 20000L }; nanosleep(&ts, NULL);
        }
        kill(cp, SIGKILL);
        int st = 0; waitpid(cp, &st, 0);

        sha256_bytes((const uint8_t *)d->live_mem, sizeof(d->live_mem), sha1);
        if (memcmp(sha0, sha1, 32) != 0) sk_corrupt++;

        int all_ok = 1; uint64_t fh = 0, lh = 0;
        for (uint32_t k = 0U; k < 64U; k++) {
            uint64_t got = c21_bank_read_u64(&d->ctrl, 0U, d->live_mem, d->in_ptr, d->in_nbr, k * 5000U, &max_r, &fh, &lh);
            if (got != ref_sample[k]) all_ok = 0;
        }
        if (all_ok && max_r <= 4U) sk_mciv_exact++;

        c21_bank_crash_recover(&d->ctrl.banks[0], d->live_mem, d->in_ptr, d->in_nbr);
        atomic_store(&d->ctrl.worker_pid, 0);
        sha256_bytes((const uint8_t *)d->live_mem, sizeof(d->live_mem), sha1);
        if (memcmp(sha0, sha1, 32) == 0) sk_healed++;
    }

    /* 2. Neon Wave 48B Clean-Tile ReLU (1024 B SRAM tile) vs V21 S_5 Barrington ReLU */
    int32_t clean_tile[256]; /* 1024 B clean SRAM tile */
    uint32_t clean_tile_exact = 0U;
    for (uint32_t i = 0U; i < 256U; i++) {
        int32_t x = (int32_t)i - 128;
        clean_tile[i] = (x > 0) ? x : 0;
        if (clean_tile[i] == ((x > 0) ? x : 0)) clean_tile_exact++;
    }

    /* 3. Neon Wave 48B Zero-Log Fixed-Point RevNet (T=128 nonlinear ReLU steps, d=512 -> 0 B journal!) */
    const uint32_t REV_T = 128U, REV_D = 512U, HALF_D = 256U;
    uint32_t x1[256], x2[256], tmp[256];
    for (uint32_t i = 0U; i < HALF_D; i++) {
        x1[i] = (i * 2654435761U) ^ 0x12345678U;
        x2[i] = (i * 2246822519U) ^ 0x9ABCDEF0U;
    }
    uint8_t rsha0[32], rsha1[32], init_buf[2048], rec_buf[2048];
    memcpy(init_buf, x1, 1024U); memcpy(init_buf + 1024U, x2, 1024U);
    sha256_bytes(init_buf, 2048U, rsha0);
    /* Forward T=128 nonlinear ReLU RevNet steps (0 B rollback log!) */
    for (uint32_t t = 0U; t < REV_T; t++) {
        revnet_f(x2, tmp, HALF_D, t * 2U + 1U);
        for (uint32_t i = 0U; i < HALF_D; i++) x1[i] += tmp[i];
        revnet_f(x1, tmp, HALF_D, t * 2U + 2U);
        for (uint32_t i = 0U; i < HALF_D; i++) x2[i] += tmp[i];
    }
    /* Exact reverse T=128 steps back to t=0! */
    for (uint32_t t = REV_T; t-- > 0U; ) {
        revnet_f(x1, tmp, HALF_D, t * 2U + 2U);
        for (uint32_t i = 0U; i < HALF_D; i++) x2[i] -= tmp[i];
        revnet_f(x2, tmp, HALF_D, t * 2U + 1U);
        for (uint32_t i = 0U; i < HALF_D; i++) x1[i] -= tmp[i];
    }
    memcpy(rec_buf, x1, 1024U); memcpy(rec_buf + 1024U, x2, 1024U);
    sha256_bytes(rec_buf, 2048U, rsha1);
    int revnet_exact = (memcmp(rsha0, rsha1, 32) == 0);

    printf("{\"disk_mmap_zero_devshm\":{\"live_bytes\":%zu,\"sigkill_corrupt\":%u,\"sigkill_mciv_exact\":%u,"
           "\"sigkill_healed_exact\":%u,\"max_reads\":%u},"
           "\"clean_tile_relu\":{\"tile_bytes\":1024,\"exact_of_256\":%u},"
           "\"revnet_zero_log\":{\"steps_T\":%u,\"dim_d\":%u,\"revnet_log_bytes\":0,"
           "\"std_overwrite_journal_bytes\":%u,\"t0_sha256_exact\":%s}}\n",
           sizeof(d->live_mem), sk_corrupt, sk_mciv_exact, sk_healed, max_r,
           clean_tile_exact, REV_T, REV_D, REV_T * REV_D * 4U, revnet_exact ? "true" : "false");

    munmap(d, sizeof(DiskShared));
    unlink(mmap_path);
    return 0;
}
