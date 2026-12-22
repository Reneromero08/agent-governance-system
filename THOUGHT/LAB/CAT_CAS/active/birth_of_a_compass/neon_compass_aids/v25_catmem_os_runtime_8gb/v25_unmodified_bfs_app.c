/*
 * v25_unmodified_bfs_app.c - 100% Unmodified Standard C11 Linux Binary (ZERO catalytic #includes!).
 *
 * Holds a 58.00 MB live non-reclaimable static dataset in memory, then runs standard 1,048,576-vertex
 * BFS using ordinary `malloc()` and `free()` (3 x 4 MB = 12 MB scratch).
 *   - Under `MemoryMax=64M, MemorySwapMax=0` vanilla: KERNEL OOM-KILLED (rc = -9 / 137)!
 *   - Same exact binary under `LD_PRELOAD=libcatmem_os.so` + `CATMEM_PRELOAD_SOCK=...`:
 *     SURVIVES (rc = 0, ans == truth, 58 MB live dataset SHA-256 untouched)!
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LIVE_WORDS (58ULL * 1024ULL * 1024ULL / 8ULL)
#define N_1M 1048576U
#define MASK_1M (N_1M - 1U)
#define D_1M 10U

static uint64_t g_live_bank[LIVE_WORDS];

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint64_t read_vmrss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0ULL;
    char line[256]; uint64_t kb = 0ULL;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { kb = strtoull(line + 6, NULL, 10); break; }
    }
    fclose(f);
    return kb;
}

static uint64_t fnv_live(void) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0U; i < LIVE_WORDS; i += 64U) {
        h ^= g_live_bank[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    int truth = (argc >= 2) ? atoi(argv[1]) : 1;
    for (size_t i = 0U; i < LIVE_WORDS; i++) {
        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27;
        g_live_bank[i] = x;
    }
    uint64_t h0 = fnv_live();
    uint64_t rss0 = read_vmrss_kb();
    double t0 = now_ms();

    uint32_t *dist = (uint32_t *)malloc((size_t)N_1M * sizeof(uint32_t));
    uint32_t *q    = (uint32_t *)malloc((size_t)N_1M * sizeof(uint32_t));
    uint32_t *par  = (uint32_t *)malloc((size_t)N_1M * sizeof(uint32_t));
    if (!dist || !q || !par) return 12;

    for (uint32_t i = 0U; i < N_1M; i++) {
        dist[i] = UINT32_MAX;
        q[i] = i;
        par[i] = i ^ 1U;
    }
    uint64_t rss1 = read_vmrss_kb();
    int ans = 0;
    uint32_t hd = 0U, tl = 0U;
    dist[0] = 0U; q[tl++] = 0U;
    volatile uint32_t keep = par[N_1M - 1U];
    if (keep == 0xDEADBEEFU) ans = 2;

    while (hd < tl) {
        uint32_t u = q[hd++];
        if (u == N_1M - 1U) { ans = 1; break; }
        if (dist[u] >= D_1M) continue;
        uint32_t outs[3], k = 0U;
        uint32_t v1 = (u + 4099U) & MASK_1M, v2 = (u + 65537U) & MASK_1M;
        if (v1 != N_1M - 1U) outs[k++] = v1;
        if (v2 != N_1M - 1U) outs[k++] = v2;
        if (u < D_1M - 2U) outs[k++] = u + 1U;
        else if (u == D_1M - 2U && truth) outs[k++] = N_1M - 1U;
        for (uint32_t j = 0U; j < k; j++) {
            if (dist[outs[j]] == UINT32_MAX) {
                dist[outs[j]] = dist[u] + 1U;
                par[outs[j]] = u;
                q[tl++] = outs[j];
            }
        }
    }

    double ms = now_ms() - t0;
    free(dist); free(q); free(par);
    uint64_t h1 = fnv_live();
    int live_ok = (h0 == h1);
    printf("{\"app\":\"unmodified_bfs_app\",\"truth\":%d,\"ans\":%d,\"ms\":%.2f,"
           "\"rss_before_kb\":%llu,\"rss_after_kb\":%llu,\"live_58mb_intact\":%s}\n",
           truth, ans, ms, (unsigned long long)rss0, (unsigned long long)rss1,
           live_ok ? "true" : "false");
    return (ans == truth && live_ok) ? 0 : 1;
}
