/*
 * ryzen_substrate_lab.c - Real Physical Silicon Substrate Lab (Learn.md Priorities 7 & 12)
 *
 * Tests the EXACT Learn.md Priority 7 & 12 question on AMD Ryzen 9 5900X (two 6-core CCDs):
 *   "Same formal computation, different physical substrate conditions:
 *    measure whether cache hierarchy / MESI coherence / Infinity Fabric cross-CCD physics
 *    produces measurable timing signatures while verifying that the formal mathematical output
 *    and bit-exact catalytic XOR tape restoration remain 100% invariant!"
 *
 * 5 Controlled Physical Substrate Arms (30 interleaved randomized rounds to cancel boost/thermal drift):
 *   Arm 0: same_core_smt_0_12          (pinned cpu0 & cpu12: shared L1d/L2, padded 64B)
 *   Arm 1: same_ccd_padded_0_1         (pinned cpu0 & cpu1:  shared L3 CCD0, padded 64B)
 *   Arm 2: same_ccd_false_share_0_1    (pinned cpu0 & cpu1:  SAME 64B cache line -> intra-CCD MESI!)
 *   Arm 3: cross_ccd_false_share_0_6   (pinned cpu0 & cpu6:  SAME 64B cache line -> CCD0<->CCD1 Infinity Fabric!)
 *   Arm 4: cross_ccd_atomic_lock_0_6   (pinned cpu0 & cpu6:  hardware LOCK XOR across CCDs!)
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_ARMS       5
#define N_ROUNDS     30
#define N_ITERS      200000U
#define TAPE_WORDS   64U

static inline uint64_t rdtscp_ordered(void) {
    uint32_t lo, hi, aux;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t lcg64(uint64_t s) {
    return s * 6364136223846793005ULL + 1442695040888963407ULL;
}

typedef struct {
    volatile uint64_t *slot_a;
    volatile uint64_t *slot_b;
    int cpu_id;
    int use_atomic;
    int worker_id;
    pthread_barrier_t *bar;
    uint64_t cycles;
    uint64_t checksum;
} WorkerArg;

static void pin_to_cpu(int cpu_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

/*
 * Exact catalytic XOR workload:
 *   Each worker borrows its assigned occupied 64-bit tape word, applies N_ITERS reversible XOR
 *   updates while reading a deterministic accumulator checksum, and uncomputes EVERY XOR step
 *   in reverse so the occupied word returns 100% bit-exact to its starting value!
 */
static void *worker_fn(void *arg_p) {
    WorkerArg *w = (WorkerArg *)arg_p;
    pin_to_cpu(w->cpu_id);
    volatile uint64_t *cell = (w->worker_id == 0) ? w->slot_a : w->slot_b;
    uint64_t init_val = *cell;
    uint64_t acc = 0ULL;

    pthread_barrier_wait(w->bar);
    uint64_t t0 = rdtscp_ordered();

    uint64_t mask = (w->worker_id == 0) ? 0xA5A55A5A3C3CC3C3ULL : 0x5A5AA5A5C3C33C3CULL;
    for (uint32_t i = 0U; i < N_ITERS; i++) {
        uint64_t delta = mask ^ (uint64_t)i;
        if (w->use_atomic) {
            uint64_t v = __sync_xor_and_fetch(cell, delta);
            acc ^= (v ^ init_val);
            (void)__sync_xor_and_fetch(cell, delta);
        } else {
            uint64_t v = *cell ^ delta;
            *cell = v;
            acc ^= (v ^ init_val);
            *cell = v ^ delta;
        }
    }

    uint64_t t1 = rdtscp_ordered();
    pthread_barrier_wait(w->bar);
    w->cycles = t1 - t0;
    w->checksum = acc;
    return NULL;
}

typedef struct {
    volatile uint64_t words[TAPE_WORDS] __attribute__((aligned(64)));
} AlignedTape;

static AlignedTape g_tape;

int main(void) {
    const char *arm_names[N_ARMS] = {
        "same_core_smt_0_12",
        "same_ccd_padded_0_1",
        "same_ccd_false_share_0_1",
        "cross_ccd_false_share_0_6",
        "cross_ccd_atomic_lock_0_6"
    };
    const int arm_cpu0[N_ARMS]   = { 0, 0, 0, 0, 0 };
    const int arm_cpu1[N_ARMS]   = { 12, 1, 1, 6, 6 };
    const int arm_offset[N_ARMS] = { 8, 8, 1, 1, 1 }; /* 8*8B=64B padded vs 1*8B=8B SAME 64B cache line! */
    const int arm_atomic[N_ARMS] = { 0, 0, 0, 0, 1 };

    uint64_t cycles[N_ARMS][N_ROUNDS];
    uint64_t ref_cs0 = 0ULL, ref_cs1 = 0ULL;
    int ref_set = 0;
    int all_restored = 1;
    int all_outputs_identical = 1;

    /* Initialize occupied dirty tape */
    uint64_t snap[TAPE_WORDS];
    uint64_t s = 0x51A7F00DCAFEBABEULL;
    for (uint32_t i = 0U; i < TAPE_WORDS; i++) {
        s = lcg64(s);
        g_tape.words[i] = s;
        snap[i] = s;
    }

    /* Warmup */
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, 2);

    uint32_t rng = 0x12345678U;
    for (int r = 0; r < N_ROUNDS; r++) {
        /* Fisher-Yates shuffle arm order every round to cancel boost/thermal drift! */
        int order[N_ARMS] = { 0, 1, 2, 3, 4 };
        for (int i = N_ARMS - 1; i > 0; i--) {
            rng = rng * 1664525U + 1013904223U;
            int j = (int)(rng % (uint32_t)(i + 1));
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        for (int k = 0; k < N_ARMS; k++) {
            int a = order[k];
            WorkerArg w0 = { &g_tape.words[0], &g_tape.words[arm_offset[a]], arm_cpu0[a], arm_atomic[a], 0, &bar, 0, 0 };
            WorkerArg w1 = { &g_tape.words[0], &g_tape.words[arm_offset[a]], arm_cpu1[a], arm_atomic[a], 1, &bar, 0, 0 };
            pthread_t t0, t1;
            pthread_create(&t0, NULL, worker_fn, &w0);
            pthread_create(&t1, NULL, worker_fn, &w1);
            pthread_join(t0, NULL);
            pthread_join(t1, NULL);

            cycles[a][r] = (w0.cycles > w1.cycles) ? w0.cycles : w1.cycles;
            if (!ref_set) { ref_cs0 = w0.checksum; ref_cs1 = w1.checksum; ref_set = 1; }
            else if (w0.checksum != ref_cs0 || w1.checksum != ref_cs1) all_outputs_identical = 0;

            for (uint32_t wi = 0U; wi < TAPE_WORDS; wi++) {
                if (g_tape.words[wi] != snap[wi]) all_restored = 0;
            }
        }
    }
    pthread_barrier_destroy(&bar);

    printf("{\"n_arms\":%d,\"n_rounds\":%d,\"iters_per_round\":%u", N_ARMS, N_ROUNDS, N_ITERS);
    printf(",\"all_tapes_restored_exact\":%s", all_restored ? "true" : "false");
    printf(",\"all_formal_outputs_identical\":%s", all_outputs_identical ? "true" : "false");
    printf(",\"ref_checksum_hex\":\"%016llx%016llx\",\"arms\":[",
           (unsigned long long)ref_cs0, (unsigned long long)ref_cs1);
    for (int a = 0; a < N_ARMS; a++) {
        if (a) printf(",");
        printf("{\"name\":\"%s\",\"cpu0\":%d,\"cpu1\":%d,\"offset_bytes\":%d,\"atomic\":%s,\"cycles\":[",
               arm_names[a], arm_cpu0[a], arm_cpu1[a], arm_offset[a] * 8, arm_atomic[a] ? "true" : "false");
        for (int r = 0; r < N_ROUNDS; r++) {
            if (r) printf(",");
            printf("%llu", (unsigned long long)cycles[a][r]);
        }
        printf("]}");
    }
    printf("]}\n");
    return (all_restored && all_outputs_identical) ? 0 : 1;
}
