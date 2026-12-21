/* guest.c - bare-metal dirty phase/pi tape slice (7-bit ASCII). */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

static volatile u8 dirty_tape[32] = {
    0x9e, 0x37, 0x79, 0xb9, 0x7f, 0x4a, 0x7c, 0x15,
    0xf3, 0x9c, 0x08, 0x2d, 0x48, 0x8b, 0x5a, 0x3e,
    0xd1, 0x65, 0x4c, 0xa6, 0x2f, 0x1b, 0x6e, 0xc5,
    0x83, 0x90, 0x47, 0xdd, 0x1c, 0x72, 0xbc, 0x0a
};
static u8 tape_clean[32];
static u8 sha0[32];
static u32 mhist[512];
static u32 failures;
static u32 rng_state = 0x6d2b79f5u;

static inline void outb(u16 p, u8 v) { __asm__ volatile("outb %0, %1" : : "a"(v), "Nd"(p)); }
static inline u8 inb(u16 p) { u8 v; __asm__ volatile("inb %1, %0" : "=a"(v) : "Nd"(p)); return v; }
static inline void outl(u16 p, u32 v) { __asm__ volatile("outl %0, %1" : : "a"(v), "Nd"(p)); }
static inline void rdtsc(u32 *lo, u32 *hi) { __asm__ volatile("rdtsc" : "=a"(*lo), "=d"(*hi)); }

static void serial_init(void) {
    outb(0x3f8u + 1u, 0x00u); outb(0x3f8u + 3u, 0x80u); outb(0x3f8u + 0u, 0x01u);
    outb(0x3f8u + 1u, 0x00u); outb(0x3f8u + 3u, 0x03u); outb(0x3f8u + 2u, 0xc7u);
    outb(0x3f8u + 4u, 0x0bu);
}
static void serial_putc(u8 c) {
    while ((inb(0x3fdu) & 0x20u) == 0u) { }
    outb(0x3f8u, c);
}
static void print_str(const char *s) { while (*s) serial_putc((u8)*s++); }
static void print_u32(u32 v) {
    char buf[12]; u32 i = 0u;
    if (!v) { serial_putc('0'); return; }
    while (v) { buf[i++] = (char)('0' + (v % 10u)); v /= 10u; }
    while (i) serial_putc((u8)buf[--i]);
}
static void print_hex_digit(u32 v) {
    const char *h = "0123456789abcdef";
    serial_putc((u8)h[v & 15u]);
}
static void print_hex_byte(u32 v) {
    print_hex_digit((v >> 4) & 15u); print_hex_digit(v & 15u);
}
static void print_hex32(u32 v) {
    u32 i;
    for (i = 0u; i < 8u; i++) print_hex_digit((v >> (28u - 4u * i)) & 15u);
}
static void print_digest(const u8 *d) {
    u32 i;
    for (i = 0u; i < 32u; i++) print_hex_byte((u32)d[i]);
}
static void print_gate(u32 ok) { print_str(ok ? "PASS" : "FAIL"); }

static u32 xorshift32(void) {
    u32 x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng_state = x;
    return x;
}
static u32 parity8(u32 v) {
    v ^= v >> 4; v ^= v >> 2; v ^= v >> 1;
    return v & 1u;
}
static u32 pop8(u32 v) {
    u32 c = 0u;
    while (v) { c += v & 1u; v >>= 1; }
    return c;
}
static void cyc_delta(u32 l0, u32 h0, u32 l1, u32 h1, u32 *dl, u32 *dh) {
    *dl = l1 - l0; *dh = h1 - h0 - (l1 < l0 ? 1u : 0u);
}
static void print_cycles(u32 lo, u32 hi) {
    print_str(" cycles_lo="); print_u32(lo); print_str(" cycles_hi="); print_u32(hi);
    print_str(" cycles_hex=0x"); print_hex32(lo);
}

#define ROTR(x, n) (((x) >> (n)) | ((x) << (32u - (n))))
static const u32 H0[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};
static const u32 K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};
static const u8 ABC_DIGEST[32] = {
    0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
    0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
    0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
    0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
};

static void sha_block(u32 h[8], const u8 blk[64]) {
    u32 w[64], a, b, c, d, e, f, g, hh, t1, t2, i;
    for (i = 0u; i < 16u; i++)
        w[i] = ((u32)blk[i * 4u] << 24) | ((u32)blk[i * 4u + 1u] << 16) |
               ((u32)blk[i * 4u + 2u] << 8) | (u32)blk[i * 4u + 3u];
    for (i = 16u; i < 64u; i++)
        w[i] = w[i - 16u] + (ROTR(w[i - 15u], 7u) ^ ROTR(w[i - 15u], 18u) ^ (w[i - 15u] >> 3)) +
               w[i - 7u] + (ROTR(w[i - 2u], 17u) ^ ROTR(w[i - 2u], 19u) ^ (w[i - 2u] >> 10));
    a = h[0]; b = h[1]; c = h[2]; d = h[3]; e = h[4]; f = h[5]; g = h[6]; hh = h[7];
    for (i = 0u; i < 64u; i++) {
        t1 = hh + (ROTR(e, 6u) ^ ROTR(e, 11u) ^ ROTR(e, 25u)) + ((e & f) ^ ((~e) & g)) + K[i] + w[i];
        t2 = (ROTR(a, 2u) ^ ROTR(a, 13u) ^ ROTR(a, 22u)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void sha256(const u8 *msg, u32 len, u8 out[32]) {
    u32 h[8], i, j, rem, total, bitlen;
    u8 tail[128];
    for (i = 0u; i < 8u; i++) h[i] = H0[i];
    i = 0u;
    while (len - i >= 64u) { sha_block(h, msg + i); i += 64u; }
    rem = len - i;
    for (j = 0u; j < 128u; j++) tail[j] = 0u;
    for (j = 0u; j < rem; j++) tail[j] = msg[i + j];
    tail[rem] = 0x80u;
    total = (rem + 9u <= 64u) ? 64u : 128u;
    bitlen = len * 8u;
    tail[total - 4u] = (u8)(bitlen >> 24); tail[total - 3u] = (u8)(bitlen >> 16);
    tail[total - 2u] = (u8)(bitlen >> 8); tail[total - 1u] = (u8)bitlen;
    sha_block(h, tail);
    if (total == 128u) sha_block(h, tail + 64);
    for (i = 0u; i < 8u; i++) {
        out[i * 4u] = (u8)(h[i] >> 24); out[i * 4u + 1u] = (u8)(h[i] >> 16);
        out[i * 4u + 2u] = (u8)(h[i] >> 8); out[i * 4u + 3u] = (u8)h[i];
    }
}

static u32 bytes_eq(const u8 *a, const u8 *b) {
    u32 i;
    for (i = 0u; i < 32u; i++) if (a[i] != b[i]) return 0u;
    return 1u;
}

static u32 witness_shot(u32 k, u32 trial, u32 shot, u32 *target) {
    u32 m = k - 1u, X = 1u << m;
    u32 x = shot & (X - 1u), q = shot >> m;
    u32 e0, inc_trials, ebase, qflip, sflip, E, T, P, last;
    if (k == 8u) { e0 = (trial < 41u) ? 5u : 4u; inc_trials = 21u; }
    else if (k == 6u) { e0 = (trial < 31u) ? 21u : 20u; inc_trials = 32u; }
    else { e0 = (trial < 39u) ? 90u : 89u; inc_trials = 32u; }
    ebase = (q < e0) ? 0u : 1u;
    qflip = (trial < inc_trials) ? e0 : 0u;
    sflip = qflip * X;
    E = ebase ^ ((shot == sflip) ? 1u : 0u);
    T = ((trial & 1u) ^ (q & 1u) ^ (x & 1u)) & 1u;
    P = T ^ E;
    last = (parity8(x) ^ P) & 1u;
    *target = T;
    return x | (last << m);
}

static void exp1(void) {
    u32 k, trial, shot, i, w, mask, total;
    u8 db[32], da[32];
    u32 t0l, t0h, t1l, t1h, t2l, t2h, t3l, t3h, rlo, rhi, clo, chi;
    sha256((const u8 *)dirty_tape, 32u, db);
    print_str("EXP1_BEGIN pin="); print_digest(db); print_str("\n");
    if (!bytes_eq(db, sha0)) failures++;
    for (k = 4u; k <= 8u; k += 2u) {
        u32 phase_correct = 0u, restored_shots = 0u, sha_trials = 0u;
        u32 neg_correct = 0u, neg_mismatch = 0u;
        u32 nstates = 1u << k, best = 0u, phase_bp, marginal_bp, neg_bp, phase_ok, marginal_ok;
        total = 65536u;
        for (i = 0u; i < 512u; i++) mhist[i] = 0u;
        sha256((const u8 *)dirty_tape, 32u, db);
        if (!bytes_eq(db, sha0)) failures++;
        rdtsc(&t0l, &t0h);
        for (trial = 0u; trial < 64u; trial++) {
            u32 slot = trial & 31u;
            u32 saved = (u32)(dirty_tape[slot] & 1u);
            for (shot = 0u; shot < 1024u; shot++) {
                u32 T, par;
                u32 wm = witness_shot(k, trial, shot, &T);
                u8 before = dirty_tape[slot];
                for (i = 0u; i < k; i++) dirty_tape[slot] ^= (u8)((wm >> i) & 1u);
                par = ((u32)dirty_tape[slot] & 1u) ^ saved;
                if (par == T) phase_correct++;
                for (i = k; i > 0u; i--) dirty_tape[slot] ^= (u8)((wm >> (i - 1u)) & 1u);
                if (dirty_tape[slot] == before) restored_shots++;
                mhist[(wm << 1) | T]++;
            }
            sha256((const u8 *)dirty_tape, 32u, da);
            if (bytes_eq(da, sha0)) sha_trials++;
        }
        rdtsc(&t1l, &t1h);
        cyc_delta(t0l, t0h, t1l, t1h, &rlo, &rhi);
        for (mask = 1u; mask + 1u < nstates; mask++) {
            u32 cnt = 0u, acc;
            for (w = 0u; w < nstates; w++) {
                u32 p = parity8(w & mask);
                cnt += mhist[(w << 1) | p];
            }
            acc = (cnt > total - cnt) ? cnt : total - cnt;
            if (acc > best) best = acc;
        }
        phase_bp = (phase_correct * 10000u) / total;
        marginal_bp = (best * 10000u) / total;
        phase_ok = (phase_correct * 10000u >= 5797u * total) ? 1u : 0u;
        marginal_ok = (best * 10000u <= 5035u * total) ? 1u : 0u;
        print_str("EXP1_WITNESS k="); print_u32(k);
        print_str(" phase_correct="); print_u32(phase_correct);
        print_str(" phase_bp="); print_u32(phase_bp);
        print_str(" phase_threshold_bp=5797 phase_gate="); print_gate(phase_ok);
        print_str(" marginal_correct="); print_u32(best);
        print_str(" marginal_bp="); print_u32(marginal_bp);
        print_str(" marginal_threshold_bp=5035 marginal_gate="); print_gate(marginal_ok);
        print_str("\n");
        print_str("EXP1_RESTORE k="); print_u32(k);
        print_str(" restored_shots="); print_u32(restored_shots);
        print_str("/"); print_u32(total);
        print_str(" sha_trials="); print_u32(sha_trials); print_str("/64");
        print_str(" sha_before="); print_digest(db);
        print_str(" sha_after="); print_digest(da);
        print_cycles(rlo, rhi); print_str("\n");
        if (!phase_ok || !marginal_ok || restored_shots != total || sha_trials != 64u ||
            !bytes_eq(db, sha0) || !bytes_eq(da, sha0)) failures++;
        rdtsc(&t2l, &t2h);
        for (trial = 0u; trial < 64u; trial++) {
            u32 slot = trial & 31u;
            u32 saved = (u32)(dirty_tape[slot] & 1u);
            for (shot = 0u; shot < 1024u; shot++) {
                u32 T, par;
                u32 wm = witness_shot(k, trial, shot, &T);
                for (i = 0u; i < k; i++) dirty_tape[slot] ^= (u8)((wm >> i) & 1u);
                par = ((u32)dirty_tape[slot] & 1u) ^ saved;
                if (par == T) neg_correct++;
            }
            sha256((const u8 *)dirty_tape, 32u, da);
            if (!bytes_eq(da, sha0)) neg_mismatch++;
            for (i = 0u; i < 32u; i++) dirty_tape[i] = tape_clean[i];
        }
        rdtsc(&t3l, &t3h);
        cyc_delta(t2l, t2h, t3l, t3h, &clo, &chi);
        neg_bp = (neg_correct * 10000u) / total;
        print_str("EXP1_CONTROL k="); print_u32(k);
        print_str(" neg_correct="); print_u32(neg_correct);
        print_str(" neg_bp="); print_u32(neg_bp);
        print_str(" neg_shots="); print_u32(total);
        print_str(" neg_mismatch_trials="); print_u32(neg_mismatch); print_str("/64");
        print_str(" neg_sha="); print_digest(da);
        print_cycles(clo, chi); print_str("\n");
        sha256((const u8 *)dirty_tape, 32u, db);
        if (neg_mismatch != 64u || bytes_eq(da, sha0) || !bytes_eq(db, sha0)) failures++;
    }
    sha256((const u8 *)dirty_tape, 32u, da);
    print_str("EXP1_END pin="); print_digest(da); print_str(" match=");
    print_gate(bytes_eq(da, sha0)); print_str("\n");
    if (!bytes_eq(da, sha0)) failures++;
}

struct GaugeState {
    u16 wins_a;
    u16 wins_b;
    u16 step;
    u16 repairs;
    u8 locked;
    u8 arm;
};
_Static_assert(sizeof(struct GaugeState) == 10u, "GaugeState must be 10 clean bytes");

/* Environment oracle ONLY: learner never receives true_pol. */
static u32 env_pass_fail(u32 proposed_pol, u32 true_pol, u32 perm_seed, u32 step) {
    u32 h = xorshift32() ^ (perm_seed * 2654435761u) ^ (step * 2246822519u);
    h ^= h >> 15;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    /* Aligned polarity succeeds at ~70%, wrong polarity at ~30% (noisy scalar consequence). */
    return ((h & 1023u) < ((proposed_pol == true_pol) ? 717u : 307u)) ? 1u : 0u;
}

static u32 gauge_trial_blind(u32 true_pol, u32 perm_seed) {
    struct GaugeState g = {0u, 0u, 0u, 0u, 0u, 0u};
    u32 step;
    for (step = 0u; step < 256u; step++) {
        u32 try_arm = step & 1u;
        u8 saved = dirty_tape[0] & 1u;
        u32 reward = env_pass_fail(try_arm, true_pol, perm_seed, step);
        /* Borrow dirty_tape[0] to fold 1-bit consequence phase, extract, uncompute. */
        dirty_tape[0] ^= (u8)reward;
        u32 obs = ((u32)dirty_tape[0] & 1u) ^ (u32)saved;
        dirty_tape[0] ^= (u8)reward;
        if (try_arm == 0u) g.wins_a += (u16)obs;
        else g.wins_b += (u16)obs;
        g.step++;
    }
    g.locked = 1u;
    g.arm = (g.wins_b > g.wins_a) ? 1u : 0u;
    g.repairs = (g.arm == 0u) ? g.wins_a : g.wins_b;
    return (u32)g.arm;
}

static void exp2(void) {
    u32 mode, p, i;
    u8 db[32], da[32];
    u32 l0, h0, l1, h1, dlo, dhi;
    sha256((const u8 *)dirty_tape, 32u, db);
    print_str("EXP2_BEGIN pin="); print_digest(db); print_str("\n");
    if (!bytes_eq(db, sha0)) failures++;
    for (mode = 0u; mode < 2u; mode++) {
        u32 recovered = 0u, sha_restored = 0u, netbits = 0u;
        sha256((const u8 *)dirty_tape, 32u, db);
        rng_state = 0x6d2b79f5u ^ (mode * 0x9e3779b9u);
        rdtsc(&l0, &h0);
        for (p = 0u; p < 64u; p++) {
            u32 inferred = gauge_trial_blind(mode, 788000u + p);
            if (inferred == mode) recovered++;
            sha256((const u8 *)dirty_tape, 32u, da);
            if (bytes_eq(da, sha0)) sha_restored++;
        }
        rdtsc(&l1, &h1);
        cyc_delta(l0, h0, l1, h1, &dlo, &dhi);
        for (i = 0u; i < 32u; i++) netbits += pop8((u32)(dirty_tape[i] ^ tape_clean[i]));
        sha256((const u8 *)dirty_tape, 32u, da);
        print_str(mode ? "EXP2_INVERTED" : "EXP2_ALIGNED");
        print_str(" recovered="); print_u32(recovered); print_str("/64");
        print_str(" state_clean_bytes="); print_u32((u32)sizeof(struct GaugeState));
        print_str(" state_clean_total="); print_u32(64u * (u32)sizeof(struct GaugeState)); print_str("/640");
        print_str(" net_dirty_bits="); print_u32(netbits);
        print_str(" sha_restored="); print_u32(sha_restored); print_str("/64");
        print_str(" sha_before="); print_digest(db);
        print_str(" sha_after="); print_digest(da);
        print_cycles(dlo, dhi); print_str("\n");
        if (recovered != 64u || sizeof(struct GaugeState) != 10u ||
            sha_restored != 64u || netbits != 0u || !bytes_eq(db, sha0) || !bytes_eq(da, sha0)) failures++;
    }
    sha256((const u8 *)dirty_tape, 32u, da);
    print_str("EXP2_END pin="); print_digest(da); print_str(" match=");
    print_gate(bytes_eq(da, sha0)); print_str("\n");
    if (!bytes_eq(da, sha0)) failures++;
}

void guest(void) {
    u32 i;
    u8 d[32];
    serial_init();
    sha256((const u8 *)"abc", 3u, d);
    if (!bytes_eq(d, ABC_DIGEST)) {
        print_str("SHA256_SELFTEST FAIL\n");
        outl((u16)0xf4, 1u);
        for (;;) __asm__ volatile("hlt");
    }
    print_str("SHA256_SELFTEST OK\n");
    for (i = 0u; i < 32u; i++) tape_clean[i] = dirty_tape[i];
    sha256(tape_clean, 32u, sha0);
    print_str("DIRTY_TAPE_INITIAL_SHA256 "); print_digest(sha0); print_str("\n");
    exp1();
    exp2();
    sha256((const u8 *)dirty_tape, 32u, d);
    print_str("FINAL_PIN "); print_digest(d); print_str("\n");
    if (failures == 0u && bytes_eq(d, sha0)) {
        print_str("PASS\n");
        outl((u16)0xf4, 0u);
    } else {
        print_str("FAIL\n");
        outl((u16)0xf4, 1u);
    }
    for (;;) __asm__ volatile("hlt");
}
