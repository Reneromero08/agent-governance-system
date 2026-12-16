#include <stdint.h>
#include "wave37_primon267_pkt.h"

#define MULTIBOOT_MAGIC 0x1BADB002u
#define MULTIBOOT_FLAGS 0x00000003u
#define MULTIBOOT_CHECKSUM (0u - (MULTIBOOT_MAGIC + MULTIBOOT_FLAGS))

static const uint32_t multiboot_header[3]
    __attribute__((section(".multiboot"), used, aligned(4))) = {
        MULTIBOOT_MAGIC, MULTIBOOT_FLAGS, MULTIBOOT_CHECKSUM
    };

__asm__(
    ".section .text\n"
    ".global _start\n"
    ".type _start, @function\n"
    "_start:\n"
    "  cli\n"
    "  movl $stack_top, %esp\n"
    "  xorl %ebp, %ebp\n"
    "  call kernel_main\n"
    "1:\n"
    "  hlt\n"
    "  jmp 1b\n"
    ".size _start, . - _start\n"
);

#define TAPE_ADDR 0x04000000u
#define TAPE_WORDS 16384u
#define TAPE_SEED 0x37267A01u
#define BORROW_WORDS (2u * (uint32_t)PKT_NSITES + 4u * (uint32_t)PKT_NPROJ)

static volatile uint32_t *const tape = (volatile uint32_t *)TAPE_ADDR;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} u128;

static inline uint8_t inb(uint16_t port) {
    uint8_t value;
    __asm__ volatile("inb %1, %0" : "=a"(value) : "Nd"(port));
    return value;
}

static inline void outb(uint16_t port, uint8_t value) {
    __asm__ volatile("outb %0, %1" : : "a"(value), "Nd"(port));
}

static inline void outw(uint16_t port, uint16_t value) {
    __asm__ volatile("outw %0, %1" : : "a"(value), "Nd"(port));
}

static void serial_init(void) {
    outb(0x3F8u + 1u, 0x00u);
    outb(0x3F8u + 3u, 0x80u);
    outb(0x3F8u + 0u, 0x01u);
    outb(0x3F8u + 1u, 0x00u);
    outb(0x3F8u + 3u, 0x03u);
    outb(0x3F8u + 2u, 0xC7u);
    outb(0x3F8u + 4u, 0x0Bu);
}

static void serial_putc(char c) {
    while ((inb(0x3F8u + 5u) & 0x20u) == 0u) {
        /* wait for transmit holding register empty */
    }
    outb(0x3F8u, (uint8_t)c);
}

static void serial_puts(const char *s) {
    while (*s != '\0') {
        serial_putc(*s);
        ++s;
    }
}

static void u64_div10(uint64_t value, uint64_t *quotient, uint32_t *remainder) {
    uint32_t hi = (uint32_t)(value >> 32);
    uint32_t lo = (uint32_t)(value & 0xFFFFFFFFULL);
    uint32_t hi_q = hi / 10u;
    uint32_t hi_r = hi % 10u;
    uint32_t lo_hi = lo >> 16;
    uint32_t lo_lo = lo & 0xFFFFu;
    uint32_t comb1 = hi_r * 65536u + lo_hi;
    uint32_t q1 = comb1 / 10u;
    uint32_t r1 = comb1 % 10u;
    uint32_t comb2 = r1 * 65536u + lo_lo;
    uint32_t q2 = comb2 / 10u;
    uint32_t r2 = comb2 % 10u;
    *quotient = ((uint64_t)hi_q << 32) | ((uint64_t)q1 << 16) | (uint64_t)q2;
    *remainder = r2;
}

static void serial_put_u64_dec(uint64_t value) {
    char buf[24];
    uint32_t n = 0u;
    if (value == 0ULL) {
        serial_putc('0');
        return;
    }
    while (value != 0ULL) {
        uint64_t q;
        uint32_t r;
        u64_div10(value, &q, &r);
        buf[n] = (char)('0' + r);
        ++n;
        value = q;
    }
    while (n > 0u) {
        --n;
        serial_putc(buf[n]);
    }
}

static void serial_put_i64(int64_t value) {
    uint64_t mag;
    if (value < 0) {
        serial_putc('-');
        mag = (uint64_t)(-(value + 1)) + 1ULL;
    } else {
        mag = (uint64_t)value;
    }
    serial_put_u64_dec(mag);
}

static void serial_put_u64_hex(uint64_t value) {
    static const char hexdigits[] = "0123456789abcdef";
    int i;
    for (i = 15; i >= 0; --i) {
        uint32_t nib = (uint32_t)((value >> (unsigned int)(i * 4)) & 0xFULL);
        serial_putc(hexdigits[nib]);
    }
}

static uint64_t mul_u32(uint32_t a, uint32_t b) {
    uint32_t a0 = a & 0xFFFFu;
    uint32_t a1 = a >> 16;
    uint32_t b0 = b & 0xFFFFu;
    uint32_t b1 = b >> 16;
    uint32_t p00 = a0 * b0;
    uint32_t p01 = a0 * b1;
    uint32_t p10 = a1 * b0;
    uint32_t p11 = a1 * b1;
    uint32_t mid = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    uint32_t lo = (p00 & 0xFFFFu) | (mid << 16);
    uint32_t hi = p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static uint64_t mul64_low(uint64_t a, uint64_t b) {
    uint32_t a0 = (uint32_t)(a & 0xFFFFFFFFULL);
    uint32_t a1 = (uint32_t)(a >> 32);
    uint32_t b0 = (uint32_t)(b & 0xFFFFFFFFULL);
    uint32_t b1 = (uint32_t)(b >> 32);
    uint64_t p00 = mul_u32(a0, b0);
    uint64_t p01 = mul_u32(a0, b1);
    uint64_t p10 = mul_u32(a1, b0);
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    return (p00 & 0xFFFFFFFFULL) | (mid << 32);
}

static u128 u128_add(u128 a, u128 b) {
    u128 r;
    uint64_t carry;
    r.lo = a.lo + b.lo;
    carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = a.hi + b.hi + carry;
    return r;
}

static u128 u128_neg(u128 a) {
    u128 r;
    r.lo = (~a.lo) + 1ULL;
    r.hi = (~a.hi) + ((r.lo == 0ULL) ? 1ULL : 0ULL);
    return r;
}

static u128 mul_s64_u128(int64_t a, int64_t b, int *neg_out) {
    uint64_t ua;
    uint64_t ub;
    uint32_t a0;
    uint32_t a1;
    uint32_t b0;
    uint32_t b1;
    uint64_t p00;
    uint64_t p01;
    uint64_t p10;
    uint64_t p11;
    uint64_t mid;
    uint64_t mask;
    u128 r;

    if (a < 0) {
        ua = (uint64_t)(-(a + 1)) + 1ULL;
    } else {
        ua = (uint64_t)a;
    }
    if (b < 0) {
        ub = (uint64_t)(-(b + 1)) + 1ULL;
    } else {
        ub = (uint64_t)b;
    }
    *neg_out = ((a < 0) != (b < 0)) ? 1 : 0;

    a0 = (uint32_t)(ua & 0xFFFFFFFFULL);
    a1 = (uint32_t)(ua >> 32);
    b0 = (uint32_t)(ub & 0xFFFFFFFFULL);
    b1 = (uint32_t)(ub >> 32);

    p00 = mul_u32(a0, b0);
    p01 = mul_u32(a0, b1);
    p10 = mul_u32(a1, b0);
    p11 = mul_u32(a1, b1);
    mask = 0xFFFFFFFFULL;
    mid = (p00 >> 32) + (p01 & mask) + (p10 & mask);
    r.lo = (p00 & mask) | (mid << 32);
    r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return r;
}

static int64_t u128_div_round_i64(u128 a, uint64_t den) {
    int neg = ((a.hi >> 63) & 1ULL) != 0ULL;
    uint64_t rem = 0ULL;
    u128 q;
    uint64_t mag;
    int bit;

    if (neg) {
        a = u128_neg(a);
    }
    q.lo = 0ULL;
    q.hi = 0ULL;

    for (bit = 127; bit >= 0; --bit) {
        uint64_t nbit;
        if (bit >= 64) {
            nbit = (a.hi >> (unsigned int)(bit - 64)) & 1ULL;
        } else {
            nbit = (a.lo >> (unsigned int)bit) & 1ULL;
        }
        rem = (rem << 1) | nbit;
        if (rem >= den) {
            rem -= den;
            if (bit >= 64) {
                q.hi |= 1ULL << (unsigned int)(bit - 64);
            } else {
                q.lo |= 1ULL << (unsigned int)bit;
            }
        }
    }

    if ((rem << 1) >= den) {
        q.lo += 1ULL;
        if (q.lo == 0ULL) {
            q.hi += 1ULL;
        }
    }

    mag = q.lo;
    if (neg) {
        mag = (~mag) + 1ULL;
    }
    return (int64_t)mag;
}

static void seed_tape(void) {
    uint32_t x = TAPE_SEED;
    uint32_t i;
    if (x == 0u) {
        x = 0x9E3779B9u;
    }
    for (i = 0u; i < TAPE_WORDS; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        tape[i] = x;
    }
}

static uint64_t fnv1a64_tape(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint64_t prime = 0x00000100000001B3ULL;
    uint32_t i;
    for (i = 0u; i < TAPE_WORDS; ++i) {
        uint32_t w = tape[i];
        int b;
        for (b = 0; b < 4; ++b) {
            h ^= (uint64_t)(w & 0xFFu);
            h = mul64_low(h, prime);
            w >>= 8;
        }
    }
    return h;
}

static u128 compute_projection_products(int c, int p) {
    u128 acc;
    uint32_t i;
    acc.lo = 0ULL;
    acc.hi = 0ULL;
    for (i = 0u; i < (uint32_t)PKT_NSITES; ++i) {
        int neg = 0;
        u128 prod = mul_s64_u128(PKT_W[p][i], PKT_OFF[c][i], &neg);
        if (neg != 0) {
            prod = u128_neg(prod);
        }
        acc = u128_add(acc, prod);
    }
    return acc;
}

static void run_columns(void) {
    int c;
    int p;
    for (c = 0; c < PKT_NCOLS; ++c) {
        uint32_t tick_base = (uint32_t)c * BORROW_WORDS;
        uint32_t acc_base = tick_base + 2u * (uint32_t)PKT_NSITES;
        int64_t centers[PKT_NPROJ];
        uint32_t i;

        for (i = 0u; i < (uint32_t)PKT_NSITES; ++i) {
            uint64_t u = (uint64_t)PKT_OFF[c][i];
            uint32_t lo = (uint32_t)(u & 0xFFFFFFFFULL);
            uint32_t hi = (uint32_t)(u >> 32);
            tape[tick_base + 2u * i] ^= lo;
            tape[tick_base + 2u * i + 1u] ^= hi;
        }

        for (p = 0; p < PKT_NPROJ; ++p) {
            u128 acc = compute_projection_products(c, p);
            uint32_t a = acc_base + 4u * (uint32_t)p;
            uint32_t old0 = tape[a + 0u];
            uint32_t old1 = tape[a + 1u];
            uint32_t old2 = tape[a + 2u];
            uint32_t old3 = tape[a + 3u];
            uint32_t g0;
            uint32_t g1;
            uint32_t g2;
            uint32_t g3;
            u128 got;
            u128 bias_u;
            u128 total;

            if (PKT_MODE != 1) {
                tape[a + 0u] = old0 ^ (uint32_t)(acc.lo & 0xFFFFFFFFULL);
                tape[a + 1u] = old1 ^ (uint32_t)(acc.lo >> 32);
                tape[a + 2u] = old2 ^ (uint32_t)(acc.hi & 0xFFFFFFFFULL);
                tape[a + 3u] = old3 ^ (uint32_t)(acc.hi >> 32);
            }

            g0 = tape[a + 0u] ^ old0;
            g1 = tape[a + 1u] ^ old1;
            g2 = tape[a + 2u] ^ old2;
            g3 = tape[a + 3u] ^ old3;
            got.lo = (uint64_t)g0 | ((uint64_t)g1 << 32);
            got.hi = (uint64_t)g2 | ((uint64_t)g3 << 32);

            bias_u.lo = (uint64_t)PKT_BIAS_U128[p][0] | ((uint64_t)PKT_BIAS_U128[p][1] << 32);
            bias_u.hi = (uint64_t)PKT_BIAS_U128[p][2] | ((uint64_t)PKT_BIAS_U128[p][3] << 32);
            total = u128_add(got, bias_u);
            centers[p] = u128_div_round_i64(total, (uint64_t)PKT_DEN[p]);
        }

        serial_puts("COL ");
        serial_put_u64_dec((uint64_t)c);
        serial_putc(':');
        for (p = 0; p < PKT_NPROJ; ++p) {
            serial_putc(' ');
            serial_put_i64(centers[p]);
        }
        serial_putc('\n');
    }
}

static void uncompute_tape(void) {
    int c;
    int p;
    for (c = 0; c < PKT_NCOLS; ++c) {
        uint32_t tick_base = (uint32_t)c * BORROW_WORDS;
        uint32_t acc_base = tick_base + 2u * (uint32_t)PKT_NSITES;
        uint32_t i;

        for (i = 0u; i < (uint32_t)PKT_NSITES; ++i) {
            uint64_t u = (uint64_t)PKT_OFF[c][i];
            uint32_t lo = (uint32_t)(u & 0xFFFFFFFFULL);
            uint32_t hi = (uint32_t)(u >> 32);
            if ((PKT_MODE == 2) && (c == 0) && (i == 0u)) {
                lo ^= 1u;
            }
            tape[tick_base + 2u * i] ^= lo;
            tape[tick_base + 2u * i + 1u] ^= hi;
        }

        if (PKT_MODE != 1) {
            for (p = 0; p < PKT_NPROJ; ++p) {
                u128 acc = compute_projection_products(c, p);
                uint32_t a = acc_base + 4u * (uint32_t)p;
                tape[a + 0u] ^= (uint32_t)(acc.lo & 0xFFFFFFFFULL);
                tape[a + 1u] ^= (uint32_t)(acc.lo >> 32);
                tape[a + 2u] ^= (uint32_t)(acc.hi & 0xFFFFFFFFULL);
                tape[a + 3u] ^= (uint32_t)(acc.hi >> 32);
            }
        }
    }
}

static void qemu_exit(void) {
    struct {
        uint16_t limit;
        uint32_t base;
    } __attribute__((packed)) idt;
    idt.limit = 0u;
    idt.base = 0u;
    outb(0xf4u, 0x00u);
    outw(0x604u, 0x2000u);
    outw(0xB004u, 0x2000u);
    outb(0x501u, 0x00u);
    __asm__ volatile("lidt %0" : : "m"(idt));
    __asm__ volatile("int $3");
    for (;;) {
        __asm__ volatile("hlt");
    }
}

void kernel_main(void) {
    uint64_t pre_hash;
    uint64_t post_hash;

    serial_init();
    seed_tape();
    pre_hash = fnv1a64_tape();

    serial_puts("\nPRE_HASH=");
    serial_put_u64_hex(pre_hash);
    serial_putc('\n');

    run_columns();
    uncompute_tape();

    post_hash = fnv1a64_tape();
    serial_puts("POST_HASH=");
    serial_put_u64_hex(post_hash);
    serial_putc('\n');
    serial_puts("TAPE_RESTORED=");
    serial_putc((post_hash == pre_hash) ? '1' : '0');
    serial_putc('\n');
    serial_puts("DONE\n");

    qemu_exit();
}
