/* Optional V16 build of the existing guest services. COM1 is the same
 * emulated UART configured by serial_init. No host-facing options change.
 * Bound bursts by the 16550 transmit FIFO and retain single-byte fallback. */
#define v11_serial_init v16_original_init
#define v11_serial_puts v16_original_puts
#define v11_serial_put_sha v16_original_sha
#define v11_serial_put_u32 v16_original_u32
#include "v11_legacy_ops.c"
#undef v11_serial_init
#undef v11_serial_puts
#undef v11_serial_put_sha
#undef v11_serial_put_u32

_Static_assert(V16_BURST >= 1 && V16_BURST <= 16, "Invalid guest UART burst");

static uint8_t fifo_active;
void v11_serial_init(void) {
    v16_original_init();
    fifo_active = (inb(0x3F8 + 2) & 0xC0U) == 0xC0U;
}

static void v16_write(const char *src, uint32_t left) {
    if (!fifo_active) {
        while (left--) serial_putc(*src++);
        return;
    }
    while (left) {
        uint32_t count = left < V16_BURST ? left : V16_BURST;
        left -= count;
        while (!(inb(0x3F8 + 5) & 0x20U)) {}
        __asm__ volatile ("cld\n\trep outsb"
            : "+S"(src), "+c"(count) : "d"((uint16_t)0x3F8) : "memory", "cc");
    }
}

void v11_serial_puts(const char *s) {
    uint32_t n = 0;
    while (s[n]) ++n;
    v16_write(s, n);
}

void v11_serial_put_sha(const uint8_t h[32]) {
    static const char hex[] = "0123456789abcdef";
    char buf[64];
    for (unsigned i=0; i<32; ++i) {
        buf[2*i]=hex[h[i] >> 4];
        buf[2*i+1]=hex[h[i] & 15U];
    }
    v16_write(buf, sizeof buf);
}

void v11_serial_put_u32(uint32_t n) {
    char buf[10];
    uint32_t pos=sizeof buf;
    do {
        buf[--pos]=(char)('0' + n % 10U);
        n /= 10U;
    } while (n);
    v16_write(buf+pos, sizeof buf-pos);
}
