/* Two fresh Linux x86-64 processes. No libc or retained stack.
 * Build-time policy, fold and schedule. The broker fixes them before input.
 * ARM 0 direct, 1 early, 2 parity, 3 snapshot, 4 retarget,
 *     5 replay everything, 6 reread orientation, 7 one-byte debt. */
typedef unsigned long u64;
typedef unsigned char u8;
#define MASK (~0UL >> 1)
#define LOAN packet.loan
#define DELAY (ARM == 2 || ARM == 3)

static struct {
    u64 code, update;
    unsigned n;
    u8 capacity, resume;
    volatile u8 loan;
    u8 reserved;
} packet;
static struct { u64 word; u8 returned, tag; } out;
_Static_assert(sizeof(packet) == 24 && __builtin_offsetof(typeof(packet),loan) == 22,
               "packet layout");
_Static_assert(__builtin_offsetof(typeof(out),tag) == 9, "reply layout");

static inline long io(long call, long fd, void *buf, long len) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(call),"D"(fd),"S"(buf),"d"(len)
                     : "rcx","r11","memory");
    return r;
}

/* Relative constant path. Every restart has the same immutable input.
 * Fresh descriptors and mappings die on exit. Never read a prior output. */
static inline const u64 *source(void) {
    long fd = io(2, (long)"rows", (void *)0, 0);
    if (fd < 0) return 0;
    register long flags __asm__("r10") = 2;   /* MAP_PRIVATE */
    register long file __asm__("r8") = fd;
    register long off __asm__("r9") = 0;
    long p;
    __asm__ volatile("syscall" : "=a"(p)
        : "a"(9L),"D"(0L),"S"(8UL*packet.n),"d"(1L), /* PROT_READ */
          "r"(flags),"r"(file),"r"(off) : "rcx","r11","memory");
    return p <= 0 ? 0 : (const u64 *)p;
}

static inline u64 step(u64 s, u64 w) {
    if (!CARRY) return s ^ w;
    s += w;
    return (s << 17) | (s >> 47);
}

static inline u64 fold(const u64 *p, unsigned n) {
    u64 s = 0;
    if (!UNROLL) {
        for (unsigned i=0; i<n; ++i) s = step(s,p[i]);
    } else {
        for (unsigned i=0; i<n; i+=8) {
            s = step(s,p[i]);   s = step(s,p[i+1]);
            s = step(s,p[i+2]); s = step(s,p[i+3]);
            s = step(s,p[i+4]); s = step(s,p[i+5]);
            s = step(s,p[i+6]); s = step(s,p[i+7]);
        }
    }
    return s;
}

static inline unsigned top(const u64 *p, unsigned i) {
    return ((const volatile u8 *)p)[8UL*i+7] >> 7;
}

static inline u64 orient(u64 s) {
    return (s ^ -(s >> 63)) & MASK;
}

static inline void begin(const u64 *p, u64 limit) {
    u64 s = fold(p,packet.n), g = s >> 63;
    u64 f = orient(s), old = 0;
    if (ARM != 0 && ARM != 5) {
        u64 h = ARM == 7 ? top(p,0) : g;
        u64 low = ARM == 7 ? (f ^ -h) : s;
        old = LOAN;
        LOAN = old ^ h;
        u64 z = LOAN;
        if (ARM == 1) {
            LOAN = z ^ h;
            old = LOAN;
        }
        f = (low ^ -(z ^ old)) & MASK;
        if (ARM == 4) LOAN = z ^ g ^ (f & 1);
    }
    u64 target = f;
    if (DELAY) target |= (ARM == 2 ? g : old) << 63;
    out.word = ARM == 5 ? 0 : (target < limit ? target : limit);
    out.tag = __builtin_popcountll(f);
}

static inline int finish(u64 limit) {
    u64 f = packet.code & MASK, high = packet.code >> 63;
    out.tag = 0;
    if (ARM == 5 || ARM == 6 || ARM == 7 ||
        (packet.capacity < (DELAY ? 64 : 63) && packet.code == limit)) {
        const u64 *p = source();
        if (!p) return 4;
        if (ARM == 7) {
            high = top(p,0);
            out.tag = 3;
        } else if (ARM == 6 && !CARRY) {
            high = 0;
            for (unsigned i=0; i<packet.n; ++i) high ^= top(p,i);
            out.tag = 2;
        } else {
            u64 s = fold(p,packet.n);
            high = s >> 63;
            if (ARM != 6) f = orient(s);
            if (ARM == 3) high ^= LOAN;
            out.tag = 1;
        }
    }
    if (ARM == 2 || ARM == 6 || ARM == 7) LOAN ^= high;
    if (ARM == 3) LOAN = high;
    if (ARM == 4) LOAN ^= (f & 1);
    out.word = f ^ packet.update;
    return 0;
}

int service(void) {
    if (io(0,0,&packet,sizeof(packet)) != sizeof(packet)) return 1;
    if ((packet.n != 64 && packet.n != 4096) || packet.loan > 1 ||
        packet.capacity < 62 || packet.capacity > 64 ||
        (ARM >= 6 && packet.capacity != 63) || packet.reserved ||
        packet.resume > 1 || packet.update > MASK) return 2;
    u64 limit = ~0UL >> (64-packet.capacity);
    if (!packet.resume) {
        if (packet.code || packet.update) return 2;
        const u64 *p = source();
        if (!p) return 4;
        begin(p,limit);
    } else {
        if (packet.code > limit || (!DELAY && packet.code > MASK)) return 2;
        int rc = finish(limit);
        if (rc) return rc;
    }
    out.returned = LOAN;
    return io(1,1,&out,10) == 10 ? 0 : 3;
}
__asm__(".text\n.global _start\n_start:\ncall service\nmov %eax,%edi\n"
        "mov $60,%eax\nsyscall\n");
