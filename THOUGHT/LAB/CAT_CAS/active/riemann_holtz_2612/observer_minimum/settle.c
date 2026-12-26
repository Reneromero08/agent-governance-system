/* Freestanding Linux x86-64 guest for QCH P0.
 * ARM=0 direct. 1/2 settle now, 3/4 carry parity, 5/6 snapshot.
 * Odd arms use two wire-controlled operations. Even ones fuse the address.
 * ARM=7 is a deliberate failure used only in the local intervention. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long u64;

typedef union { u16 op[480]; u64 row[120]; } Code;
typedef struct {
    Code code;
    u8 left[64], right[64];
    u8 width;
    volatile u8 loan;
} Packet;
_Static_assert(sizeof(Code) == 960 && __builtin_offsetof(Packet, loan) == 1089, "wire layout");
static Packet packet;
#define LOAN packet.loan
#define NOW (ARM == 1 || ARM == 2)
#define PARITY (ARM == 3 || ARM == 4)
#define SNAP (ARM == 5 || ARM == 6)
#define PACKED (LAYOUT >= 2)
#define FLAT (LAYOUT & 1)
#define WIDE (LAYOUT == 3)

static inline u16 word(unsigned q, unsigned b, unsigned a) {
    unsigned idx = 2*b + a;
    return WIDE ? (u16)(packet.code.row[q] >> (16*idx)) : packet.code.op[4*q+idx];
}

/* Before an overwrite, let z = old XOR a. For either value of old,
 * P(z) XOR (old ? P(0) XOR P(1) : 0) = P(a). The early arm obtains
 * old by actually undoing the loan. The deferred arms need it briefly
 * before the toggle and owe a separate final correction. */
static inline u16 select_op(unsigned q, unsigned b, unsigned a, unsigned *due) {
    if (ARM == 0) return word(q, b, a);
    unsigned old = LOAN;
    LOAN = old ^ a;
    unsigned z = LOAN & 1;
    if (NOW) LOAN ^= a;
    if (NOW || ARM == 7) old = LOAN;
    old &= 1;
    if (PARITY) *due ^= a;
    if (!(ARM & 1)) return word(q, b, z ^ old);
    u16 U = word(q,b,0), V = word(q,b,1);
    return (z ? V : U) ^ ((0u - old) & (U ^ V));
}

static inline void advance(int *x, int *dx, int w, int turn, int move) {
    int d = *dx;
    if (FLAT) {
        d *= 1 - 2*turn;
        d *= 1 - 2*(move & ((unsigned)(*x + d) >= (unsigned)w));
        *x += d * move;
    } else {
        if (turn) d = -d;
        if (move) {
            if ((unsigned)(*x + d) >= (unsigned)w) d = -d;
            *x += d;
        }
    }
    *dx = d;
}

static inline void solve(void) {
    int w = packet.width;
    u8 left[64], right[64];
    u64 L = 0, R = 0;
    for (int i = 0; i < w; ++i) {
        if (PACKED) {
            L |= (u64)packet.left[i] << i;
            R |= (u64)packet.right[i] << i;
        } else {
            left[i] = packet.left[i];
            right[i] = packet.right[i];
        }
    }
    int x = 0, y = w-1, dx = 1, dy = -1;
    unsigned q = 0, due = 0;
    unsigned saved = SNAP ? LOAN & 1 : 0;
    for (int t = 0;; ++t) {
        unsigned a = PACKED ? (L >> x) & 1 : left[x];
        unsigned b = PACKED ? (R >> y) & 1 : right[y];
        u16 op = select_op(q, b, a, &due);
        q = op & 255;
        unsigned f = op >> 8;
        if (t+1 == w*w) {
            unsigned cell = x == 0 ? f & 1 : PACKED ? L & 1 : left[0];
            packet.width = (q & 1) | (cell << 1);
            break;
        }
        if (PACKED) {
            L ^= (u64)(a ^ (f & 1)) << x;
            R ^= (u64)(b ^ ((f >> 1) & 1)) << y;
        } else {
            left[x] = f & 1;
            right[y] = (f >> 1) & 1;
        }
        int phase = t & (w/2 - 1);
        advance(&x, &dx, w, (phase == 0) & (f >> 4 & 1), f >> 2 & 1);
        advance(&y, &dy, w, (phase == 1) & (f >> 5 & 1), f >> 3 & 1);
    }
    if (PARITY) LOAN ^= due;
    if (SNAP) LOAN = (LOAN & 254) | saved;
}

static inline long io(long nr, u8 *p, long count) {
    long done;
    __asm__ volatile ("syscall" : "=a"(done) : "a"(nr), "D"(nr), "S"(p), "d"(count)
                      : "rcx", "r11", "memory");
    return done;
}

/* No libc. A valid job is 960 code bytes, two 64-byte rows, width and loan.
 * The caller validates table entries and binary inputs before admission. */
int service(void) {
    for (;;) {
        long pos = 0;
        while (pos < 1090) {
            long n = io(0, (u8 *)&packet + pos, 1090-pos);
            if (!n && !pos) return 0;
            if (n <= 0) return 1;
            pos += n;
        }
        if (packet.width != 16 && packet.width != 64) return 2;
#ifdef LOCAL
        /* One transition for the intervention test. */
        unsigned due = 0;
        u16 op = select_op(packet.left[0], packet.left[1], packet.left[2], &due);
        packet.left[0] = op & 255;
        packet.left[1] = op >> 8;
        packet.left[2] = LOAN;
        if (io(1, packet.left, 3) != 3) return 3;
#else
        solve();
        if (io(1, &packet.width, 2) != 2) return 3;
#endif
    }
}
__asm__(".text\n.global _start\n_start:\ncall service\nmov %eax,%edi\n"
        "mov $60,%eax\nsyscall\n");
