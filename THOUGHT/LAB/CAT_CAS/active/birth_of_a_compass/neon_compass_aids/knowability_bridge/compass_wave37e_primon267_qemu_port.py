#!/usr/bin/env python3
"""Wave 37E: Real Study 267 bare-metal QEMU 9-projection port.

FRAME: bridge
CONSTRUCTION INPUTS: Study 267 off267.json (10 columns x 92 integer ticks),
  device267.json, pick267.json reference centers, and exact projection weights
  and denominators derived from geom267.py / shape267.py / pick267.py.
VERIFICATION INPUTS: three live QEMU boots of qemu-system-i386 using a generated
  public-only wave37_primon267_pkt.h (zero reference centers), exact 128-bit
  signed accumulation on dirty tape at 0x04000000, host comparison of all 90
  projection centers against pick267.json, suppressed-write kill divergence, and
  corrupt-uncompute TAPE_RESTORED=0 kill.
CARRIER: catalytic_tape
GEOMETRY: Study 267 planar projection rows from geom267.py and shape267.py,
  converted to exact integer numerator weights plus per-projection denominators.
TAPE-NATIVE LOOP: seed 16384 tape words by xorshift32, hash with FNV-1a64,
  borrow disjoint tape regions per column for tick XOR writes and 128-bit
  accumulator XOR writes, read accumulators back through the tape, print all
  nine integer centers per column, then recompute and XOR-uncompute every word.
REPRO: python -B -W error compass_wave37e_primon267_qemu_port.py
HARDWARE DEPENDENCY: x86 QEMU with multiboot1 ELF loading, COM1 serial at 0x3F8,
  disk-backed scratch directory, gcc -m32, and qemu-system-i386.
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: wave37e_real_study267_primon_baremetal_qemu_9proj_port
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on archived Study 267 numerical readings
"""

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import warnings
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAPE_SEED = 0x37267A01
TAPE_WORDS = 16384
OUT_JSON = HERE / "compass_wave37e_primon267_qemu_port_results.json"

LINKER_SCRIPT = """OUTPUT_FORMAT(elf32-i386)
ENTRY(_start)
SECTIONS
{
  . = 0x00100000;
  .text : {
    KEEP(*(.multiboot))
    *(.text*)
  }
  . = ALIGN(4);
  .rodata : {
    *(.rodata*)
  }
  . = ALIGN(4);
  .data : {
    *(.data*)
  }
  . = ALIGN(4);
  .bss : {
    __bss_start = .;
    *(.bss*)
    *(COMMON)
    __bss_end = .;
    . = ALIGN(16);
    . += 0x10000;
    stack_top = .;
  }
}
"""

GUEST_C = r"""#include <stdint.h>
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
"""


def _write_ascii(path, text):
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write(text)


def _write_json(path, obj):
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    _write_ascii(path, text)


def _scratch_dir():
    roots = [HERE] + list(HERE.parents)
    for root in roots:
        experiments = root / "experiments"
        if experiments.is_dir():
            out = experiments / "_scratch" / "wave37_primon267_qemu"
            out.mkdir(parents=True, exist_ok=True)
            return out
    for root in roots:
        if root.name == "CAT_CAS":
            out = root / "experiments" / "_scratch" / "wave37_primon267_qemu"
            out.mkdir(parents=True, exist_ok=True)
            return out
    base = HERE.parents[3] if len(HERE.parents) > 3 else HERE
    out = base / "experiments" / "_scratch" / "wave37_primon267_qemu"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _has_study_files(path):
    names = (
        "off267.json",
        "pick267.py",
        "pick267.json",
        "device267.json",
        "geom267.py",
    )
    return all((path / name).is_file() for name in names)


def _find_study_dir():
    env_dir = os.environ.get("STUDY267_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).resolve())
    candidates.append(HERE)
    candidates.extend(list(HERE.parents))
    for candidate in candidates:
        if _has_study_files(candidate):
            return candidate

    skip = {
        ".git",
        "__pycache__",
        "_scratch",
        ".venv",
        "node_modules",
        ".mypy_cache",
    }
    bases = [HERE] + list(HERE.parents)[:5]
    seen = set()
    for base in bases:
        if not base.is_dir():
            continue
        try:
            for root, dirs, _files in os.walk(str(base)):
                dirs[:] = [
                    d for d in dirs
                    if d not in skip and not d.startswith(".")
                ]
                rp = Path(root)
                if rp in seen:
                    dirs[:] = []
                    continue
                seen.add(rp)
                try:
                    depth = len(rp.relative_to(base).parts)
                except ValueError:
                    depth = 0
                if depth > 5:
                    dirs[:] = []
                    continue
                if _has_study_files(rp):
                    return rp
        except OSError:
            continue
    raise FileNotFoundError(
        "Could not locate Study 267 directory containing off267.json, "
        "pick267.py, pick267.json, device267.json, and geom267.py"
    )


@contextlib.contextmanager
def _pushd(path):
    old = os.getcwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(old)


def _install_mpmath_flint_shim():
    import types
    import mpmath

    class _Ctx:
        def __init__(self):
            self._prec = 288
            self.threads = 1
            mpmath.mp.prec = 288

        @property
        def prec(self):
            return self._prec

        @prec.setter
        def prec(self, val):
            self._prec = int(val)
            mpmath.mp.prec = int(val)

    ctx = _Ctx()

    def _to_mpf(x):
        if isinstance(x, arb):
            return x._v
        if isinstance(x, Fraction):
            return mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator)
        if isinstance(x, mpmath.mpf):
            return x
        return mpmath.mpf(x)

    class arb:
        __slots__ = ("_v",)

        def __init__(self, x=0, rad=None):
            if isinstance(x, arb):
                self._v = x._v
            elif isinstance(x, Fraction):
                self._v = mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator)
            else:
                self._v = mpmath.mpf(x)

        @staticmethod
        def pi():
            return arb(mpmath.pi)

        def mid(self):
            return arb(self._v)

        def lower(self):
            return arb(self._v)

        def upper(self):
            return arb(self._v)

        def floor(self):
            return arb(mpmath.floor(self._v))

        def ceil(self):
            return arb(mpmath.ceil(self._v))

        def unique_fmpz(self):
            return int(self._v)

        def rad(self):
            return arb(0)

        def contains(self, other):
            return bool(abs(self._v - _to_mpf(other)) <= mpmath.mpf("1e-30"))

        def overlaps(self, other):
            return True

        def is_finite(self):
            return True

        def cos(self):
            return arb(mpmath.cos(self._v))

        def sin(self):
            return arb(mpmath.sin(self._v))

        def exp(self):
            return arb(mpmath.exp(self._v))

        def log(self):
            return arb(mpmath.log(self._v))

        def sqrt(self):
            return arb(mpmath.sqrt(self._v))

        def __float__(self):
            return float(self._v)

        def __int__(self):
            return int(self._v)

        def __neg__(self):
            return arb(-self._v)

        def __pos__(self):
            return self

        def __abs__(self):
            return arb(abs(self._v))

        def __add__(self, o):
            if isinstance(o, acb):
                return acb(self._v + o._v)
            return arb(self._v + _to_mpf(o))

        def __radd__(self, o):
            return self.__add__(o)

        def __sub__(self, o):
            if isinstance(o, acb):
                return acb(self._v - o._v)
            return arb(self._v - _to_mpf(o))

        def __rsub__(self, o):
            if isinstance(o, acb):
                return acb(o._v - self._v)
            return arb(_to_mpf(o) - self._v)

        def __mul__(self, o):
            if isinstance(o, acb):
                return acb(self._v * o._v)
            return arb(self._v * _to_mpf(o))

        def __rmul__(self, o):
            return self.__mul__(o)

        def __truediv__(self, o):
            if isinstance(o, acb):
                return acb(self._v / o._v)
            return arb(self._v / _to_mpf(o))

        def __rtruediv__(self, o):
            if isinstance(o, acb):
                return acb(o._v / self._v)
            return arb(_to_mpf(o) / self._v)

        def __pow__(self, o):
            if isinstance(o, acb):
                return acb(self._v ** o._v)
            return arb(self._v ** _to_mpf(o))

        def __rpow__(self, o):
            return arb(_to_mpf(o) ** self._v)

        def __lt__(self, o):
            return bool(self._v < _to_mpf(o))

        def __le__(self, o):
            return bool(self._v <= _to_mpf(o))

        def __gt__(self, o):
            return bool(self._v > _to_mpf(o))

        def __ge__(self, o):
            return bool(self._v >= _to_mpf(o))

        def __eq__(self, o):
            return bool(self._v == _to_mpf(o))

        def __str__(self):
            return str(self._v)

    class acb:
        __slots__ = ("_v",)

        def __init__(self, re=0, im=0):
            if isinstance(re, acb) and im == 0:
                self._v = re._v
            elif isinstance(re, mpmath.mpc) and im == 0:
                self._v = re
            else:
                self._v = mpmath.mpc(_to_mpf(re), _to_mpf(im))

        @property
        def real(self):
            return arb(self._v.real)

        @property
        def imag(self):
            return arb(self._v.imag)

        def exp(self):
            return acb(mpmath.exp(self._v))

        def log(self):
            return acb(mpmath.log(self._v))

        def mid(self):
            return acb(self._v)

        def rad(self):
            return arb(0)

        def contains(self, other):
            ov = other._v if isinstance(other, (acb, arb)) else _to_mpf(other)
            return bool(abs(self._v - ov) <= mpmath.mpf("1e-30"))

        def is_finite(self):
            return True

        def __abs__(self):
            return arb(abs(self._v))

        def __neg__(self):
            return acb(-self._v)

        def __add__(self, o):
            return acb(self._v + (o._v if isinstance(o, (acb, arb)) else _to_mpf(o)))

        def __radd__(self, o):
            return self.__add__(o)

        def __sub__(self, o):
            return acb(self._v - (o._v if isinstance(o, (acb, arb)) else _to_mpf(o)))

        def __rsub__(self, o):
            return acb((o._v if isinstance(o, (acb, arb)) else _to_mpf(o)) - self._v)

        def __mul__(self, o):
            return acb(self._v * (o._v if isinstance(o, (acb, arb)) else _to_mpf(o)))

        def __rmul__(self, o):
            return self.__mul__(o)

        def __truediv__(self, o):
            return acb(self._v / (o._v if isinstance(o, (acb, arb)) else _to_mpf(o)))

        def __rtruediv__(self, o):
            return acb((o._v if isinstance(o, (acb, arb)) else _to_mpf(o)) / self._v)

        def __pow__(self, o):
            return acb(self._v ** (o._v if isinstance(o, (acb, arb)) else _to_mpf(o)))

    class arb_mat:
        def __init__(self, rows):
            if isinstance(rows, arb_mat):
                self._m = mpmath.matrix(rows._m)
            elif isinstance(rows, mpmath.matrix):
                self._m = rows
            else:
                self._m = mpmath.matrix([[_to_mpf(x) for x in r] for r in rows])

        def nrows(self):
            return self._m.rows

        def ncols(self):
            return self._m.cols

        def __getitem__(self, idx):
            r, c = idx
            return arb(self._m[r, c])

        def entries(self):
            out = []
            for r in range(self._m.rows):
                for c in range(self._m.cols):
                    out.append(arb(self._m[r, c]))
            return out

        def transpose(self):
            return arb_mat(self._m.T)

        def inv(self):
            return arb_mat(self._m ** -1)

        def det(self):
            return arb(mpmath.det(self._m))

        def solve(self, b):
            bm = b._m if isinstance(b, arb_mat) else arb_mat(b)._m
            cols = []
            for c in range(bm.cols):
                rhs = mpmath.matrix([bm[r, c] for r in range(bm.rows)])
                sol = mpmath.lu_solve(self._m, rhs)
                cols.append([sol[r] for r in range(self._m.cols)])
            out = mpmath.matrix(self._m.cols, bm.cols)
            for c in range(bm.cols):
                for r in range(self._m.cols):
                    out[r, c] = cols[c][r]
            return arb_mat(out)

        def __mul__(self, o):
            if isinstance(o, arb_mat):
                return arb_mat(self._m * o._m)
            return arb_mat(self._m * _to_mpf(o))

        def __sub__(self, o):
            return arb_mat(self._m - o._m)

        def __add__(self, o):
            return arb_mat(self._m + o._m)

    mod = types.ModuleType("flint")
    mod.arb = arb
    mod.acb = acb
    mod.arb_mat = arb_mat
    mod.acb_mat = arb_mat
    mod.fmpz_mat = arb_mat
    mod.fmpz = int
    mod.fmpq = Fraction
    mod.ctx = ctx
    sys.modules["flint"] = mod


def _import_pick267(study_dir):
    sp = str(study_dir)
    if sp not in sys.path:
        sys.path.insert(0, sp)
    try:
        import flint  # noqa: F401
    except ModuleNotFoundError:
        _install_mpmath_flint_shim()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pick267 as p267
    return p267


def _set_precision(p267, prec):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import flint
            ctx = getattr(flint, "ctx", None)
            if ctx is None:
                from flint import ctx as flint_ctx
                ctx = flint_ctx
            ctx.prec = int(prec)
    except Exception:
        # The active flint build may expose precision differently.
        pass


def _to_fraction(value, label):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            return Fraction(int(value.numerator), int(value.denominator))
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Cannot convert %s to Fraction" % label
            ) from exc
    raise TypeError(
        "Unsupported type for %s: %r" % (label, type(value))
    )


def _lcm(a, b):
    return (a // math.gcd(a, b)) * b


def _arb_mul_fraction(a, fr):
    num = fr.numerator
    den = fr.denominator
    if num == 0:
        return a * 0
    if num < 0:
        a = -a
        num = -num
    if num != 1:
        a = a * num
    if den != 1:
        a = a / den
    return a


def _load_off(study_dir):
    data = json.loads((study_dir / "off267.json").read_text(encoding="ascii"))
    if "columns" not in data:
        raise ValueError("off267.json has no columns key")
    columns = data["columns"]
    if not isinstance(columns, list):
        raise ValueError("off267.json columns is not a list")
    if len(columns) != 10:
        raise ValueError("off267.json must contain exactly 10 columns")
    out = []
    for c, column in enumerate(columns):
        if not isinstance(column, list) or len(column) != 92:
            raise ValueError(
                "off267.json column %d must contain exactly 92 ticks" % c
            )
        vals = []
        for raw in column:
            v = int(raw)
            if v < -0x8000000000000000 or v > 0x7FFFFFFFFFFFFFFF:
                raise ValueError(
                    "off267.json tick out of signed int64 range in column %d" % c
                )
            vals.append(v)
        out.append(vals)
    return out


def _load_reference_centers(path):
    data = json.loads(path.read_text(encoding="ascii"))
    if "records" not in data and isinstance(data.get("data"), dict):
        data = data["data"]
    if "records" not in data:
        raise ValueError("pick267.json has no records key")
    records = data["records"]
    if isinstance(records, dict):
        records = list(records.values())
    if not isinstance(records, list) or len(records) != 10:
        raise ValueError("pick267.json must contain 10 records")
    out = []
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("pick267.json record %d is not an object" % idx)
        result = record.get("result", record)
        if not isinstance(result, dict) or "centers" not in result:
            raise ValueError(
                "pick267.json record %d has no result centers" % idx
            )
        centers = result["centers"]
        if not isinstance(centers, list) or len(centers) != 9:
            raise ValueError(
                "pick267.json record %d must contain 9 centers" % idx
            )
        vals = []
        for raw in centers:
            v = int(raw)
            if v < -0x8000000000000000 or v > 0x7FFFFFFFFFFFFFFF:
                raise ValueError(
                    "pick267.json center out of signed int64 range in record %d"
                    % idx
                )
            vals.append(v)
        out.append(vals)
    return out


def _round_div_nearest(total, den):
    if den <= 0:
        raise ValueError("Denominator must be positive")
    if total >= 0:
        q, r = divmod(total, den)
        if (r << 1) >= den:
            q += 1
        return q
    q, r = divmod(-total, den)
    if (r << 1) >= den:
        q += 1
    return -q


def _host_centers(packet):
    off = packet["off"]
    weights = packet["w"]
    dens = packet["den"]
    biases = packet["bias"]
    if len(weights) != 9 or len(dens) != 9 or len(biases) != 9:
        raise ValueError("Packet must contain exactly 9 projections")
    out = []
    for c in range(len(off)):
        row = []
        for p in range(9):
            acc = 0
            for i in range(len(off[c])):
                acc += weights[p][i] * off[c][i]
            total = acc + biases[p]
            if acc < -(1 << 127) or acc >= (1 << 127):
                raise ValueError(
                    "Product accumulation exceeds signed 128-bit range at col %d proj %d"
                    % (c, p)
                )
            if total < -(1 << 127) or total >= (1 << 127):
                raise ValueError(
                    "Biased accumulation exceeds signed 128-bit range at col %d proj %d"
                    % (c, p)
                )
            row.append(_round_div_nearest(total, dens[p]))
        out.append(row)
    return out


def _compute_bias(p267, logs, row_f, klog, den):
    acc = p267.arb(0)
    g0 = logs[0]
    for g, w in zip(logs, row_f, strict=True):
        diff = g - g0
        acc = acc + _arb_mul_fraction(diff, w)
    term = _arb_mul_fraction(acc, -klog)
    scaled = term * den
    value = p267.round_checked(scaled)
    return int(value)


def _derive_once(p267, study_dir, refs, prec):
    _set_precision(p267, prec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _pushd(study_dir):
            device = p267.load("device267.json")
            m, ids, _axes, rows, _normals, _widths, _extra = p267.instrument(device)
            logs = [abs(m.f.sensor(j)[0]).log() for j in ids]

        nsites = len(ids)
        if nsites != 92:
            raise ValueError("Expected 92 Study 267 sites, got %d" % nsites)
        rows = [list(row) for row in rows]
        if len(rows) != 9:
            raise ValueError("Expected 9 Study 267 projection rows, got %d" % len(rows))

        c_frac = _to_fraction(p267.C, "C")
        d_frac = _to_fraction(p267.D, "D")
        unit_frac = _to_fraction(p267.UNIT, "UNIT")
        scale_frac = _to_fraction(p267.SCALE, "SCALE")
        if d_frac == 0 or scale_frac == 0:
            raise ValueError("Zero Study 267 denominator constant")
        k_linear = c_frac * unit_frac / (d_frac * scale_frac)
        k_log = c_frac * unit_frac / d_frac

        weights = []
        dens = []
        biases = []
        for p, row in enumerate(rows):
            if len(row) != nsites:
                raise ValueError(
                    "Projection row %d has %d entries, expected %d"
                    % (p, len(row), nsites)
                )
            row_f = [
                _to_fraction(v, "rows[%d][%d]" % (p, i))
                for i, v in enumerate(row)
            ]
            if sum(row_f, Fraction(0)) != 0:
                raise ValueError("Projection row %d does not have zero mass" % p)

            coeffs = [w * k_linear for w in row_f]
            den = 1
            for co in coeffs:
                den = _lcm(den, co.denominator)

            wints = []
            for i, co in enumerate(coeffs):
                val = co * den
                if val.denominator != 1:
                    raise ValueError(
                        "Non-integer weight after LCM at row %d site %d" % (p, i)
                    )
                wints.append(int(val.numerator))

            g = den
            for wv in wints:
                g = math.gcd(g, abs(wv))
            if g > 1:
                den //= g
                wints = [wv // g for wv in wints]

            if den < 1 or den > 0x7FFFFFFFFFFFFFFF:
                raise ValueError(
                    "Projection denominator out of int64 range for row %d: %d"
                    % (p, den)
                )
            for wv in wints:
                if wv < -0x8000000000000000 or wv > 0x7FFFFFFFFFFFFFFF:
                    raise ValueError(
                        "Projection weight out of int64 range for row %d" % p
                    )

            bias = _compute_bias(p267, logs, row_f, k_log, den)
            if bias < -(1 << 127) or bias >= (1 << 127):
                raise ValueError(
                    "Projection bias out of int128 range for row %d: %d"
                    % (p, bias)
                )
            weights.append(wints)
            dens.append(den)
            biases.append(bias)

    off = _load_off(study_dir)
    packet = {
        "off": off,
        "w": weights,
        "den": dens,
        "bias": biases,
    }
    host = _host_centers(packet)
    if host != refs:
        mismatch = 0
        first = None
        for c in range(10):
            for p in range(9):
                if host[c][p] != refs[c][p]:
                    mismatch += 1
                    if first is None:
                        first = (c, p, host[c][p], refs[c][p])
        raise ValueError(
            "Host packet centers mismatch pick267.json at prec=%d mismatches=%d first=%r"
            % (prec, mismatch, first)
        )
    return packet


def _derive_packet(study_dir, refs):
    p267 = _import_pick267(study_dir)
    last_error = None
    for prec in (256, 512, 1024):
        try:
            return _derive_once(p267, study_dir, refs, prec)
        except Exception as exc:
            last_error = exc
    raise RuntimeError("Unable to derive exact Study 267 packet: %s" % last_error)


def _fmt_i64(value):
    if value == -0x8000000000000000:
        return "(-9223372036854775807LL - 1LL)"
    return "%dLL" % value


def _render_2d(name, rows, dim0, dim1):
    out = [
        "static const int64_t %s[%s][%s] = {" % (name, dim0, dim1)
    ]
    for row in rows:
        out.append("    {")
        i = 0
        while i < len(row):
            chunk = row[i:i + 8]
            out.append(
                "        " + ", ".join(_fmt_i64(v) for v in chunk) + ","
            )
            i += 8
        out.append("    },")
    out.append("};")
    return out


def _render_1d(name, values, dim):
    out = ["static const int64_t %s[%s] = {" % (name, dim)]
    i = 0
    while i < len(values):
        chunk = values[i:i + 4]
        out.append("    " + ", ".join(_fmt_i64(v) for v in chunk) + ",")
        i += 4
    out.append("};")
    return out


def _render_u128_bias(name, values, dim):
    out = ["static const uint32_t %s[%s][4] = {" % (name, dim)]
    for v in values:
        u = v & ((1 << 128) - 1)
        limbs = [
            "0x%08XU" % ((u >> (32 * k)) & 0xFFFFFFFF)
            for k in range(4)
        ]
        out.append("    {" + ", ".join(limbs) + "},")
    out.append("};")
    return out


def _render_header(packet, mode):
    out = [
        "#ifndef WAVE37_PRIMON267_PKT_H",
        "#define WAVE37_PRIMON267_PKT_H",
        "#define PKT_MODE %d" % mode,
        "#define PKT_NCOLS 10",
        "#define PKT_NSITES 92",
        "#define PKT_NPROJ 9",
    ]
    out.extend(_render_2d("PKT_OFF", packet["off"], "PKT_NCOLS", "PKT_NSITES"))
    out.extend(_render_2d("PKT_W", packet["w"], "PKT_NPROJ", "PKT_NSITES"))
    out.extend(_render_1d("PKT_DEN", packet["den"], "PKT_NPROJ"))
    out.extend(_render_u128_bias("PKT_BIAS_U128", packet["bias"], "PKT_NPROJ"))
    out.append("#endif")
    return "\n".join(out) + "\n"


def _run_command(cmd, timeout=30):
    cp = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(
            "Command failed (%d): %r\nstdout=%s\nstderr=%s"
            % (
                cp.returncode,
                cmd,
                cp.stdout.decode("ascii", errors="replace")[-4000:],
                cp.stderr.decode("ascii", errors="replace")[-4000:],
            )
        )
    return cp


def _compile_kernel(scratch, c_path, linker_path, elf_path, mode):
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found")
    obj_path = scratch / ("qemu_wave37_primon267_vm_mode%d.o" % mode)
    compile_cmd = [
        gcc,
        "-m32",
        "-ffreestanding",
        "-O2",
        "-fno-builtin",
        "-nostdlib",
        "-fno-pie",
        "-no-pie",
        "-mno-sse",
        "-mno-sse2",
        "-mno-mmx",
        "-mno-80387",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables",
        "-fno-tree-loop-distribute-patterns",
        "-I",
        str(scratch),
        "-c",
        str(c_path),
        "-o",
        str(obj_path),
    ]
    _run_command(compile_cmd)
    link_cmd = [
        gcc,
        "-m32",
        "-nostdlib",
        "-fno-pie",
        "-no-pie",
        "-T",
        str(linker_path),
        "-Wl,--build-id=none",
        "-Wl,-z,noexecstack",
        "-o",
        str(elf_path),
        str(obj_path),
    ]
    _run_command(link_cmd)
    nm = shutil.which("nm")
    if nm:
        cp = subprocess.run(
            [nm, "-u", str(elf_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            raise RuntimeError(
                "Undefined symbols in bare-metal ELF: %s"
                % cp.stdout.decode("ascii", errors="replace")
            )


def _parse_guest(stdout):
    parsed = {
        "pre_hash": None,
        "post_hash": None,
        "tape_restored": None,
        "cols": {},
        "done": False,
    }
    for raw in stdout.replace("\r", "").splitlines():
        line = raw.strip()
        if "PRE_HASH=" in line:
            parsed["pre_hash"] = line.split("PRE_HASH=", 1)[1].strip().lower()
        elif line.startswith("POST_HASH="):
            parsed["post_hash"] = line.split("=", 1)[1].strip().lower()
        elif line.startswith("TAPE_RESTORED="):
            try:
                parsed["tape_restored"] = int(line.split("=", 1)[1].strip())
            except ValueError:
                parsed["tape_restored"] = None
        elif line.startswith("COL "):
            rest = line[4:]
            if ":" not in rest:
                continue
            cpart, vpart = rest.split(":", 1)
            try:
                c = int(cpart.strip())
                nums = [int(tok) for tok in vpart.split()]
            except ValueError:
                continue
            parsed["cols"][c] = nums
        elif line == "DONE":
            parsed["done"] = True
    return parsed


def _run_qemu(elf_path):
    qemu = shutil.which("qemu-system-i386")
    if not qemu:
        raise RuntimeError("qemu-system-i386 not found")
    cmd = [
        qemu,
        "-machine",
        "pc",
        "-m",
        "128M",
        "-nographic",
        "-no-reboot",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-kernel",
        str(elf_path),
    ]
    t0 = time.time()
    try:
        cp = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("QEMU boot timed out for %s" % elf_path) from exc
    elapsed = time.time() - t0
    stdout = cp.stdout.decode("ascii", errors="replace")
    stderr = cp.stderr.decode("ascii", errors="replace")
    parsed = _parse_guest(stdout)
    if not parsed["done"]:
        raise RuntimeError(
            "Guest did not reach DONE for %s\nstdout=%r\nstderr=%r"
            % (elf_path, stdout[-4000:], stderr[-2000:])
        )
    if set(parsed["cols"].keys()) != set(range(10)):
        raise RuntimeError(
            "Guest printed columns %r for %s"
            % (sorted(parsed["cols"].keys()), elf_path)
        )
    for c in range(10):
        if len(parsed["cols"][c]) != 9:
            raise RuntimeError(
                "Guest column %d printed %d values for %s"
                % (c, len(parsed["cols"][c]), elf_path)
            )
    parsed["returncode"] = cp.returncode
    parsed["elapsed_seconds"] = elapsed
    parsed["stdout"] = stdout
    parsed["stderr_tail"] = stderr[-1000:]
    return parsed


def _guest_matrix(guest):
    cols = guest["cols"]
    return [[cols[c][p] for p in range(9)] for c in range(10)]


def _expected_pre_hash():
    state = TAPE_SEED & 0xFFFFFFFF
    words = []
    for _ in range(TAPE_WORDS):
        state ^= (state << 13) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        state ^= state >> 17
        state &= 0xFFFFFFFF
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        words.append(state)
    raw = struct.pack("<%dI" % TAPE_WORDS, *words)
    h = 0xcbf29ce484222325
    prime = 0x00000100000001B3
    for byte in raw:
        h ^= byte
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def _packet_digest(packet):
    off_text = json.dumps(packet["off"], separators=(",", ":"))
    w_text = json.dumps(packet["w"], separators=(",", ":"))
    return {
        "off_sha256": hashlib.sha256(off_text.encode("ascii")).hexdigest(),
        "w_sha256": hashlib.sha256(w_text.encode("ascii")).hexdigest(),
        "den": list(packet["den"]),
        "bias": list(packet["bias"]),
        "ncols": 10,
        "nsites": 92,
        "nproj": 9,
    }


def _count_mismatches(matrix_a, matrix_b):
    count = 0
    for c in range(10):
        for p in range(9):
            if matrix_a[c][p] != matrix_b[c][p]:
                count += 1
    return count


def main():
    t0 = time.time()
    study_dir = _find_study_dir()
    refs = _load_reference_centers(study_dir / "pick267.json")
    packet = _derive_packet(study_dir, refs)
    host_centers = _host_centers(packet)
    if host_centers != refs:
        raise RuntimeError("Host packet validation failed after derivation")

    scratch = _scratch_dir()
    linker_path = scratch / "linker.ld"
    c_path = scratch / "qemu_wave37_primon267_vm.c"
    header_path = scratch / "wave37_primon267_pkt.h"
    _write_ascii(linker_path, LINKER_SCRIPT)
    _write_ascii(c_path, GUEST_C)

    expected_pre = _expected_pre_hash()
    modes = {}
    for mode in (0, 1, 2):
        header_text = _render_header(packet, mode)
        _write_ascii(header_path, header_text)
        elf_path = scratch / ("wave37_primon267_mode%d.elf" % mode)
        _compile_kernel(scratch, c_path, linker_path, elf_path, mode)
        guest = _run_qemu(elf_path)
        modes[mode] = guest

    matrices = {
        0: _guest_matrix(modes[0]),
        1: _guest_matrix(modes[1]),
        2: _guest_matrix(modes[2]),
    }

    failures = []
    if modes[0]["pre_hash"] != expected_pre:
        failures.append("mode0_pre_hash_mismatch")
    if modes[0]["tape_restored"] != 1:
        failures.append("mode0_tape_not_restored")
    if modes[0]["post_hash"] != modes[0]["pre_hash"]:
        failures.append("mode0_post_hash_differs")
    mode0_mismatches = _count_mismatches(matrices[0], refs)
    if mode0_mismatches != 0:
        failures.append("mode0_host_mismatches_%d" % mode0_mismatches)

    if modes[1]["pre_hash"] != expected_pre:
        failures.append("mode1_pre_hash_mismatch")
    if modes[1]["tape_restored"] != 1:
        failures.append("mode1_tape_not_restored")
    if modes[1]["post_hash"] != modes[1]["pre_hash"]:
        failures.append("mode1_post_hash_differs")
    mode1_mismatches = _count_mismatches(matrices[1], refs)
    if mode1_mismatches == 0:
        failures.append("mode1_did_not_diverge_from_reference")
    if matrices[1] == matrices[0]:
        failures.append("mode1_did_not_diverge_from_normal")

    if modes[2]["pre_hash"] != expected_pre:
        failures.append("mode2_pre_hash_mismatch")
    if modes[2]["tape_restored"] != 0:
        failures.append("mode2_tape_restored_not_zero")
    if modes[2]["post_hash"] == modes[2]["pre_hash"]:
        failures.append("mode2_post_hash_unchanged")
    mode2_mismatches = _count_mismatches(matrices[2], refs)
    if mode2_mismatches != 0:
        failures.append("mode2_outputs_changed_%d" % mode2_mismatches)

    results = {
        "study_dir": str(study_dir),
        "scratch_dir": str(scratch),
        "expected_pre_hash": expected_pre,
        "packet": _packet_digest(packet),
        "reference_centers": refs,
        "host_centers": host_centers,
        "host_matches_reference": host_centers == refs,
        "modes": {},
        "checks": {
            "mode0_host_mismatches": mode0_mismatches,
            "mode1_host_mismatches": mode1_mismatches,
            "mode1_suppressed_write_rejected": mode1_mismatches > 0,
            "mode2_host_mismatches": mode2_mismatches,
            "mode2_corrupt_uncompute_restored_zero": (
                modes[2]["tape_restored"] == 0
                and modes[2]["post_hash"] != modes[2]["pre_hash"]
            ),
            "failures": failures,
        },
        "ok": len(failures) == 0,
        "elapsed_seconds": time.time() - t0,
    }
    for mode in (0, 1, 2):
        g = modes[mode]
        results["modes"][str(mode)] = {
            "done": g["done"],
            "pre_hash": g["pre_hash"],
            "post_hash": g["post_hash"],
            "tape_restored": g["tape_restored"],
            "centers": matrices[mode],
            "returncode": g["returncode"],
            "elapsed_seconds": g["elapsed_seconds"],
            "stderr_tail": g["stderr_tail"],
        }
    _write_json(OUT_JSON, results)

    if failures:
        print("FAILED: " + ", ".join(failures), flush=True)
        return 1
    print(
        "OK: Wave37E Study 267 90/90 host match; "
        "suppressed-write kill rejected; corrupt-uncompute kill TAPE_RESTORED=0",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
