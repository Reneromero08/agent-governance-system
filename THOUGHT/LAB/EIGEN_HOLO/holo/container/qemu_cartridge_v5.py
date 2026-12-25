"""qemu_cartridge_v5.py - Pillar 3: Live Bare-Metal QEMU Hardware-Mounted .holo v5 Cartridge.

Compiles a minimal freestanding 32-bit x86 Multiboot kernel including `hfs5_guest.h`
with ZERO libc, ZERO heap, ZERO SSE/AVX/MMX (verified via `objdump`), boots real
`qemu-system-x86_64 -kernel <elf> -initrd <drive.holo>` mapping any `.holo` v5 file
directly into bare-metal guest physical RAM, audits header/footer/every HBLK block and
RAW payload SHA-256 in guest RAM, performs an in-place catalytic dirty-tape borrow ->
disturb -> extract -> uncompute -> SHA-256 restore proof on a 4K-aligned tensor inside
the cartridge, and fails closed (`rc=-12`) on 1-bit tamper.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .spec_v5 import sha256_hex

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[4]
_QEMU_BUILD_DIR = _REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "holo_v5_qemu"

_LINKER_LDS = """ENTRY(_start)
SECTIONS {
    . = 0x00100000;
    .text ALIGN(4096)   : { KEEP(*(.multiboot)) *(.text*) }
    .rodata ALIGN(4096) : { *(.rodata*) }
    .data ALIGN(4096)   : { *(.data*) }
    .bss ALIGN(4096)    : { *(COMMON) *(.bss*) }
    . = ALIGN(4096);
    _kernel_end = .;
}
"""

_BOOT_S = """.section .multiboot,"a"
.align 4
.long 0x1BADB002
.long 0x00000003
.long -(0x1BADB002 + 0x00000003)

.section .bss
.align 16
stack_bottom:
.skip 65536
stack_top:

.section .text
.global _start
.extern hfs5_kmain
_start:
    cli
    movl $stack_top, %esp
    pushl %ebx
    pushl %eax
    call hfs5_kmain
1:
    hlt
    jmp 1b
"""

_GUEST_MAIN_C = r"""#include <stdint.h>
#include "hfs5_guest.h"

typedef struct __attribute__((packed)) {
    uint32_t flags;
    uint32_t mem_lower;
    uint32_t mem_upper;
    uint32_t boot_device;
    uint32_t cmdline;
    uint32_t mods_count;
    uint32_t mods_addr;
} mb_info_t;

typedef struct __attribute__((packed)) {
    uint32_t mod_start;
    uint32_t mod_end;
    uint32_t string;
    uint32_t reserved;
} mb_mod_t;

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ __volatile__("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ __volatile__("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static void serial_init(void) {
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x80);
    outb(0x3F8 + 0, 0x03);
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
    outb(0x3F8 + 2, 0xC7);
    outb(0x3F8 + 4, 0x0B);
}

static void serial_putc(char c) {
    while ((inb(0x3F8 + 5) & 0x20) == 0) {}
    outb(0x3F8, (uint8_t)c);
}

static void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}

static void serial_put_u32(uint32_t v) {
    char buf[16];
    int n = 0;
    if (v == 0) { serial_putc('0'); return; }
    while (v > 0) {
        buf[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n > 0) serial_putc(buf[--n]);
}

static void serial_put_i32(int32_t v) {
    if (v < 0) {
        serial_putc('-');
        serial_put_u32((uint32_t)(-(v + 1)) + 1u);
    } else {
        serial_put_u32((uint32_t)v);
    }
}

static void serial_put_hex(const uint8_t *buf, uint32_t len) {
    static const char H[17] = "0123456789abcdef";
    for (uint32_t i = 0; i < len; ++i) {
        serial_putc(H[(buf[i] >> 4) & 0xFu]);
        serial_putc(H[buf[i] & 0xFu]);
    }
}

static void qemu_exit(uint8_t code) {
    outb(0xF4, code);
    for (;;) { __asm__ __volatile__("hlt"); }
}

void hfs5_kmain(uint32_t magic, uint32_t mbi_addr) {
    serial_init();
    int mb_ok = (magic == 0x2BADB002u);
    const mb_info_t *mbi = (const mb_info_t *)(uintptr_t)mbi_addr;

    if (!mb_ok || (mbi->flags & 8u) == 0u || mbi->mods_count == 0u) {
        serial_puts("HFS5_QEMU_BEGIN\n{\"ok\":false,\"rc\":-1,\"error\":\"no_initrd_cartridge\"}\nHFS5_QEMU_END\n");
        qemu_exit(1);
    }

    const mb_mod_t *mod = (const mb_mod_t *)(uintptr_t)mbi->mods_addr;
    uint8_t *img = (uint8_t *)(uintptr_t)mod->mod_start;
    uint32_t img_len = mod->mod_end - mod->mod_start;

    hfs5_guest_report_t rep;
    int rc = hfs5_guest_verify_image(img, img_len, &rep);

    int cat_ran = 0;
    int cat_restored = 0;
    int phase_conj_restored = 0;
    uint32_t extracted_ck = 0u;
    int32_t fringe_re = 0;
    int32_t fringe_im = 0;
    uint8_t pre_sha[32];
    uint8_t post_sha[32];
    uint8_t pc_pre_sha[32];
    uint8_t pc_post_sha[32];
    for (uint32_t i = 0; i < 32u; ++i) {
        pre_sha[i] = 0u; post_sha[i] = 0u;
        pc_pre_sha[i] = 0u; pc_post_sha[i] = 0u;
    }

    if (rc == HFS5_GUEST_OK && rep.first_4k_tensor_off != 0u && rep.first_4k_tensor_len > 0u) {
        cat_ran = 1;
        uint8_t *tape = img + rep.first_4k_tensor_off;
        int crc = hfs5_guest_catalytic_borrow(tape, rep.first_4k_tensor_len, 0xA5u, &extracted_ck, pre_sha, post_sha);
        cat_restored = (crc == HFS5_GUEST_OK) ? 1 : 0;
        int pcrc = hfs5_guest_phase_conjugate_catalytic(
            tape, rep.first_4k_tensor_len, &fringe_re, &fringe_im, pc_pre_sha, pc_post_sha
        );
        phase_conj_restored = (pcrc == HFS5_GUEST_OK) ? 1 : 0;
    }

    serial_puts("HFS5_QEMU_BEGIN\n{");
    serial_puts("\"ok\":"); serial_puts(rc == HFS5_GUEST_OK ? "true" : "false");
    serial_puts(",\"rc\":"); serial_put_i32(rc);
    serial_puts(",\"mb_magic_ok\":true");
    serial_puts(",\"cartridge_bytes\":"); serial_put_u32(img_len);
    serial_puts(",\"version\":"); serial_put_u32(rep.version);
    serial_puts(",\"tenant_id\":"); serial_put_u32(rep.tenant_id);
    serial_puts(",\"generation\":"); serial_put_u32(rep.generation);
    serial_puts(",\"total_blocks\":"); serial_put_u32(rep.total_blocks);
    serial_puts(",\"raw_blocks_verified\":"); serial_put_u32(rep.raw_blocks_verified);
    serial_puts(",\"compressed_blocks\":"); serial_put_u32(rep.compressed_blocks);
    serial_puts(",\"first_4k_tensor_off\":"); serial_put_u32(rep.first_4k_tensor_off);
    serial_puts(",\"first_4k_tensor_len\":"); serial_put_u32(rep.first_4k_tensor_len);
    serial_puts(",\"super_root_sha256\":\""); serial_put_hex(rep.super_root_sha256, 32u); serial_puts("\"");
    serial_puts(",\"image_sha256\":\""); serial_put_hex(rep.image_sha256, 32u); serial_puts("\"");
    serial_puts(",\"catalytic_ran\":"); serial_puts(cat_ran ? "true" : "false");
    serial_puts(",\"catalytic_restored\":"); serial_puts(cat_restored ? "true" : "false");
    serial_puts(",\"phase_conjugate_restored\":"); serial_puts(phase_conj_restored ? "true" : "false");
    serial_puts(",\"fringe_re\":"); serial_put_i32(fringe_re);
    serial_puts(",\"fringe_im\":"); serial_put_i32(fringe_im);
    serial_puts(",\"extracted_checksum\":"); serial_put_u32(extracted_ck);
    serial_puts(",\"tape_pre_sha256\":\""); serial_put_hex(pre_sha, 32u); serial_puts("\"");
    serial_puts(",\"tape_post_sha256\":\""); serial_put_hex(post_sha, 32u); serial_puts("\"");
    serial_puts(",\"phase_conj_post_sha256\":\""); serial_put_hex(pc_post_sha, 32u); serial_puts("\"");
    serial_puts("}\nHFS5_QEMU_END\n");

    qemu_exit(rc == HFS5_GUEST_OK ? 0 : 2);
}
"""

_BANNED_INSN_RE = re.compile(r"\b(vmov|vadd|vmul|vfmadd|vpadd|vpxor|movaps|movups|xmm|ymm|zmm|mm[0-7])\b", re.IGNORECASE)


def qemu_toolchain_available() -> bool:
    return bool(shutil.which("qemu-system-x86_64") and shutil.which("clang") and shutil.which("ld"))


def build_qemu_guest_kernel(build_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compile the freestanding zero-AVX/zero-SSE bare-metal HFS5 guest ELF kernel."""
    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    header = _THIS_DIR / "hfs5_guest.h"
    elf_path = bdir / "hfs5_guest_kernel.elf"
    boot_s = bdir / "boot.S"
    main_c = bdir / "guest_main.c"
    lds = bdir / "linker.ld"
    boot_o = bdir / "boot.o"
    main_o = bdir / "guest_main.o"

    boot_s.write_text(_BOOT_S, encoding="ascii")
    main_c.write_text(_GUEST_MAIN_C, encoding="ascii")
    lds.write_text(_LINKER_LDS, encoding="ascii")

    subprocess.run(
        ["clang", "--target=i386-elf", "-c", str(boot_s), "-o", str(boot_o)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "clang",
            "--target=i386-elf",
            "-ffreestanding",
            "-nostdlib",
            "-fno-pic",
            "-fno-pie",
            "-fno-stack-protector",
            "-O2",
            "-std=c11",
            "-mno-sse",
            "-mno-sse2",
            "-mno-avx",
            "-mno-avx2",
            "-mno-mmx",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(_THIS_DIR),
            "-c",
            str(main_c),
            "-o",
            str(main_o),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["ld", "-m", "elf_i386", "-T", str(lds), "-nostdlib", str(boot_o), str(main_o), "-o", str(elf_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    banned_hits = 0
    if shutil.which("objdump"):
        dis = subprocess.run(["objdump", "-d", str(elf_path)], check=True, capture_output=True, text=True).stdout
        banned_hits = len(_BANNED_INSN_RE.findall(dis))
        if banned_hits != 0:
            raise RuntimeError(f"Banned SIMD/AVX instruction detected in freestanding guest ELF: {banned_hits}")

    return {
        "elf_path": str(elf_path),
        "elf_bytes": elf_path.stat().st_size,
        "header_sha256": sha256_hex(header.read_bytes()),
        "banned_simd_avx_insns": banned_hits,
    }


def _prepare_space_safe_initrd(p: Path, bdir: Path) -> Tuple[str, str, Optional[Path]]:
    """Return `(cwd, initrd_arg, temp_copy_or_None)` avoiding QEMU `-initrd` space/comma splitting."""
    if " " not in p.name and "," not in p.name:
        return str(p.parent), p.name, None
    bdir.mkdir(parents=True, exist_ok=True)
    tmp_name = f"cartridge_{os.getpid()}_{time.time_ns()}.holo"
    tmp_copy = bdir / tmp_name
    shutil.copy2(p, tmp_copy)
    return str(bdir), tmp_name, tmp_copy


def run_qemu_cartridge_verify(
    holo_path: Path,
    timeout_s: float = 15.0,
    build_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Boot real qemu-system-x86_64 with `holo_path` mapped as a bare-metal cartridge (space-safe)."""
    p = Path(holo_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Cartridge .holo file not found: {p}")
    if not qemu_toolchain_available():
        raise RuntimeError("QEMU bare-metal toolchain requires qemu-system-x86_64, clang, and ld")

    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    kinfo = build_qemu_guest_kernel(build_dir=bdir)
    serial_path = bdir / f"serial_{os.getpid()}_{time.time_ns()}.txt"
    if serial_path.exists():
        serial_path.unlink()

    run_cwd, initrd_arg, tmp_copy = _prepare_space_safe_initrd(p, bdir)
    mem_mb = max(32, int((p.stat().st_size // (1024 * 1024)) + 32))
    cmd = [
        "qemu-system-x86_64",
        "-m",
        f"{mem_mb}M",
        "-kernel",
        kinfo["elf_path"],
        "-initrd",
        initrd_arg,
        "-display",
        "none",
        "-serial",
        f"file:{serial_path}",
        "-monitor",
        "none",
        "-no-reboot",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ]
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=run_cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        vm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        if tmp_copy is not None and tmp_copy.exists():
            tmp_copy.unlink()

    raw_serial = serial_path.read_text(encoding="ascii", errors="replace") if serial_path.exists() else ""
    if serial_path.exists():
        serial_path.unlink()

    if "HFS5_QEMU_BEGIN" not in raw_serial or "HFS5_QEMU_END" not in raw_serial:
        raise RuntimeError(
            f"QEMU guest did not emit HFS5_QEMU JSON (rc={proc.returncode}): "
            f"serial={raw_serial[:300]!r} stderr={proc.stderr[:300]!r}"
        )
    payload_str = raw_serial.split("HFS5_QEMU_BEGIN", 1)[1].split("HFS5_QEMU_END", 1)[0].strip()
    guest = json.loads(payload_str)
    host_img_sha = sha256_hex(p.read_bytes())
    return {
        "qemu_vm_ms": vm_ms,
        "qemu_exit_code": proc.returncode,
        "kernel_elf_bytes": kinfo["elf_bytes"],
        "kernel_banned_simd_avx_insns": kinfo["banned_simd_avx_insns"],
        "host_image_sha256": host_img_sha,
        "image_sha_match": (guest.get("image_sha256") == host_img_sha),
        "guest": guest,
    }


# ---------------------------------------------------------------------------
# Phase 8 Pillar 5: Hardware-Paged Interactive Bare-Metal QEMU .holo Tape Machine
# ---------------------------------------------------------------------------

_GUEST_RPC_C = r"""#include <stdint.h>
#include "hfs5_guest.h"

typedef struct __attribute__((packed)) {
    uint32_t flags;
    uint32_t mem_lower;
    uint32_t mem_upper;
    uint32_t boot_device;
    uint32_t cmdline;
    uint32_t mods_count;
    uint32_t mods_addr;
} mb_info_t;

typedef struct __attribute__((packed)) {
    uint32_t mod_start;
    uint32_t mod_end;
    uint32_t string;
    uint32_t reserved;
} mb_mod_t;

/* 64 MiB 1:1 identity-mapped hardware paging tables (16 * 4 MiB = 16384 4KB pages) */
static uint32_t g_pg_dir[1024] __attribute__((aligned(4096)));
static uint32_t g_pg_tables[16][1024] __attribute__((aligned(4096)));
extern uint8_t _kernel_end[];

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ __volatile__("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ __volatile__("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static void serial_init(void) {
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x80);
    outb(0x3F8 + 0, 0x03);
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
    outb(0x3F8 + 2, 0xC7);
    outb(0x3F8 + 4, 0x0B);
}

static void serial_putc(char c) {
    while ((inb(0x3F8 + 5) & 0x20) == 0) {}
    outb(0x3F8, (uint8_t)c);
}

static char serial_getc(void) {
    while ((inb(0x3F8 + 5) & 0x01) == 0) {}
    return (char)inb(0x3F8);
}

static void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}

static void serial_put_u32(uint32_t v) {
    char buf[16];
    int n = 0;
    if (v == 0) { serial_putc('0'); return; }
    while (v > 0) {
        buf[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n > 0) serial_putc(buf[--n]);
}

static void serial_put_i32(int32_t v) {
    if (v < 0) {
        serial_putc('-');
        serial_put_u32((uint32_t)(-(v + 1)) + 1u);
    } else {
        serial_put_u32((uint32_t)v);
    }
}

static void serial_put_hex(const uint8_t *buf, uint32_t len) {
    static const char H[17] = "0123456789abcdef";
    for (uint32_t i = 0; i < len; ++i) {
        serial_putc(H[(buf[i] >> 4) & 0xFu]);
        serial_putc(H[buf[i] & 0xFu]);
    }
}

static void qemu_exit(uint8_t code) {
    outb(0xF4, code);
    for (;;) { __asm__ __volatile__("hlt"); }
}

static uint32_t read_cr0(void) {
    uint32_t val;
    __asm__ __volatile__("movl %%cr0, %0" : "=r"(val));
    return val;
}

static void enable_hardware_wp_paging(
    uint32_t mod_start,
    uint32_t mod_end,
    uint32_t tape_start,
    uint32_t tape_end,
    uint32_t *ro_pages_out,
    uint32_t *rw_tape_pages_out
) {
    uint32_t ro_cnt = 0u;
    uint32_t rw_cnt = 0u;
    uint32_t k_end_pg = ((uint32_t)(uintptr_t)_kernel_end + 4095u) >> 12;
    uint32_t ro_pg0 = mod_start >> 12;
    uint32_t ro_pg1 = (mod_end + 4095u) >> 12;
    uint32_t rw_pg0 = (tape_end > tape_start) ? (tape_start >> 12) : 0u;
    uint32_t rw_pg1 = (tape_end > tape_start) ? ((tape_end + 4095u) >> 12) : 0u;

    for (uint32_t d = 0; d < 1024u; ++d) g_pg_dir[d] = 0u;
    for (uint32_t t = 0; t < 16u; ++t) {
        for (uint32_t p = 0; p < 1024u; ++p) {
            uint32_t pg = (t << 10) | p;
            uint32_t addr = pg << 12;
            uint32_t flags = 0x03u; /* Present + RW */
            if (pg >= ro_pg0 && pg < ro_pg1 && pg >= k_end_pg) {
                if (tape_end > tape_start && pg >= rw_pg0 && pg < rw_pg1) {
                    flags = 0x03u; /* Designated 4K catalytic dirty-tape window: RW */
                    rw_cnt += 1u;
                } else {
                    flags = 0x01u; /* Immutable .holo header/blocks: Hardware RO! */
                    ro_cnt += 1u;
                }
            }
            g_pg_tables[t][p] = addr | flags;
        }
        g_pg_dir[t] = ((uint32_t)(uintptr_t)&g_pg_tables[t][0]) | 0x03u;
    }
    *ro_pages_out = ro_cnt;
    *rw_tape_pages_out = rw_cnt;

    uint32_t pd_addr = (uint32_t)(uintptr_t)&g_pg_dir[0];
    __asm__ __volatile__(
        "movl %0, %%cr3\n\t"
        "movl %%cr0, %%eax\n\t"
        "orl $0x80010000, %%eax\n\t"
        "movl %%eax, %%cr0\n\t"
        : : "r"(pd_addr) : "eax", "memory"
    );
}

static int str_eq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        ++a; ++b;
    }
    return (*a == 0 && *b == 0);
}

static int str_startswith(const char *s, const char *pfx) {
    while (*pfx) {
        if (*s != *pfx) return 0;
        ++s; ++pfx;
    }
    return 1;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static uint32_t parse_u32_hex_or_dec(const char *s) {
    while (*s == ' ') ++s;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
        uint32_t v = 0u;
        while (*s) {
            int n = hex_nibble(*s++);
            if (n < 0) break;
            v = (v << 4) | (uint32_t)n;
        }
        return v;
    }
    uint32_t v = 0u;
    while (*s >= '0' && *s <= '9') {
        v = v * 10u + (uint32_t)(*s - '0');
        ++s;
    }
    return v;
}

static uint32_t serial_readline(char *buf, uint32_t cap) {
    uint32_t n = 0u;
    for (;;) {
        char c = serial_getc();
        if (c == '\r') continue;
        if (c == '\n') {
            buf[n] = 0;
            return n;
        }
        if (n + 1u < cap) buf[n++] = c;
    }
}

void hfs5_kmain(uint32_t magic, uint32_t mbi_addr) {
    serial_init();
    int mb_ok = (magic == 0x2BADB002u);
    const mb_info_t *mbi = (const mb_info_t *)(uintptr_t)mbi_addr;
    if (!mb_ok || (mbi->flags & 8u) == 0u || mbi->mods_count == 0u) {
        serial_puts("{\"ok\":false,\"error\":\"no_initrd\"}\n");
        qemu_exit(1);
    }

    const mb_mod_t *mod = (const mb_mod_t *)(uintptr_t)mbi->mods_addr;
    uint8_t *img = (uint8_t *)(uintptr_t)mod->mod_start;
    uint32_t img_len = mod->mod_end - mod->mod_start;

    hfs5_guest_report_t rep;
    int init_rc = hfs5_guest_verify_image(img, img_len, &rep);

    uint32_t ro_pages = 0u, rw_tape_pages = 0u;
    uint32_t tape_start = (init_rc == HFS5_GUEST_OK && rep.first_4k_tensor_off != 0u)
        ? (mod->mod_start + rep.first_4k_tensor_off) : 0u;
    uint32_t tape_end = (tape_start != 0u) ? (tape_start + rep.first_4k_tensor_len) : 0u;
    enable_hardware_wp_paging(mod->mod_start, mod->mod_end, tape_start, tape_end, &ro_pages, &rw_tape_pages);
    uint32_t cr0 = read_cr0();
    int cr0_pg = ((cr0 & 0x80000000u) != 0u) ? 1 : 0;
    int cr0_wp = ((cr0 & 0x00010000u) != 0u) ? 1 : 0;

    serial_puts("HFS5_RPC_READY {\"ok\":");
    serial_puts(init_rc == HFS5_GUEST_OK ? "true" : "false");
    serial_puts(",\"rc\":"); serial_put_i32(init_rc);
    serial_puts(",\"cr0_pg\":"); serial_put_u32((uint32_t)cr0_pg);
    serial_puts(",\"cr0_wp\":"); serial_put_u32((uint32_t)cr0_wp);
    serial_puts(",\"ro_pages\":"); serial_put_u32(ro_pages);
    serial_puts(",\"rw_tape_pages\":"); serial_put_u32(rw_tape_pages);
    serial_puts("}\n");

    char line[128];
    for (;;) {
        (void)serial_readline(line, sizeof(line));
        if (str_eq(line, "QUIT")) {
            serial_puts("{\"cmd\":\"QUIT\",\"ok\":true}\n");
            qemu_exit(0);
        } else if (str_eq(line, "PING")) {
            serial_puts("{\"cmd\":\"PING\",\"ok\":true,\"cr0_pg\":");
            serial_put_u32((uint32_t)cr0_pg);
            serial_puts(",\"cr0_wp\":"); serial_put_u32((uint32_t)cr0_wp);
            serial_puts(",\"ro_pages\":"); serial_put_u32(ro_pages);
            serial_puts(",\"rw_tape_pages\":"); serial_put_u32(rw_tape_pages);
            serial_puts("}\n");
        } else if (str_eq(line, "INFO") || str_eq(line, "VERIFY")) {
            int vrc = hfs5_guest_verify_image(img, img_len, &rep);
            serial_puts("{\"cmd\":\""); serial_puts(line);
            serial_puts("\",\"ok\":"); serial_puts(vrc == HFS5_GUEST_OK ? "true" : "false");
            serial_puts(",\"rc\":"); serial_put_i32(vrc);
            serial_puts(",\"generation\":"); serial_put_u32(rep.generation);
            serial_puts(",\"total_blocks\":"); serial_put_u32(rep.total_blocks);
            serial_puts(",\"raw_blocks_verified\":"); serial_put_u32(rep.raw_blocks_verified);
            serial_puts(",\"super_root_sha256\":\""); serial_put_hex(rep.super_root_sha256, 32u);
            serial_puts("\"}\n");
        } else if (str_startswith(line, "CATALYTIC_XOR")) {
            uint8_t mask = (uint8_t)(parse_u32_hex_or_dec(line + 13) & 0xFFu);
            if (mask == 0u) mask = 0x5Au;
            if (rep.first_4k_tensor_off == 0u || rep.first_4k_tensor_len == 0u) {
                serial_puts("{\"cmd\":\"CATALYTIC_XOR\",\"ok\":false,\"error\":\"no_4k_tape\"}\n");
            } else {
                uint32_t ck = 0u;
                uint8_t pre[32], post[32];
                int crc = hfs5_guest_catalytic_borrow(
                    img + rep.first_4k_tensor_off, rep.first_4k_tensor_len, mask, &ck, pre, post
                );
                serial_puts("{\"cmd\":\"CATALYTIC_XOR\",\"ok\":");
                serial_puts(crc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"mask\":"); serial_put_u32((uint32_t)mask);
                serial_puts(",\"checksum\":"); serial_put_u32(ck);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(pre, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(post, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "PHASE_CONJ")) {
            uint32_t k = parse_u32_hex_or_dec(line + 10) & 3u;
            if (rep.first_4k_tensor_off == 0u || rep.first_4k_tensor_len == 0u) {
                serial_puts("{\"cmd\":\"PHASE_CONJ\",\"ok\":false,\"error\":\"no_4k_tape\"}\n");
            } else {
                int32_t fre = 0, fim = 0;
                uint8_t pre[32], post[32];
                int prc = hfs5_guest_phase_conjugate_catalytic_k(
                    img + rep.first_4k_tensor_off, rep.first_4k_tensor_len, k, &fre, &fim, pre, post
                );
                serial_puts("{\"cmd\":\"PHASE_CONJ\",\"ok\":");
                serial_puts(prc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"quarter_turns\":"); serial_put_u32(k);
                serial_puts(",\"fringe_re\":"); serial_put_i32(fre);
                serial_puts(",\"fringe_im\":"); serial_put_i32(fim);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(pre, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(post, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "SPC_LOOKUP ")) {
            const char *hx = line + 11;
            if (hx[0] == '@' && hx[1] == 'H' && hx[2] == ':') hx += 3;
            uint8_t pfx[6];
            int ok_hex = 1;
            for (uint32_t i = 0; i < 6u; ++i) {
                int hi = hex_nibble(hx[i * 2u]);
                int lo = hex_nibble(hx[i * 2u + 1u]);
                if (hi < 0 || lo < 0) { ok_hex = 0; break; }
                pfx[i] = (uint8_t)((hi << 4) | lo);
            }
            if (!ok_hex) {
                serial_puts("{\"cmd\":\"SPC_LOOKUP\",\"ok\":false,\"error\":\"bad_hex12\"}\n");
            } else {
                hfs5_guest_block_hit_t hit;
                int lrc = hfs5_guest_spc_lookup_prefix(img, img_len, pfx, &hit);
                serial_puts("{\"cmd\":\"SPC_LOOKUP\",\"ok\":");
                serial_puts((lrc == HFS5_GUEST_OK && hit.found) ? "true" : "false");
                serial_puts(",\"found\":"); serial_puts(hit.found ? "true" : "false");
                serial_puts(",\"block_off\":"); serial_put_u32(hit.block_off);
                serial_puts(",\"payload_off\":"); serial_put_u32(hit.payload_off);
                serial_puts(",\"raw_len\":"); serial_put_u32(hit.raw_len);
                serial_puts(",\"btype\":"); serial_put_u32((uint32_t)hit.btype);
                serial_puts(",\"sha256\":\""); serial_put_hex(hit.raw_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "CHAR_DEMOD")) {
            uint32_t ck = parse_u32_hex_or_dec(line + 10) & 255u;
            if (rep.first_4k_tensor_off == 0u || rep.first_4k_tensor_len < 512u) {
                serial_puts("{\"cmd\":\"CHAR_DEMOD\",\"ok\":false,\"error\":\"no_4k_tape\"}\n");
            } else {
                uint32_t proj = 0u;
                uint8_t pre[32], post[32];
                int drc = hfs5_guest_grh_char_demod_mod257(
                    img + rep.first_4k_tensor_off, rep.first_4k_tensor_len, ck, &proj, pre, post
                );
                serial_puts("{\"cmd\":\"CHAR_DEMOD\",\"ok\":");
                serial_puts(drc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"prime_p\":257,\"char_k\":"); serial_put_u32(ck);
                serial_puts(",\"proj_mod257\":"); serial_put_u32(proj);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(pre, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(post, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "MOBIUS_CHECK")) {
            const char *p1 = line + 12;
            uint32_t s1 = parse_u32_hex_or_dec(p1) & 255u;
            while (*p1 == ' ') ++p1;
            while (*p1 && *p1 != ' ') ++p1;
            uint32_t s2 = parse_u32_hex_or_dec(p1) & 255u;
            if (rep.first_4k_tensor_off == 0u || rep.first_4k_tensor_len < 512u) {
                serial_puts("{\"cmd\":\"MOBIUS_CHECK\",\"ok\":false,\"error\":\"no_4k_tape\"}\n");
            } else {
                uint32_t mob = 0u;
                uint8_t pre[32], post[32];
                int mrc = hfs5_guest_mobius_coset_mod257(
                    img + rep.first_4k_tensor_off, rep.first_4k_tensor_len, s1, s2, &mob, pre, post
                );
                serial_puts("{\"cmd\":\"MOBIUS_CHECK\",\"ok\":");
                serial_puts(mrc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"shift1\":"); serial_put_u32(s1);
                serial_puts(",\"shift2\":"); serial_put_u32(s2);
                serial_puts(",\"mobius_mod257\":"); serial_put_u32(mob);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(pre, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(post, 32u);
                serial_puts("\"}\n");
            }
        } else {
            serial_puts("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
        }
    }
}
"""


def build_qemu_rpc_kernel(build_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compile the hardware-paged zero-AVX/zero-SSE bare-metal HFS5 RPC tape-machine ELF."""
    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    header = _THIS_DIR / "hfs5_guest.h"
    elf_path = bdir / "hfs5_rpc_machine.elf"
    boot_s = bdir / "boot_rpc.S"
    main_c = bdir / "guest_rpc.c"
    lds = bdir / "linker_rpc.ld"
    boot_o = bdir / "boot_rpc.o"
    main_o = bdir / "guest_rpc.o"

    boot_s.write_text(_BOOT_S, encoding="ascii")
    main_c.write_text(_GUEST_RPC_C, encoding="ascii")
    lds.write_text(_LINKER_LDS, encoding="ascii")

    subprocess.run(
        ["clang", "--target=i386-elf", "-c", str(boot_s), "-o", str(boot_o)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "clang",
            "--target=i386-elf",
            "-ffreestanding",
            "-nostdlib",
            "-fno-pic",
            "-fno-pie",
            "-fno-stack-protector",
            "-O2",
            "-std=c11",
            "-mno-sse",
            "-mno-sse2",
            "-mno-avx",
            "-mno-avx2",
            "-mno-mmx",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(_THIS_DIR),
            "-c",
            str(main_c),
            "-o",
            str(main_o),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["ld", "-m", "elf_i386", "-T", str(lds), "-nostdlib", str(boot_o), str(main_o), "-o", str(elf_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    banned_hits = 0
    if shutil.which("objdump"):
        dis = subprocess.run(["objdump", "-d", str(elf_path)], check=True, capture_output=True, text=True).stdout
        banned_hits = len(_BANNED_INSN_RE.findall(dis))
        if banned_hits != 0:
            raise RuntimeError(f"Banned SIMD/AVX instruction detected in freestanding RPC ELF: {banned_hits}")

    return {
        "elf_path": str(elf_path),
        "elf_bytes": elf_path.stat().st_size,
        "header_sha256": sha256_hex(header.read_bytes()),
        "banned_simd_avx_insns": banned_hits,
    }


def run_qemu_tape_rpc(
    holo_path: Path,
    commands: Sequence[str],
    timeout_s: float = 15.0,
    build_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Boot the hardware-paged bare-metal QEMU .holo tape machine and run live serial RPC commands."""
    p = Path(holo_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Cartridge .holo file not found: {p}")
    if not qemu_toolchain_available():
        raise RuntimeError("QEMU bare-metal toolchain requires qemu-system-x86_64, clang, and ld")

    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    kinfo = build_qemu_rpc_kernel(build_dir=bdir)
    run_cwd, initrd_arg, tmp_copy = _prepare_space_safe_initrd(p, bdir)
    mem_mb = max(64, int((p.stat().st_size // (1024 * 1024)) + 48))

    cmd = [
        "qemu-system-x86_64",
        "-m",
        f"{mem_mb}M",
        "-kernel",
        kinfo["elf_path"],
        "-initrd",
        initrd_arg,
        "-display",
        "none",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-no-reboot",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ]
    script_lines = [str(c).strip() for c in commands if str(c).strip()]
    if not script_lines or script_lines[-1] != "QUIT":
        script_lines.append("QUIT")

    t0 = time.perf_counter()
    ready_info: Optional[Dict[str, Any]] = None
    responses: List[Dict[str, Any]] = []
    proc = subprocess.Popen(
        cmd,
        cwd=run_cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        # Wait for HFS5_RPC_READY banner before sending interactive RPC lines (zero dropped UART bytes!)
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if s.startswith("HFS5_RPC_READY "):
                ready_info = json.loads(s[len("HFS5_RPC_READY ") :])
                break
        if ready_info is not None:
            for c_line in script_lines:
                proc.stdin.write(c_line + "\n")
                proc.stdin.flush()
                rline = proc.stdout.readline()
                if not rline:
                    break
                rs = rline.strip()
                if rs.startswith("{") and rs.endswith("}"):
                    responses.append(json.loads(rs))
        proc.stdin.close()
        proc.wait(timeout=timeout_s)
        vm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception:
        proc.kill()
        proc.wait(timeout=5.0)
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            stderr_txt = proc.stderr.read()
            proc.stderr.close()
        else:
            stderr_txt = ""
        if tmp_copy is not None and tmp_copy.exists():
            tmp_copy.unlink()

    if ready_info is None:
        raise RuntimeError(
            f"QEMU RPC machine did not emit HFS5_RPC_READY (rc={proc.returncode}): stderr={stderr_txt[:300]!r}"
        )

    return {
        "ok": bool(ready_info.get("ok", False)) and all(bool(r.get("ok", False)) for r in responses),
        "qemu_vm_ms": vm_ms,
        "kernel_elf_bytes": kinfo["elf_bytes"],
        "kernel_banned_simd_avx_insns": kinfo["banned_simd_avx_insns"],
        "boot": ready_info,
        "responses": responses,
    }
