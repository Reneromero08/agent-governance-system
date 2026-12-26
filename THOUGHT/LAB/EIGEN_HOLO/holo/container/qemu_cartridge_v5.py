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


# ---------------------------------------------------------------------------
# Phase 24 Mountain 3+1+2: Bare-Metal MMU #PF + RFC-8032 Ed25519 + Q16-RevGRU
#                          + Non-Abelian S_5 Dirty-Tape QEMU Appliance
# ---------------------------------------------------------------------------

_APPLIANCE_BOOT_S = """.section .multiboot,"a"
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
.global isr_pf_stub
.global hw_try_write_u8
.extern hfs5_kmain
.extern g_pf_caught
.extern g_pf_cr2
.extern g_pf_err
.extern g_pf_recover_eip

_start:
    cli
    movl $stack_top, %esp
    pushl %ebx
    pushl %eax
    call hfs5_kmain
1:
    hlt
    jmp 1b

/* Real x86 hardware #PF (Interrupt 14) trap handler with clean recovery */
isr_pf_stub:
    pushl %eax
    movl 4(%esp), %eax
    movl %eax, g_pf_err
    movl %cr2, %eax
    movl %eax, g_pf_cr2
    movl $1, g_pf_caught
    movl g_pf_recover_eip, %eax
    movl %eax, 8(%esp)
    popl %eax
    addl $4, %esp
    iret

/* int hw_try_write_u8(volatile uint8_t *addr, uint8_t val) -> 0 if OK, 1 if #PF caught */
hw_try_write_u8:
    movl $0, g_pf_caught
    movl $0, g_pf_cr2
    movl $0, g_pf_err
    movl $.Lpf_recover, g_pf_recover_eip
    movl 4(%esp), %ecx
    movb 8(%esp), %dl
    movb %dl, (%ecx)
    movl $0, %eax
    ret
.Lpf_recover:
    movl $1, %eax
    ret
"""

_GUEST_APPLIANCE_C = r"""#include <stdint.h>
#include "hfs5_appliance_guest.h"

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

typedef struct __attribute__((packed)) {
    uint16_t off_lo;
    uint16_t selector;
    uint8_t  zero;
    uint8_t  type_attr;
    uint16_t off_hi;
} idt_entry_t;

typedef struct __attribute__((packed)) {
    uint16_t limit;
    uint32_t base;
} idtr_t;

/* 64 MiB 1:1 identity-mapped hardware paging tables */
static uint32_t g_pg_dir[1024] __attribute__((aligned(4096)));
static uint32_t g_pg_tables[16][1024] __attribute__((aligned(4096)));
/* Clean-RAM cliff arena: Page 0 (4096 B) RW clean budget, Page 1 (4096 B) UNMAPPED GUARD PAGE! */
static uint8_t g_snap_arena[8192] __attribute__((aligned(4096)));
/* Token stream buffer (up to 4096 tokens) */
static uint8_t g_tok_buf[4096];
static idt_entry_t g_idt[256] __attribute__((aligned(16)));

extern uint8_t _kernel_end[];
extern void isr_pf_stub(void);
extern int hw_try_write_u8(volatile uint8_t *addr, uint8_t val);

volatile uint32_t g_pf_caught = 0u;
volatile uint32_t g_pf_cr2 = 0u;
volatile uint32_t g_pf_err = 0u;
volatile uint32_t g_pf_recover_eip = 0u;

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

static void install_idt_pf(void) {
    uint16_t cs_sel = 0x0008u;
    __asm__ __volatile__("movw %%cs, %0" : "=r"(cs_sel));
    for (uint32_t i = 0; i < 256u; ++i) {
        g_idt[i].off_lo = 0u;
        g_idt[i].selector = 0u;
        g_idt[i].zero = 0u;
        g_idt[i].type_attr = 0u;
        g_idt[i].off_hi = 0u;
    }
    uint32_t handler = (uint32_t)(uintptr_t)&isr_pf_stub;
    g_idt[14].off_lo = (uint16_t)(handler & 0xFFFFu);
    g_idt[14].selector = cs_sel;
    g_idt[14].zero = 0u;
    g_idt[14].type_attr = 0x8Eu; /* Present, DPL=0, 32-bit interrupt gate */
    g_idt[14].off_hi = (uint16_t)((handler >> 16) & 0xFFFFu);

    idtr_t idtr;
    idtr.limit = (uint16_t)(sizeof(g_idt) - 1u);
    idtr.base = (uint32_t)(uintptr_t)&g_idt[0];
    __asm__ __volatile__("lidt %0" : : "m"(idtr));
}

static void enable_appliance_mmu(
    uint32_t mod_start,
    uint32_t mod_end,
    uint32_t tape_start,
    uint32_t tape_end,
    uint32_t guard_page_addr,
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
    uint32_t guard_pg = guard_page_addr >> 12;

    for (uint32_t d = 0; d < 1024u; ++d) g_pg_dir[d] = 0u;
    for (uint32_t t = 0; t < 16u; ++t) {
        for (uint32_t p = 0; p < 1024u; ++p) {
            uint32_t pg = (t << 10) | p;
            uint32_t addr = pg << 12;
            uint32_t flags = 0x03u; /* Present + RW */
            if (pg == guard_pg) {
                flags = 0x00u; /* UNMAPPED HARDWARE GUARD PAGE! */
            } else if (pg >= ro_pg0 && pg < ro_pg1 && pg >= k_end_pg) {
                if (tape_end > tape_start && pg >= rw_pg0 && pg < rw_pg1) {
                    flags = 0x03u; /* Designated 4K catalytic dirty-tape window: RW */
                    rw_cnt += 1u;
                } else {
                    flags = 0x01u; /* Immutable .holo headers/weights/sig: Hardware RO! */
                    ro_cnt += 1u;
                }
            }
            g_pg_tables[t][p] = (flags == 0x00u) ? 0u : (addr | flags);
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

static uint32_t parse_u32_next(const char **pp) {
    const char *s = *pp;
    while (*s == ' ') ++s;
    uint32_t v = 0u;
    while (*s >= '0' && *s <= '9') {
        v = v * 10u + (uint32_t)(*s - '0');
        ++s;
    }
    *pp = s;
    return v;
}

static int32_t parse_i32_next(const char **pp) {
    const char *s = *pp;
    while (*s == ' ') ++s;
    int neg = 0;
    if (*s == '-') {
        neg = 1;
        ++s;
    }
    uint32_t v = 0u;
    while (*s >= '0' && *s <= '9') {
        v = v * 10u + (uint32_t)(*s - '0');
        ++s;
    }
    *pp = s;
    return neg ? -(int32_t)v : (int32_t)v;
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

    hfs5_magic_blk_t rq_blk, ed_blk, pm_blk, cp_blk, cs_blk, dr_blk;
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "RQ16", &rq_blk);
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "ED25", &ed_blk);
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "PMCM", &pm_blk);
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "CPWS", &cp_blk);
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "CPSC", &cs_blk);
    (void)hfs5_guest_find_raw_magic_block(img, img_len, "DRMR", &dr_blk);

    /* Bare-metal RFC-8032 Ed25519 verification BEFORE mounting model, Primon, or Compass execution! */
    int ed25519_checked = 0;
    int ed25519_ok = 0;
    const hfs5_magic_blk_t *signed_target = dr_blk.found ? &dr_blk :
        (rq_blk.found ? &rq_blk :
        (pm_blk.found ? &pm_blk : (cp_blk.found ? &cp_blk : (cs_blk.found ? &cs_blk : (const hfs5_magic_blk_t *)0))));
    if (init_rc == HFS5_GUEST_OK && signed_target != (const hfs5_magic_blk_t *)0 && ed_blk.found && ed_blk.raw_len >= 132u) {
        ed25519_checked = 1;
        const uint8_t *ed = img + ed_blk.payload_off;
        const uint8_t *pk32 = ed + 4u;
        const uint8_t *sig64 = ed + 36u;
        const uint8_t *env_sha32 = ed + 100u;
        uint8_t actual_w_sha32[32];
        hfs5_guest_sha256(img + signed_target->payload_off, signed_target->raw_len, actual_w_sha32);
        if (hfs5_guest_ct_eq32(actual_w_sha32, env_sha32) &&
            hfs5_guest_ed25519_verify_msg32(sig64, actual_w_sha32, pk32) == HFS5_GUEST_OK) {
            ed25519_ok = 1;
        } else {
            ed25519_ok = 0;
            init_rc = HFS5_GUEST_ERR_TAMPER;
        }
    }

    install_idt_pf();
    uint32_t ro_pages = 0u, rw_tape_pages = 0u;
    uint32_t tape_start = (rep.first_4k_tensor_off != 0u)
        ? (mod->mod_start + rep.first_4k_tensor_off) : 0u;
    uint32_t tape_end = (tape_start != 0u) ? (tape_start + rep.first_4k_tensor_len) : 0u;
    uint32_t guard_addr = (uint32_t)(uintptr_t)&g_snap_arena[4096];
    enable_appliance_mmu(
        mod->mod_start, mod->mod_end, tape_start, tape_end, guard_addr, &ro_pages, &rw_tape_pages
    );
    uint32_t cr0 = read_cr0();
    int cr0_pg = ((cr0 & 0x80000000u) != 0u) ? 1 : 0;
    int cr0_wp = ((cr0 & 0x00010000u) != 0u) ? 1 : 0;

    serial_puts("HFS5_APPLIANCE_READY {\"ok\":");
    serial_puts(init_rc == HFS5_GUEST_OK ? "true" : "false");
    serial_puts(",\"rc\":"); serial_put_i32(init_rc);
    serial_puts(",\"cr0_pg\":"); serial_put_u32((uint32_t)cr0_pg);
    serial_puts(",\"cr0_wp\":"); serial_put_u32((uint32_t)cr0_wp);
    serial_puts(",\"ro_pages\":"); serial_put_u32(ro_pages);
    serial_puts(",\"rw_tape_pages\":"); serial_put_u32(rw_tape_pages);
    serial_puts(",\"guard_addr\":"); serial_put_u32(guard_addr);
    serial_puts(",\"rq16_found\":"); serial_puts(rq_blk.found ? "true" : "false");
    serial_puts(",\"pmcm_found\":"); serial_puts(pm_blk.found ? "true" : "false");
    serial_puts(",\"cpws_found\":"); serial_puts(cp_blk.found ? "true" : "false");
    serial_puts(",\"cpsc_found\":"); serial_puts(cs_blk.found ? "true" : "false");
    serial_puts(",\"drmr_found\":"); serial_puts(dr_blk.found ? "true" : "false");
    serial_puts(",\"ed25519_checked\":"); serial_puts(ed25519_checked ? "true" : "false");
    serial_puts(",\"ed25519_ok\":"); serial_puts(ed25519_ok ? "true" : "false");
    serial_puts("}\n");

    uint32_t tok_len = 0u;
    uint32_t obs_len = 0u;
    static uint8_t g_obs_buf[4096];
    static char line[4352];
    for (;;) {
        (void)serial_readline(line, sizeof(line));
        if (str_eq(line, "QUIT")) {
            serial_puts("{\"cmd\":\"QUIT\",\"ok\":true}\n");
            qemu_exit(0);
        } else if (str_startswith(line, "VERIFY_ED25519_PK ")) {
            /* Verify ED25 block against an externally supplied trusted 64-hex public key */
            const char *hx = line + 18;
            uint8_t trusted_pk[32];
            int ok_hex = 1;
            for (uint32_t i = 0; i < 32u; ++i) {
                int hi = hex_nibble(hx[i * 2u]);
                int lo = hex_nibble(hx[i * 2u + 1u]);
                if (hi < 0 || lo < 0) { ok_hex = 0; break; }
                trusted_pk[i] = (uint8_t)((hi << 4) | lo);
            }
            int v_ok = 0;
            if (ok_hex && signed_target != (const hfs5_magic_blk_t *)0 && ed_blk.found && ed_blk.raw_len >= 132u) {
                const uint8_t *ed = img + ed_blk.payload_off;
                const uint8_t *sig64 = ed + 36u;
                uint8_t w_sha32[32];
                hfs5_guest_sha256(img + signed_target->payload_off, signed_target->raw_len, w_sha32);
                if (hfs5_guest_ed25519_verify_msg32(sig64, w_sha32, trusted_pk) == HFS5_GUEST_OK) {
                    v_ok = 1;
                }
            }
            serial_puts("{\"cmd\":\"VERIFY_ED25519_PK\",\"ok\":");
            serial_puts(v_ok ? "true" : "false");
            serial_puts(",\"rc\":"); serial_put_i32(v_ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER);
            serial_puts("}\n");
        } else if (str_eq(line, "FAULT_WRITE_RO")) {
            volatile uint8_t *target = rq_blk.found
                ? (volatile uint8_t *)(img + rq_blk.payload_off)
                : (volatile uint8_t *)img;
            int faulted = hw_try_write_u8(target, 0xFFu);
            serial_puts("{\"cmd\":\"FAULT_WRITE_RO\",\"ok\":");
            serial_puts(faulted ? "true" : "false");
            serial_puts(",\"hw_page_fault\":"); serial_puts(faulted ? "true" : "false");
            serial_puts(",\"vector\":14,\"err_code\":"); serial_put_u32(g_pf_err);
            serial_puts(",\"cr2\":"); serial_put_u32(g_pf_cr2);
            serial_puts(",\"target_addr\":"); serial_put_u32((uint32_t)(uintptr_t)target);
            serial_puts("}\n");
        } else if (str_startswith(line, "BASELINE_SNAP_CLIFF ")) {
            const char *pp = line + 20;
            uint32_t t_steps = parse_u32_next(&pp);
            uint32_t b_per_step = parse_u32_next(&pp);
            if (b_per_step == 0u) b_per_step = 128u;
            int faulted = 0;
            uint32_t completed = 0u;
            for (uint32_t step = 0; step < t_steps; ++step) {
                uint32_t off = step * b_per_step;
                uint32_t end_off = off + b_per_step;
                /* Touch start & end byte of each step's snapshot record inside g_snap_arena */
                if (hw_try_write_u8(&g_snap_arena[off], (uint8_t)(step & 0xFFu))) {
                    faulted = 1;
                    break;
                }
                if (hw_try_write_u8(&g_snap_arena[end_off - 1u], (uint8_t)(step & 0xFFu))) {
                    faulted = 1;
                    break;
                }
                completed = step + 1u;
            }
            serial_puts("{\"cmd\":\"BASELINE_SNAP_CLIFF\",\"ok\":");
            serial_puts(!faulted ? "true" : "false");
            serial_puts(",\"t_requested\":"); serial_put_u32(t_steps);
            serial_puts(",\"bytes_per_step\":"); serial_put_u32(b_per_step);
            serial_puts(",\"steps_completed\":"); serial_put_u32(completed);
            serial_puts(",\"hw_page_fault\":"); serial_puts(faulted ? "true" : "false");
            serial_puts(",\"err_code\":"); serial_put_u32(g_pf_err);
            serial_puts(",\"cr2\":"); serial_put_u32(g_pf_cr2);
            serial_puts(",\"guard_addr\":"); serial_put_u32(guard_addr);
            serial_puts("}\n");
        } else if (str_startswith(line, "LOAD_TOKENS ")) {
            const char *s = line + 12;
            tok_len = 0u;
            while (*s && tok_len < 4096u) {
                if (*s >= '0' && *s <= '9') {
                    g_tok_buf[tok_len++] = (uint8_t)(*s - '0');
                }
                ++s;
            }
            serial_puts("{\"cmd\":\"LOAD_TOKENS\",\"ok\":true,\"tok_len\":");
            serial_put_u32(tok_len);
            serial_puts("}\n");
        } else if (str_startswith(line, "LOAD_OBS ")) {
            const char *s = line + 9;
            obs_len = 0u;
            while (*s && obs_len < 4096u) {
                if (*s >= '0' && *s <= '9') {
                    g_obs_buf[obs_len++] = (uint8_t)(*s - '0');
                }
                ++s;
            }
            serial_puts("{\"cmd\":\"LOAD_OBS\",\"ok\":true,\"obs_len\":");
            serial_put_u32(obs_len);
            serial_puts("}\n");
        } else if (str_startswith(line, "BUDDY_Q16_RUN ")) {
            const char *pp = line + 14;
            uint32_t mode = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (!rq_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u || tok_len == 0u) {
                serial_puts("{\"cmd\":\"BUDDY_Q16_RUN\",\"ok\":false,\"rc\":-12,\"error\":\"unverified_or_empty\"}\n");
            } else {
                hfs5_rq16_run_report_t rrep;
                int brc = hfs5_guest_rq16_run_and_rollback(
                    img + rq_blk.payload_off,
                    rq_blk.raw_len,
                    g_tok_buf,
                    tok_len,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    &g_snap_arena[0],
                    4096u,
                    (int)mode,
                    (int)kill_skip,
                    &rrep
                );
                serial_puts("{\"cmd\":\"BUDDY_Q16_RUN\",\"ok\":");
                serial_puts(brc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(brc);
                serial_puts(",\"mode\":"); serial_put_u32(mode);
                serial_puts(",\"n_steps\":"); serial_put_u32(rrep.n_steps);
                serial_puts(",\"total_dumped_bits\":"); serial_put_u32(rrep.total_dumped_bits);
                serial_puts(",\"entropy_sink_bytes\":"); serial_put_u32(rrep.entropy_sink_bytes);
                serial_puts(",\"final_pred\":"); serial_put_u32(rrep.final_pred);
                serial_puts(",\"final_logits_q16\":[");
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (c > 0u) serial_putc(',');
                    serial_put_i32(rrep.final_logits[c]);
                }
                serial_puts("],\"max_state_err\":"); serial_put_u32(rrep.max_state_err);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(rrep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(rrep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "S5_PINGPONG_CAT ")) {
            const char *pp = line + 16;
            uint32_t width = parse_u32_next(&pp);
            uint32_t sweeps = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (rep.first_4k_tensor_off == 0u || width == 0u || width > rep.first_4k_tensor_len) {
                serial_puts("{\"cmd\":\"S5_PINGPONG_CAT\",\"ok\":false,\"rc\":-1}\n");
            } else {
                uint8_t fperm[5];
                uint32_t fcrc = 0u;
                uint8_t pre[32], post[32];
                int src = hfs5_guest_s5_pingpong_catalytic(
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    width,
                    sweeps,
                    (int)kill_skip,
                    fperm,
                    &fcrc,
                    pre,
                    post
                );
                serial_puts("{\"cmd\":\"S5_PINGPONG_CAT\",\"ok\":");
                serial_puts(src == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(src);
                serial_puts(",\"width\":"); serial_put_u32(width);
                serial_puts(",\"sweeps\":"); serial_put_u32(sweeps);
                serial_puts(",\"final_perm\":[");
                for (uint32_t k = 0; k < 5u; ++k) {
                    if (k > 0u) serial_putc(',');
                    serial_put_u32((uint32_t)fperm[k]);
                }
                serial_puts("],\"final_tape_crc\":"); serial_put_u32(fcrc);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(pre, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(post, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "NEOBUS_Z64_CAT ")) {
            const char *pp = line + 15;
            uint32_t inc_seed = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"NEOBUS_Z64_CAT\",\"ok\":false,\"rc\":-1}\n");
            } else {
                hfs5_neobus_z64_report_t zrep;
                int zrc = hfs5_guest_neobus_z64_catalytic(
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    inc_seed,
                    (int)kill_skip,
                    &zrep
                );
                serial_puts("{\"cmd\":\"NEOBUS_Z64_CAT\",\"ok\":");
                serial_puts(zrc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(zrc);
                serial_puts(",\"n_words\":"); serial_put_u32(zrep.n_words);
                serial_puts(",\"clean_acc_bytes\":"); serial_put_u32(zrep.clean_acc_bytes);
                serial_puts(",\"backup_bytes\":"); serial_put_u32(zrep.backup_bytes);
                serial_puts(",\"max_diff_nonzero\":"); serial_put_u32(zrep.max_diff_nonzero);
                serial_puts(",\"out_lo32\":[");
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (c > 0u) serial_putc(',');
                    serial_put_u32(zrep.out_lo32[c]);
                }
                serial_puts("],\"pre_sha256\":\""); serial_put_hex(zrep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(zrep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "CATOS_B3_SWAR ")) {
            const char *pp = line + 14;
            uint32_t x0 = parse_u32_next(&pp) & 7u;
            uint32_t x1 = parse_u32_next(&pp) & 7u;
            uint32_t kill_skip = parse_u32_next(&pp);
            if (rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"CATOS_B3_SWAR\",\"ok\":false,\"rc\":-1}\n");
            } else {
                hfs5_catos_b3_report_t brep;
                int brc = hfs5_guest_catos_b3_swar_catalytic(
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    x0,
                    x1,
                    (int)kill_skip,
                    &brep
                );
                serial_puts("{\"cmd\":\"CATOS_B3_SWAR\",\"ok\":");
                serial_puts(brc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(brc);
                serial_puts(",\"exhaustive_restore_errs\":"); serial_put_u32(brep.exhaustive_restore_errs);
                serial_puts(",\"exhaustive_monomial_errs\":"); serial_put_u32(brep.exhaustive_monomial_errs);
                serial_puts(",\"swar_groups\":"); serial_put_u32(brep.swar_groups);
                serial_puts(",\"swar_evals\":"); serial_put_u32(brep.swar_evals);
                serial_puts(",\"swar_cubic_errs\":"); serial_put_u32(brep.swar_cubic_errs);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(brep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(brep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "DELTA3_CUBIC_CAT ")) {
            const char *pp = line + 17;
            uint32_t xv = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"DELTA3_CUBIC_CAT\",\"ok\":false,\"rc\":-1}\n");
            } else {
                hfs5_delta3_report_t drep;
                int drc = hfs5_guest_delta3_cubic_catalytic(
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    xv,
                    (int)kill_skip,
                    &drep
                );
                serial_puts("{\"cmd\":\"DELTA3_CUBIC_CAT\",\"ok\":");
                serial_puts(drc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(drc);
                serial_puts(",\"cubic_exact_words\":"); serial_put_u32(drep.cubic_exact_words);
                serial_puts(",\"total_words\":"); serial_put_u32(drep.total_words);
                serial_puts(",\"deg4_leaked_words\":"); serial_put_u32(drep.deg4_leaked_words);
                serial_puts(",\"sample_cubic_lo32\":"); serial_put_u32(drep.sample_cubic_lo32);
                serial_puts(",\"expected_cubic_lo32\":"); serial_put_u32(drep.expected_cubic_lo32);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(drep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(drep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_EVAL ")) {
            const char *pp = line + 13;
            uint32_t nw = parse_u32_next(&pp);
            if (nw > HFS5_COMPASS_MAX_WORLDS) nw = HFS5_COMPASS_MAX_WORLDS;
            int32_t sig = parse_i32_next(&pp);
            uint32_t w_oth = parse_u32_next(&pp);
            uint32_t u_conv = parse_u32_next(&pp);
            uint32_t p_con = parse_u32_next(&pp);
            uint32_t c_prb = parse_u32_next(&pp);
            uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
            uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
            int32_t best_l2[HFS5_COMPASS_MAX_WORLDS];
            int32_t run_l2[HFS5_COMPASS_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                alive[w] = parse_u32_next(&pp);
                best_act[w] = parse_u32_next(&pp);
                best_l2[w] = parse_i32_next(&pp);
                run_l2[w] = parse_i32_next(&pp);
            }
            hfs5_compass_eval_report_t crep;
            hfs5_guest_compass_eval_q16(
                nw, alive, best_act, best_l2, run_l2, sig, w_oth, u_conv, p_con, c_prb, &crep
            );
            serial_puts("{\"cmd\":\"COMPASS_EVAL\",\"ok\":true,\"decision\":");
            serial_put_u32(crep.decision);
            serial_puts(",\"reason_code\":"); serial_put_u32(crep.reason_code);
            serial_puts(",\"m_alive\":"); serial_put_u32(crep.m_alive);
            serial_puts(",\"injected_rival\":"); serial_put_u32(crep.injected_rival);
            serial_puts(",\"unanimous\":"); serial_put_u32(crep.unanimous);
            serial_puts(",\"chosen_action\":"); serial_put_i32(crep.chosen_action);
            serial_puts(",\"min_margin_q16\":"); serial_put_i32(crep.min_margin_q16);
            serial_puts(",\"s_min_q16\":"); serial_put_u32(crep.s_min_q16);
            serial_puts("}\n");
        } else if (str_startswith(line, "COMPASS_SCORE_PROBE ")) {
            const char *pp = line + 20;
            uint32_t nw = parse_u32_next(&pp);
            uint32_t na = parse_u32_next(&pp);
            if (nw > HFS5_COMPASS_MAX_WORLDS) nw = HFS5_COMPASS_MAX_WORLDS;
            if (na > HFS5_COMPASS_MAX_ACTIONS) na = HFS5_COMPASS_MAX_ACTIONS;
            uint32_t rel = parse_u32_next(&pp);
            uint32_t c_con = parse_u32_next(&pp);
            uint32_t gam = parse_u32_next(&pp);
            int32_t eps_ev = parse_i32_next(&pp);
            uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
            uint32_t pi_q[HFS5_COMPASS_MAX_WORLDS];
            uint32_t pc_q[HFS5_COMPASS_MAX_WORLDS];
            uint32_t pe_q[HFS5_COMPASS_MAX_WORLDS];
            uint32_t pn_q[HFS5_COMPASS_MAX_WORLDS];
            uint32_t adist[HFS5_COMPASS_MAX_WORLDS][HFS5_COMPASS_MAX_ACTIONS];
            for (uint32_t w = 0u; w < nw; ++w) {
                alive[w] = parse_u32_next(&pp);
                pi_q[w] = parse_u32_next(&pp);
                pc_q[w] = parse_u32_next(&pp);
                pe_q[w] = parse_u32_next(&pp);
                pn_q[w] = parse_u32_next(&pp);
                for (uint32_t a = 0u; a < na; ++a) {
                    adist[w][a] = parse_u32_next(&pp);
                }
            }
            hfs5_compass_probe_report_t prep;
            hfs5_guest_compass_score_probe_q16(
                nw, na, alive, pi_q, adist, pc_q, pe_q, pn_q, rel, c_con, gam, eps_ev, &prep
            );
            serial_puts("{\"cmd\":\"COMPASS_SCORE_PROBE\",\"ok\":true,\"accepted\":");
            serial_put_u32(prep.accepted);
            serial_puts(",\"eg_q16\":"); serial_put_i32(prep.eg_q16);
            serial_puts(",\"d_pre_q16\":"); serial_put_i32(prep.d_pre_q16);
            serial_puts(",\"d_post_q16\":"); serial_put_i32(prep.d_post_q16);
            serial_puts(",\"delta_d_q16\":"); serial_put_i32(prep.delta_d_q16);
            serial_puts(",\"score_q16\":"); serial_put_i32(prep.score_q16);
            serial_puts(",\"pi_post_q16\":[");
            for (uint32_t w = 0u; w < nw; ++w) {
                if (w > 0u) serial_putc(',');
                serial_put_u32(prep.pi_post_q16[w]);
            }
            serial_puts("]}\n");
        } else if (str_startswith(line, "PRIMON_COMMIT_VERIFY ")) {
            const char *pp = line + 21;
            uint32_t zc[4];
            for (uint32_t k = 0u; k < 4u; ++k) zc[k] = parse_u32_next(&pp);
            if (!pm_blk.found || !ed25519_ok) {
                serial_puts("{\"cmd\":\"PRIMON_COMMIT_VERIFY\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_pmcm\"}\n");
            } else {
                hfs5_primon_verify_report_t pv;
                int prc = hfs5_guest_primon_commit_verify(
                    img + pm_blk.payload_off, pm_blk.raw_len, ed25519_ok, zc, &pv
                );
                serial_puts("{\"cmd\":\"PRIMON_COMMIT_VERIFY\",\"ok\":");
                serial_puts(prc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(prc);
                serial_puts(",\"ed25519_ok\":true,\"level\":"); serial_put_u32(pv.level);
                serial_puts(",\"bracket_ok\":"); serial_puts(pv.bracket_ok ? "true" : "false");
                serial_puts(",\"sturm_ok\":"); serial_puts(pv.sturm_ok ? "true" : "false");
                serial_puts(",\"field_prime\":"); serial_put_u32(pv.field_prime);
                serial_puts(",\"poly_degree\":"); serial_put_u32(pv.poly_degree);
                serial_puts(",\"evaded\":"); serial_puts(pv.evaded ? "true" : "false");
                serial_puts(",\"detected_oldspace\":"); serial_puts(pv.detected_oldspace ? "true" : "false");
                serial_puts(",\"evals\":[");
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (k > 0u) serial_putc(',');
                    serial_put_u32(pv.evals[k]);
                }
                serial_puts("]}\n");
            }
        } else if (str_startswith(line, "COMPASS_BOOT_STEP ")) {
            const char *pp = line + 18;
            uint32_t rel = parse_u32_next(&pp);
            uint32_t c_con = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (!cp_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"COMPASS_BOOT_STEP\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_cpws\"}\n");
            } else {
                const hfs5_cpws_t *cp_hdr = (const hfs5_cpws_t *)(img + cp_blk.payload_off);
                uint32_t nw = cp_hdr->n_worlds;
                if (nw > HFS5_CPWS_MAX_WORLDS) nw = HFS5_CPWS_MAX_WORLDS;
                uint32_t pc_q[HFS5_CPWS_MAX_WORLDS];
                uint32_t pe_q[HFS5_CPWS_MAX_WORLDS];
                uint32_t pn_q[HFS5_CPWS_MAX_WORLDS];
                for (uint32_t w = 0u; w < nw; ++w) {
                    pc_q[w] = parse_u32_next(&pp);
                    pe_q[w] = parse_u32_next(&pp);
                    pn_q[w] = parse_u32_next(&pp);
                }
                hfs5_cpws_boot_step_report_t bsr;
                int brc = hfs5_guest_compass_boot_step(
                    img + cp_blk.payload_off,
                    cp_blk.raw_len,
                    ed25519_ok,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    rel,
                    c_con,
                    (int)kill_skip,
                    pc_q,
                    pe_q,
                    pn_q,
                    &bsr
                );
                serial_puts("{\"cmd\":\"COMPASS_BOOT_STEP\",\"ok\":");
                serial_puts(brc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(brc);
                serial_puts(",\"ed25519_ok\":true,\"n_worlds\":"); serial_put_u32(bsr.n_worlds);
                serial_puts(",\"decision\":"); serial_put_u32(bsr.eval_rep.decision);
                serial_puts(",\"reason_code\":"); serial_put_u32(bsr.eval_rep.reason_code);
                serial_puts(",\"m_alive\":"); serial_put_u32(bsr.eval_rep.m_alive);
                serial_puts(",\"injected_rival\":"); serial_put_u32(bsr.eval_rep.injected_rival);
                serial_puts(",\"unanimous\":"); serial_put_u32(bsr.eval_rep.unanimous);
                serial_puts(",\"chosen_action\":"); serial_put_i32(bsr.eval_rep.chosen_action);
                serial_puts(",\"s_min_q16\":"); serial_put_u32(bsr.eval_rep.s_min_q16);
                serial_puts(",\"probe_accepted\":"); serial_put_u32(bsr.probe_rep.accepted);
                serial_puts(",\"eg_q16\":"); serial_put_i32(bsr.probe_rep.eg_q16);
                serial_puts(",\"d_pre_q16\":"); serial_put_i32(bsr.probe_rep.d_pre_q16);
                serial_puts(",\"d_post_q16\":"); serial_put_i32(bsr.probe_rep.d_post_q16);
                serial_puts(",\"delta_d_q16\":"); serial_put_i32(bsr.probe_rep.delta_d_q16);
                serial_puts(",\"score_q16\":"); serial_put_i32(bsr.probe_rep.score_q16);
                serial_puts(",\"pi_post_q16\":[");
                for (uint32_t w = 0u; w < bsr.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(bsr.probe_rep.pi_post_q16[w]);
                }
                serial_puts("],\"pre_sha256\":\""); serial_put_hex(bsr.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(bsr.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_SESSION ")) {
            const char *pp = line + 16;
            uint32_t reply_mask = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (!cs_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"COMPASS_SESSION\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_cpsc\"}\n");
            } else {
                hfs5_cpsc_session_report_t srep;
                int src = hfs5_guest_compass_session(
                    img + cs_blk.payload_off,
                    cs_blk.raw_len,
                    ed25519_ok,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    reply_mask,
                    (int)kill_skip,
                    &srep
                );
                serial_puts("{\"cmd\":\"COMPASS_SESSION\",\"ok\":");
                serial_puts(src == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(src);
                serial_puts(",\"ed25519_ok\":true,\"rounds_run\":"); serial_put_u32(srep.rounds_run);
                serial_puts(",\"spawned_rivals_total\":"); serial_put_u32(srep.spawned_rivals_total);
                serial_puts(",\"rejected_trap_probes\":"); serial_put_u32(srep.rejected_trap_probes);
                serial_puts(",\"final_n_worlds\":"); serial_put_u32(srep.final_n_worlds);
                serial_puts(",\"final_decision\":"); serial_put_u32(srep.final_eval.decision);
                serial_puts(",\"final_reason_code\":"); serial_put_u32(srep.final_eval.reason_code);
                serial_puts(",\"final_m_alive\":"); serial_put_u32(srep.final_eval.m_alive);
                serial_puts(",\"final_chosen_action\":"); serial_put_i32(srep.final_eval.chosen_action);
                serial_puts(",\"final_s_min_q16\":"); serial_put_u32(srep.final_eval.s_min_q16);
                serial_puts(",\"rounds\":[");
                for (uint32_t r = 0u; r < srep.rounds_run; ++r) {
                    if (r > 0u) serial_putc(',');
                    serial_puts("{\"r\":"); serial_put_u32(srep.rounds[r].round_idx);
                    serial_puts(",\"p\":"); serial_put_u32(srep.rounds[r].chosen_probe);
                    serial_puts(",\"b\":"); serial_put_u32(srep.rounds[r].reply_bit);
                    serial_puts(",\"m_after\":"); serial_put_u32(srep.rounds[r].m_alive_after);
                    serial_puts(",\"spawn\":"); serial_put_u32(srep.rounds[r].spawned_rival);
                    serial_puts(",\"score\":"); serial_put_i32(srep.rounds[r].score_q16);
                    serial_puts(",\"eg\":"); serial_put_i32(srep.rounds[r].eg_exp_q16);
                    serial_putc('}');
                }
                serial_puts("],\"final_pi_q16\":[");
                for (uint32_t w = 0u; w < srep.final_n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(srep.final_pi_q16[w]);
                }
                serial_puts("],\"transcript_sha256\":\""); serial_put_hex(srep.transcript_sha256, 32u);
                serial_puts("\",\"pre_sha256\":\""); serial_put_hex(srep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(srep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_DREAM_RUN ")) {
            const char *pp = line + 18;
            uint32_t mode = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (!dr_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u || tok_len == 0u) {
                serial_puts("{\"cmd\":\"COMPASS_DREAM_RUN\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_drmr\"}\n");
            } else {
                hfs5_drmr_report_t drep;
                int drc = hfs5_guest_compass_dream_run(
                    img + dr_blk.payload_off,
                    dr_blk.raw_len,
                    ed25519_ok,
                    g_tok_buf,
                    tok_len,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    &g_snap_arena[0],
                    4096u,
                    (int)mode,
                    (int)kill_skip,
                    &drep
                );
                serial_puts("{\"cmd\":\"COMPASS_DREAM_RUN\",\"ok\":");
                serial_puts(drc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(drc);
                serial_puts(",\"ed25519_ok\":true,\"n_worlds\":"); serial_put_u32(drep.n_worlds);
                serial_puts(",\"n_steps\":"); serial_put_u32(drep.n_steps);
                serial_puts(",\"act_count\":"); serial_put_u32(drep.act_count);
                serial_puts(",\"probe_count\":"); serial_put_u32(drep.probe_count);
                serial_puts(",\"rollback_events\":"); serial_put_u32(drep.rollback_events);
                serial_puts(",\"rollback_steps_total\":"); serial_put_u32(drep.rollback_steps_total);
                serial_puts(",\"dream_resolved_count\":"); serial_put_u32(drep.dream_resolved_count);
                serial_puts(",\"dream_state_err\":"); serial_put_u32(drep.dream_state_err);
                serial_puts(",\"max_state_err\":"); serial_put_u32(drep.max_state_err);
                serial_puts(",\"total_dumped_bits\":"); serial_put_u32(drep.total_dumped_bits);
                serial_puts(",\"final_decision\":"); serial_put_u32(drep.final_decision);
                serial_puts(",\"final_reason_code\":"); serial_put_u32(drep.final_reason_code);
                serial_puts(",\"final_chosen_action\":"); serial_put_i32(drep.final_chosen_action);
                serial_puts(",\"final_s_min_q16\":"); serial_put_u32(drep.final_s_min_q16);
                serial_puts(",\"final_logits_q16\":[");
                for (uint32_t w = 0u; w < drep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_putc('[');
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        if (c > 0u) serial_putc(',');
                        serial_put_i32(drep.final_logits[w][c]);
                    }
                    serial_putc(']');
                }
                serial_puts("],\"transcript_sha256\":\""); serial_put_hex(drep.transcript_sha256, 32u);
                serial_puts("\",\"pre_sha256\":\""); serial_put_hex(drep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(drep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "CATOS_O2D_COMM ")) {
            const char *pp = line + 15;
            uint32_t sx = parse_u32_next(&pp);
            uint32_t sy = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            if (rep.first_4k_tensor_off == 0u) {
                serial_puts("{\"cmd\":\"CATOS_O2D_COMM\",\"ok\":false,\"rc\":-1}\n");
            } else {
                hfs5_catos_o2d_report_t orep;
                int orc = hfs5_guest_catos_o2d_commutator(
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    sx,
                    sy,
                    (int)kill_skip,
                    &orep
                );
                serial_puts("{\"cmd\":\"CATOS_O2D_COMM\",\"ok\":");
                serial_puts(orc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(orc);
                serial_puts(",\"pairs_processed\":"); serial_put_u32(orep.pairs_processed);
                serial_puts(",\"norm_drift_pairs\":"); serial_put_u32(orep.norm_drift_pairs);
                serial_puts(",\"sign_match_errs\":"); serial_put_u32(orep.sign_match_errs);
                serial_puts(",\"catalytic_dot_xy\":"); serial_put_u32(orep.catalytic_dot_xy);
                serial_puts(",\"expected_dot_xy\":"); serial_put_u32(orep.expected_dot_xy);
                serial_puts(",\"pre_sha256\":\""); serial_put_hex(orep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(orep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_DREAM_STEER ")) {
            const char *pp = line + 20;
            uint32_t mode = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            uint32_t alive_thr = parse_u32_next(&pp);
            if (alive_thr == 0u) alive_thr = 6554u; /* default 0.10 in Q16 */
            if (!dr_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u || tok_len == 0u || obs_len < tok_len) {
                serial_puts("{\"cmd\":\"COMPASS_DREAM_STEER\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_drmr_or_obs\"}\n");
            } else {
                hfs5_drmr_steer_report_t srep;
                int src = hfs5_guest_compass_dream_steer(
                    img + dr_blk.payload_off,
                    dr_blk.raw_len,
                    ed25519_ok,
                    g_tok_buf,
                    g_obs_buf,
                    tok_len,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    &g_snap_arena[0],
                    4096u,
                    alive_thr,
                    (int)mode,
                    (int)kill_skip,
                    &srep
                );
                serial_puts("{\"cmd\":\"COMPASS_DREAM_STEER\",\"ok\":");
                serial_puts(src == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(src);
                serial_puts(",\"ed25519_ok\":true,\"n_worlds\":"); serial_put_u32(srep.n_worlds);
                serial_puts(",\"n_steps\":"); serial_put_u32(srep.n_steps);
                serial_puts(",\"raw_act_count\":"); serial_put_u32(srep.raw_act_count);
                serial_puts(",\"steered_act_count\":"); serial_put_u32(srep.steered_act_count);
                serial_puts(",\"probes_queried\":"); serial_put_u32(srep.probes_queried);
                serial_puts(",\"rollback_events\":"); serial_put_u32(srep.rollback_events);
                serial_puts(",\"rollback_steps_total\":"); serial_put_u32(srep.rollback_steps_total);
                serial_puts(",\"pruned_worlds_count\":"); serial_put_u32(srep.pruned_worlds_count);
                serial_puts(",\"dream_steered_commits\":"); serial_put_u32(srep.dream_steered_commits);
                serial_puts(",\"singleton_guard_triggers\":"); serial_put_u32(srep.singleton_guard_triggers);
                serial_puts(",\"dream_state_err\":"); serial_put_u32(srep.dream_state_err);
                serial_puts(",\"max_state_err\":"); serial_put_u32(srep.max_state_err);
                serial_puts(",\"final_alive_mask\":"); serial_put_u32(srep.final_alive_mask);
                serial_puts(",\"final_pi_q16\":[");
                for (uint32_t w = 0u; w < srep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(srep.final_pi_q16[w]);
                }
                serial_puts("],\"transcript_sha256\":\""); serial_put_hex(srep.transcript_sha256, 32u);
                serial_puts("\",\"pre_sha256\":\""); serial_put_hex(srep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(srep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_DREAM_SELF_HEAL ")) {
            const char *pp = line + 24;
            uint32_t mode = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            uint32_t rule_id = parse_u32_next(&pp);
            uint32_t alive_thr = parse_u32_next(&pp);
            if (rule_id == 0u) rule_id = 1u;
            if (alive_thr == 0u) alive_thr = 6554u;
            if (!dr_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u || tok_len == 0u) {
                serial_puts("{\"cmd\":\"COMPASS_DREAM_SELF_HEAL\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_drmr\"}\n");
            } else {
                hfs5_drmr_self_heal_report_t hrep;
                int hrc = hfs5_guest_compass_dream_self_heal(
                    img + dr_blk.payload_off,
                    dr_blk.raw_len,
                    ed25519_ok,
                    g_tok_buf,
                    tok_len,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    &g_snap_arena[0],
                    4096u,
                    rule_id,
                    alive_thr,
                    (int)mode,
                    (int)kill_skip,
                    &hrep
                );
                serial_puts("{\"cmd\":\"COMPASS_DREAM_SELF_HEAL\",\"ok\":");
                serial_puts(hrc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(hrc);
                serial_puts(",\"ed25519_ok\":true,\"n_worlds\":"); serial_put_u32(hrep.n_worlds);
                serial_puts(",\"n_steps\":"); serial_put_u32(hrep.n_steps);
                serial_puts(",\"rule_id\":"); serial_put_u32(hrep.rule_id);
                serial_puts(",\"raw_act_count\":"); serial_put_u32(hrep.raw_act_count);
                serial_puts(",\"self_healed_act_count\":"); serial_put_u32(hrep.self_healed_act_count);
                serial_puts(",\"rollback_events\":"); serial_put_u32(hrep.rollback_events);
                serial_puts(",\"rollback_steps_total\":"); serial_put_u32(hrep.rollback_steps_total);
                serial_puts(",\"pruned_worlds_count\":"); serial_put_u32(hrep.pruned_worlds_count);
                serial_puts(",\"self_healed_commits\":"); serial_put_u32(hrep.self_healed_commits);
                serial_puts(",\"singleton_guard_triggers\":"); serial_put_u32(hrep.singleton_guard_triggers);
                serial_puts(",\"all_violated_conflict_events\":"); serial_put_u32(hrep.all_violated_conflict_events);
                serial_puts(",\"total_law_violations\":[");
                for (uint32_t w = 0u; w < hrep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(hrep.total_law_violations[w]);
                }
                serial_puts("],\"dream_state_err\":"); serial_put_u32(hrep.dream_state_err);
                serial_puts(",\"max_state_err\":"); serial_put_u32(hrep.max_state_err);
                serial_puts(",\"final_alive_mask\":"); serial_put_u32(hrep.final_alive_mask);
                serial_puts(",\"final_pi_q16\":[");
                for (uint32_t w = 0u; w < hrep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(hrep.final_pi_q16[w]);
                }
                serial_puts("],\"transcript_sha256\":\""); serial_put_hex(hrep.transcript_sha256, 32u);
                serial_puts("\",\"pre_sha256\":\""); serial_put_hex(hrep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(hrep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else if (str_startswith(line, "COMPASS_DREAM_RETRACE ")) {
            const char *pp = line + 22;
            uint32_t mode = parse_u32_next(&pp);
            uint32_t kill_skip = parse_u32_next(&pp);
            uint32_t rule_id = parse_u32_next(&pp);
            uint32_t alive_thr = parse_u32_next(&pp);
            if (rule_id == 0u) rule_id = 1u;
            if (alive_thr == 0u) alive_thr = 6554u;
            if (!dr_blk.found || !ed25519_ok || rep.first_4k_tensor_off == 0u || tok_len == 0u) {
                serial_puts("{\"cmd\":\"COMPASS_DREAM_RETRACE\",\"ok\":false,\"rc\":-12,\"ed25519_ok\":false,\"error\":\"unverified_or_missing_drmr\"}\n");
            } else {
                hfs5_drmr_retrace_report_t rrep;
                int rrc = hfs5_guest_compass_dream_retrace(
                    img + dr_blk.payload_off,
                    dr_blk.raw_len,
                    ed25519_ok,
                    g_tok_buf,
                    tok_len,
                    img + rep.first_4k_tensor_off,
                    rep.first_4k_tensor_len,
                    &g_snap_arena[0],
                    4096u,
                    rule_id,
                    alive_thr,
                    (int)mode,
                    (int)kill_skip,
                    &rrep
                );
                serial_puts("{\"cmd\":\"COMPASS_DREAM_RETRACE\",\"ok\":");
                serial_puts(rrc == HFS5_GUEST_OK ? "true" : "false");
                serial_puts(",\"rc\":"); serial_put_i32(rrc);
                serial_puts(",\"ed25519_ok\":true,\"n_worlds\":"); serial_put_u32(rrep.n_worlds);
                serial_puts(",\"n_steps\":"); serial_put_u32(rrep.n_steps);
                serial_puts(",\"rule_id\":"); serial_put_u32(rrep.rule_id);
                serial_puts(",\"raw_act_count\":"); serial_put_u32(rrep.raw_act_count);
                serial_puts(",\"pass1_act_count\":"); serial_put_u32(rrep.pass1_act_count);
                serial_puts(",\"retraced_act_count\":"); serial_put_u32(rrep.retraced_act_count);
                serial_puts(",\"early_steps_recovered\":"); serial_put_u32(rrep.early_steps_recovered);
                serial_puts(",\"pruned_worlds_count\":"); serial_put_u32(rrep.pruned_worlds_count);
                serial_puts(",\"locally_familiar_steps\":"); serial_put_u32(rrep.locally_familiar_steps);
                serial_puts(",\"joint_consistent_mask\":"); serial_put_u32(rrep.joint_consistent_mask);
                serial_puts(",\"redial_joint_empty\":"); serial_put_u32(rrep.redial_joint_empty);
                serial_puts(",\"retrace_executed\":"); serial_put_u32(rrep.retrace_executed);
                serial_puts(",\"full_law_violations\":[");
                for (uint32_t w = 0u; w < rrep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(rrep.full_law_violations[w]);
                }
                serial_puts("],\"final_alive_mask\":"); serial_put_u32(rrep.final_alive_mask);
                serial_puts(",\"final_pi_q16\":[");
                for (uint32_t w = 0u; w < rrep.n_worlds; ++w) {
                    if (w > 0u) serial_putc(',');
                    serial_put_u32(rrep.final_pi_q16[w]);
                }
                serial_puts("],\"dream_state_err\":"); serial_put_u32(rrep.dream_state_err);
                serial_puts(",\"retrace_state_err\":"); serial_put_u32(rrep.retrace_state_err);
                serial_puts(",\"max_state_err\":"); serial_put_u32(rrep.max_state_err);
                serial_puts(",\"transcript_sha256\":\""); serial_put_hex(rrep.transcript_sha256, 32u);
                serial_puts("\",\"pre_sha256\":\""); serial_put_hex(rrep.pre_sha256, 32u);
                serial_puts("\",\"post_sha256\":\""); serial_put_hex(rrep.post_sha256, 32u);
                serial_puts("\"}\n");
            }
        } else {
            serial_puts("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
        }
    }
}
"""


def build_qemu_appliance_kernel(build_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compile the Phase-24 MMU-#PF + RFC-8032 Ed25519 + Q16-RevGRU + S_5 bare-metal ELF."""
    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    hdr_app = _THIS_DIR / "hfs5_appliance_guest.h"
    elf_path = bdir / "hfs5_appliance.elf"
    boot_s = bdir / "boot_appliance.S"
    main_c = bdir / "guest_appliance.c"
    lds = bdir / "linker_appliance.ld"
    boot_o = bdir / "boot_appliance.o"
    main_o = bdir / "guest_appliance.o"

    boot_s.write_text(_APPLIANCE_BOOT_S, encoding="ascii")
    main_c.write_text(_GUEST_APPLIANCE_C, encoding="ascii")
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
            raise RuntimeError(f"Banned SIMD/AVX instruction detected in freestanding appliance ELF: {banned_hits}")

    return {
        "elf_path": str(elf_path),
        "elf_bytes": elf_path.stat().st_size,
        "appliance_header_sha256": sha256_hex(hdr_app.read_bytes()),
        "banned_simd_avx_insns": banned_hits,
    }


def run_qemu_appliance_rpc(
    holo_path: Path,
    commands: Sequence[str],
    timeout_s: float = 20.0,
    build_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Boot the MMU-#PF + Ed25519 + Q16-RevGRU + S_5 QEMU appliance and execute RPC commands."""
    p = Path(holo_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Cartridge .holo file not found: {p}")
    if not qemu_toolchain_available():
        raise RuntimeError("QEMU bare-metal toolchain requires qemu-system-x86_64, clang, and ld")

    bdir = _QEMU_BUILD_DIR if build_dir is None else Path(build_dir)
    kinfo = build_qemu_appliance_kernel(build_dir=bdir)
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
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if s.startswith("HFS5_APPLIANCE_READY "):
                ready_info = json.loads(s[len("HFS5_APPLIANCE_READY ") :])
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
            f"QEMU appliance did not emit HFS5_APPLIANCE_READY (rc={proc.returncode}): stderr={stderr_txt[:300]!r}"
        )

    return {
        "ok": bool(ready_info.get("ok", False)),
        "qemu_vm_ms": vm_ms,
        "kernel_elf_bytes": kinfo["elf_bytes"],
        "kernel_banned_simd_avx_insns": kinfo["banned_simd_avx_insns"],
        "boot": ready_info,
        "responses": responses,
    }


def pack_generic_rq16_ed25_cartridge(
    rq16_blob: bytes,
    out_path: Path,
    private_key_pem: bytes,
    dirty_tape_bytes: Optional[bytes] = None,
    dirty_tape_seed: int = 25001,
    signer_id: str = "hfs5_appliance_generic",
    note: str = "Signed RQ16+ED25 bare-metal QEMU appliance cartridge",
) -> Dict[str, Any]:
    """Zero-PyTorch adapter packing ANY `RQ16` v1/v2 blob + 4K dirty tape + `ED25` Ed25519 envelope.

    Enables CatChat `tools/neo_bus/` or any pure-NumPy/C99 producer to directly sign and boot
    `.holo` v5 cartridges on `run_qemu_appliance_rpc()` without importing PyTorch.
    """
    import hashlib
    import numpy as np
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from .holo_v5 import HoloDriveV5
    from .proof_v5 import sign_holo_drive
    from .spec_v5 import ALIGN_4K

    if len(rq16_blob) < 28 or rq16_blob[:4] != b"RQ16":
        raise ValueError("rq16_blob must begin with 4-byte magic b'RQ16'")
    priv = serialization.load_pem_private_key(private_key_pem, password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("private_key_pem must be an Ed25519 private key")
    raw_pub32 = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    w_sha32 = hashlib.sha256(rq16_blob).digest()
    raw_sig64 = priv.sign(w_sha32)
    ed25_env = b"ED25" + raw_pub32 + raw_sig64 + w_sha32

    if dirty_tape_bytes is None:
        rng = np.random.default_rng(int(dirty_tape_seed))
        dirty_arr = rng.integers(0, 256, size=(4096,), dtype=np.uint8)
    else:
        if len(dirty_tape_bytes) != 4096:
            raise ValueError("dirty_tape_bytes must be exactly 4096 bytes")
        dirty_arr = np.frombuffer(dirty_tape_bytes, dtype=np.uint8).copy()

    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()

    drv = HoloDriveV5.create(p, tenant_id=25, note=note)
    try:
        drv.put_tensor("dirty_tape_4k", dirty_arr, compress=False, alignment=ALIGN_4K)
        drv.put_tensor("rq16_weights", np.frombuffer(rq16_blob, dtype=np.uint8).copy(), compress=False, alignment=ALIGN_4K)
        drv.put_tensor("ed25519_env", np.frombuffer(ed25_env, dtype=np.uint8).copy(), compress=False, alignment=ALIGN_4K)
        cinfo = drv.commit(note="pack generic RQ16 + 4K dirty tape + ED25")
    finally:
        drv.close()

    sig_info = sign_holo_drive(p, private_key_pem, signer_id=signer_id, note=note)
    return {
        "ok": True,
        "path": str(p),
        "file_bytes": int(p.stat().st_size),
        "rq16_blob_bytes": len(rq16_blob),
        "rq16_weights_sha256": w_sha32.hex(),
        "dirty_tape_sha256": hashlib.sha256(dirty_arr.tobytes()).hexdigest(),
        "ed25519_pubkey_hex": raw_pub32.hex(),
        "ed25519_sig_hex": raw_sig64.hex(),
        "base_generation": int(cinfo["generation"]),
        "signed_generation": int(sig_info["signature_commit_generation"]),
        "super_root_sha256": str(sig_info["signature_commit_super_root_sha256"]),
    }
