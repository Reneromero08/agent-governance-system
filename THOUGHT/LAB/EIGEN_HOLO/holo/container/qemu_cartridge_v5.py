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
from typing import Any, Dict, Optional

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


def run_qemu_cartridge_verify(
    holo_path: Path,
    timeout_s: float = 15.0,
    build_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Boot real qemu-system-x86_64 with `holo_path` mapped as a bare-metal cartridge."""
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

    mem_mb = max(32, int((p.stat().st_size // (1024 * 1024)) + 32))
    cmd = [
        "qemu-system-x86_64",
        "-m",
        f"{mem_mb}M",
        "-kernel",
        kinfo["elf_path"],
        "-initrd",
        str(p),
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
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
    vm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
