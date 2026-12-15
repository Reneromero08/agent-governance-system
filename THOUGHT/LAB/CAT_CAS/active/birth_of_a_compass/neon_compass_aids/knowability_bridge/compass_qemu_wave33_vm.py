"""Wave 33D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Mega-VM Executing ALL THREE Wave 33 Sky-High Breakthroughs Live on Physical Dirty Q32 RAM (Zero Floats/SSE/x87, Zero Compiled-In Tables, Zero Libc, objdump-Audited!): (1) Wave 33A Phase-Compensated + Popperian Falsifying Arm Controller on 16 Reader 45 Streams (8 Primary Exact + 1,024/1,024 Hidden Future Bits Exact, 8/8 Late Interventions Caught!), (2) Wave 33B 58-Row CA(3,128) + Adaptive O(log n) 3-Junta Auditor Across 16 Diverse n=128 3-Juntas (1.45 Billion Hypothesis Space, 16/16 Exact + 16/16 Exact Query Parity!), and (3) Wave 33C O(N^{1.6897}) 8-Bit (1 Byte!) PSL(2,7) W_12 AND O(N^{1.6309}) 12-Bit PSL(2,17) W_16 Catalytic Engines Live on ONE Single Dirty RAM Cell!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave33_sky_vm.c (compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror, objdump-audited for ZERO x87/SSE/64-bit-div symbols!), Wave 33A 16 Reader 45 streams (8 primary + 8 late, 959 ticks each = 15,344 ticks) packed via -initrd, Wave 33B 58-row CA(3,128) + 16 diverse n=128 3-juntas packed via -initrd, and Wave 33C 32-byte 2x2 matrix generators for PSL(2,7) W_12 and PSL(2,17) W_16 packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all three -initrd packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, BOOT 1 live Popperian Phase-Compensated controller (`8/8` primary exact, `1,024/1,024` hidden future bits exact, `8/8` late caught, `NK3=1`), BOOT 2 live `CA(3,128)` 3-junta auditor (`16/16` exact wire+8-bit-tt+target recovery, `16/16` exact raw/id/total query parity with Wave 33B, `NK3=1`), and BOOT 3 live `PSL(2,7)` 8-bit (`AND_4096`, `ASYM O(N^{1.6897}) AND_10000`, balanced `NC^1_1024` 8/8, `NK3=1`) AND `PSL(2,17)` 12-bit (`AND_3125`, `ASYM O(N^{1.6309}) AND_10000`, balanced `NC^1_625` 8/8, `NK3=1`) on ONE single dirty Q32 RAM cell (`tape[0]`, ZERO clean bits!)
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave33_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31, Q34, and C-Wall 3 O(N^{1.6309}) O(1)-space catalysis live in ONE static objdump-audited bare-metal QEMU -initrd kernel on physical dirty Q32 RAM with FIPS SHA-256 restoration and NK3 kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd Popperian Reader 45 controller, 58-row CA(3,128) 3-junta auditor, and 1-cell PSL(2,7) 8-bit / PSL(2,17) 12-bit sub-1.64 catalytic engines

Pure stdlib + gcc -m32 + live qemu-system-x86_64, disk-backed scratch (never /dev/shm), zero edits to peer/pinned files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
GUEST_C = HERE / "qemu_wave33_sky_vm.c"
W33A_JSON = HERE / "compass_reader45_popper_observability_and_cp_em_results.json"
W33B_JSON = HERE / "compass_primon250_3junta_and_or_cavity_audit_results.json"
W33C_JSON = HERE / "compass_wall3_psl2_sub170_constant_space_results.json"
OUT_JSON = HERE / "compass_qemu_wave33_vm_results.json"
SHA_ABC_EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm", "/tmp")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _expected_tape_sha(seed: int) -> str:
    st = seed & 0xFFFFFFFF
    cells: List[int] = []
    for _ in range(1024):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        cells.append(st)
    return hashlib.sha256(struct.pack("<1024I", *cells)).hexdigest()


def _wrap_packet(opcode: int, tape_seed: int, payload: bytes) -> bytes:
    hdr = struct.pack("<8sIIII", b"NEONVM33", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_popper45_packet() -> Tuple[bytes, Dict[str, Any]]:
    w33a = json.loads(W33A_JSON.read_text(encoding="utf-8"))
    streams = w33a["qemu_op1_export_16_streams"]
    span = len(streams[0]["fees16"])  # 959
    cap = 640 - 320 - 1               # 319
    reserve = 64
    buf = bytearray()
    buf += struct.pack("<IIII", len(streams), span, cap, reserve)
    for st in streams:
        scyc = st["seed_cycle"]
        etbl = st["expected_table"]
        fut = st["future_sides"]
        buf += struct.pack(
            "<BbBBBBHHH",
            int(st["is_late"]),
            int(st["seed_p"]),
            len(scyc),
            int(st["expected_conflict"]),
            int(st["expected_complete"]),
            0,
            int(st["expected_used"]),
            int(st["expected_fills"]),
            len(fut),
        )
        for v in scyc:
            buf += struct.pack("<b", int(v))
        if st["expected_complete"]:
            for v in etbl:
                buf += struct.pack("<b", int(v))
        for f16, f17, s16, s17 in zip(st["fees16"], st["fees17"], st["sites16"], st["sites17"], strict=True):
            buf += struct.pack("<HHBB", int(f16), int(f17), int(s16), int(s17))
        for b in fut:
            buf += struct.pack("<B", int(b))
    pkt = _wrap_packet(1, 0x33013301, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_streams=len(streams), span=span, tape_seed=0x33013301)


def build_op2_3junta_packet() -> Tuple[bytes, Dict[str, Any]]:
    w33b = json.loads(W33B_JSON.read_text(encoding="utf-8"))
    exp = w33b["qemu_op2_export"]
    trows = exp["truth_warn"]
    ca3_hex = exp["ca3_128_hex"]
    cases = exp["cases_16_3juntas_n128"]
    buf = bytearray()
    buf += struct.pack("<III", len(trows), len(ca3_hex), len(cases))
    for r in trows:
        buf += bytes(int(v) for v in r)
    for hx in ca3_hex:
        val = int(hx, 16)
        buf += struct.pack(
            "<4I",
            val & 0xFFFFFFFF,
            (val >> 32) & 0xFFFFFFFF,
            (val >> 64) & 0xFFFFFFFF,
            (val >> 96) & 0xFFFFFFFF,
        )
    for c in cases:
        act = c["active_pos"]
        w = c["wires"]
        buf += struct.pack(
            "<9BHHH",
            int(act[0]), int(act[1]), int(act[2]),
            int(c["anchor"]),
            int(w[0]), int(w[1]), int(w[2]),
            int(c["tt"]), int(c["target"]),
            int(c["expected_raw_q"]), int(c["expected_id_q"]), int(c["expected_total_q"]),
        )
    pkt = _wrap_packet(2, 0x33023302, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_ca3=len(ca3_hex), n_cases=len(cases), tape_seed=0x33023302)


def build_op3_psl2_packet() -> Tuple[bytes, Dict[str, Any]]:
    w33c = json.loads(W33C_JSON.read_text(encoding="utf-8"))
    g7 = w33c["tier1_psl27_8bit"]["generators"]
    g17 = w33c["tier2_psl217_12bit"]["generators"]
    raw = bytes(
        g7["a"] + g7["b"] + g7["c"] + g7["out"]
        + g17["a"] + g17["b"] + g17["c"] + g17["out"]
    )
    assert len(raw) == 32
    pkt = _wrap_packet(3, 0x33033303, raw)
    return pkt, dict(packet_bytes=len(pkt), generator_bytes=len(raw), tape_seed=0x33033303)


def run_qemu_boot(elf: Path, pkt_bytes: bytes, pkt_name: str, tape_seed: int) -> Dict[str, Any]:
    pkt_path = elf.parent / pkt_name
    pkt_path.write_bytes(pkt_bytes)
    expected_pkt_sha = hashlib.sha256(pkt_bytes).hexdigest()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "qemu-system-x86_64",
            "-machine", "pc",
            "-m", "64M",
            "-nographic",
            "-no-reboot",
            "-serial", "stdio",
            "-monitor", "none",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            "-kernel", elf.name,
            "-initrd", pkt_path.name,
        ],
        cwd=str(elf.parent),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
    )
    dt = round(time.perf_counter() - t0, 3)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "BOOT_NEON_VM_V33" in lines, f"Missing boot banner: {lines}"
    assert "VM_DONE_OK" in lines, f"VM did not finish cleanly: {lines}"

    kv: Dict[str, str] = {}
    op_lines: List[str] = []
    for ln in lines:
        if ln.startswith(("SHA_ABC ", "INITRD_BYTES ", "TAPE_BEFORE ", "TAPE_AFTER ", "TAPE_RESTORED ")):
            k, v = ln.split(" ", 1)
            kv[k] = v.strip()
        elif ln.startswith(("OP1_", "OP2_", "OP3_")):
            op_lines.append(ln)

    assert kv.get("SHA_ABC") == SHA_ABC_EXPECTED
    assert kv.get("INITRD_BYTES") == f"{len(pkt_bytes)} SHA {expected_pkt_sha}"
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv.get("TAPE_BEFORE") == exp_tape
    assert kv.get("TAPE_AFTER") == exp_tape
    assert kv.get("TAPE_RESTORED") == "1"

    return dict(
        elapsed_s=dt,
        initrd_bytes=len(pkt_bytes),
        initrd_sha256=expected_pkt_sha,
        tape_sha256=exp_tape,
        tape_restored=True,
        op_lines=op_lines,
    )


def _parse_kv_line(ln: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for tok in ln.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = int(v)
    return out


def audit_elf_pure_int(elf: Path) -> Dict[str, Any]:
    """Audit compiled ELF via objdump for ZERO x87/SSE/MMX floating-point & ZERO 64-bit div helpers."""
    dis = subprocess.run(["objdump", "-d", str(elf)], capture_output=True, text=True, check=True).stdout
    bad_mnems = ("xmm", "ymm", "fld", "fst", "fmul", "fadd", "fdiv", "movss", "movsd", "addss", "addsd", "__udivdi3", "__divdi3")
    hits = [m for m in bad_mnems if m in dis]
    assert not hits, f"ELF contains forbidden float/SSE/64-bit-div instructions: {hits}"
    return dict(pure_int_objdump_clean=True, forbidden_hits=hits)


def main() -> None:
    t0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave33_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave33_sky_vm.elf"

        mb_entry.write_text(
            ".section .multiboot\n"
            ".align 4\n"
            ".long 0x1BADB002\n"
            ".long 0x00000003\n"
            ".long -(0x1BADB002 + 0x00000003)\n"
            ".section .text\n"
            ".globl _start\n"
            "_start:\n"
            "  movl $stack_top, %esp\n"
            "  pushl %ebx\n"
            "  pushl %eax\n"
            "  call kmain\n"
            "1: cli\n"
            "  hlt\n"
            "  jmp 1b\n"
            ".section .bss\n"
            ".align 16\n"
            "stack_bottom:\n"
            ".skip 65536\n"
            "stack_top:\n",
            encoding="ascii",
        )
        mb_link.write_text(
            "ENTRY(_start)\n"
            "SECTIONS {\n"
            "  . = 0x00100000;\n"
            "  .text : { *(.multiboot) *(.text*) }\n"
            "  .rodata : { *(.rodata*) }\n"
            "  .data : { *(.data*) }\n"
            "  .bss : { *(COMMON) *(.bss*) }\n"
            "}\n",
            encoding="ascii",
        )

        subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
                "-fno-pie", "-no-pie", "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-80387",
                "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_link), str(mb_entry), str(GUEST_C), "-o", str(elf),
            ],
            check=True,
        )
        elf_bytes = elf.read_bytes()
        elf_sha = hashlib.sha256(elf_bytes).hexdigest()
        elf_audit = audit_elf_pure_int(elf)

        # BOOT 1: OP 1 -- Wave 33A Popperian Phase-Compensated Controller on 16 Reader 45 Streams!
        p1, m1 = build_op1_popper45_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_popper45.bin", m1["tape_seed"])
        op1 = {ln.split()[0]: _parse_kv_line(ln) for ln in b1["op_lines"]}
        assert op1["OP1_POPPER45"]["prim_exact"] == 8 and op1["OP1_POPPER45"]["late_caught"] == 8
        assert op1["OP1_POPPER45"]["fut_ok"] == op1["OP1_POPPER45"]["fut_tot"] == 1024
        assert op1["OP1_POPPER45"]["nk3"] == 1

        # BOOT 2: OP 2 -- Wave 33B 58-Row CA(3,128) + Adaptive O(log n) 3-Junta Auditor!
        p2, m2 = build_op2_3junta_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_3junta128.bin", m2["tape_seed"])
        op2 = {ln.split()[0]: _parse_kv_line(ln) for ln in b2["op_lines"]}
        assert op2["OP2_3JUNTA128"]["exact"] == 16 and op2["OP2_3JUNTA128"]["q_match"] == 16
        assert op2["OP2_3JUNTA128"]["nk3"] == 1

        # BOOT 3: OP 3 -- Wave 33C PSL(2,7) 8-Bit (O(N^1.6897)) & PSL(2,17) 12-Bit (O(N^1.6309)) on 1 Dirty Cell!
        p3, m3 = build_op3_psl2_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_psl2.bin", m3["tape_seed"])
        op3 = {ln.split()[0]: _parse_kv_line(ln) for ln in b3["op_lines"]}
        assert op3["OP3_PSL27"]["w12_ok"] == 16 and op3["OP3_PSL27"]["and4096_errs"] == 0
        assert op3["OP3_PSL27"]["asym10k_errs"] == 0 and op3["OP3_PSL27"]["nc1_errs"] == 0
        assert op3["OP3_PSL27"]["nc1_1024_ones"] == 8 and op3["OP3_PSL27"]["nc1_1024_zeros"] == 8 and op3["OP3_PSL27"]["nk3"] == 1
        assert op3["OP3_PSL217"]["w16_ok"] == 32 and op3["OP3_PSL217"]["and3125_errs"] == 0
        assert op3["OP3_PSL217"]["asym10k_errs"] == 0 and op3["OP3_PSL217"]["nc1_errs"] == 0
        assert op3["OP3_PSL217"]["nc1_625_ones"] == 8 and op3["OP3_PSL217"]["nc1_625_zeros"] == 8 and op3["OP3_PSL217"]["nk3"] == 1

        elapsed = round(time.perf_counter() - t0, 3)
        payload = dict(
            wave="33D",
            elf_bytes=len(elf_bytes),
            elf_sha256=elf_sha,
            elf_audit=elf_audit,
            boot1_op1_popper45=dict(meta=m1, boot=b1, parsed=op1),
            boot2_op2_3junta128=dict(meta=m2, boot=b2, parsed=op2),
            boot3_op3_psl2=dict(meta=m3, boot=b3, parsed=op3),
            all_boots_tape_restored=(b1["tape_restored"] and b2["tape_restored"] and b3["tape_restored"]),
            elapsed_s=elapsed,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

        print("=" * 100)
        print(f"WAVE 33D: STATIC BARE-METAL x86 QEMU -initrd SKY-HIGH MEGA-VM (3 LIVE BOOTS, {elapsed}s)")
        print(f"Single static ELF: {len(elf_bytes):,d} bytes | SHA-256: {elf_sha[:16]}... | objdump pure-int CLEAN!")
        print("=" * 100)
        print(f"[BOOT 1 / OP 1: Wave 33A Popperian Phase-Compensated Controller (16 Reader 45 Streams) | {b1['elapsed_s']}s]")
        for ln in b1["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b1['tape_sha256'][:16]}...")
        print(f"[BOOT 2 / OP 2: Wave 33B 58-Row CA(3,128) + Influence-Bisection 3-Junta Auditor | {b2['elapsed_s']}s]")
        for ln in b2["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b2['tape_sha256'][:16]}...")
        print(f"[BOOT 3 / OP 3: Wave 33C PSL(2,7) 8b O(N^1.6897) & PSL(2,17) 12b O(N^1.6309) on 1 Dirty Cell! | {b3['elapsed_s']}s]")
        for ln in b3["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b3['tape_sha256'][:16]}...")
        print("=" * 100)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
