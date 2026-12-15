"""Wave 34D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Sky-Piercing Mega-VM Executing ALL THREE Wave 34 Breakthroughs Live on Physical Dirty Q32 RAM (Zero Floats/SSE/x87, Zero Compiled-In Tables, Zero Libc, objdump-Audited!): (1) Wave 34A Zero-Warmup Minimax Calendar + Cold-Start Popperian Refuter on 16 Real Compass Reader 47 Streams (Bit-Exact Issued & Paid Parity, 100% Hidden Future Exact, 0 Stress False Alarms, NK3=1), (2) Wave 34B Pure-Integer GF(2053) Berlekamp-Massey + Chien Signed-Cancellation Breaker on 16 Adversarial Zero-Sum Cases (Including Adjacent 8-Fault Zero-Sum Cluster, 16/16 Exact, NK3=1), and (3) Wave 34C Sub-1.40 O(1)-Space SL(11,2) O(N^1.5000), SL(19,2) O(N^1.4242), and SL(35,2) O(N^1.3631) Palindromic-Square Catalytic Engines Executing AND_100,000 + Balanced NC^1 Directly on Physical Dirty RAM (ZERO Clean Bits, NK3=1, FIPS 180-4 SHA-256 RAM Restoration!).

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave34_sky_vm.c (compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror, objdump-audited for ZERO x87/SSE/64-bit-div symbols!), Wave 34A 200-arm minimax calendar + 16 real Reader 47 streams packed via -initrd, Wave 34B 16 GF(2053) zero-sum syndromes packed via -initrd, and Wave 34C critical permille thresholds packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all three -initrd packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, BOOT 1 Wave 34A zero-warmup cold-start refuter (`16/16` issued/paid match, `100%` future bits exact, `0` stress issued, `NK3=1`), BOOT 2 Wave 34B `GF(2053)` Berlekamp-Massey (`16/16` exact locations & signed amplitudes, `13/13` zero-sum broken, `NK3=1`), and BOOT 3 Wave 34C `SL(11,2)`, `SL(19,2)`, and `SL(35,2)` running `AND_100,000` + balanced `NC^1` (`8/8`) directly on physical dirty Q32 RAM (`0` clean bits, `0` errors, `NK3=1`)
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave34_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31, Q34, and C-Wall 3 sub-1.40 O(1)-space catalysis live in ONE static objdump-audited bare-metal QEMU -initrd kernel on physical dirty Q32 RAM with FIPS SHA-256 restoration and NK3 kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd zero-warmup Reader 47/48 refuter, GF(2053) signed-cancellation breaker, and SL(11,2)/SL(19,2)/SL(35,2) sub-1.40 catalytic engines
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
GUEST_C = HERE / "qemu_wave34_sky_vm.c"
W34A_JSON = HERE / "compass_reader48_zero_warmup_minimax_calendar_results.json"
W34B_JSON = HERE / "compass_primon251_vandermonde_signed_or_breaker_results.json"
W34C_JSON = HERE / "compass_wall3_slm2_sub140_million_input_results.json"
OUT_JSON = HERE / "compass_qemu_wave34_vm_results.json"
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
    hdr = struct.pack("<8sIIII", b"NEONVM34", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def _pack_signs_2bit(seq: List[int]) -> bytes:
    n_bytes = (len(seq) + 3) // 4
    out = bytearray(n_bytes)
    for t, v in enumerate(seq):
        code = 1 if v > 0 else (2 if v < 0 else 0)
        out[t >> 2] |= code << ((t & 3) * 2)
    return bytes(out)


def build_op1_cold48_packet() -> Tuple[bytes, Dict[str, Any]]:
    w34a = json.loads(W34A_JSON.read_text(encoding="utf-8"))
    cal = w34a["neon_calendar_200_arms"]
    streams = w34a["qemu_op1_export_16_streams"]
    width = len(streams[0]["s16"]) + 1  # 4096
    buf = bytearray()
    buf += struct.pack("<III", len(streams), len(cal), width)
    buf += bytes(int(a) for a in cal)
    exp_exact_sum = 0
    exp_issued_sum = 0
    for st in streams:
        is_stress = 1 if st["kind"] in ("fair", "outside", "late") else 0
        exp_issued_sum += int(st["expected_issued"])
        exp_exact_sum += int(st["expected_exact"])
        buf += struct.pack(
            "<BBBBH",
            is_stress,
            int(st["expected_issued"]),
            int(st["expected_exact"]),
            int(st["expected_restarts"]),
            int(st["expected_paid"]),
        )
        for v in st["future_signs"]:
            buf += struct.pack("<b", int(v))
        buf += _pack_signs_2bit(st["s16"])
        buf += _pack_signs_2bit(st["s17"])
    pkt = _wrap_packet(1, 0x34013401, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt),
        n_streams=len(streams),
        cal_len=len(cal),
        exp_issued_sum=exp_issued_sum,
        exp_exact_sum=exp_exact_sum,
        tape_seed=0x34013401,
    )


def build_op2_gf2053_packet() -> Tuple[bytes, Dict[str, Any]]:
    w34b = json.loads(W34B_JSON.read_text(encoding="utf-8"))
    cases = w34b["layer3_gf2053_berlekamp_massey_pure_int"]["qemu_op2_export_16_cases"]
    buf = bytearray()
    buf += struct.pack("<I", len(cases))
    exp_zerosum = 0
    for c in cases:
        s = int(c["s"])
        syn = c["syndrome"]
        faults = c["expected_faults"]
        if s > 0 and int(syn[0]) == 0:
            exp_zerosum += 1
        buf += struct.pack("<BB", s, len(syn))
        for v in syn:
            buf += struct.pack("<H", int(v))
        for loc, _ in faults:
            buf += struct.pack("<H", int(loc))
        for _, amp in faults:
            buf += struct.pack("<b", int(amp))
    pkt = _wrap_packet(2, 0x34023402, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt),
        n_cases=len(cases),
        exp_zerosum=exp_zerosum,
        tape_seed=0x34023402,
    )


def _critical_p_permille(fanin: int, depth: int) -> int:
    def eval_prob(p: float) -> float:
        cur = p
        for lv in range(depth):
            is_or = ((depth - 1 - lv) % 2 == 0)
            cur = (1.0 - (1.0 - cur) ** fanin) if is_or else (cur**fanin)
        return cur

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_prob(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return int(round(1000.0 * 0.5 * (lo + hi)))


def build_op3_slm2_packet() -> Tuple[bytes, Dict[str, Any]]:
    # Confirm Wave 34C results artifact exists before booting OP3
    assert W34C_JSON.exists(), "Missing Wave 34C results JSON"
    pm10 = _critical_p_permille(10, 3)
    pm18 = _critical_p_permille(18, 3)
    pm34 = _critical_p_permille(34, 2)
    raw = struct.pack("<III", pm10, pm18, pm34)
    pkt = _wrap_packet(3, 0x34033403, raw)
    return pkt, dict(
        packet_bytes=len(pkt),
        pm10=pm10,
        pm18=pm18,
        pm34=pm34,
        tape_seed=0x34033403,
    )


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
    assert "BOOT_NEON_VM_V34" in lines, f"Missing boot banner: {lines}"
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
    bad_mnems = ("xmm", "ymm", "fld", "fst", "fmul", "fadd", "fdiv", "movss", "movsd", "addss", "addsd", "__udivdi3", "__divdi3", "__umoddi3", "__moddi3")
    hits = [m for m in bad_mnems if m in dis]
    assert not hits, f"ELF contains forbidden float/SSE/64-bit-div instructions: {hits}"
    return dict(pure_int_objdump_clean=True, forbidden_hits=hits)


def main() -> None:
    t0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave34_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave34_sky_vm.elf"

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

        # BOOT 1: OP 1 -- Wave 34A Zero-Warmup Minimax Calendar + Cold-Start Popperian Refuter
        p1, m1 = build_op1_cold48_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_cold48.bin", m1["tape_seed"])
        op1 = {ln.split()[0]: _parse_kv_line(ln) for ln in b1["op_lines"]}
        assert op1["OP1_COLD48"]["issued_match"] == 16 and op1["OP1_COLD48"]["paid_match"] == 16
        assert op1["OP1_COLD48"]["exact_ok"] == m1["exp_exact_sum"]
        assert op1["OP1_COLD48"]["stress_issued"] == 0
        assert op1["OP1_COLD48"]["fut_ok"] == op1["OP1_COLD48"]["fut_tot"] == 128 * m1["exp_issued_sum"]
        assert op1["OP1_COLD48"]["nk3"] == 1

        # BOOT 2: OP 2 -- Wave 34B Pure-Integer GF(2053) Berlekamp-Massey + Chien
        p2, m2 = build_op2_gf2053_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_gf2053.bin", m2["tape_seed"])
        op2 = {ln.split()[0]: _parse_kv_line(ln) for ln in b2["op_lines"]}
        assert op2["OP2_GF2053"]["exact"] == 16 and op2["OP2_GF2053"]["zerosum_broken"] == m2["exp_zerosum"]
        assert op2["OP2_GF2053"]["nk3"] == 1

        # BOOT 3: OP 3 -- Wave 34C Sub-1.40 SL(11,2), SL(19,2), SL(35,2) Directly on Dirty Q32 RAM!
        p3, m3 = build_op3_slm2_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_slm2.bin", m3["tape_seed"])
        op3 = {ln.split()[0]: _parse_kv_line(ln) for ln in b3["op_lines"]}
        assert op3["OP3_SL11"]["gate_ok"] == 1024 and op3["OP3_SL11"]["and_errs"] == 0
        assert op3["OP3_SL11"]["ones"] == 8 and op3["OP3_SL11"]["zeros"] == 8 and op3["OP3_SL11"]["nc1_errs"] == 0 and op3["OP3_SL11"]["nk3"] == 1
        assert op3["OP3_SL19"]["gate_ok"] == 19 and op3["OP3_SL19"]["and_errs"] == 0
        assert op3["OP3_SL19"]["ones"] == 8 and op3["OP3_SL19"]["zeros"] == 8 and op3["OP3_SL19"]["nc1_errs"] == 0 and op3["OP3_SL19"]["nk3"] == 1
        assert op3["OP3_SL35"]["gate_ok"] == 35 and op3["OP3_SL35"]["and_errs"] == 0
        assert op3["OP3_SL35"]["ones"] == 8 and op3["OP3_SL35"]["zeros"] == 8 and op3["OP3_SL35"]["nc1_errs"] == 0 and op3["OP3_SL35"]["nk3"] == 1

        elapsed = round(time.perf_counter() - t0, 3)
        payload = dict(
            wave="34D",
            elf_bytes=len(elf_bytes),
            elf_sha256=elf_sha,
            elf_audit=elf_audit,
            boot1_op1_cold48=dict(meta=m1, boot=b1, parsed=op1),
            boot2_op2_gf2053=dict(meta=m2, boot=b2, parsed=op2),
            boot3_op3_slm2=dict(meta=m3, boot=b3, parsed=op3),
            all_boots_tape_restored=(b1["tape_restored"] and b2["tape_restored"] and b3["tape_restored"]),
            elapsed_s=elapsed,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

        print("=" * 100)
        print(f"WAVE 34D: STATIC BARE-METAL x86 QEMU -initrd SKY-PIERCING MEGA-VM (3 LIVE BOOTS, {elapsed}s)")
        print(f"Single static ELF: {len(elf_bytes):,d} bytes | SHA-256: {elf_sha[:16]}... | objdump pure-int CLEAN!")
        print("=" * 100)
        print(f"[BOOT 1 / OP 1: Wave 34A Zero-Warmup Minimax Refuter (16 Reader 47 Streams) | {b1['elapsed_s']}s]")
        for ln in b1["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b1['tape_sha256'][:16]}...")
        print(f"[BOOT 2 / OP 2: Wave 34B Pure-Int GF(2053) Berlekamp-Massey + Chien (16 Zero-Sum) | {b2['elapsed_s']}s]")
        for ln in b2["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b2['tape_sha256'][:16]}...")
        print(f"[BOOT 3 / OP 3: Wave 34C Sub-1.40 SL(11,2)/SL(19,2)/SL(35,2) AND_100k on Dirty RAM! | {b3['elapsed_s']}s]")
        for ln in b3["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b3['tape_sha256'][:16]}...")
        print("=" * 100)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
