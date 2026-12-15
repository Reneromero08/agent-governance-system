"""Wave 32C: Static Bare-Metal x86 QEMU 10.2.1 -initrd Mega-VM Executing ALL THREE Wave 32 Breakthroughs Live on Physical Dirty Q32 RAM: (1) Wave 32A 16/16 Primon review247 Catalyst + 16/16 n=128 Saturation-Silent ordered2 Bit-Plane Half-Space Audit (0/16 Saturation-First Control, 653,626-Hypothesis Space!), (2) Wave 32B Pure-Integer Unsupervised MDL-EM Phase Clock Compiler XOR-Borrowed on 704 Dirty RAM Cells Solving 12 Compass (3,2)-Poisoned Primary Streams Live (1,536/1,536 Hidden Future Bits Exact!), and (3) Wave 32B Jitter-Guarded VOI Zero-Queue Ring-Buffer Q8 Compass Across 20 Real Metered Streams (15,360 Jobs, 0 Skips, 0 Shifts, 20/20 Bit-Exact Host Parity)!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave32_compass_vm.c (ZERO compiled-in problem tables, ZERO libc, ZERO libm, ZERO floats, ZERO 64-bit division, compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -Wall -Wextra -Werror), Wave 32A 16 review247 catalyst/clean layouts + 16 n=128 saturation-silent ordered2 cases packed via -initrd, Wave 32B 12 real Compass (3,2)-poisoned 640-job causal trails + 128-job hidden continuations packed via -initrd, and Wave 32B 20 real metered streams (14 bench42 incl. 6 jitter + 6 multi-switch/drift stress = 15,360 jobs) packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all three -initrd packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, BOOT 1 live bare-metal 16/16 review247 catalyst (0/16 clean FP) + 16/16 n=128 ordered2 exact recovery (0/16 saturation-first hits, 16/16 bit-exact raw/id/total query parity with Wave 32A, NK3=1), BOOT 2 live bare-metal pure-integer MDL-EM on 704 dirty RAM cells solving 12/12 (3,2)-poisoned streams (12/12 bit-exact host parity + 1,536/1,536 hidden continuation bits exact, NK3=1), and BOOT 3 live bare-metal Jitter-Guarded VOI Ring-Buffer Q8 Compass across 20 real metered streams (20/20 bit-exact host parity on lag-priced & strict meters, 0 skips, 0 shifts, beating Wave 31A strict and Join, NK3=1)
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave32_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31, Q34, and Study 248 live in ONE static bare-metal QEMU -initrd kernel on physical dirty Q32 RAM with FIPS SHA-256 restoration and NK3 kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd 5-class bit-plane audit, 704-cell dirty-RAM pure-integer MDL-EM clock on (3,2) bags, and 20-stream Jitter-Guarded VOI Ring Q8 Compass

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
GUEST_C = HERE / "qemu_wave32_compass_vm.c"
W32A_JSON = HERE / "compass_primon248_bitplane_universal_fault_audit_results.json"
W32B_JSON = HERE / "compass_reader44_audit_32_and_jitter_guard_results.json"
OUT_JSON = HERE / "compass_qemu_wave32_vm_results.json"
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
    hdr = struct.pack("<8sIIII", b"NEONVM32", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_bitplane_packet() -> Tuple[bytes, Dict[str, Any]]:
    w32a = json.loads(W32A_JSON.read_text(encoding="utf-8"))
    exp = w32a["qemu_export"]
    trows = exp["truth_warn"]
    cats = exp["catalyst_16_layouts"]
    ords = exp["ordered2_n128_16_cases"]
    buf = bytearray()
    buf += struct.pack("<III", len(trows), len(cats), len(ords))
    for r in trows:
        buf += bytes(int(v) for v in r)
    for c in cats:
        act = c["active_pos"]
        buf += struct.pack("<4B", int(act[0]), int(act[1]), int(act[2]), int(c["true_spare"]))
    for c in ords:
        act = c["active_pos"]
        buf += struct.pack(
            "<10B",
            int(act[0]), int(act[1]), int(act[2]),
            int(c["anchor"]), int(c["sp1"]), int(c["sp2"]), int(c["target"]),
            int(c["expected_raw_q"]), int(c["expected_id_q"]), int(c["expected_total_q"]),
        )
    pkt = _wrap_packet(1, 0x32013201, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_cat=len(cats), n_ord=len(ords), tape_seed=0x32013201)


def build_op2_mdl_em_packet() -> Tuple[bytes, Dict[str, Any]]:
    w32b = json.loads(W32B_JSON.read_text(encoding="utf-8"))
    streams = w32b["qemu_op2_export_12_poisoned_streams"]
    buf = bytearray()
    buf += struct.pack("<I", len(streams))
    for st in streams:
        votes = st["trail_votes"]
        sites = st["trail_sites"]
        fees = st["trail_fees"]
        fut = st["future_sides"]
        cyc = st["expected_cycle"]
        buf += struct.pack(
            "<IIbBH",
            len(votes),
            len(fut),
            int(st["expected_polarity"]),
            int(st["expected_period"]),
            int(st["expected_start_idx"]),
        )
        for v in cyc:
            buf += struct.pack("<b", int(v))
        for x, s, f in zip(votes, sites, fees, strict=True):
            buf += struct.pack("<bBH", int(x), int(s), int(f))
        for b in fut:
            buf += struct.pack("<B", int(b))
    pkt = _wrap_packet(2, 0x32023202, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_streams=len(streams), tape_seed=0x32023202)


def build_op3_jg_ring_packet() -> Tuple[bytes, Dict[str, Any]]:
    w32b = json.loads(W32B_JSON.read_text(encoding="utf-8"))
    streams = w32b["qemu_op3_export_20_metered_streams"]
    cal = w32b["part2_jitter_guard_466560jobs"]["calibration_null_4120000"]
    tau_alt = int(cal["tau_alt"])
    tau_lock = int(cal["tau_lock"])
    tau_join = int(cal["tau_join"])
    jg_cd = 24

    buf = bytearray()
    buf += struct.pack("<IIIII", len(streams), tau_alt, tau_lock, tau_join, jg_cd)
    total_jobs = 0
    for st in streams:
        n_jobs = len(st["fees16"])
        total_jobs += n_jobs
        buf += struct.pack(
            "<10I",
            n_jobs,
            int(st["expected_priced"]),
            int(st["expected_strict"]),
            int(st["expected_unpriced"]),
            int(st["expected_extra_lag"]),
            int(st["expected_strict_ctrl"]),
            int(st["expected_locks"]),
            int(st["expected_jg_armed"]),
            int(st["expected_v31_strict"]),
            int(st["expected_join"]),
        )
        for f16, f17, s16, s17 in zip(st["fees16"], st["fees17"], st["sites16"], st["sites17"], strict=True):
            buf += struct.pack("<HHBB", int(f16), int(f17), int(s16), int(s17))
    pkt = _wrap_packet(3, 0x32033203, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt), n_streams=len(streams), total_jobs=total_jobs,
        tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join, jg_cd=jg_cd, tape_seed=0x32033203,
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
        timeout=90,
    )
    dt = round(time.perf_counter() - t0, 3)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "BOOT_NEON_VM_V32" in lines, f"Missing boot banner: {lines}"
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


def main() -> None:
    t0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave32_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave32_compass_vm.elf"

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
                "-fno-pie", "-no-pie", "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_link), str(mb_entry), str(GUEST_C), "-o", str(elf),
            ],
            check=True,
        )
        elf_bytes = elf.read_bytes()
        elf_sha = hashlib.sha256(elf_bytes).hexdigest()

        # BOOT 1: OP 1 -- Wave 32A review247 catalyst + n=128 ordered2 bit-plane half-space audit!
        p1, m1 = build_op1_bitplane_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_bitplane.bin", m1["tape_seed"])
        op1 = {ln.split()[0]: _parse_kv_line(ln) for ln in b1["op_lines"]}
        assert op1["OP1_CAT14"]["cat_exact"] == 16 and op1["OP1_CAT14"]["clean_fp"] == 0
        assert op1["OP1_BITPLANE128"]["exact"] == 16 and op1["OP1_BITPLANE128"]["q_match"] == 16
        assert op1["OP1_BITPLANE128"]["sat_hits"] == 0 and op1["OP1_BITPLANE128"]["nk3"] == 1

        # BOOT 2: OP 2 -- Wave 32B Pure-Integer MDL-EM on 704 Dirty RAM Cells solving 12 (3,2) streams!
        p2, m2 = build_op2_mdl_em_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_mdl_em.bin", m2["tape_seed"])
        op2 = {ln.split()[0]: _parse_kv_line(ln) for ln in b2["op_lines"]}
        assert op2["OP2_MDL_EM"]["host_exact"] == 12
        assert op2["OP2_MDL_EM"]["fut_exact"] == 12
        assert op2["OP2_MDL_EM"]["fut_bits_ok"] == op2["OP2_MDL_EM"]["fut_bits_tot"] == 1536
        assert op2["OP2_MDL_EM"]["nk3"] == 1

        # BOOT 3: OP 3 -- Wave 32B Jitter-Guarded VOI Ring-Buffer Q8 Compass across 20 real metered streams!
        p3, m3 = build_op3_jg_ring_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_jg_ring.bin", m3["tape_seed"])
        op3 = {ln.split()[0]: _parse_kv_line(ln) for ln in b3["op_lines"]}
        assert op3["OP3_JG32"]["host_exact"] == 20
        assert op3["OP3_JG32"]["skipped"] == 0 and op3["OP3_JG32"]["shifts"] == 0
        assert op3["OP3_JG32"]["sum_strict"] < op3["OP3_JG32"]["sum_v31s"]
        assert op3["OP3_JG32"]["sum_strict"] < op3["OP3_JG32"]["sum_join"]
        assert op3["OP3_JG32"]["nk3"] == 1

        elapsed = round(time.perf_counter() - t0, 3)
        payload = dict(
            wave="32C",
            elf_bytes=len(elf_bytes),
            elf_sha256=elf_sha,
            boot1_op1_bitplane=dict(meta=m1, boot=b1, parsed=op1),
            boot2_op2_mdl_em=dict(meta=m2, boot=b2, parsed=op2),
            boot3_op3_jg_ring=dict(meta=m3, boot=b3, parsed=op3),
            all_boots_tape_restored=(b1["tape_restored"] and b2["tape_restored"] and b3["tape_restored"]),
            elapsed_s=elapsed,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

        print("=" * 96)
        print(f"WAVE 32C: STATIC BARE-METAL x86 QEMU -initrd MEGA-VM (3 LIVE BOOTS, {elapsed}s)")
        print(f"Single static ELF: {len(elf_bytes):,d} bytes | SHA-256: {elf_sha[:16]}... | -Wall -Wextra -Werror CLEAN")
        print("=" * 96)
        print(f"[BOOT 1 / OP 1: Wave 32A review247 Catalyst + n=128 ordered2 Bit-Plane Audit | {b1['elapsed_s']}s]")
        for ln in b1["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b1['tape_sha256'][:16]}...")
        print(f"[BOOT 2 / OP 2: Wave 32B Pure-Integer MDL-EM on 704 Dirty RAM Cells (12 (3,2) Streams) | {b2['elapsed_s']}s]")
        for ln in b2["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b2['tape_sha256'][:16]}...")
        print(f"[BOOT 3 / OP 3: Wave 32B Jitter-Guarded VOI Ring Q8 Compass (20 Streams, 15,360 Jobs) | {b3['elapsed_s']}s]")
        for ln in b3["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b3['tape_sha256'][:16]}...")
        print("=" * 96)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
