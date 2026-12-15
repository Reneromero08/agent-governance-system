"""Wave 31D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Constant-Space Mega-VM Executing ALL THREE Wave 31 Breakthroughs Live on Physical Dirty Q32 RAM: (1) Wave 31C O(1) Constant-Space (6-7 Dirty Bits = 1 Single Dirty RAM Cell!) A_5 W_8 Sub-Quadratic Catalytic AND_81, AND_729, AND_4374 (624.9x), AND_6561 (1,093.5x!), & Mixed AND_3/OR_3/NOT NC^1 (729 Leaves, 8/8 Balanced!), (2) Wave 31B n=128 2-Spare Cooperative Pair Hidden-Rewiring Group-Testing Audit (16/16 Exact out of 162,751 Hypotheses = 8,565x!), and (3) Wave 31A VOI Dual-Speed Zero-Queue Ring-Buffer Q8 Compass (0 Queue Skips, 0 History Shifts, Strict Full-Ctrl-Work Meter) Across 18 Real Metered Streams (13,824 Jobs, 18/18 Bit-Exact Host Match)!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave31_constant_space_vm.c (ZERO compiled-in problem tables, ZERO libc, ZERO libm, compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -Wall -Wextra -Werror), Wave 31C 4,264-byte A_5 / W_8 / coset table packet packed via -initrd, Wave 31B 16 blind n=128 2-spare cooperative hidden-rewiring instances + Study 247 truth rows packed via -initrd, and Wave 31A 18 real metered streams (12 bench42 + 6 multi-switch/drift = 13,824 jobs) packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all three -initrd packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, BOOT 1 live bare-metal O(1) 6-7 dirty bit AND_81, AND_729, AND_4374 (624.9x), AND_6561 (1,093.5x on ONE 6-bit A_5 RAM cell!), and balanced NC^1_729 (8 ones / 8 zeros, 0 errs, NK3=1), BOOT 2 live bare-metal n=128 2-spare pair-rewiring audit (16/16 exact, 16/16 exact query-count match, 0 single-spare hits, NK3=1), and BOOT 3 live bare-metal VOI Ring-Buffer Q8 Compass (18/18 bit-exact host match on BOTH lag-priced & strict full-controller-work meters across 13,824 jobs, 0 skipped queue, 0 history shifts, beating Join, Wave 30C, Reader 42, and Fixed + NK3=1)
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave31_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31, Q34, and Wall-3 O(1) constant-space sub-quadratic catalysis live in ONE static bare-metal QEMU -initrd kernel on dirty Q32 physical RAM with FIPS SHA-256 restoration and NK3 kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd O(1) 1-cell A_5 W_8 AND_6561 & NC^1, n=128 2-spare audit, and 18-stream VOI Ring Q8 Compass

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
GUEST_C = HERE / "qemu_wave31_constant_space_vm.c"
W31A_JSON = HERE / "compass_reader43_voi_zeroqueue_strict_audit_results.json"
W31B_JSON = HERE / "compass_primon247_novelty_detector_and_rewire_audit_results.json"
W31C_JSON = HERE / "compass_wall3_a5_constant_space_subquadratic_results.json"
W31C_TBL = HERE.parents[3] / "experiments" / "_scratch" / "wave31c_a5" / "a5_w8_tables.bin"
OUT_JSON = HERE / "compass_qemu_wave31_vm_results.json"
SHA_ABC_EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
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
    hdr = struct.pack("<8sIIII", b"NEONVM31", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_a5_w8_packet() -> Tuple[bytes, Dict[str, Any]]:
    w31c = json.loads(W31C_JSON.read_text(encoding="utf-8"))
    raw = W31C_TBL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == w31c["qemu_table_bin_sha256"]
    pkt = _wrap_packet(1, 0x31013101, raw)
    return pkt, dict(packet_bytes=len(pkt), table_bytes=len(raw), tape_seed=0x31013101)


def build_op2_rewire128_packet() -> Tuple[bytes, Dict[str, Any]]:
    w31b = json.loads(W31B_JSON.read_text(encoding="utf-8"))
    exp = w31b["qemu_export_n128_2spare"]
    trows = exp["truth_rows"]
    cases = exp["cases"]
    buf = bytearray()
    buf += struct.pack("<II", len(trows), len(cases))
    for r in trows:
        buf += bytes(int(v) for v in r)
    for c in cases:
        act = c["active_pos"]
        buf += struct.pack(
            "<8B",
            int(act[0]), int(act[1]), int(act[2]),
            int(c["anchor"]), int(c["sp1"]), int(c["sp2"]),
            int(c["target"]), int(c["expected_q"]),
        )
    pkt = _wrap_packet(2, 0x31023102, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_cases=len(cases), tape_seed=0x31023102)


def build_op3_voi_ring_packet() -> Tuple[bytes, Dict[str, Any]]:
    w31a = json.loads(W31A_JSON.read_text(encoding="utf-8"))
    streams = w31a["qemu_export_18_streams"]
    cal = w31a["calibration_null_4120000"]
    tau_alt = int(cal["tau_alt"])
    tau_lock = int(cal["tau_lock"])
    tau_join = int(cal["tau_join"])

    buf = bytearray()
    buf += struct.pack("<IIII", len(streams), tau_alt, tau_lock, tau_join)
    total_jobs = 0
    for st in streams:
        n_jobs = len(st["fees16"])
        total_jobs += n_jobs
        buf += struct.pack(
            "<12I",
            n_jobs,
            int(st["expected_priced"]),
            int(st["expected_strict"]),
            int(st["expected_unpriced"]),
            int(st["expected_extra_lag"]),
            int(st["expected_strict_ctrl"]),
            int(st["expected_locks"]),
            int(st["expected_voi_unlocks"]),
            int(st["expected_join"]),
            int(st["expected_v30"]),
            int(st["expected_r42"]),
            int(st["expected_fix_best"]),
        )
        for f16, f17, s16, s17 in zip(st["fees16"], st["fees17"], st["sites16"], st["sites17"]):
            buf += struct.pack("<HHBB", int(f16), int(f17), int(s16), int(s17))
    pkt = _wrap_packet(3, 0x31033103, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt), n_streams=len(streams), total_jobs=total_jobs,
        tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join, tape_seed=0x31033103,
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
    assert "BOOT_NEON_VM_V31" in lines, f"Missing boot banner: {lines}"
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
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave31_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave31_constant_space_vm.elf"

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

        # BOOT 1: OP 1 -- O(1) 6-7 dirty bit A_5 W_8 AND_81, AND_729, AND_4374, AND_6561 & NC^1_729!
        p1, m1 = build_op1_a5_w8_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_a5_w8.bin", m1["tape_seed"])
        op1_parsed = {ln.split()[0]: _parse_kv_line(ln) for ln in b1["op_lines"]}
        assert op1_parsed["OP1_AND81"]["errs"] == 0 and op1_parsed["OP1_AND81"]["nk3"] == 1
        assert op1_parsed["OP1_AND729"]["errs"] == 0
        assert op1_parsed["OP1_AND4374"]["errs"] == 0
        assert op1_parsed["OP1_AND6561"]["errs"] == 0
        assert op1_parsed["OP1_NC1_729"]["errs"] == 0 and op1_parsed["OP1_NC1_729"]["ones"] == 8 and op1_parsed["OP1_NC1_729"]["zeros"] == 8

        # BOOT 2: OP 2 -- n=128 2-Spare Cooperative Pair Rewiring Audit!
        p2, m2 = build_op2_rewire128_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_rewire128.bin", m2["tape_seed"])
        op2 = _parse_kv_line(b2["op_lines"][0])
        assert op2["exact"] == op2["cases"] == 16
        assert op2["q_match"] == 16
        assert op2["single_spare_hits"] == 0
        assert op2["nk3"] == 1

        # BOOT 3: OP 3 -- 18-Stream VOI Dual-Speed Zero-Queue Ring-Buffer Q8 Compass (13,824 jobs)!
        p3, m3 = build_op3_voi_ring_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_voi_ring.bin", m3["tape_seed"])
        op3 = _parse_kv_line(b3["op_lines"][0])
        assert op3["host_exact"] == op3["streams"] == 18
        assert op3["skipped"] == 0 and op3["shifts"] == 0
        assert op3["sum_v31"] < op3["sum_join"] and op3["sum_strict"] < op3["sum_join"]
        assert op3["sum_v31"] < op3["sum_v30"]
        assert op3["nk3"] == 1

        elapsed = round(time.perf_counter() - t0, 3)
        payload = dict(
            wave="31D",
            kernel_c=GUEST_C.name,
            elf_bytes=len(elf_bytes),
            elf_sha256=elf_sha,
            boot1_op1_a5_w8_const_space=dict(meta=m1, boot=b1, parsed=op1_parsed),
            boot2_op2_rewire128_2spare=dict(meta=m2, boot=b2, parsed=op2),
            boot3_op3_voi_ring_18streams=dict(meta=m3, boot=b3, parsed=op3),
            all_3_boots_sha256_restored=True,
            elapsed_s=elapsed,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

        print("=" * 94)
        print(f"WAVE 31D: BARE-METAL QEMU 10.2.1 CONSTANT-SPACE MEGA-VM (ELF {len(elf_bytes):,d}B, {elapsed}s)")
        print(f"  ELF SHA-256: {elf_sha[:24]}... | ALL 3 BOOTS FIPS SHA-256 RAM RESTORED!")
        print("=" * 94)
        print(f"[BOOT 1 - OP1 A_5 W_8 O(1) 1-CELL CATALYSIS ({b1['elapsed_s']}s, {len(p1)}B -initrd)]")
        for ln in b1["op_lines"]:
            print(f"  {ln}")
        print(f"[BOOT 2 - OP2 n=128 2-SPARE PAIR REWIRE AUDIT ({b2['elapsed_s']}s, {len(p2)}B -initrd)]")
        print(f"  {b2['op_lines'][0]}  (avg_q={op2['sum_q']/16:.2f} out of 162,751 wirings!)")
        print(f"[BOOT 3 - OP3 VOI ZERO-QUEUE RING Q8 COMPASS ({b3['elapsed_s']}s, {len(p3):,d}B -initrd)]")
        print(f"  {b3['op_lines'][0]}")
        print("=" * 94)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
