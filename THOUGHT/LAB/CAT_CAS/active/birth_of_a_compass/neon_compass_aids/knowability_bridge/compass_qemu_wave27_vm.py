"""Wave 27D: Static Bare-Metal x86 QEMU 10.2.1 -initrd VM Running (1) Sub-Linear Recursive s=2m Catalytic Trees AND_64 (32 Dirty Q32 Cells, 1,352 Evals) & AND_512 (48 Dirty Q32 Cells = 0.09375/in = 10.67x Sub-Linear, 140,608 Evals -- Strictly Beating H_3-Tree AND_343 on Inputs, Dirty Cells & Leaf Calls!) and (2) Pure-Integer Q8 Discounted RegimeCompass Live on 20 Real Metered order39 & Mid-Stream Regime-Drift Streams (640 Jobs) Borrowed on Dirty Q32 Physical RAM!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave27_tree_and_regime_vm.c (zero compiled-in problem tables, compiled once with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -Wall -Wextra -Werror), Wave 26B exported m=8 s=16 t=13 AG(2,4) symmetric tables packed via -initrd for recursive AND_64/AND_512 execution, and Wave 27C exported 20 real metered Compass Reader 39 order39 & mid-stream regime-drift streams (640 jobs) packed via -initrd for pure-integer Q8 RegimeCompass execution on borrowed dirty Q32 RAM cells tape[0..3]
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of both -initrd binary packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across both QEMU boots, 32 live bare-metal QEMU AND_64 tests on 32 dirty cells (0/32 errs, 1,352 leaf evals) + 16 live bare-metal QEMU AND_512 tests on 48 dirty cells hitting all 8 subtrees (0/16 errs, 140,608 leaf evals, NK3 skip-restore SHA-256 kill), 20/20 bit-exact host match on bare-metal Q8 RegimeCompass across 640 real metered Reader 39 jobs beating both Reader 39 and random-switch null, plus NK3 skip-restore SHA-256 kill on borrowed register cells
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave27_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, execute sub-linear s=2m recursive AND_64 (32b) & AND_512 (48b) AND pure-integer Q8 Discounted RegimeCompass live inside ONE static bare-metal QEMU -initrd kernel on dirty Q32 physical RAM
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd sub-linear AND_64/AND_512 trees and Q8 RegimeCompass controller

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
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
GUEST_C = HERE / "qemu_wave27_tree_and_regime_vm.c"
W26B_JSON = HERE / "compass_wall3_linear_s2m_50pct_clean_results.json"
W27C_JSON = HERE / "compass_reader39_drift_and_pareto_results.json"
OUT_JSON = HERE / "compass_qemu_wave27_vm_results.json"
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
    hdr = struct.pack("<8sIIII", b"NEONVM27", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_sublinear_tree_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Pack Wave 26B's m=8, s=16, t=13 (50% clean!) gadget for bare-metal recursive AND_64 & AND_512."""
    assert W26B_JSON.exists(), "Run Wave 26B first!"
    w26b = json.loads(W26B_JSON.read_text(encoding="ascii"))
    r8 = [r for r in w26b["linear_s2m_50pct_clean_ladder"] if r["m"] == 8][0]
    A_list = r8["export_A_list"]
    mons = [tuple(bm) for bm in r8["export_mons"]]
    poly_vpis = r8["export_poly_vpis"]

    depth_states = [list(combinations_with_replacement(range(10), d)) for d in range(5)]
    depth_idx = [{st: i for i, st in enumerate(lst)} for lst in depth_states]
    trans_flat: List[int] = []
    trans_off: List[int] = []
    for d in range(4):
        trans_off.append(len(trans_flat))
        nxt_map = depth_idx[d + 1]
        for st in depth_states[d]:
            for mi in range(10):
                trans_flat.append(nxt_map[tuple(sorted(st + (mi,)))])

    mon_masks = [sum(1 << r for r in bm) for bm in mons]
    active_by_val = [[mi for mi, mm in enumerate(mon_masks) if (val & mm) == mm] for val in range(16)]
    act_off: List[int] = []
    act_len: List[int] = []
    act_flat: List[int] = []
    for a in active_by_val:
        act_off.append(len(act_flat))
        act_len.append(len(a))
        act_flat.extend(a)

    buf = bytearray()
    for c0, c1 in A_list:
        buf += struct.pack("<II", c0, c1)
    for lst in depth_states:
        buf += struct.pack("<I", len(lst))
    for off in trans_off:
        buf += struct.pack("<I", off)
    buf += struct.pack("<I", len(trans_flat))
    buf += struct.pack(f"<{len(trans_flat)}H", *trans_flat)
    if len(trans_flat) & 1:
        buf += struct.pack("<H", 0)
    buf += struct.pack("<16B", *act_off)
    buf += struct.pack("<16B", *act_len)
    buf += struct.pack("<I", len(act_flat))
    buf += struct.pack(f"<{len(act_flat)}B", *act_flat)
    while len(buf) & 3:
        buf += b"\x00"
    for j in range(13):
        ws = [0] * 23
        for vpi in poly_vpis[j]:
            ws[vpi >> 5] |= 1 << (vpi & 31)
        buf += struct.pack("<23I", *ws)

    pkt = _wrap_packet(1, 0x27D00001, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), packet_sha256=hashlib.sha256(pkt).hexdigest())


def build_op2_q8_regime_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Pack Wave 27C's 20 real metered order39 & mid-stream regime-drift streams (640 jobs!) via -initrd."""
    assert W27C_JSON.exists(), "Run Wave 27C first!"
    w27c = json.loads(W27C_JSON.read_text(encoding="ascii"))
    streams = w27c["qemu_export_streams"]
    assert len(streams) == 20

    buf = bytearray()
    buf += struct.pack("<I", len(streams))
    total_jobs = 0
    for st in streams:
        jobs = st["jobs"]
        total_jobs += len(jobs)
        buf += struct.pack("<IIII", len(jobs), st["exp_q8_total"], st["exp_r39_total"], st["exp_fixed16"])
        for f16, f17, st16, st17 in jobs:
            buf += struct.pack("<HHBBBB", f16, f17, st16, st17, 0, 0)

    pkt = _wrap_packet(2, 0x27D00002, bytes(buf))
    return pkt, dict(
        n_streams=len(streams),
        total_jobs=total_jobs,
        stream_tags=[st["tag"] for st in streams],
        packet_bytes=len(pkt),
        packet_sha256=hashlib.sha256(pkt).hexdigest(),
    )


def boot_qemu_with_initrd(elf: Path, pkt_path: Path, expected_pkt_sha: str, tape_seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "qemu-system-x86_64",
            "-m", "64M",
            "-kernel", elf.name,
            "-initrd", pkt_path.name,
            "-display", "none",
            "-serial", "stdio",
            "-monitor", "none",
            "-no-reboot",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ],
        cwd=str(elf.parent),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    dt = round(time.perf_counter() - t0, 3)
    assert proc.returncode == 1, f"QEMU failed (rc={proc.returncode}): {proc.stderr}\nSTDOUT:\n{proc.stdout}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    kv: Dict[str, str] = {}
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) == 2:
            kv[parts[0]] = parts[1]
    assert "BOOT_NEON_VM_V27" in lines and "VM_DONE_OK" in lines, f"Missing markers: {proc.stdout}"
    assert kv["SHA_ABC"] == SHA_ABC_EXPECTED
    assert kv["INITRD_BYTES"].split()[2] == expected_pkt_sha
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv["TAPE_BEFORE"] == exp_tape and kv["TAPE_AFTER"] == exp_tape and kv["TAPE_RESTORED"] == "1"
    return dict(qemu_elapsed_s=dt, lines=lines, kv=kv, tape_sha256=exp_tape, initrd_sha256=expected_pkt_sha)


def main() -> None:
    t0 = time.perf_counter()
    assert shutil.which("qemu-system-x86_64") and shutil.which("gcc") and GUEST_C.exists()

    print("[1/3] Packing 2 sealed -initrd payloads (OP1 AND_64/AND_512 tree, OP2 Q8 RegimeCompass 20 streams)...", flush=True)
    pkt1, meta1 = build_op1_sublinear_tree_packet()
    pkt2, meta2 = build_op2_q8_regime_packet()
    print(f"  OP1={meta1['packet_bytes']}B | OP2={meta2['packet_bytes']}B ({meta2['n_streams']} streams = {meta2['total_jobs']} real metered jobs)", flush=True)

    print("[2/3] Compiling ONE static freestanding Multiboot ELF & booting live QEMU 10.2.1 twice...", flush=True)
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        td_p = Path(td)
        mb_s = td_p / "mb_entry.S"
        mb_s.write_text(
            """.section .multiboot
.align 4
.long 0x1BADB002
.long 0x00000003
.long -(0x1BADB002 + 0x00000003)

.section .text
.global _start
_start:
    mov $stack_top, %esp
    push %ebx
    push %eax
    call kmain
1:  hlt
    jmp 1b

.section .bss
.align 16
stack_bottom:
    .skip 131072
stack_top:
""",
            encoding="ascii",
        )
        mb_ld = td_p / "mb_link.ld"
        mb_ld.write_text(
            """ENTRY(_start)
SECTIONS {
    . = 1M;
    .text : { *(.multiboot) *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : { *(COMMON) *(.bss*) }
}
""",
            encoding="ascii",
        )
        elf = td_p / "qemu_wave27_tree_and_regime_vm.elf"
        comp = subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
                "-fno-pie", "-no-pie", "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_ld), str(mb_s), str(GUEST_C), "-o", str(elf),
            ],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{comp.stderr}")
        elf_bytes = elf.stat().st_size
        elf_sha = hashlib.sha256(elf.read_bytes()).hexdigest()
        print(f"  Static ELF compiled CLEAN (-Wall -Wextra -Werror): {elf_bytes:,} bytes, SHA {elf_sha[:16]}", flush=True)

        p1 = td_p / "op1_tree.bin"
        p2 = td_p / "op2_regime.bin"
        p1.write_bytes(pkt1)
        p2.write_bytes(pkt2)

        res1 = boot_qemu_with_initrd(elf, p1, meta1["packet_sha256"], 0x27D00001)
        print(f"  BOOT 1 (OP1 Sub-Linear Tree, {res1['qemu_elapsed_s']}s):", flush=True)
        print(f"    {res1['kv']['OP1_AND64']}", flush=True)
        print(f"    {res1['kv']['OP1_AND512']}", flush=True)

        res2 = boot_qemu_with_initrd(elf, p2, meta2["packet_sha256"], 0x27D00002)
        print(f"  BOOT 2 (OP2 Q8 RegimeCompass, {res2['qemu_elapsed_s']}s): {res2['kv']['OP2_Q8_REGIME']}", flush=True)

    print("[3/3] Asserting zero errors, 20/20 bit-exact host parity, and NK3 SHA-256 kills...", flush=True)
    m64 = dict(tok.split("=") for tok in res1["kv"]["OP1_AND64"].split())
    m512 = dict(tok.split("=") for tok in res1["kv"]["OP1_AND512"].split())
    mreg = dict(tok.split("=") for tok in res2["kv"]["OP2_Q8_REGIME"].split())

    assert m64["errs"] == "0" and m64["leaf_evals"] == "1352"
    assert m512["errs"] == "0" and m512["leaf_evals"] == "140608" and m512["nk3_caught"] == "1"
    assert mreg["exact_match"] == "20/20" and mreg["nk3_caught"] == "1"
    assert int(mreg["sum_q8"]) < int(mreg["sum_r39"]) and int(mreg["sum_q8"]) < int(mreg["sum_fix"]) and int(mreg["sum_q8"]) < int(mreg["sum_null"])

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="27D",
        static_kernel=dict(
            source=GUEST_C.name,
            elf_bytes=elf_bytes,
            elf_sha256=elf_sha,
            compiled_in_problem_tables=0,
            compiler_flags="-m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror",
        ),
        op1_sublinear_s2m_trees=dict(
            meta=meta1,
            AND_64=m64,
            AND_512=m512,
            tape_sha256=res1["tape_sha256"],
            tape_restored=True,
            qemu_elapsed_s=res1["qemu_elapsed_s"],
        ),
        op2_baremetal_q8_regime_compass=dict(
            meta=meta2,
            summary=mreg,
            tape_sha256=res2["tape_sha256"],
            tape_restored=True,
            qemu_elapsed_s=res2["qemu_elapsed_s"],
        ),
        total_elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 27D in {elapsed}s -> {OUT_JSON.name} (BOTH QEMU -initrd boots 100% PASS + FIPS SHA-256 restored!)", flush=True)


if __name__ == "__main__":
    main()
