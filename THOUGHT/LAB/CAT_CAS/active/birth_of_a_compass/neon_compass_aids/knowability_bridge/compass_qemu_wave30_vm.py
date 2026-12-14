"""Wave 30D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Trinity Mega-VM Executing THREE Live Frontier Engines on Dirty Q32 Physical RAM: (1) World-Record Ternary Radix-e (1.8928 b/d) LIVE AND_81 (12 RAM Cells!), AND_729 (18 Cells!), & AND_6561 (24 Cells = 273.4x Sub-Linear!) vs Binary BCKLS14 AND_4096 (24 Cells, Same 16.77M Evals!), (2) Wave 30A Self-Falsifying Non-Monotone Hidden-Inhibitor Pinpointer (n=64, 16/16 Exact!), and (3) Wave 30C Zero-Queue Double-Resonance Join-Assisted Q8 Compass Across 12 Real Metered bench42.py 768-Job Streams (9,216 Jobs, 12/12 Bit-Exact Host Match, 0 Skipped Queue Entries, Beating Join, Wave 29C, Reader 42, and Fixed)!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave30_trinity_vm.c (ZERO compiled-in problem tables, ZERO libc, ZERO libm, compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -Wall -Wextra -Werror), Wave 30B Gray-code flip schedules packed via -initrd (36 bytes total!) for live bare-metal Ternary AND_6561 vs Binary AND_4096 comparison, Wave 30A exported 16 unseen n=64 silent-singleton + hidden-inhibitor traps packed via -initrd (92 bytes!), and Wave 30C exported 12 real metered Compass bench42.py 768-job streams (9,216 jobs) packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all three -initrd packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, BOOT 1 live bare-metal Ternary AND_81 (12 cells!), AND_729 (18 cells!), AND_6561 (24 cells = 273.4x!) & Binary AND_4096 (24 cells, identical 16,777,216 evals -> +60.2% more inputs on same RAM & calls!) with 0 errs & 2x NK3 kills, BOOT 2 live bare-metal n=64 hidden-inhibitor pinpointing (16/16 exact inhibitor, 16/16 all-4 controls, 16/16 explicit reversal witnesses, 0/192 singleton hits, NK3 kill!), BOOT 3 live bare-metal 48-register Zero-Queue Double-Resonance Q8 Compass achieving 12/12 bit-exact host match across 9,216 real bench42.py jobs with 0 skipped queue entries while beating Join, Wave 29C, Reader 42, and Fixed + NK3 kill
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave30_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, execute all three Wave 30 breakthroughs live from ONE static bare-metal QEMU -initrd kernel on dirty Q32 physical RAM with FIPS SHA-256 restoration and NK3 kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd Ternary AND_6561 (24 cells), n=64 hidden-inhibitor pinpointer, and bench42 Zero-Queue Q8 Compass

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
GUEST_C = HERE / "qemu_wave30_trinity_vm.c"
W30A_JSON = HERE / "compass_primon247_nonmonotone_falsifier_and_fourier_results.json"
W30C_JSON = HERE / "compass_reader42_zeroqueue_resonance_join_results.json"
OUT_JSON = HERE / "compass_qemu_wave30_vm_results.json"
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
    hdr = struct.pack("<8sIIII", b"NEONVM30", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_radix_e_packet() -> Tuple[bytes, Dict[str, Any]]:
    # Closed reflected Gray-code flip schedules for m=2 ([0,1,0,1]) and m=3 ([0,1,0,2,0,1,0,2])!
    payload = struct.pack("<4B8B", 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0, 2)
    pkt = _wrap_packet(1, 0x30013001, payload)
    return pkt, dict(packet_bytes=len(pkt), tape_seed=0x30013001)


def build_op2_inh64_packet() -> Tuple[bytes, Dict[str, Any]]:
    w30a = json.loads(W30A_JSON.read_text(encoding="utf-8"))
    trials = w30a["part2_n64_inhibitor_scaling"]["qemu_export_16_n64_inhibitor"]
    buf = bytearray()
    buf += struct.pack("<I", len(trials))
    for tr in trials:
        for s in tr["slots"]:
            buf += struct.pack("<B", int(s))
    pkt = _wrap_packet(2, 0x30023002, bytes(buf))
    return pkt, dict(packet_bytes=len(pkt), n_trials=len(trials), tape_seed=0x30023002)


def build_op3_zeroqueue_bench42_packet() -> Tuple[bytes, Dict[str, Any]]:
    w30c = json.loads(W30C_JSON.read_text(encoding="utf-8"))
    streams = w30c["qemu_export_12_bench42_streams"]
    cal = w30c["calibration_null_4120000"]
    tau_lock = int(cal["tau_lock"])
    tau_join = int(cal["tau_join"])

    buf = bytearray()
    buf += struct.pack("<III", len(streams), tau_lock, tau_join)
    total_jobs = 0
    for st in streams:
        jobs = st["jobs"]
        total_jobs += len(jobs)
        buf += struct.pack(
            "<IIIIIIIIII",
            len(jobs),
            int(st["expected_priced"]),
            int(st["expected_unpriced"]),
            int(st["expected_extra_lag"]),
            int(st["expected_active"]),
            int(st["expected_locks"]),
            int(st["expected_join"]),
            int(st["expected_w29"]),
            int(st["expected_r42"]),
            int(st["expected_fix_best"]),
        )
        for f16, f17, s16, s17 in jobs:
            buf += struct.pack("<HHBB", int(f16), int(f17), int(s16), int(s17))
    pkt = _wrap_packet(3, 0x30033003, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt), n_streams=len(streams), total_jobs=total_jobs,
        tau_lock=tau_lock, tau_join=tau_join, tape_seed=0x30033003,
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
    assert proc.returncode == 1, f"QEMU failed (rc={proc.returncode}): {proc.stderr}\nSTDOUT:\n{proc.stdout}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    kv: Dict[str, str] = {}
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) == 2:
            kv[parts[0]] = parts[1]
    assert "BOOT_NEON_VM_V30" in lines and "VM_DONE_OK" in lines, f"Missing markers: {proc.stdout}"
    assert kv["SHA_ABC"] == SHA_ABC_EXPECTED
    assert kv["INITRD_BYTES"].split()[2] == expected_pkt_sha
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv["TAPE_BEFORE"] == exp_tape and kv["TAPE_AFTER"] == exp_tape and kv["TAPE_RESTORED"] == "1"
    return dict(qemu_elapsed_s=dt, lines=lines, kv=kv, tape_sha256=exp_tape, initrd_sha256=expected_pkt_sha)


def main() -> None:
    t0 = time.perf_counter()
    assert shutil.which("qemu-system-x86_64") and shutil.which("gcc") and GUEST_C.exists()

    print("[1/3] Packing 3 sealed -initrd payloads (OP1 36B radix-e, OP2 92B inh64, OP3 55KB bench42)...", flush=True)
    pkt1, meta1 = build_op1_radix_e_packet()
    pkt2, meta2 = build_op2_inh64_packet()
    pkt3, meta3 = build_op3_zeroqueue_bench42_packet()
    print(f"  OP1={meta1['packet_bytes']}B | OP2={meta2['packet_bytes']}B ({meta2['n_trials']} trials) | OP3={meta3['packet_bytes']}B ({meta3['n_streams']} bench42 streams = {meta3['total_jobs']} jobs)", flush=True)

    print("[2/3] Compiling ONE static freestanding Multiboot ELF (-Wall -Wextra -Werror) & booting live QEMU 10.2.1 3x...", flush=True)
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
        elf = td_p / "qemu_wave30_trinity_vm.elf"
        subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
                "-fno-pie", "-no-pie", "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_ld), str(mb_s), str(GUEST_C), "-o", str(elf),
            ],
            check=True,
        )
        elf_bytes = elf.stat().st_size
        elf_sha = hashlib.sha256(elf.read_bytes()).hexdigest()

        b1 = run_qemu_boot(elf, pkt1, "op1_radix.bin", meta1["tape_seed"])
        b2 = run_qemu_boot(elf, pkt2, "op2_inh64.bin", meta2["tape_seed"])
        b3 = run_qemu_boot(elf, pkt3, "op3_zq42.bin", meta3["tape_seed"])

    def parse_kv(s: str) -> Dict[str, int]:
        return {k: int(v) for tok in s.split() for k, v in [tok.split("=")]}

    p_ter = parse_kv(b1["kv"]["OP1_TER"])
    p_bin = parse_kv(b1["kv"]["OP1_BIN"])
    p_inh = parse_kv(b2["kv"]["OP2_INH64"])
    p_zq = parse_kv(b3["kv"]["OP3_ZQ42"])

    assert p_ter["e81"] == 0 and p_ter["e729"] == 0 and p_ter["e6561"] == 0 and p_ter["ev6561"] == 16777216 and p_ter["nk3"] == 1
    assert p_bin["e4096"] == 0 and p_bin["ev4096"] == 16777216 and p_bin["nk3"] == 1
    assert p_inh["inh_ok"] == 16 and p_inh["all4_ok"] == 16 and p_inh["rev_ok"] == 16 and p_inh["sing"] == 0 and p_inh["nk3"] == 1
    assert p_zq["host_exact"] == 12 and p_zq["skipped"] == 0 and p_zq["sum_zq"] < p_zq["sum_join"] and p_zq["sum_zq"] < p_zq["sum_w29"] and p_zq["sum_zq"] < p_zq["sum_r42"] and p_zq["sum_zq"] < p_zq["sum_fix"] and p_zq["nk3"] == 1

    payload = dict(
        wave="Wave 30D",
        theorem="ONE static freestanding bare-metal x86 Multiboot QEMU 10.2.1 -initrd Trinity Mega-VM (zero compiled-in tables, -Wall -Wextra -Werror) executes ALL THREE Wave 30 frontier engines on physical dirty Q32 RAM with FIPS SHA-256 restoration & NK3 kills: (1) LIVE Ternary Radix-e AND_81 (12 cells!), AND_729 (18 cells!), & AND_6561 (24 cells = 273.4x sub-linear!) beating Binary AND_4096 by +60.2% inputs on identical 24 cells & 16.77M evals, (2) LIVE n=64 Self-Falsifying Hidden-Inhibitor Pinpointer (16/16 exact inhibitor + all-4 + reversal witness, 0/192 singletons), and (3) LIVE 48-register Zero-Queue Double-Resonance Join-Assisted Q8 Compass across 12 real metered bench42.py 768-job streams (9,216 jobs, 12/12 bit-exact host match, 0 skipped queue entries, beating Join, Wave 29C, Reader 42, and Fixed)!",
        elf_bytes=elf_bytes,
        elf_sha256=elf_sha,
        boot1_op1_radix_e=dict(meta=meta1, ternary=p_ter, binary=p_bin, qemu_s=b1["qemu_elapsed_s"], tape_sha256=b1["tape_sha256"], initrd_sha256=b1["initrd_sha256"]),
        boot2_op2_inh64=dict(meta=meta2, parsed=p_inh, qemu_s=b2["qemu_elapsed_s"], tape_sha256=b2["tape_sha256"], initrd_sha256=b2["initrd_sha256"]),
        boot3_op3_zq42=dict(meta=meta3, parsed=p_zq, qemu_s=b3["qemu_elapsed_s"], tape_sha256=b3["tape_sha256"], initrd_sha256=b3["initrd_sha256"]),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"[3/3] ALL THREE BARE-METAL QEMU BOOTS PASSED! Static ELF={elf_bytes:,}B (sha={elf_sha[:12]}...)")
    print(
        f"  BOOT 1 (OP1, {b1['qemu_elapsed_s']}s, initrd={meta1['packet_bytes']}B): "
        f"Ternary AND_81(12b)/AND_729(18b)/AND_6561(24b = 273.4x!) errs=0/0/0 evals={p_ter['ev6561']:,} (nk3={p_ter['nk3']}) "
        f"vs Binary AND_4096(24b) errs=0 evals={p_bin['ev4096']:,} (nk3={p_bin['nk3']}) | SHA restored"
    )
    print(
        f"  BOOT 2 (OP2, {b2['qemu_elapsed_s']}s, initrd={meta2['packet_bytes']}B): "
        f"n=64 Inhibitor: inh={p_inh['inh_ok']}/16 all4={p_inh['all4_ok']}/16 rev={p_inh['rev_ok']}/16 "
        f"avg_q={p_inh['sum_q']/16:.1f} sing={p_inh['sing']}/192 nk3={p_inh['nk3']} | SHA restored"
    )
    print(
        f"  BOOT 3 (OP3, {b3['qemu_elapsed_s']}s, initrd={meta3['packet_bytes']}B): "
        f"bench42 Zero-Queue Q8 (12 streams = {p_zq['jobs']} jobs, host_exact={p_zq['host_exact']}/12, skipped=0, extra_lag={p_zq['sum_ex']}): "
        f"ZQ_P={p_zq['sum_zq']:,} < Join={p_zq['sum_join']:,} < W29C={p_zq['sum_w29']:,} < R42={p_zq['sum_r42']:,} < Fix={p_zq['sum_fix']:,} | nk3={p_zq['nk3']} | SHA restored"
    )
    print(f"Total elapsed={payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
